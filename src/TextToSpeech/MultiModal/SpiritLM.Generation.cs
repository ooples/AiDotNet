using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.FrontEnd;
using AiDotNet.TextToSpeech.Latest;

namespace AiDotNet.TextToSpeech.MultiModal;

public partial class SpiritLM<T>
{
    private TResult Inference<TResult>(Func<TResult> run)
    {
        ThrowIfDisposed();
        bool wasTraining = IsTrainingMode;
        var outer = _samplingRandom;
        SetTrainingMode(false);
        // Each call samples from a generator seeded afresh, so a call depends on its input and the seed only.
        _samplingRandom = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(SeedValue);
        try
        {
            using var _ = new NoGradScope<T>();
            return run();
        }
        finally
        {
            _samplingRandom = outer;
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// The prompt of interleaved inputs (the release's <c>_build_prompt</c>): each run of a modality opened by its marker,
    /// speech as its token string, and the output modality's marker when the last input differs.
    /// </summary>
    /// <exception cref="NotSupportedException">Always, once the arguments are valid: this step is not available in this
    /// version.</exception>
    public string Prompt(IReadOnlyList<SpiritLmContent<T>> inputs, SpiritLmModality output)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        throw UnavailableTextStep.Error("Writing a SpiritLM prompt of text and speech tokens", UseAnotherModel);
    }

    private Tensor<T> Row(Tensor<T> logits)
    {
        int vocabulary = _options.VocabSize;
        return Engine.TensorSlice(Engine.Reshape(logits, new[] { logits.Length }), new[] { logits.Length - vocabulary }, new[] { vocabulary });
    }

    private Tensor<T> Embed(IReadOnlyList<int> ids)
    {
        var table = new int[1, ids.Count];
        for (int i = 0; i < ids.Count; i++)
        {
            if (ids[i] < 0 || ids[i] >= _options.VocabSize) throw new ArgumentOutOfRangeException(nameof(ids), $"Token ids lie in [0, {_options.VocabSize}).");
            table[0, i] = ids[i];
        }
        return LanguageModel.Embed(table);
    }

    /// <summary>
    /// Continues prompt ids by up to <paramref name="maxNewTokens"/> (and the context of
    /// <see cref="SpiritLMOptions.MaxTextLength"/>), until <c>&lt;/s&gt;</c>, with the forbidden ids at −∞ (transformers'
    /// <c>bad_words_ids</c>) and transformers' sampling (temperature, top-k, top-p; greedy at temperature 0).
    /// </summary>
    internal List<int> GenerateIds(int[] prompt, HashSet<int> forbidden, int maxNewTokens, Random random)
    {
        if (prompt.Length >= _options.MaxTextLength) throw new ArgumentException($"The prompt's {prompt.Length} tokens fill the {_options.MaxTextLength}-token context.");
        var cache = new LlamaCache<T>();
        var (_, logits) = LanguageModel.Forward(Embed(prompt), null, null, cache, lastLogitsOnly: true);
        int end = Tokenizer.EosId;
        var generated = new List<int>();
        while (generated.Count < maxNewTokens && cache.Length < _options.MaxTextLength)
        {
            var row = Row(logits!);
            row = TtsSampling<T>.Forbid(row, forbidden);
            int next = _options.Temperature <= 0 ? NucleusSampling<T>.Greedy(row) : NucleusSampling<T>.Sample(row, _options.Temperature, _options.TopK, _options.TopP, null, random);
            generated.Add(next);
            if (next == end) break;
            (_, logits) = LanguageModel.Forward(Embed(new[] { next }), null, null, cache, lastLogitsOnly: true);
        }
        return generated;
    }

    /// <summary>The paper's limit (App. D) for a generation of <paramref name="output"/> after inputs ending in
    /// <paramref name="lastInputIsSpeech"/>.</summary>
    internal int MaxNewTokens(SpiritLmModality output, bool lastInputIsSpeech) => output switch
    {
        SpiritLmModality.Text => _options.MaxNewTextTokens,
        _ => lastInputIsSpeech ? _options.MaxNewSpeechTokensFromSpeech : _options.MaxNewSpeechTokensFromText,
    };

    /// <summary>
    /// Generates <paramref name="output"/> after interleaved text and speech (the release's <c>Spiritlm.generate</c>): the
    /// prompt built, the other modality's tokens forbidden unless the output is arbitrary, and the result decoded — text as
    /// it is, speech voiced. An arbitrary generation is split into its text and speech runs; a speech run continuing the
    /// prompt's last speech is voiced with that speech as context and the context's share of the audio cut, and speech runs
    /// of fewer than 25 units are dropped, as the release does.
    /// </summary>
    /// <exception cref="NotSupportedException">Always, once the arguments are valid: generation needs speech-token steps that
    /// are not available in this version.</exception>
    public IReadOnlyList<SpiritLmContent<T>> Generate(IReadOnlyList<SpiritLmContent<T>> inputs, SpiritLmModality output)
    {
        ThrowIfDisposed();
        if (inputs is null || inputs.Count == 0) throw new ArgumentException("Give at least one input.", nameof(inputs));
        string prompt = Prompt(inputs, output);
        return Inference(() => GenerateFrom(prompt, output, MaxNewTokens(output, inputs[inputs.Count - 1].IsSpeech)));
    }

    /// <summary>Generates after a prompt already written as a string (<c>[Text]…</c>, <c>[Speech][Hu…]…</c>).</summary>
    public IReadOnlyList<SpiritLmContent<T>> Generate(string prompt, SpiritLmModality output, int maxNewTokens)
    {
        ThrowIfDisposed();
        if (prompt is null) throw new ArgumentNullException(nameof(prompt));
        if (maxNewTokens <= 0) throw new ArgumentOutOfRangeException(nameof(maxNewTokens));
        return Inference(() => GenerateFrom(prompt, output, maxNewTokens));
    }

    private IReadOnlyList<SpiritLmContent<T>> GenerateFrom(string prompt, SpiritLmModality output, int maxNewTokens)
    {
        if (output == SpiritLmModality.Arbitrary)
            throw UnavailableTextStep.Error("Splitting SpiritLM's output into text and speech", UseAnotherModel);
        var ids = GenerateIds(Encode(prompt), Forbidden(output), maxNewTokens, SamplingRandom());
        string fresh = Decode(ids).Trim();
        return output == SpiritLmModality.Text
            ? new[] { SpiritLmContent<T>.FromText(fresh) }
            : new[] { new SpiritLmContent<T> { SpeechTokens = fresh, Audio = Speak(fresh) } };
    }

    // ---------------------------------------------------------------- TTS

    /// <summary>The speech SpiritLM writes after <c>[Text]{text}[Speech]</c> (text-to-speech continuation, App. D's 200
    /// tokens).</summary>
    public override Tensor<T> Synthesize(string text)
    {
        ThrowIfDisposed();
        if (text is null) throw new ArgumentNullException(nameof(text));
        if (IsOnnxMode && OnnxModel is not null) return OnnxModel.Run(PreprocessText(text));
        if (!HasPaperLayers) return base.Synthesize(text);
        return PredictCore(PreprocessText(text));
    }

    /// <inheritdoc />
    /// <remarks>The text's token ids (<see cref="TokenizeText"/>).</remarks>
    protected override Tensor<T> PreprocessText(string text)
    {
        if (!HasPaperLayers) return base.PreprocessText(text);
        var ids = TokenizeText(text);
        if (ids.Length == 0) throw new ArgumentException("The text has no tokens.", nameof(text));
        return IndexTtsOps.Ids<T>(ids);
    }

    private int[] TokenIds(Tensor<T> tensor, string name)
    {
        var ids = new int[tensor.Length];
        var values = ConversionsHelper.ToDoubles<T>(tensor.ToArray());
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = (int)Math.Round(values[i]);
            if (ids[i] < 0 || ids[i] >= _options.VocabSize) throw new ArgumentOutOfRangeException(name, $"Token ids lie in [0, {_options.VocabSize}).");
        }
        return ids;
    }

    /// <inheritdoc />
    /// <remarks><paramref name="input"/> is the text's token ids; the result is the 16 kHz speech SpiritLM writes after
    /// it.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null) return OnnxModel.Run(input);
        if (!HasPaperLayers) return base.PredictCore(input);
        string text = Decode(TokenIds(input, nameof(input)));
        var result = Generate(new[] { SpiritLmContent<T>.FromText(text) }, SpiritLmModality.Speech);
        return result[0].Audio ?? new Tensor<T>(new[] { 0 });
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessAudio(Tensor<T> output) => output;
}
