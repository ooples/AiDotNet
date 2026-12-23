using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.TextToSpeech.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>
/// Llasa: a Llama language model that writes the codes of a single-codebook speech codec after the text it reads.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>Reference:</b> "Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis" (Ye et al.
/// 2025, arXiv:2502.04128).</para>
/// <para><b>Verified against the paper only.</b> This class was written from the paper and the Llasa-1B model card. It has not
/// been compared with the authors' program and doesn't load their weights (CC-BY-NC-4.0), whose vocabulary is ordered
/// differently.</para>
/// <para>
/// A sequence is the text's tokens between two markers, then a marker that starts the speech, the speech codes and a marker
/// that ends them (§2.2 and §3.2.1: text left, speech right; the markers are the model card's). Training is next-token
/// prediction with the loss on the speech codes and the end marker only. Synthesis samples codes until the end marker or
/// <see cref="LlasaOptions.MaxSequenceLength"/>. With a <see cref="TtsModelBase{T}.Voice"/> whose
/// <see cref="TtsVoice{T}.ReferenceTokens"/> hold the transcript of a recording and whose
/// <see cref="TtsVoice{T}.ReferenceCodecTokens"/> hold its codes, the text follows that transcript and the codes continue
/// the recording's, which clones its voice (the model card's prompted synthesis). The paper's inference-time search with
/// external verifiers is not part of this class.
/// </para>
/// <para><b>For Beginners:</b> give the model a codec (X-codec2 for Llasa) to hear the result; without one,
/// <see cref="TtsModelBase{T}.Predict"/> returns the codes.</para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis",
    "https://arxiv.org/abs/2502.04128",
    Year = 2025,
    Authors = "Ye et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-5, Schedule = LearningRateSchedulerType.LinearWarmup,
                WarmupFraction = 0.01, PostWarmupDecay = LinearWarmupScheduler.DecayMode.Cosine,
                Source = "Ye et al. 2025, Sec. 3.2.1: peak learning rate 5e-5, cosine schedule to 10 % after a warmup of 3 % of one of " +
                         "three epochs. The paper doesn't name the optimizer; AdamW is this library's choice.")]
public partial class Llasa<T> : TtsModelBase<T>, ICodecTts<T>
{
    private readonly LlasaOptions _options;
    private readonly IAudioCodec<T>? _codec;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private LlamaNetwork<T>? _network;

    /// <summary>Creates a trainable model.</summary>
    /// <param name="architecture">The network architecture. Custom layers aren't supported: the paper fixes the network.</param>
    /// <param name="options">The settings, or null for Llasa-1B's.</param>
    /// <param name="codec">The speech codec whose codes the model writes (X-codec2 for Llasa), or null to work on codes only.</param>
    /// <param name="optimizer">The optimizer, or null for the paper's schedule.</param>
    public Llasa(
        NeuralNetworkArchitecture<T> architecture,
        LlasaOptions? options = null,
        IAudioCodec<T>? codec = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new LlasaOptions();
        _options.Validate();
        if (Architecture.Layers is { Count: > 0 })
            throw new ArgumentException("Llasa builds the paper's network and can't use custom layers.", nameof(architecture));
        if (codec is not null && (codec.NumQuantizers != 1 || codec.CodebookSize != _options.SpeechCodebookSize))
            throw new ArgumentException(
                $"Llasa writes one codebook of {_options.SpeechCodebookSize} codes; the codec has {codec.NumQuantizers} of {codec.CodebookSize}.",
                nameof(codec));
        _codec = codec;
        Options = _options;
        base.SampleRate = codec?.SampleRate ?? _options.SampleRate;
        base.HopSize = _options.HopSize;
        base.HiddenDim = _options.HiddenDim;
        _optimizer = optimizer ?? CreatePaperOptimizer();
        InitializeLayers();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
    {
        int steps = _options.TrainingSteps;
        var schedule = new LinearWarmupScheduler(_options.LearningRate, Math.Max(1, (int)Math.Round(0.01 * steps)), steps,
            decayMode: LinearWarmupScheduler.DecayMode.Cosine, endLr: 0.1 * _options.LearningRate);
        var optimizer = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay,
            trainingStepsOverride: steps, learningRateSchedulerOverride: schedule)
            ?? throw new InvalidOperationException("Llasa's training recipe could not be created.");
        // The paper doesn't clip gradients.
        if (optimizer.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> settings)
            settings.EnableGradientClipping = false;
        return optimizer;
    }

    /// <inheritdoc />
    public int MaxTextLength => _options.MaxTextLength;

    /// <inheritdoc />
    protected override int MaxTextTokens => _options.MaxTextLength;

    /// <inheritdoc />
    public int NumCodebooks => 1;

    /// <inheritdoc />
    public int CodebookSize => _options.SpeechCodebookSize;

    /// <inheritdoc />
    public int CodecFrameRate => _codec?.TokenFrameRate ?? _options.SampleRate / _options.HopSize;

    /// <inheritdoc />
    public override int CodecTokenCodebooks => 1;

    /// <inheritdoc />
    public override int CodecTokenVocabulary => _options.SpeechCodebookSize;

    /// <inheritdoc />
    protected override TtsSupervision RequiredSupervision => TtsSupervision.CodecTokens;

    // ------------------------------------------------------------- layout

    private int TextStart => _options.TextVocabularySize;
    private int TextEnd => _options.TextVocabularySize + 1;
    private int SpeechStart => _options.TextVocabularySize + 2;

    /// <summary>The id of the marker that ends the speech.</summary>
    internal int SpeechEnd => _options.TextVocabularySize + 3;

    /// <summary>The id of speech code 0; code c is this plus c.</summary>
    internal int SpeechOffset => _options.TextVocabularySize + LlasaOptions.MarkerCount;

    /// <summary>The prompt the model continues: the text between its markers, the speech marker and any prompt codes.</summary>
    internal int[] Prompt(IReadOnlyList<int> text, IReadOnlyList<int> promptCodes)
    {
        CheckText(text);
        CheckCodes(promptCodes);
        var ids = new List<int>(text.Count + promptCodes.Count + 3) { TextStart };
        ids.AddRange(text);
        ids.Add(TextEnd);
        ids.Add(SpeechStart);
        foreach (int code in promptCodes) ids.Add(SpeechOffset + code);
        if (ids.Count >= _options.MaxSequenceLength)
            throw new ArgumentException(
                $"The prompt has {ids.Count} tokens; {nameof(LlasaOptions.MaxSequenceLength)} is {_options.MaxSequenceLength}.");
        return ids.ToArray();
    }

    /// <summary>A training sequence and its labels: the codes and the end marker are scored, everything before them is
    /// not (−100). The sequence is cropped to <see cref="LlasaOptions.MaxSequenceLength"/>.</summary>
    internal (int[] Ids, int[] Labels) TrainingSequence(IReadOnlyList<int> text, IReadOnlyList<int> codes)
    {
        if (codes.Count == 0) throw new ArgumentException("The recording has no codes.", nameof(codes));
        var prompt = Prompt(text, Array.Empty<int>());
        int length = Math.Min(prompt.Length + codes.Count + 1, _options.MaxSequenceLength);
        var ids = new int[length];
        var labels = new int[length];
        for (int i = 0; i < length; i++)
        {
            int s = i - prompt.Length;
            ids[i] = s < 0 ? prompt[i] : s < codes.Count ? SpeechOffset + codes[s] : SpeechEnd;
            labels[i] = s < 0 ? -100 : ids[i];
        }
        return (ids, labels);
    }

    private void CheckText(IReadOnlyList<int> text)
    {
        if (text.Count == 0) throw new ArgumentException("The text has no tokens.", nameof(text));
        foreach (int id in text)
            if (id < 0 || id >= _options.TextVocabularySize)
                throw new ArgumentOutOfRangeException(nameof(text), $"Text token {id} is outside [0, {_options.TextVocabularySize}).");
    }

    private void CheckCodes(IReadOnlyList<int> codes)
    {
        foreach (int code in codes)
            if (code < 0 || code >= _options.SpeechCodebookSize)
                throw new ArgumentOutOfRangeException(nameof(codes), $"Speech code {code} is outside [0, {_options.SpeechCodebookSize}).");
    }

    // ------------------------------------------------------------- network

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (_network is not null) return;
        var layers = new List<LayerBase<T>>();
        _network = new LlamaNetwork<T>(Engine, layers, new LlamaConfiguration
        {
            VocabSize = _options.VocabSize,
            Hidden = _options.HiddenDim,
            Layers = _options.NumDecoderLayers,
            Heads = _options.NumHeads,
            KeyValueHeads = _options.KeyValueHeads,
            Intermediate = _options.IntermediateSize,
            RmsEpsilon = _options.RmsEpsilon,
            RopeTheta = _options.RopeTheta,
            RopeScalingFactor = _options.RopeScalingFactor,
            TieWordEmbeddings = _options.TieWordEmbeddings,
        });
        // Llama's initialization: normal weights of standard deviation 0.02, norms at 1.
        _network.InitializeLikeReference(RandomHelper.CreateSeededRandom(Architecture.RandomSeed ?? _options.SamplingSeed));
        ComponentLayers.AddRange(layers);
    }

    private LlamaNetwork<T> Network => _network ?? throw new InvalidOperationException("Llasa's network has not been built.");

    private static int[,] Row(IReadOnlyList<int> ids)
    {
        var row = new int[1, ids.Count];
        for (int i = 0; i < ids.Count; i++) row[0, i] = ids[i];
        return row;
    }

    // ------------------------------------------------------------- synthesis

    /// <inheritdoc />
    protected override Tensor<T> PreprocessText(string text)
    {
        Guard.NotNull(text);
        var tokenizer = _options.TextTokenizer ?? throw new InvalidOperationException(
            $"Llasa reads text through its language model's tokenizer. Set {nameof(LlasaOptions)}.{nameof(LlasaOptions.TextTokenizer)}, " +
            "or pass token ids to Predict.");
        var ids = tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds;
        if (ids.Count == 0) throw new ArgumentException("The text has no tokens.", nameof(text));
        if (ids.Count > MaxTextTokens)
            throw new ArgumentException($"The text has {ids.Count} tokens; {nameof(LlasaOptions.MaxTextLength)} is {MaxTextTokens}.", nameof(text));
        return IdTensor(ids);
    }

    /// <summary>Generates speech codes, <c>[frames, 1]</c>, from text token ids <c>[tokens]</c> (or <c>[batch, frames, 1]</c>
    /// from <c>[batch, tokens]</c>, padded with code 0).</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        if (input.Rank == 1) return Codes(Generate(RoundedIds(input)));
        if (input.Rank != 2)
            throw new ArgumentException($"Expected text tokens [tokens] or [batch, tokens], got [{string.Join(", ", input.Shape)}].", nameof(input));
        var outputs = new List<Tensor<T>>(input.Shape[0]);
        for (int b = 0; b < input.Shape[0]; b++) outputs.Add(Codes(Generate(RoundedIds(BatchRow(input, b)))));
        return PadAndStack(outputs, 1);
    }

    private static Tensor<T> Codes(int[] codes) => new Tensor<T>(new[] { codes.Length, 1 },
        new Vector<T>(Array.ConvertAll(codes, c => MathHelper.GetNumericOperations<T>().FromDouble(c))));

    /// <summary>Samples codes after <paramref name="text"/> until the end marker or the sequence limit.</summary>
    internal int[] Generate(IReadOnlyList<int> text)
    {
        int[] promptCodes = Array.Empty<int>();
        IReadOnlyList<int> fullText = text;
        if (Voice?.ReferenceCodecTokens is { } reference)
        {
            var transcript = Voice.ReferenceTokens ?? throw new InvalidOperationException(
                $"Prompted synthesis continues the text of the recording; set {nameof(TtsVoice<T>.ReferenceTokens)} on {nameof(Voice)} " +
                "to the token ids of its transcript.");
            promptCodes = RoundedIds(reference);
            fullText = RoundedIds(transcript).Concat(text).ToArray();
        }
        var prompt = Prompt(fullText, promptCodes);
        var network = Network;
        network.Training = false;
        using var _ = new NoGradScope<T>();
        var random = RandomHelper.CreateSeededRandom(_options.SamplingSeed);
        var cache = new LlamaCache<T>();
        var codes = new List<int>();
        var logits = network.Forward(network.Embed(Row(prompt)), null, null, cache, lastLogitsOnly: true).Logits
            ?? throw new InvalidOperationException("The decoder produced no logits.");
        for (int length = prompt.Length; length < _options.MaxSequenceLength; length++)
        {
            int next = Draw(logits, random);
            if (next == SpeechEnd) break;
            codes.Add(next - SpeechOffset);
            if (length + 1 == _options.MaxSequenceLength) break;
            logits = network.Forward(network.Embed(new[,] { { next } }), null, null, cache, lastLogitsOnly: true).Logits
                ?? throw new InvalidOperationException("The decoder produced no logits.");
        }
        return codes.ToArray();
    }

    /// <summary>Draws the next token among the speech codes and the end marker, with the temperature and top-p of the
    /// options. Text tokens and the other markers carry no loss in training, so they are never drawn.</summary>
    internal int Draw(Tensor<T> logits, Random random) => SpeechTokenSampler<T>.Draw(Engine, logits, _options.VocabSize,
        SpeechEnd, _options.VocabSize - SpeechEnd, _options.Temperature, _options.TopP, random);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessAudio(Tensor<T> modelOutput) => DecodeFromTokens(modelOutput);

    private IAudioCodec<T> Codec => _codec ?? throw new InvalidOperationException(
        "This Llasa has no codec. Pass one (X-codec2) to the constructor to turn codes into audio, or use Predict for the codes.");

    /// <inheritdoc />
    /// <returns>The codes <c>[frames, 1]</c>.</returns>
    public Tensor<T> EncodeToTokens(Tensor<T> audio)
    {
        var codes = Codec.Encode(audio);
        var frames = new int[codes.GetLength(1)];
        for (int f = 0; f < frames.Length; f++) frames[f] = codes[0, f];
        return Codes(frames);
    }

    /// <inheritdoc />
    /// <param name="tokens">The codes <c>[frames, 1]</c> or <c>[frames]</c>.</param>
    public Tensor<T> DecodeFromTokens(Tensor<T> tokens)
    {
        Guard.NotNull(tokens);
        if (!(tokens.Rank == 1 || (tokens.Rank == 2 && tokens.Shape[1] == 1)))
            throw new ArgumentException($"Expected codes [frames, 1], got [{string.Join(", ", tokens.Shape)}].", nameof(tokens));
        var codes = RoundedIds(tokens);
        CheckCodes(codes);
        var row = new int[1, codes.Length];
        for (int f = 0; f < codes.Length; f++) row[0, f] = codes[f];
        return Codec.Decode(row);
    }

    // -------------------------------------------------------------- training

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A token/mel pair has no speech codes, so it can't train this model.
        ThrowIfTokenMelTrainingUnsupported();
        return false;
    }

    /// <inheritdoc />
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        var (ids, labels) = Prepare(sample);
        Network.Training = true;
        TrainWithCustomObjective(IdTensor(ids), IdTensor(labels.Select(l => Math.Max(l, 0)).ToArray()),
            (_, _) => Objective(ids, labels), _optimizer);
        return LastLoss ?? NumOps.Zero;
    }

    /// <inheritdoc />
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        var (ids, labels) = Prepare(sample);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        Network.Training = false;
        try
        {
            using var _ = new NoGradScope<T>();
            return Objective(ids, labels)[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    private (int[] Ids, int[] Labels) Prepare(TtsTrainingSample<T> sample)
    {
        var text = RoundedIds(sample.Tokens);
        int[] codes;
        if (sample.CodecTokens is { } tokens)
        {
            if (!(tokens.Rank == 1 || (tokens.Rank == 2 && tokens.Shape[1] == 1)))
                throw new ArgumentException($"Llasa's codes are one codebook, [frames, 1]; got [{string.Join(", ", tokens.Shape)}].", nameof(sample));
            codes = RoundedIds(tokens);
        }
        else
        {
            var audio = sample.Audio ?? throw new ArgumentException("Set the sample's CodecTokens or Audio.", nameof(sample));
            codes = RoundedIds(EncodeToTokens(audio));
        }
        CheckCodes(codes);
        return TrainingSequence(text, codes);
    }

    /// <summary>The mean cross-entropy of the next token over the scored positions (§2.2).</summary>
    private Tensor<T> Objective(int[] ids, int[] labels)
    {
        var network = Network;
        var (_, logits) = network.ForwardWithLogits(network.Embed(Row(ids)));
        return network.CausalLmLoss(logits, Row(labels));
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "Llasa",
            Description = "Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis (Ye et al., 2025)",
            FeatureCount = _options.HiddenDim,
            Complexity = _options.NumDecoderLayers,
        };
        metadata.AdditionalInfo["Architecture"] = "Llasa";
        metadata.AdditionalInfo["Verification"] = "VerifiedAgainstPaperOnly";
        metadata.AdditionalInfo["SampleRate"] = SampleRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata.AdditionalInfo["SpeechCodebookSize"] = _options.SpeechCodebookSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
