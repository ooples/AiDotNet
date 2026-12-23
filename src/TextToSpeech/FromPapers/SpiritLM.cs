using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.TextToSpeech.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>
/// SPIRIT LM (Base): a Llama 2 language model over text tokens and HuBERT speech units, trained on text, speech and both
/// interleaved word by word.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>Reference:</b> "SPIRIT LM: Interleaved Spoken and Written Language Model" (Nguyen et al. 2024,
/// arXiv:2402.05755).</para>
/// <para><b>Verified against the paper only.</b> This class was written from the paper. It has not been compared with the
/// authors' program and doesn't load their weights, whose licence doesn't allow commercial use.</para>
/// <para>
/// Speech is written as units with repeated units merged (§3.1), text with the text tokenizer, each stretch after its
/// modality token: "[TEXT]the cat[SPEECH][Hu3][Hu7]…[TEXT]the mat". A training sample carries the text tokens and the
/// recording's units (<see cref="TtsTrainingSample{T}.CodecTokens"/>, one unit per 40 ms frame). Each step trains on one
/// of three sequences, drawn with equal chance so that every modality is seen about equally often (§3.3): the speech
/// alone, the text alone, or both interleaved at word boundaries. Interleaving needs a word alignment: the text tokens
/// per word in <see cref="TtsTrainingSample{T}.WordLengths"/> and the unit frames per word in
/// <see cref="TtsTrainingSample{T}.WordFrames"/>; text spans then hold 10–30 words and speech spans 5–15 (Appendix A),
/// starting with either modality. Without an alignment a step uses one of the other two sequences.
/// </para>
/// <para>
/// Synthesis continues "[TEXT] text [SPEECH]" with units until the model returns to text or writes
/// <see cref="SpiritLMOptions.MaxNewTokens"/> units. A unit vocoder (the paper's HiFi-GAN with a duration predictor)
/// given as the codec turns them into audio. SPIRIT LM Expressive, with its pitch and style tokens, is not part of this
/// class.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "SPIRIT LM: Interleaved Spoken and Written Language Model",
    "https://arxiv.org/abs/2402.05755",
    Year = 2024,
    Authors = "Nguyen et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 3e-5,
                Source = "Nguyen et al. 2024, Appendix A: constant learning rate 3e-5. The paper doesn't name the optimizer; AdamW is " +
                         "this library's choice.")]
public partial class SpiritLM<T> : TtsModelBase<T>, ICodecTts<T>
{
    private readonly SpiritLMOptions _options;
    private readonly IAudioCodec<T>? _codec;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly Random _trainingRandom;
    private LlamaNetwork<T>? _network;

    /// <summary>Creates a trainable model.</summary>
    /// <param name="architecture">The network architecture. Custom layers aren't supported: the paper fixes the network.</param>
    /// <param name="options">The settings, or null for the paper's.</param>
    /// <param name="codec">The speech tokenizer and unit vocoder: Encode gives the units of a recording, one per frame, and
    /// Decode turns merged units into audio. Null to work on units only.</param>
    /// <param name="optimizer">The optimizer, or null for the paper's constant learning rate.</param>
    public SpiritLM(
        NeuralNetworkArchitecture<T> architecture,
        SpiritLMOptions? options = null,
        IAudioCodec<T>? codec = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new SpiritLMOptions();
        _options.Validate();
        if (Architecture.Layers is { Count: > 0 })
            throw new ArgumentException("SPIRIT LM builds the paper's network and can't use custom layers.", nameof(architecture));
        if (codec is not null && (codec.NumQuantizers != 1 || codec.CodebookSize != _options.UnitCount))
            throw new ArgumentException(
                $"SPIRIT LM reads one stream of {_options.UnitCount} units; the codec has {codec.NumQuantizers} codebooks of {codec.CodebookSize}.",
                nameof(codec));
        _codec = codec;
        Options = _options;
        base.SampleRate = codec?.SampleRate ?? _options.SampleRate;
        base.HopSize = _options.HopSize;
        base.HiddenDim = _options.HiddenDim;
        _trainingRandom = RandomHelper.CreateSeededRandom(_options.SamplingSeed);
        _optimizer = optimizer ?? CreatePaperOptimizer();
        InitializeLayers();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
    {
        var optimizer = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
            ?? throw new InvalidOperationException("SPIRIT LM's training recipe could not be created.");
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
    public int CodebookSize => _options.UnitCount;

    /// <inheritdoc />
    public int CodecFrameRate => _codec?.TokenFrameRate ?? _options.SampleRate / _options.HopSize;

    /// <inheritdoc />
    public override int CodecTokenCodebooks => 1;

    /// <inheritdoc />
    public override int CodecTokenVocabulary => _options.UnitCount;

    /// <inheritdoc />
    protected override TtsSupervision RequiredSupervision => TtsSupervision.CodecTokens;

    // ------------------------------------------------------------- layout

    /// <summary>The id of [SPEECH].</summary>
    internal int SpeechMarker => _options.TextVocabularySize;

    /// <summary>The id of [TEXT].</summary>
    internal int TextMarker => _options.TextVocabularySize + 1;

    /// <summary>The id of unit 0; unit u is this plus u.</summary>
    internal int UnitOffset => _options.TextVocabularySize + SpiritLMOptions.MarkerCount;

    /// <summary>The units with each run of equal units merged into one (§3.1).</summary>
    internal static List<int> Deduplicate(IEnumerable<int> units)
    {
        var merged = new List<int>();
        foreach (int unit in units)
            if (merged.Count == 0 || merged[merged.Count - 1] != unit) merged.Add(unit);
        return merged;
    }

    /// <summary>"[SPEECH]" and the merged units.</summary>
    internal List<int> SpeechSequence(IReadOnlyList<int> units)
    {
        var ids = new List<int>(units.Count + 1) { SpeechMarker };
        ids.AddRange(Deduplicate(units).Select(u => UnitOffset + u));
        return ids;
    }

    /// <summary>"[TEXT]" and the text tokens.</summary>
    internal List<int> TextSequence(IReadOnlyList<int> text)
    {
        var ids = new List<int>(text.Count + 1) { TextMarker };
        ids.AddRange(text);
        return ids;
    }

    /// <summary>
    /// Text and speech interleaved at word boundaries (§3.1, Appendix A): spans of words alternate between the modalities,
    /// starting with a random one; a text span has a uniform number of words in <see cref="SpiritLMOptions.TextSpanWords"/>
    /// and a speech span in <see cref="SpiritLMOptions.SpeechSpanWords"/>. Each span starts with its modality token, and a
    /// speech span's units are merged within it.
    /// </summary>
    /// <param name="text">The text tokens.</param>
    /// <param name="wordTokens">The text tokens of each word.</param>
    /// <param name="units">The units, one per frame.</param>
    /// <param name="wordFrames">The frames of each word.</param>
    /// <param name="random">The source of the draws.</param>
    internal List<int> Interleave(IReadOnlyList<int> text, IReadOnlyList<int> wordTokens, IReadOnlyList<int> units,
        IReadOnlyList<int> wordFrames, Random random)
    {
        var ids = new List<int>(text.Count + units.Count);
        bool speech = random.Next(2) == 0;
        int word = 0, token = 0, frame = 0;
        while (word < wordTokens.Count)
        {
            var range = speech ? _options.SpeechSpanWords : _options.TextSpanWords;
            int end = Math.Min(wordTokens.Count, word + random.Next(range[0], range[1] + 1));
            int tokens = 0, frames = 0;
            for (int w = word; w < end; w++)
            {
                tokens += wordTokens[w];
                frames += wordFrames[w];
            }
            ids.AddRange(speech
                ? SpeechSequence(units.Skip(frame).Take(frames).ToList())
                : TextSequence(text.Skip(token).Take(tokens).ToList()));
            token += tokens;
            frame += frames;
            word = end;
            speech = !speech;
        }
        return ids;
    }

    /// <summary>The prompt of text-to-speech: "[TEXT]", the text and "[SPEECH]".</summary>
    internal int[] Prompt(IReadOnlyList<int> text)
    {
        CheckText(text);
        var ids = TextSequence(text);
        ids.Add(SpeechMarker);
        return ids.ToArray();
    }

    private void CheckText(IReadOnlyList<int> text)
    {
        if (text.Count == 0) throw new ArgumentException("The text has no tokens.", nameof(text));
        foreach (int id in text)
            if (id < 0 || id >= _options.TextVocabularySize)
                throw new ArgumentOutOfRangeException(nameof(text), $"Text token {id} is outside [0, {_options.TextVocabularySize}).");
    }

    private void CheckUnits(IReadOnlyList<int> units)
    {
        foreach (int unit in units)
            if (unit < 0 || unit >= _options.UnitCount)
                throw new ArgumentOutOfRangeException(nameof(units), $"Unit {unit} is outside [0, {_options.UnitCount}).");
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
            KeyValueHeads = _options.NumHeads,
            Intermediate = _options.IntermediateSize,
            RmsEpsilon = _options.RmsEpsilon,
            RopeTheta = _options.RopeTheta,
        });
        // Llama's initialization: normal weights of standard deviation 0.02, norms at 1. The paper initializes the new
        // tokens' embeddings randomly (Appendix A).
        _network.InitializeLikeReference(RandomHelper.CreateSeededRandom(Architecture.RandomSeed ?? _options.SamplingSeed));
        ComponentLayers.AddRange(layers);
    }

    private LlamaNetwork<T> Network => _network ?? throw new InvalidOperationException("SPIRIT LM's network has not been built.");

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
            $"SPIRIT LM reads text through Llama 2's tokenizer. Set {nameof(SpiritLMOptions)}.{nameof(SpiritLMOptions.TextTokenizer)}, " +
            "or pass token ids to Predict.");
        var ids = tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds;
        if (ids.Count == 0) throw new ArgumentException("The text has no tokens.", nameof(text));
        if (ids.Count > MaxTextTokens)
            throw new ArgumentException($"The text has {ids.Count} tokens; {nameof(SpiritLMOptions.MaxTextLength)} is {MaxTextTokens}.", nameof(text));
        return IdTensor(ids);
    }

    /// <summary>Generates merged units, <c>[units, 1]</c>, from text token ids <c>[tokens]</c> (or <c>[batch, units, 1]</c>
    /// from <c>[batch, tokens]</c>, padded with unit 0).</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        if (input.Rank == 1) return Units(Generate(RoundedIds(input)));
        if (input.Rank != 2)
            throw new ArgumentException($"Expected text tokens [tokens] or [batch, tokens], got [{string.Join(", ", input.Shape)}].", nameof(input));
        var outputs = new List<Tensor<T>>(input.Shape[0]);
        for (int b = 0; b < input.Shape[0]; b++) outputs.Add(Units(Generate(RoundedIds(BatchRow(input, b)))));
        return PadAndStack(outputs, 1);
    }

    private static Tensor<T> Units(int[] units) => new Tensor<T>(new[] { units.Length, 1 },
        new Vector<T>(Array.ConvertAll(units, u => MathHelper.GetNumericOperations<T>().FromDouble(u))));

    /// <summary>Samples units after "[TEXT] text [SPEECH]" until the model writes [TEXT] or
    /// <see cref="SpiritLMOptions.MaxNewTokens"/> units.</summary>
    internal int[] Generate(IReadOnlyList<int> text)
    {
        var prompt = Prompt(text);
        var network = Network;
        network.Training = false;
        using var _ = new NoGradScope<T>();
        var random = RandomHelper.CreateSeededRandom(_options.SamplingSeed);
        var cache = new LlamaCache<T>();
        var units = new List<int>();
        var logits = network.Forward(network.Embed(Row(prompt)), null, null, cache, lastLogitsOnly: true).Logits
            ?? throw new InvalidOperationException("The decoder produced no logits.");
        while (units.Count < _options.MaxNewTokens)
        {
            int next = Draw(logits, random);
            if (next == TextMarker) break;
            units.Add(next - UnitOffset);
            if (units.Count == _options.MaxNewTokens) break;
            logits = network.Forward(network.Embed(new[,] { { next } }), null, null, cache, lastLogitsOnly: true).Logits
                ?? throw new InvalidOperationException("The decoder produced no logits.");
        }
        return units.ToArray();
    }

    /// <summary>Draws the next token among [TEXT] and the units, with the paper's temperature and top-p (Appendix D).</summary>
    internal int Draw(Tensor<T> logits, Random random) => SpeechTokenSampler<T>.Draw(Engine, logits, _options.VocabSize,
        new[] { (TextMarker, _options.VocabSize - TextMarker) }, _options.Temperature, _options.TopP, random);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessAudio(Tensor<T> modelOutput) => DecodeFromTokens(modelOutput);

    private IAudioCodec<T> Codec => _codec ?? throw new InvalidOperationException(
        "This SPIRIT LM has no unit vocoder. Pass one as the codec to turn units into audio, or use Predict for the units.");

    /// <inheritdoc />
    /// <returns>The units, one per frame, <c>[frames, 1]</c>.</returns>
    public Tensor<T> EncodeToTokens(Tensor<T> audio)
    {
        var units = Codec.Encode(audio);
        var frames = new int[units.GetLength(1)];
        for (int f = 0; f < frames.Length; f++) frames[f] = units[0, f];
        return Units(frames);
    }

    /// <inheritdoc />
    /// <param name="tokens">Merged units <c>[units, 1]</c> or <c>[units]</c>.</param>
    public Tensor<T> DecodeFromTokens(Tensor<T> tokens)
    {
        Guard.NotNull(tokens);
        if (!(tokens.Rank == 1 || (tokens.Rank == 2 && tokens.Shape[1] == 1)))
            throw new ArgumentException($"Expected units [units, 1], got [{string.Join(", ", tokens.Shape)}].", nameof(tokens));
        var units = RoundedIds(tokens);
        CheckUnits(units);
        var row = new int[1, units.Length];
        for (int f = 0; f < units.Length; f++) row[0, f] = units[f];
        return Codec.Decode(row);
    }

    // -------------------------------------------------------------- training

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A token/mel pair has no speech units, so it can't train this model.
        ThrowIfTokenMelTrainingUnsupported();
        return false;
    }

    /// <inheritdoc />
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        var ids = Sequence(sample, _trainingRandom);
        Network.Training = true;
        TrainWithCustomObjective(IdTensor(ids), IdTensor(ids), (_, _) => Objective(ids), _optimizer);
        return LastLoss ?? NumOps.Zero;
    }

    /// <inheritdoc />
    /// <remarks>The sequence is drawn with <see cref="SpiritLMOptions.SamplingSeed"/>, so equal parameters give equal values.</remarks>
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        var ids = Sequence(sample, RandomHelper.CreateSeededRandom(_options.SamplingSeed));
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        Network.Training = false;
        try
        {
            using var _ = new NoGradScope<T>();
            return Objective(ids)[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>One of the three training sequences of the sample, cropped to <see cref="SpiritLMOptions.MaxSequenceLength"/>.</summary>
    internal int[] Sequence(TtsTrainingSample<T> sample, Random random)
    {
        var text = RoundedIds(sample.Tokens);
        CheckText(text);
        int[] units;
        if (sample.CodecTokens is { } tokens)
        {
            if (!(tokens.Rank == 1 || (tokens.Rank == 2 && tokens.Shape[1] == 1)))
                throw new ArgumentException($"SPIRIT LM's units are one stream, [frames, 1]; got [{string.Join(", ", tokens.Shape)}].", nameof(sample));
            units = RoundedIds(tokens);
        }
        else
        {
            var audio = sample.Audio ?? throw new ArgumentException("Set the sample's CodecTokens or Audio.", nameof(sample));
            units = RoundedIds(EncodeToTokens(audio));
        }
        if (units.Length == 0) throw new ArgumentException("The recording has no units.", nameof(sample));
        CheckUnits(units);
        bool aligned = sample.WordLengths is not null && sample.WordFrames is not null;
        if (aligned)
        {
            var words = sample.WordLengths ?? Array.Empty<int>();
            var frames = sample.WordFrames ?? Array.Empty<int>();
            if (words.Length != frames.Length || words.Any(w => w < 0) || frames.Any(f => f < 0)
                || words.Sum() != text.Length || frames.Sum() != units.Length)
                throw new ArgumentException(
                    "Interleaving needs one entry per word in WordLengths (text tokens, adding up to the tokens) and in WordFrames " +
                    "(unit frames, adding up to the units).", nameof(sample));
        }
        int kind = random.Next(aligned ? 3 : 2);
        var ids = kind switch
        {
            0 => SpeechSequence(units),
            1 => TextSequence(text),
            _ => Interleave(text, sample.WordLengths ?? Array.Empty<int>(), units, sample.WordFrames ?? Array.Empty<int>(), random),
        };
        if (ids.Count < 2) throw new ArgumentException("The sequence is too short to train on.", nameof(sample));
        return ids.Take(_options.MaxSequenceLength).ToArray();
    }

    /// <summary>The mean cross-entropy of the next token over the sequence.</summary>
    private Tensor<T> Objective(int[] ids)
    {
        var network = Network;
        var (_, logits) = network.ForwardWithLogits(network.Embed(Row(ids)));
        return network.CausalLmLoss(logits, Row(ids));
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "SpiritLM",
            Description = "SPIRIT LM: Interleaved Spoken and Written Language Model (Nguyen et al., 2024), Base",
            FeatureCount = _options.HiddenDim,
            Complexity = _options.NumDecoderLayers,
        };
        metadata.AdditionalInfo["Architecture"] = "SpiritLM";
        metadata.AdditionalInfo["Verification"] = "VerifiedAgainstPaperOnly";
        metadata.AdditionalInfo["SampleRate"] = SampleRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata.AdditionalInfo["UnitCount"] = _options.UnitCount.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
