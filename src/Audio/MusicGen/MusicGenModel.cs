using AiDotNet.Attributes;
using AiDotNet.Audio.Generation;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Tokenization.Specialized;

namespace AiDotNet.Audio.MusicGen;

/// <summary>
/// MusicGen (Copet et al. 2023): text-to-music generation with one transformer language model over the four codebooks
/// of a 32 kHz EnCodec, interleaved by the "delay" pattern and conditioned on frozen T5 text embeddings through
/// cross-attention, sampled with classifier-free guidance.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The text is tokenized with t5-base's SentencePiece model and encoded by a T5 encoder (frozen, as the paper's
/// pretrained conditioner), projected to the model width. The language model (<see cref="MusicGenCore{T}"/>) reads the
/// delay-interleaved codes and is trained with each codebook's cross-entropy over its valid steps. Training applies the
/// paper's condition merging, description dropout, word dropout and condition dropout; the optimizer is AdamW (or
/// D-Adaptation for the 300M model) with clipping and a cosine schedule, and an EMA of the weights is what generation
/// uses once training has updated it. Generation fills the pattern step by step with
/// <c>uncond + 3 · (cond − uncond)</c> logits and top-k sampling, then decodes the codes with EnCodec.
/// </para>
/// <para>The T5 encoder and EnCodec are implemented natively; their published weights load with
/// <see cref="LoadTextEncoderWeights"/> and the codec's own loader, and the language model's with
/// <see cref="LoadLanguageModelWeights"/> (audiocraft state-dict names).</para>
/// <para><b>For Beginners:</b> Describe the music you want and MusicGen writes it: it predicts compressed audio a
/// frame at a time, steered toward the description, and a codec turns those frames into sound.</para>
/// </remarks>
/// <example>
/// <code>
/// // MusicGen is a waveform model: a one-dimensional generative input (its layers come from MusicGenOptions)
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(InputType.OneDimensional,
///     NeuralNetworkTaskType.Generative, inputSize: 1, outputSize: 1);
/// var clip = Tensor&lt;float&gt;.CreateRandom(1, 32000);   // 1 s at MusicGen's 32 kHz
/// var musicGen = new MusicGenModel&lt;float&gt;(architecture, new MusicGenOptions { ModelSize = MusicGenModelSize.Small });
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(musicGen)
///     .Build(new List&lt;MusicGenTrainingSample&lt;float&gt;&gt;
///     {
///         new MusicGenTrainingSample&lt;float&gt; { Audio = clip, Description = "lofi hip hop with a mellow piano" }
///     });
/// var music = musicGen.GenerateMusic("an upbeat 80s synth-pop track", durationSeconds: 10);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Simple and Controllable Music Generation", "https://arxiv.org/abs/2306.05284", Year = 2023,
    Authors = "Jade Copet, Felix Kreuk, Itai Gat, Tal Remez, David Kant, Gabriel Synnaeve, Yossi Adi, Alexandre Défossez")]
[PaperOptimizer(OptimizerKind.DAdaptAdam, LearningRate = 1.0, Beta1 = 0.9, Beta2 = 0.95, WeightDecay = 0.1,
    Variant = nameof(MusicGenModelSize.Small), Provenance = RecipeProvenance.Stated,
    Source = "Section 3.1: AdamW with beta1 = 0.9, beta2 = 0.95, decoupled weight decay 0.1, gradient clipping 1.0 and a "
             + "cosine schedule with 4000 warmup steps; D-Adaptation step sizes for the 300M model (audiocraft: lr 1).")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Beta1 = 0.9, Beta2 = 0.95, WeightDecay = 0.1,
    Provenance = RecipeProvenance.Stated,
    Source = "Section 3.1: AdamW with beta1 = 0.9, beta2 = 0.95, decoupled weight decay 0.1, gradient clipping 1.0 and a "
             + "cosine schedule with 4000 warmup steps. The paper gives no learning rate; 1e-4 is audiocraft's.")]
public partial class MusicGenModel<T> : AudioNeuralNetworkBase<T>, IAudioGenerator<T>, IPaperOptimizerVariant,
    ITrainingObjectiveProvider<T>, ISampleObjectiveModel<T, MusicGenTrainingSample<T>>
{
    /// <summary>Calls the fully specified overload with the omitted parameters' defaults.</summary>
    public int[,] GenerateCodes(Tensor<T>? tokens, int frames, int seed)
        => GenerateCodes(tokens, frames, seed, (double?)null, (int[,]?)null);

    /// <summary>Calls the fully specified overload with the omitted parameters' defaults.</summary>
    public int[,] GenerateCodes(Tensor<T>? tokens, int frames, int seed, double? guidanceScale)
        => GenerateCodes(tokens, frames, seed, guidanceScale, (int[,]?)null);

    /// <summary>Calls the fully specified overload with the omitted parameters' defaults.</summary>
    public int[,] GenerateCodes(Tensor<T>? tokens, int frames, int seed, int[,]? prompt)
        => GenerateCodes(tokens, frames, seed, (double?)null, prompt);


    private readonly MusicGenOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _suppliedOptimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _paperOptimizer;
    private readonly T5TextTokenizer _tokenizer = new();
    private readonly List<LayerBase<T>> _lmLayers = new();
    private readonly List<LayerBase<T>> _textLayers = new();
    private MusicGenCore<T>? _core;
    private T5Seq2Seq<T>? _textEncoder;
    private DenseLayer<T>? _projection;
    private DenseLayer<T>? _melodyProjection;
    private AudioCodecLayer<T>? _codec;
    private int _hopLength;
    private Random _trainingRandom;
    private Dictionary<Tensor<T>, double[]>? _ema;
    private double _emaCount;
    private int _updates;
    private bool _disposed;

    /// <summary>Creates a trainable MusicGen.</summary>
    public MusicGenModel(NeuralNetworkArchitecture<T> architecture, MusicGenOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new MusicGenOptions();
        Options = _options;
        _suppliedOptimizer = optimizer;
        _trainingRandom = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 0);
        base.SampleRate = _options.Codec.SampleRate;
        if (_options.ChromaWindow < 2 || (_options.ChromaWindow & (_options.ChromaWindow - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(options), "The chroma FFT window must be a power of two, at least two.");
        if (_options.ChromaHop <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "The chroma hop must be positive.");
        // The networks are built, and their weights allocated and initialized, on first use (EnsureBuilt): the
        // paper-size language model and text encoder hold hundreds of millions of weights, and a caller that only
        // reads the options or configures the model should not pay for them.
    }

    /// <summary>
    /// Builds the networks on first use, from the construction seed sequence, so the weights are the ones an
    /// eager build would have drawn. Idempotent.
    /// </summary>
    private void EnsureBuilt()
    {
        if (_codec is not null) return;
        ThrowIfDisposed();
        try
        {
            BuildFromConstructionSequence(InitializeLayers);
        }
        catch
        {
            // A failed build leaves nothing behind, so a retry starts from empty lists instead of appending a second set.
            _lmLayers.Clear();
            _textLayers.Clear();
            ClearLayers();
            _core = null;
            _textEncoder = null;
            _projection = null;
            _melodyProjection = null;
            _codec = null;
            throw;
        }

        InvalidateParameterCountCache();
    }

    /// <inheritdoc />
    protected override void EnsureParametersReady() => EnsureBuilt();

    /// <summary>
    /// The model reads T5 token ids, indices into the text encoder's <see cref="MusicGenOptions.TextVocabularySize"/>
    /// embedding rows.
    /// </summary>
    /// <remarks>
    /// The base answer walks the built layers, and the networks are built on first use, so before a forward it saw no
    /// layers and reported a continuous input. A caller that asked for the contract first (and generated input from it)
    /// then had its continuous values rejected by the forward's own check. The domain depends only on the options, so
    /// it is declared from them and the question builds nothing.
    /// </remarks>
    public override LayerInputDomain GetInputDomain(int[]? inputShape) =>
        LayerInputDomain.Indices(_options.TextVocabularySize);

    /// <summary>Whether the networks have been built, for tests.</summary>
    internal bool IsBuiltForTests => _codec is not null;

    // ------------------------------------------------------------------ configuration

    /// <summary>The width D, heads and layers of the configured size (preset unless overridden).</summary>
    public (int ModelDim, int Heads, int Layers) Dimensions
    {
        get
        {
            var (d, h, l) = MusicGenOptions.PresetDimensions(_options.ModelSize);
            return (_options.ModelDim > 0 ? _options.ModelDim : d, _options.NumHeads > 0 ? _options.NumHeads : h,
                _options.NumLayers > 0 ? _options.NumLayers : l);
        }
    }

    /// <inheritdoc />
    public string? PaperOptimizerVariant => UsesDAdaptation ? nameof(MusicGenModelSize.Small) : null;

    private bool UsesDAdaptation => _options.UseDAdaptation ?? _options.ModelSize == MusicGenModelSize.Small;

    /// <inheritdoc />
    public new int SampleRate => _options.Codec.SampleRate;

    /// <summary>The codec's frames per second (50).</summary>
    public double FrameRate
    {
        get
        {
            EnsureBuilt();
            return (double)SampleRate / _hopLength;
        }
    }

    /// <inheritdoc />
    public double MaxDurationSeconds => _options.DurationSeconds;

    /// <inheritdoc />
    public bool SupportsTextToAudio => false;

    /// <inheritdoc />
    public bool SupportsTextToMusic => true;

    /// <inheritdoc />
    public bool SupportsAudioContinuation => true;

    /// <inheritdoc />
    public bool SupportsAudioInpainting => false;

    /// <inheritdoc />
    public new bool IsOnnxMode => false;

    private MusicGenCore<T> Core
    {
        get
        {
            EnsureBuilt();
            return _core ?? throw new InvalidOperationException("The language model is not built.");
        }
    }

    /// <summary>The language model, for tests.</summary>
    internal MusicGenCore<T> CoreForTests => Core;

    /// <summary>The description a training step reads, for tests.</summary>
    internal string? AugmentDescriptionForTests(MusicGenTrainingSample<T> sample, Random random) => AugmentDescription(sample, random);

    /// <summary>The words that survive word dropout, for tests.</summary>
    internal string? DropWordsForTests(string text, Random random) => DropWords(text, random);

    /// <summary>The code drawn from logits, for tests.</summary>
    internal int ChooseForTests(double[] logits, Random random) => Choose(logits, random);

    /// <summary>The optimizer training uses, for tests.</summary>
    internal IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> OptimizerForTests => OptimizerFor();

    /// <summary>Whether training has produced EMA weights, for tests.</summary>
    internal bool HasEmaForTests => _ema is not null;

    /// <summary>The conditioning <c>[L, D]</c> of token ids, for tests.</summary>
    internal Tensor<T> ConditionForTests(Tensor<T>? tokens) => Condition(tokens, false, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0));

    /// <summary>The prefix of token ids and a melody, for tests.</summary>
    internal Tensor<T> MelodyConditionForTests(Tensor<T>? tokens, Tensor<T>? melody) =>
        Condition(tokens, melody is null ? null : Chroma(melody), false, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0));
    private T5Seq2Seq<T> TextEncoder
    {
        get
        {
            EnsureBuilt();
            return _textEncoder ?? throw new InvalidOperationException("The text encoder is not built.");
        }
    }

    private DenseLayer<T> Projection
    {
        get
        {
            EnsureBuilt();
            return _projection ?? throw new InvalidOperationException("The text projection is not built.");
        }
    }

    private AudioCodecLayer<T> Codec
    {
        get
        {
            EnsureBuilt();
            return _codec ?? throw new InvalidOperationException("The codec is not built.");
        }
    }

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (_codec is not null) return;
        var o = _options;
        int d = Dimensions.ModelDim;
        var initialization = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Architecture.RandomSeed ?? o.Seed ?? 0);
        _core = new MusicGenCore<T>(Engine, _lmLayers, LanguageModelConfiguration());
        _core.InitializeLikeReference(initialization);
        _textEncoder = new T5Seq2Seq<T>(Engine, _textLayers, TextEncoderConfiguration());
        _textEncoder.InitializeLikeHuggingFace(initialization);
        // audiocraft T5Conditioner.output_proj: nn.Linear(768, D) with PyTorch's default initialization.
        _projection = new DenseLayer<T>(d, (IActivationFunction<T>)new AiDotNet.ActivationFunctions.IdentityActivation<T>());
        double bound = 1 / Math.Sqrt(o.TextModelDim);
        var weight = new double[d * o.TextModelDim];
        var bias = new double[d];
        for (int i = 0; i < weight.Length; i++) weight[i] = (2 * initialization.NextDouble() - 1) * bound;
        for (int i = 0; i < bias.Length; i++) bias[i] = (2 * initialization.NextDouble() - 1) * bound;
        TorchParameters.Linear(Engine, _projection, o.TextModelDim, d, weight, bias);
        if (o.MelodyConditioning)
        {
            // audiocraft ChromaStemConditioner.output_proj: nn.Linear(12, D), PyTorch's default initialization.
            _melodyProjection = new DenseLayer<T>(d, (IActivationFunction<T>)new AiDotNet.ActivationFunctions.IdentityActivation<T>());
            double chromaBound = 1 / Math.Sqrt(MusicGenChroma.Bins);
            var chromaWeight = new double[d * MusicGenChroma.Bins];
            var chromaBias = new double[d];
            for (int i = 0; i < chromaWeight.Length; i++) chromaWeight[i] = (2 * initialization.NextDouble() - 1) * chromaBound;
            for (int i = 0; i < chromaBias.Length; i++) chromaBias[i] = (2 * initialization.NextDouble() - 1) * chromaBound;
            TorchParameters.Linear(Engine, _melodyProjection, MusicGenChroma.Bins, d, chromaWeight, chromaBias);
        }
        var codecOptions = CodecOptions();
        var codec = new EnCodec<T>(new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1)
        { RandomSeed = Architecture.RandomSeed }, codecOptions);
        ValidateCodebooks(codec.QuantizersForBandwidth(codecOptions.TargetBandwidthKbps));
        _hopLength = codec.HopLength;
        _codec = new AudioCodecLayer<T>(codec);
        // Every stage owns its parameters through the layer list, the text encoder first: its token embedding is
        // what the model's input (T5 ids) feeds.
        Layers.AddRange(_textLayers);
        Layers.Add(_projection);
        if (_melodyProjection is not null) Layers.Add(_melodyProjection);
        Layers.AddRange(_lmLayers);
        // The frozen codec is not a sequential layer: the parameter walk reaches it through _codec, as AudioLM's and
        // Bark's do. Listed here, a clone rebuilt it from the serialized layer list, which needs EnCodec to have a
        // parameterless constructor it does not have, so Clone threw.
    }

    private MusicGenConfiguration LanguageModelConfiguration()
    {
        var o = _options;
        var (d, heads, layers) = Dimensions;
        return new MusicGenConfiguration(o.ResolveDelays().Length, o.Codec.CodebookSize, d, heads, layers, o.FeedForwardScale * d,
            o.DropoutRate, o.ResolveDelays(), CrossAttention: !o.MelodyConditioning);
    }

    private T5Configuration TextEncoderConfiguration()
    {
        var o = _options;
        return new T5Configuration(o.TextVocabularySize, o.TextModelDim, o.TextFeedForwardDim, o.TextKeyValueDim, o.TextHeads,
            o.TextLayers, DecoderLayers: 0, Dropout: 0.1);
    }

    private EnCodecOptions CodecOptions()
    {
        var codecOptions = (EnCodecOptions)AiDotNet.Models.CloneEngine.CopyConfiguration(_options.Codec);
        codecOptions.IncludeDiscriminators = false;
        return codecOptions;
    }

    [Scratch]
    private (string Key, long Parameters, int Quantizers)? _unbuiltCodecCount;

    /// <inheritdoc />
    /// <remarks>
    /// Issue #3075: the count is answered from the options until the networks are built. The base count reads the
    /// parameter layout, which builds the model, so counting a paper-size MusicGen (1.5 B parameters by default)
    /// allocated every weight. The language model, text encoder and projections are counted from the same
    /// configurations their constructors read; the frozen codec, a small fraction of the model, is counted from a
    /// throwaway single-precision build, whose layer shapes do not depend on the numeric type.
    /// </remarks>
    protected override bool TryCountParametersBeforeBuild(out long count)
    {
        count = 0;
        if (_codec is not null || _options is null || _disposed) return false;
        count = CountWithoutBuilding();
        return true;
    }

    private void ValidateCodebooks(int codebooks)
    {
        var o = _options;
        int modelled = (o.Stereo ? 2 : 1) * codebooks;
        if (codebooks != o.Codec.NumQuantizers || o.ResolveDelays().Length != modelled)
            throw new ArgumentException($"MusicGen models {o.ResolveDelays().Length} delayed codebooks; the codec's bandwidth gives {modelled}.");
    }

    private long CountWithoutBuilding()
    {
        var o = _options;
        long d = Dimensions.ModelDim;
        long count = MusicGenCore<T>.ParameterCount(LanguageModelConfiguration())
            + T5Seq2Seq<T>.ParameterCount(TextEncoderConfiguration())
            + o.TextModelDim * d + d
            + (o.MelodyConditioning ? MusicGenChroma.Bins * d + d : 0);
        // The options are mutable and retained, so only the codec subtotal is cached, keyed on the codec's complete
        // configuration; the other terms are closed-form and recomputed from the current options on every call.
        var codecOptions = CodecOptions();
        string key = ConfigurationKey(codecOptions);
        if (_unbuiltCodecCount is not { } cached || cached.Key != key)
        {
            using var codec = new EnCodec<float>(new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
                NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), codecOptions);
            cached = (key, codec.GetParameterCount(), codec.QuantizersForBandwidth(codecOptions.TargetBandwidthKbps));
            _unbuiltCodecCount = cached;
        }

        ValidateCodebooks(cached.Quantizers);
        return count + cached.Parameters;
    }

    /// <summary>Every public readable property of <paramref name="options"/>, as text, in declaration order.</summary>
    private static string ConfigurationKey(object options)
    {
        var text = new System.Text.StringBuilder();
        foreach (var property in options.GetType().GetProperties(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance))
        {
            if (!property.CanRead || property.GetIndexParameters().Length != 0) continue;
            object? value = property.GetValue(options);
            text.Append(property.Name).Append('=');
            if (value is System.Collections.IEnumerable items and not string)
                foreach (var item in items) text.Append(item).Append(',');
            else
                text.Append(value);
            text.Append(';');
        }

        return text.ToString();
    }

    /// <inheritdoc />
    /// <remarks>The frozen T5 encoder and the codec are not trained.</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        var trainable = new HashSet<Tensor<T>>(Training.TapeTrainingStep<T>.CollectParameters(TrainableLayers().Cast<ILayer<T>>().ToList(), -1),
            TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(trainable.Contains).ToList();
    }

    private IEnumerable<LayerBase<T>> TrainableLayers()
    {
        EnsureBuilt();
        foreach (var layer in _lmLayers) yield return layer;
        if (_projection is not null) yield return _projection;
        if (_melodyProjection is not null) yield return _melodyProjection;
        if (!_options.FreezeTextEncoder) foreach (var layer in _textLayers) yield return layer;
    }

    // ------------------------------------------------------------------ text conditioning

    /// <summary>The T5 token ids of <paramref name="text"/> (t5-base's tokenizer, ending with <c>&lt;/s&gt;</c>).</summary>
    public Tensor<T> TextToTokens(string text)
    {
        var ids = _tokenizer.Encode(text ?? throw new ArgumentNullException(nameof(text)));
        int length = Math.Min(ids.Length, _options.MaxTextLength);
        var tensor = new Tensor<T>(new[] { length });
        var idValues = new double[length];
        for (int i = 0; i < length; i++)
        {
            if (ids[i] >= _options.TextVocabularySize)
                throw new ArgumentException($"T5's tokenizer produced id {ids[i]}, beyond the text encoder's {_options.TextVocabularySize} " +
                    "embedding rows; set TextVocabularySize to at least 32100.", nameof(text));
            idValues[i] = ids[i];
        }

        ConversionsHelper.FromDoubles<T>(idValues, tensor.AsWritableSpan());
        return tensor;
    }

    /// <summary>
    /// The conditioning: for a text model the text's <c>[L, D]</c> (zeros <c>[1, D]</c> without text, as the reference
    /// masks an absent description); for a melody model the prefix <c>[text; chroma]</c>, the melody's one-hot
    /// chromagram projected to D (zeros when it is absent or dropped: the reference masks a nullified melody but keeps
    /// its frames, five for a missing one, the chromagram of a window of silence).
    /// </summary>
    private Tensor<T> Condition(Tensor<T>? tokens, double[,]? chroma, bool training, Random random)
    {
        var text = Condition(tokens, training, random);
        if (!_options.MelodyConditioning) return text;
        int d = Dimensions.ModelDim;
        int frames = chroma?.GetLength(0) ?? 1 + _options.ChromaWindow / _options.ChromaHop;
        Tensor<T> melody;
        if (chroma is null)
        {
            melody = new Tensor<T>(new[] { frames, d });
        }
        else
        {
            int bins = MusicGenChroma.Bins;
            var values = new double[frames * bins];
            for (int f = 0; f < frames; f++)
                for (int c = 0; c < bins; c++) values[f * bins + c] = chroma[f, c];
            var oneHot = new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), new[] { frames, bins });
            EnsureBuilt();
            melody = (_melodyProjection ?? throw new InvalidOperationException("The melody projection is not built.")).Forward(oneHot);
        }
        return Engine.TensorConcatenate(new[] { text, melody }, 0);
    }

    /// <summary>The one-hot chromagram of a waveform (§2.3).</summary>
    private double[,] Chroma(Tensor<T> audio)
    {
        var values = ConversionsHelper.ToDoubles<T>(audio.ToVector().ToArray());
        // Several channels [C, samples] are mixed down to mono, as audiocraft's convert_audio does.
        int channels = audio.Rank == 2 ? audio.Shape[0] : 1, length = values.Length / channels;
        var flat = new double[length];
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < length; i++) flat[i] += values[c * length + i] / channels;
        return MusicGenChroma.Extract(flat, SampleRate, _options.ChromaWindow, _options.ChromaHop);
    }

    private Tensor<T> Condition(Tensor<T>? tokens, bool training, Random random)
    {
        if (tokens is null || tokens.Length == 0) return new Tensor<T>(new[] { 1, Dimensions.ModelDim });
        var ids = tokens.Rank == 1 ? tokens : Engine.Reshape(tokens, new[] { tokens.Length });
        Tensor<T> hidden;
        if (_options.FreezeTextEncoder)
        {
            using (new NoGradScope<T>()) hidden = TextEncoder.Encode(ids, false, random);
        }
        else hidden = TextEncoder.Encode(ids, training, random);
        return Projection.Forward(hidden);
    }

    /// <summary>
    /// The description a training step reads (audiocraft <c>augment_music_info_description</c>): with probability
    /// <see cref="MusicGenOptions.MergeMetadataProbability"/>, the metadata fields each kept with probability
    /// <see cref="MusicGenOptions.KeepMetadataFieldProbability"/>, shuffled and joined as "name: value", are appended
    /// to the description, which is itself dropped with probability <see cref="MusicGenOptions.DropDescriptionProbability"/>.
    /// </summary>
    private string? AugmentDescription(MusicGenTrainingSample<T> sample, Random random)
    {
        string? description = sample.Description;
        string metadata = "";
        if (random.NextDouble() < _options.MergeMetadataProbability)
        {
            var fields = new[] { "key", "bpm", "genre", "moods", "instrument", "keywords" };
            var pairs = new List<string>();
            foreach (var field in fields)
            {
                bool keep = random.NextDouble() < _options.KeepMetadataFieldProbability;
                if (keep && sample.Metadata is not null && sample.Metadata.TryGetValue(field, out var value) && value is not null)
                    pairs.Add($"{field}: {value}");
            }
            for (int i = pairs.Count - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (pairs[i], pairs[j]) = (pairs[j], pairs[i]);
            }
            metadata = string.Join(". ", pairs);
            if (random.NextDouble() < _options.DropDescriptionProbability) description = null;
        }
        string? merged = description is null
            ? (metadata.Length > 1 ? metadata : null)
            : string.Join(". ", description.TrimEnd('.'), metadata);
        return merged is null || merged.Trim().Length == 0 ? null : merged.Trim();
    }

    // The words of `text` each kept with probability 1 − WordDropout (audiocraft T5Conditioner.tokenize); null when
    // none survive, which the reference masks like an absent description.
    private string? DropWords(string text, Random random)
    {
        var kept = text.Split(' ').Where(_ => random.NextDouble() >= _options.WordDropout).ToArray();
        string joined = string.Join(" ", kept);
        return joined.Length == 0 ? null : joined;
    }

    // ------------------------------------------------------------------ codes

    private int[,] CodesOf(Tensor<T>? codes, Tensor<T>? audio)
    {
        int k = Core.Configuration.Codebooks, n = _options.Codec.CodebookSize;
        if (codes is not null)
        {
            if (codes.Rank != 2 || codes.Shape[1] != k)
                throw new ArgumentException($"MusicGen codes are [frames, {k}], got [{string.Join(", ", codes.Shape)}].", nameof(codes));
            var byCodebook = new int[k, codes.Shape[0]];
            var codeValues = ConversionsHelper.ToDoubles<T>(codes.ToArray());
            for (int f = 0; f < codes.Shape[0]; f++)
                for (int q = 0; q < k; q++)
                {
                    int code = (int)Math.Round(codeValues[f * k + q]);
                    if (code < 0 || code >= n) throw new ArgumentOutOfRangeException(nameof(codes), $"Codes lie in [0, {n}).");
                    byCodebook[q, f] = code;
                }
            return byCodebook;
        }
        if (audio is null) throw new ArgumentException("MusicGen trains on codec codes or the recording.");
        using var _ = new NoGradScope<T>();
        if (!_options.Stereo) return Codec.Encode(audio.Rank == 1 ? audio : Engine.Reshape(audio, new[] { audio.Length }));
        // Stereo: each channel through the codec, interleaved [L0, R0, L1, R1, ...].
        if (audio.Rank != 2 || audio.Shape[0] != 2)
            throw new ArgumentException($"Stereo MusicGen audio is [2, samples], got [{string.Join(", ", audio.Shape)}].", nameof(audio));
        int samples = audio.Shape[1];
        var left = Codec.Encode(Engine.Reshape(Engine.TensorSlice(audio, new[] { 0, 0 }, new[] { 1, samples }), new[] { samples }));
        var right = Codec.Encode(Engine.Reshape(Engine.TensorSlice(audio, new[] { 1, 0 }, new[] { 1, samples }), new[] { samples }));
        int levels = left.GetLength(0), frames = left.GetLength(1);
        var interleaved = new int[2 * levels, frames];
        for (int q = 0; q < levels; q++)
            for (int t = 0; t < frames; t++)
            {
                interleaved[2 * q, t] = left[q, t];
                interleaved[2 * q + 1, t] = right[q, t];
            }
        return interleaved;
    }

    // ------------------------------------------------------------------ training

    /// <summary>Trains one step on a clip and its description; returns the loss.</summary>
    public T Train(MusicGenTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        var codes = CodesOf(sample.Codes, sample.Audio);
        string? description = AugmentDescription(sample, _trainingRandom);
        var words = description is null ? null : DropWords(description, _trainingRandom);
        double[,]? chroma = null;
        if (_options.MelodyConditioning)
            chroma = Chroma(sample.Melody ?? sample.Audio ?? Decode(codes));
        return TrainOnCodes(codes, words is null ? null : TextToTokens(words), chroma);
    }

    /// <inheritdoc />
    /// <remarks>The input is the description's T5 token ids (<see cref="TextToTokens"/>; empty for none) and the
    /// target the clip's codes <c>[frames, codebooks]</c> or its waveform. The step drops the condition with
    /// probability <see cref="MusicGenOptions.ConditionDropout"/>.</remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        ThrowIfDisposed();
        Guard.NotNull(expectedOutput);
        bool codes = expectedOutput.Rank == 2 && expectedOutput.Shape[1] == Core.Configuration.Codebooks;
        var c = CodesOf(codes ? expectedOutput : null, codes ? null : expectedOutput);
        TrainOnCodes(c, input, _options.MelodyConditioning ? Chroma(codes ? Decode(c) : expectedOutput) : null);
        return true;
    }

    private T TrainOnCodes(int[,] codes, Tensor<T>? tokens, double[,]? chroma)
    {
        ThrowIfDisposed();
        // Classifier-free guidance dropout (§3.1): the whole condition is dropped for the step.
        bool dropped = _trainingRandom.NextDouble() < _options.ConditionDropout;
        var condition = dropped ? null : tokens;
        // A melody model also drops the melody alone (attribute dropout); its frames stay, zeroed.
        double[,]? melody = chroma;
        if (melody is not null && (dropped || _trainingRandom.NextDouble() < _options.MelodyDropout))
            melody = new double[melody.GetLength(0), MusicGenChroma.Bins];
        bool zeroMelody = melody is not null && !ReferenceEquals(melody, chroma);
        int seed = _trainingRandom.Next();
        var placeholder = new Tensor<T>(new[] { 1 });
        SetTrainingMode(true);
        try
        {
            TrainWithCustomObjective(placeholder, placeholder, (_, _) =>
            {
                var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
                return Core.Loss(codes, ConditionWithMelody(condition, melody, zeroMelody, true, random), true, random);
            }, OptimizerFor());
        }
        finally
        {
            SetTrainingMode(false);
        }
        _updates++;
        if (_options.EmaEveryUpdates > 0 && _updates % _options.EmaEveryUpdates == 0) UpdateEma();
        return LastLoss ?? NumOps.Zero;
    }

    // The conditioning with a melody that is absent, present, or present but zeroed (dropped: its frames are kept).
    private Tensor<T> ConditionWithMelody(Tensor<T>? tokens, double[,]? chroma, bool zeroMelody, bool training, Random random)
    {
        if (!_options.MelodyConditioning) return Condition(tokens, training, random);
        if (!zeroMelody || chroma is null) return Condition(tokens, chroma, training, random);
        var text = Condition(tokens, training, random);
        return Engine.TensorConcatenate(new[] { text, new Tensor<T>(new[] { chroma.GetLength(0), Dimensions.ModelDim }) }, 0);
    }

    /// <summary>The training objective on codes and token ids, deterministic and without dropout.</summary>
    public T EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        bool codes = target.Rank == 2 && target.Shape[1] == Core.Configuration.Codebooks;
        var c = CodesOf(codes ? target : null, codes ? null : target);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new NoGradScope<T>();
            var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0);
            var chroma = _options.MelodyConditioning ? Chroma(codes ? Decode(c) : target) : null;
            return Core.Loss(c, Condition(input, chroma, false, random), false, random)[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// The training objective on a clip and its description, without updating the model: deterministic, with no
    /// condition, melody or word dropout and no metadata augmentation, so held-out clips are measured the same way
    /// every time.
    /// </summary>
    /// <param name="sample">The clip (its codes or its recording) and its description.</param>
    /// <returns>The cross-entropy of the clip's codes under the model.</returns>
    public T EvaluateTrainingObjective(MusicGenTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        ThrowIfDisposed();
        var codes = CodesOf(sample.Codes, sample.Audio);
        string? description = sample.Description is { } text && text.Trim().Length > 0 ? text.Trim() : null;
        var tokens = description is null ? null : TextToTokens(description);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new NoGradScope<T>();
            var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0);
            var condition = _options.MelodyConditioning
                ? Condition(tokens, Chroma(sample.Melody ?? sample.Audio ?? Decode(codes)), false, random)
                : Condition(tokens, false, random);
            return Core.Loss(codes, condition, false, random)[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target) => EvaluateTrainingObjective(input, target);

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> OptimizerFor()
    {
        if (_suppliedOptimizer is not null) return _suppliedOptimizer;
        if (_paperOptimizer is not null) return _paperOptimizer;
        var o = _options;
        double rate = o.LearningRate ?? (UsesDAdaptation ? 1.0 : 1e-4);
        int warmup = o.WarmupSteps, total = Math.Max(o.TrainingSteps, warmup + 1);
        // audiocraft CosineLRScheduler: linear warmup, then a half cosine to zero at the last step.
        // LambdaLRScheduler evaluates step 0 on batch 1, so 1-index the warmup numerator/denominator
        // to keep batch 1 non-zero while preserving strict monotonic warmup across WarmupSteps batches.
        var schedule = new LambdaLRScheduler(rate, step =>
            step < warmup ? (step + 1.0) / (warmup + 1.0)
            : step <= total ? 0.5 * (1 + Math.Cos(Math.PI * (step - warmup) / (total - warmup)))
            : 0.0);
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer = UsesDAdaptation
            ? new DAdaptAdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new DAdaptAdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = rate,
                Beta1 = o.Beta1,
                Beta2 = o.Beta2,
                WeightDecay = o.WeightDecay,
                EnableGradientClipping = o.GradientClipNorm > 0,
                MaxGradientNorm = o.GradientClipNorm,
                LearningRateScheduler = schedule,
                SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            })
            : new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = rate,
                Beta1 = o.Beta1,
                Beta2 = o.Beta2,
                Epsilon = 1e-8,
                WeightDecay = o.WeightDecay,
                EnableGradientClipping = o.GradientClipNorm > 0,
                MaxGradientNorm = o.GradientClipNorm,
                LearningRateScheduler = schedule,
                SchedulerStepMode = SchedulerStepMode.StepPerBatch,
                UseAdaptiveBetas = false,
            });
        return _paperOptimizer = PaperOptimizerFactory.VerifyHandBuilt(this, optimizer);
    }

    // The EMA of the trained weights (audiocraft ModuleDictEMA, unbiased): w = 1/count with count ← decay·count + 1.
    private void UpdateEma()
    {
        var parameters = Training.TapeTrainingStep<T>.CollectParameters(TrainableLayers().Cast<ILayer<T>>().ToList(), -1);
        if (_ema is null)
        {
            _ema = new Dictionary<Tensor<T>, double[]>(TensorReferenceComparer<Tensor<T>>.Instance);
            foreach (var p in parameters) _ema[p] = ConversionsHelper.ToDoubles<T>(p.ToVector().ToArray());
            _emaCount = 0;
        }
        _emaCount = _emaCount * _options.EmaDecay + 1;
        double w = 1 / _emaCount;
        // Convert in fixed-size chunks through one reusable buffer, so an update allocates no model-sized arrays.
        const int ChunkSize = 4096;
        var current = new double[ChunkSize];
        foreach (var p in parameters)
        {
            var shadow = _ema[p];
            var values = p.AsSpan();
            for (int start = 0; start < shadow.Length; start += ChunkSize)
            {
                int length = Math.Min(ChunkSize, shadow.Length - start);
                ConversionsHelper.ToDoubles<T>(values.Slice(start, length), current.AsSpan(0, length));
                for (int i = 0; i < length; i++) shadow[start + i] = shadow[start + i] * (1 - w) + current[i] * w;
            }
        }
    }

    // Runs `action` with the EMA weights in place, if training has produced them.
    private TResult WithEmaWeights<TResult>(Func<TResult> action)
    {
        if (_ema is null) return action();
        var saved = new List<(Tensor<T> Parameter, T[] Values)>();
        foreach (var (p, shadow) in _ema)
        {
            var span = p.AsWritableSpan();
            saved.Add((p, span.ToArray()));
            ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(shadow, 0, span.Length), span);
            Engine.InvalidatePersistentTensor(p);
        }
        try
        {
            return action();
        }
        finally
        {
            foreach (var (p, values) in saved)
            {
                values.AsSpan().CopyTo(p.AsWritableSpan());
                Engine.InvalidatePersistentTensor(p);
            }
        }
    }

    // ------------------------------------------------------------------ generation

    /// <summary>Generates codes <c>[codebooks, frames]</c> for token ids (empty for unconditional generation),
    /// continuing an optional prompt of codes <c>[codebooks, prompt frames]</c>.</summary>
    public int[,] GenerateCodes(Tensor<T>? tokens, int frames, int seed, double? guidanceScale, int[,]? prompt)
        => GenerateCodes(tokens, null, frames, seed, guidanceScale, prompt);

    /// <summary>Generates codes conditioned on token ids and, for a melody model, a melody waveform.</summary>
    public int[,] GenerateCodes(Tensor<T>? tokens, Tensor<T>? melody, int frames, int seed, double? guidanceScale = null, int[,]? prompt = null)
    {
        if (melody is not null && !_options.MelodyConditioning)
            throw new InvalidOperationException("This MusicGen is a text model; set MelodyConditioning to condition on a melody.");
        ThrowIfDisposed();
        if (frames <= (prompt?.GetLength(1) ?? 0)) throw new ArgumentOutOfRangeException(nameof(frames), "Generate more frames than the prompt.");
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        return WithEmaWeights(() =>
        {
            bool wasTraining = IsTrainingMode;
            SetTrainingMode(false);
            try
            {
                using var _ = new NoGradScope<T>();
                var chroma = melody is null ? null : Chroma(melody);
                var condition = Condition(tokens, chroma, false, random);
                bool guided = tokens is { Length: > 0 } || chroma is not null;
                // The unconditional branch: the same prefix length, zeroed (the reference batches the two and pads).
                var unconditional = !guided ? null
                    : _options.MelodyConditioning ? new Tensor<T>(condition._shape) : Condition(null, false, random);
                return Core.Generate(condition, unconditional, guidanceScale ?? _options.GuidanceScale,
                    frames, logits => Choose(logits, random), prompt);
            }
            finally
            {
                SetTrainingMode(wasTraining);
            }
        });
    }

    // The next code from a codebook's logits (audiocraft LMModel._sample_next_token): argmax without sampling,
    // otherwise softmax(logits / T) restricted to the top p or top k and drawn.
    private int Choose(double[] logits, Random random)
    {
        int argmax = 0;
        for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[argmax]) argmax = i;
        if (!_options.UseSampling || _options.Temperature <= 0) return argmax;
        double max = logits[argmax];
        var probabilities = logits.Select(l => Math.Exp((l - max) / _options.Temperature)).ToArray();
        double sum = probabilities.Sum();
        for (int i = 0; i < probabilities.Length; i++) probabilities[i] /= sum;
        if (_options.TopP > 0)
        {
            // utils.sample_top_p: keep the smallest prefix of the descending order whose mass reaches p.
            var order = Enumerable.Range(0, probabilities.Length).OrderByDescending(i => probabilities[i]).ToArray();
            double cumulative = 0;
            var kept = new double[probabilities.Length];
            foreach (int i in order)
            {
                if (cumulative > _options.TopP) break;
                kept[i] = probabilities[i];
                cumulative += probabilities[i];
            }
            probabilities = kept;
        }
        else if (_options.TopK > 0 && _options.TopK < probabilities.Length)
        {
            // utils.sample_top_k: every probability at least the k-th largest survives (ties included).
            double threshold = probabilities.OrderByDescending(p => p).ElementAt(_options.TopK - 1);
            for (int i = 0; i < probabilities.Length; i++) if (probabilities[i] < threshold) probabilities[i] = 0;
        }
        double total = probabilities.Sum(), draw = random.NextDouble() * total, running = 0;
        for (int i = 0; i < probabilities.Length; i++)
        {
            running += probabilities[i];
            if (draw < running && probabilities[i] > 0) return i;
        }
        return Array.FindLastIndex(probabilities, p => p > 0);
    }

    // The waveform of codes: [samples], or for stereo [2, samples] from the de-interleaved channels.
    private Tensor<T> Decode(int[,] codes)
    {
        using var _ = new NoGradScope<T>();
        if (!_options.Stereo)
        {
            var audio = Codec.Decode(codes);
            return audio.Reshape(new[] { audio.Length });
        }
        int levels = codes.GetLength(0) / 2, frames = codes.GetLength(1);
        var left = new int[levels, frames];
        var right = new int[levels, frames];
        for (int q = 0; q < levels; q++)
            for (int t = 0; t < frames; t++)
            {
                left[q, t] = codes[2 * q, t];
                right[q, t] = codes[2 * q + 1, t];
            }
        var l = Codec.Decode(left);
        var r = Codec.Decode(right);
        return Engine.TensorConcatenate(new[] { l.Reshape(new[] { 1, l.Length }), r.Reshape(new[] { 1, r.Length }) }, 0);
    }

    /// <inheritdoc />
    /// <remarks>Autoregressive generation runs one step per codec frame, so <paramref name="numInferenceSteps"/> does
    /// not apply; MusicGen has no negative prompts (the guidance contrasts the description with no condition).</remarks>
    public Tensor<T> GenerateMusic(string prompt, string? negativePrompt = null, double durationSeconds = 10.0,
        int numInferenceSteps = 100, double guidanceScale = 3.0, int? seed = null)
    {
        if (negativePrompt is not null)
            throw new NotSupportedException("MusicGen's guidance contrasts the description with no condition; it has no negative prompt.");
        int frames = Math.Max(1, (int)Math.Round(durationSeconds * FrameRate));
        return Decode(GenerateCodes(TextToTokens(prompt), frames, seed ?? _options.Seed ?? 0, guidanceScale));
    }

    /// <summary>Generates music following a melody and a description (the melody model, §2.3): the melody's
    /// chromagram, quantized to its dominant pitch class per frame, conditions the generation.</summary>
    public Tensor<T> GenerateWithMelody(string prompt, Tensor<T> melody, double durationSeconds = 10.0, double guidanceScale = 3.0,
        int? seed = null)
    {
        Guard.NotNull(melody);
        int frames = Math.Max(1, (int)Math.Round(durationSeconds * FrameRate));
        return Decode(GenerateCodes(TextToTokens(prompt), melody, frames, seed ?? _options.Seed ?? 0, guidanceScale));
    }

    /// <inheritdoc />
    public Tensor<T> GenerateAudio(string prompt, string? negativePrompt = null, double durationSeconds = 5.0,
        int numInferenceSteps = 100, double guidanceScale = 3.0, int? seed = null)
        => GenerateMusic(prompt, negativePrompt, durationSeconds, numInferenceSteps, guidanceScale, seed);

    /// <inheritdoc />
    public Task<Tensor<T>> GenerateAudioAsync(string prompt, string? negativePrompt = null, double durationSeconds = 5.0,
        int numInferenceSteps = 100, double guidanceScale = 3.0, int? seed = null, CancellationToken cancellationToken = default)
        => Task.Run(() => GenerateAudio(prompt, negativePrompt, durationSeconds, numInferenceSteps, guidanceScale, seed), cancellationToken);

    /// <inheritdoc />
    /// <remarks>The input's codes are the prompt the generation continues (audiocraft <c>generate_continuation</c>);
    /// the result includes the prompt.</remarks>
    public Tensor<T> ContinueAudio(Tensor<T> inputAudio, string? prompt = null, double extensionSeconds = 5.0,
        int numInferenceSteps = 100, int? seed = null)
    {
        var promptCodes = CodesOf(null, inputAudio);
        int frames = promptCodes.GetLength(1) + Math.Max(1, (int)Math.Round(extensionSeconds * FrameRate));
        return Decode(GenerateCodes(prompt is null ? null : TextToTokens(prompt), frames, seed ?? _options.Seed ?? 0, null, promptCodes));
    }

    /// <inheritdoc />
    public Tensor<T> InpaintAudio(Tensor<T> audio, Tensor<T> mask, string? prompt = null, int numInferenceSteps = 100, int? seed = null)
        => throw new NotSupportedException("MusicGen generates left to right; it does not inpaint.");

    /// <inheritdoc />
    public AudioGenerationOptions<T> GetDefaultOptions() => new()
    {
        DurationSeconds = _options.DurationSeconds,
        GuidanceScale = _options.GuidanceScale,
        Seed = _options.Seed,
    };

    /// <inheritdoc />
    /// <remarks>The input is the description's token ids; the output is <see cref="MusicGenOptions.DurationSeconds"/>
    /// of generated audio, seeded by <see cref="ModelOptions.Seed"/>.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        int frames = Math.Max(1, (int)Math.Round(_options.DurationSeconds * FrameRate));
        return Decode(GenerateCodes(input, frames, _options.Seed ?? 0));
    }

    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => rawAudio;

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput) => modelOutput;

    // ------------------------------------------------------------------ weights

    /// <summary>Loads an audiocraft MusicGen language model: the <c>LMModel</c> state dict and the text projection
    /// <c>condition_provider.conditioners.description.output_proj</c>.</summary>
    public void LoadLanguageModelWeights(Func<string, int[], double[]> read)
    {
        Guard.NotNull(read);
        LoadLanguageModelWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read));
    }

    /// <summary>Loads an audiocraft MusicGen language model straight from <paramref name="source"/>.</summary>
    internal void LoadLanguageModelWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        Guard.NotNull(source);
        Core.LoadTorchWeights(source);
        int d = Dimensions.ModelDim, text = _options.TextModelDim;
        TorchParameters.Linear(Engine, Projection, text, d, source,
            "condition_provider.conditioners.description.output_proj.weight", "condition_provider.conditioners.description.output_proj.bias");
        if (_melodyProjection is not null)
            TorchParameters.Linear(Engine, _melodyProjection, MusicGenChroma.Bins, d, source,
                "condition_provider.conditioners.self_wav.output_proj.weight", "condition_provider.conditioners.self_wav.output_proj.bias");
        _ema = null;
    }

    /// <summary>Loads a Hugging Face T5 encoder state dict (<c>T5EncoderModel</c>, e.g. t5-base).</summary>
    public void LoadTextEncoderWeights(Func<string, int[], double[]> read) => TextEncoder.LoadHuggingFaceWeights(read);

    /// <inheritdoc />
    protected override bool SupportsParameterMutation => true;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var (d, heads, layers) = Dimensions;
        var m = new ModelMetadata<T>
        {
            Name = "MusicGen",
            Description = "Simple and Controllable Music Generation (Copet et al., 2023)",
            FeatureCount = d,
            Complexity = layers,
        };
        m.AdditionalInfo["Size"] = _options.ModelSize.ToString();
        m.AdditionalInfo["Heads"] = heads.ToString();
        m.AdditionalInfo["SampleRate"] = SampleRate.ToString();
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(MusicGenModel<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        base.Dispose(disposing);
    }
}
