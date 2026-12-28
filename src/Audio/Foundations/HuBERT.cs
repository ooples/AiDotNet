using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.Foundations;

/// <summary>
/// HuBERT (Hidden-Unit BERT) self-supervised speech representation model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// HuBERT (Hsu et al., 2021, Meta) learns speech representations by predicting masked
/// discrete speech units. It uses an offline clustering step to create pseudo-labels from
/// audio, then trains a BERT-like masked prediction task. HuBERT-Base (12 layers) and
/// HuBERT-Large (24 layers) achieve state-of-the-art on multiple speech processing tasks.
/// </para>
/// <para>
/// <b>For Beginners:</b> HuBERT is a foundation model for audio - it understands speech
/// at a deep level without needing any labels during training. It can be used as a feature
/// extractor: feed it audio and get rich embeddings that capture everything about the speech
/// (what's said, who's speaking, their emotion, etc.).
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1, outputSize: 768);
/// var model = new HuBERT&lt;float&gt;(arch, "hubert_base.onnx");
/// var embeddings = model.ExtractEmbeddings(audioWaveform);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units", "https://arxiv.org/abs/2106.07447", Year = 2021, Authors = "Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, Abdelrahman Mohamed")]
[ArchitectureFromPaper("https://arxiv.org/abs/2006.11477",
    "HuBERT keeps the wav2vec 2.0 model (Hsu et al. 2021, section 3) and changes only the pre-training target to masked "
    + "prediction of clustered hidden units, so it runs on the wav2vec 2.0 network.")]
[PaperOptimizer(OptimizerKind.Adam, Beta1 = 0.9, Beta2 = 0.98,
                LearningRate = 5e-4, Variant = "base",
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupFraction = 0.08,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                Source = "Hsu et al. 2021, Sec. IV-A: Adam with beta = (0.9, 0.98); the rate ramps up linearly over the first 8% of training steps then decays linearly back to zero. Peak learning rates 5e-4/1.5e-3/3e-3 for BASE/LARGE/X-LARGE. This row is the BASE peak rate.")]
[PaperOptimizer(OptimizerKind.Adam, Beta1 = 0.9, Beta2 = 0.98,
                LearningRate = 1.5e-3, Variant = "large",
                Schedule = LearningRateSchedulerType.LinearWarmup, WarmupFraction = 0.08,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                Source = "Hsu et al. 2021, Sec. IV-A: Adam with beta = (0.9, 0.98); the rate ramps up linearly over the first 8% of training steps then decays linearly back to zero. Peak learning rates 5e-4/1.5e-3/3e-3 for BASE/LARGE/X-LARGE. This row is the LARGE peak rate.")]
public partial class HuBERT<T> : AudioNeuralNetworkBase<T>, IAudioFoundationModel<T>, IPaperOptimizerVariant
{
    /// <inheritdoc />
    /// <remarks>
    /// Measured: <c>PredictCore</c> folds <c>Layers</c> and <c>PostprocessOutput</c> is the identity.
    /// <see cref="Wav2Vec2Network{T}"/> ends with the Transformer encoder and adds no head, so Predict
    /// returns hidden states at <c>_options.HiddenDim</c>. The convolutional feature encoder's output
    /// (<c>FeatureEncoderDim</c>) is projected to <c>HiddenDim</c> before the encoder runs.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.HiddenDim;

    #region Fields

    private readonly HuBERTOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    // The paper network on the native path; null in ONNX mode or with custom layers.
    private Wav2Vec2Network<T>? _network;

    /// <inheritdoc />
    /// <remarks>True when the encoder's LayerDrop is positive: a skipped layer is not stepped that step.</remarks>
    private protected override bool TrainingForwardSkipsLayersPerStep => _network is not null && _network.Configuration.LayerDrop > 0;
    internal Wav2Vec2Network<T>? Network => _network;
    private Random _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    #endregion

    #region IAudioFoundationModel Properties

    /// <inheritdoc />
    public int EmbeddingDimension => _options.HiddenDim;

    /// <inheritdoc />
    public int NumLayers => _options.NumLayers;

    #endregion

    #region Constructors

    /// <summary>Creates a HuBERT model in ONNX inference mode.</summary>
    public HuBERT(NeuralNetworkArchitecture<T> architecture, string modelPath, HuBERTOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = options ?? new HuBERTOptions();
        if (_options.SampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "HuBERTOptions.SampleRate must be a positive rate in Hz.");
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a HuBERT model in native training mode.</summary>
    public HuBERT(NeuralNetworkArchitecture<T> architecture, HuBERTOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new HuBERTOptions();
        if (_options.SampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "HuBERTOptions.SampleRate must be a positive rate in Hz.");
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    /// <summary>The variant this instance was built at, keying the paper recipe for it.</summary>
    /// <remarks>
    /// The paper states a different peak learning rate per size, so one recipe for the class
    /// would be wrong for every size but one. Read during construction, which is safe because
    /// the options are assigned before the optimizer is built.
    /// </remarks>
    public string PaperOptimizerVariant => _options.Variant;

    internal static async Task<HuBERT<T>> CreateAsync(HuBERTOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new HuBERTOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("hubert", $"hubert_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: 1, outputSize: options.HiddenDim);
        return new HuBERT<T>(arch, mp, options);
    }

    #endregion

    #region IAudioFoundationModel

    /// <inheritdoc />
    public Tensor<T> ExtractEmbeddings(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(audio) : Predict(audio);
    }

    /// <inheritdoc />
    public Task<Tensor<T>> ExtractEmbeddingsAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
    {
        return Task.Run(() => ExtractEmbeddings(audio), cancellationToken);
    }

    /// <inheritdoc />
    public Tensor<T> ExtractLayerFeatures(Tensor<T> audio, int layerIndex = -1)
    {
        ThrowIfDisposed();
        if (IsOnnxMode) return ExtractEmbeddings(audio);
        if (_network is not null)
        {
            int target = layerIndex < 0 ? _options.NumLayers + layerIndex : layerIndex;
            if (target < 0 || target >= _options.NumLayers)
                throw new ArgumentOutOfRangeException(nameof(layerIndex),
                    $"Layer index {layerIndex} is out of range. Valid range: [{-_options.NumLayers}, {_options.NumLayers - 1}].");
            return Unbatch(audio, Encode(audio).LayerStates[target + 1]);
        }

        int targetLayer = layerIndex < 0 ? _options.NumLayers + layerIndex : layerIndex;
        if (targetLayer < 0 || targetLayer >= _options.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(layerIndex),
                $"Layer index {layerIndex} is out of range. Valid range: [{-_options.NumLayers}, {_options.NumLayers - 1}].");
        var c = audio;
        int currentLayer = 0;
        foreach (var l in Layers)
        {
            c = l.Forward(c);
            if (l is TransformerEncoderBlock<T>) { if (currentLayer == targetLayer) return c; currentLayer++; }
        }
        return c;
    }

    /// <inheritdoc />
    public Tensor<T> ExtractWeightedFeatures(Tensor<T> audio, T[]? layerWeights = null)
    {
        ThrowIfDisposed();
        if (IsOnnxMode)
        {
            if (layerWeights is not null)
                throw new NotSupportedException("Layer weights are not supported in ONNX mode. Use native mode for weighted feature extraction.");
            return ExtractEmbeddings(audio);
        }

        // Extract all layer outputs and combine with weights
        var layerOutputs = new List<Tensor<T>>();
        var c = audio;
        if (_network is not null)
        {
            var states = Encode(audio).LayerStates;
            for (int i = 1; i < states.Count; i++) layerOutputs.Add(Unbatch(audio, states[i]));
            c = layerOutputs[^1];
        }
        else
            foreach (var l in Layers)
            {
                c = l.Forward(c);
                if (l is TransformerEncoderBlock<T>) layerOutputs.Add(c);
            }

        if (layerOutputs.Count == 0) return c;

        int count = layerOutputs.Count;
        var weights = new double[count];

        if (layerWeights is null)
        {
            for (int li = 0; li < count; li++)
                weights[li] = 1.0 / count;
        }
        else
        {
            if (layerWeights.Length != count)
                throw new ArgumentException(
                    $"layerWeights length ({layerWeights.Length}) must match the number of transformer layers ({count}).",
                    nameof(layerWeights));

            double sum = 0;
            ConversionsHelper.ToDoubles<T>(layerWeights, weights);
            for (int li = 0; li < count; li++)
            {
                sum += weights[li];
            }

            if (sum > 0)
            {
                for (int li = 0; li < count; li++)
                    weights[li] /= sum;
            }
        }

        // Weighted layer-output sum: result = Σ_li weights[li] · layerOutputs[li].
        // Each layer's add becomes a vectorised TensorMultiplyScalar +
        // TensorAdd when shapes line up — common case is identical
        // [seq, hiddenDim] tensors. Falls back to the prior scalar
        // min-length loop on shape mismatch (kept identical behaviour for
        // any caller that ships layer outputs of different lengths).
        var result = new Tensor<T>(layerOutputs[0].Shape.ToArray());
        var weightsT = ConversionsHelper.FromDoubles<T>(weights);
        for (int li = 0; li < count; li++)
        {
            T wT = weightsT[li];
            if (layerOutputs[li].Length == result.Length
                && layerOutputs[li]._shape.SequenceEqual(result._shape))
            {
                var scaled = Engine.TensorMultiplyScalar(layerOutputs[li], wT);
                result = Engine.TensorAdd(result, scaled);
            }
            else
            {
                AddPrefix(result, Engine.TensorMultiplyScalar(layerOutputs[li], wT));
            }
        }
        return result;
    }

    /// <summary>Adds the first min(result, scaled) elements of <paramref name="scaled"/> into <paramref name="result"/>.</summary>
    private void AddPrefix(Tensor<T> result, Tensor<T> scaled)
    {
        int overlap = Math.Min(result.Length, scaled.Length);
        var target = result.AsWritableSpan().Slice(0, overlap);
        NumOps.Add(target, scaled.ToArray().AsSpan(0, overlap), target);
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        _network = null;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) { Layers.AddRange(Architecture.Layers); return; }
        // The paper network: HuBERT keeps wav2vec 2.0's model (convolutional feature encoder over the raw waveform,
        // convolutional positional embedding, Transformer) and changes only the pre-training target (Hsu et al. 2021,
        // section 3). It used to be a generic template with the feature encoder approximated (#2321).
        var layers = new List<LayerBase<T>>();
        _network = new Wav2Vec2Network<T>(Engine, layers, _options.ToConfiguration());
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
    }

    /// <summary>Loads a transformers <c>HubertModel</c> state dict (its unprefixed names).</summary>
    /// <param name="read">Returns the named tensor's values, row-major, for the shape given.</param>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read));

    /// <summary>Loads a transformers <c>HubertModel</c> state dict straight from <paramref name="source"/>.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        if (_network is null) throw new InvalidOperationException("Weights load into the native HuBERT network.");
        _network.LoadTorchWeights(source);
    }

    private Wav2Vec2Network<T>.Output Encode(Tensor<T> audio)
    {
        if (_network is null) throw new InvalidOperationException("The native network is not initialized.");
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return _network.Forward(ToEncoderRate(audio), training: false, _random);
    }

    // The convolutional feature encoder is the paper's 16 kHz front end (total stride 320 = 20 ms frames), so audio
    // recorded at SampleRate is band-limited resampled to 16 kHz first; each leading row (batch item) separately.
    private const int EncoderSampleRate = 16000;

    private Tensor<T> ToEncoderRate(Tensor<T> audio)
    {
        if (SampleRate == EncoderSampleRate) return audio;
        int samples = audio.Shape[audio.Rank - 1];
        if (audio.Rank == 1) return AudioHelper<T>.ResampleBandLimited(Engine, audio, SampleRate, EncoderSampleRate);
        int rows = audio.Length / Math.Max(1, samples);
        var flat = Engine.Reshape(audio, new[] { rows, samples });
        var resampled = new Tensor<T>[rows];
        for (int r = 0; r < rows; r++)
        {
            var row = Engine.Reshape(Engine.TensorSlice(flat, new[] { r, 0 }, new[] { 1, samples }), new[] { samples });
            var converted = AudioHelper<T>.ResampleBandLimited(Engine, row, SampleRate, EncoderSampleRate);
            resampled[r] = Engine.Reshape(converted, new[] { 1, converted.Length });
        }
        var stacked = Engine.TensorConcatenate(resampled, 0);
        var shape = audio.Shape.ToArray();
        shape[shape.Length - 1] = stacked.Shape[1];
        return Engine.Reshape(stacked, shape);
    }

    private Tensor<T> Unbatch(Tensor<T> audio, Tensor<T> x)
        => audio.Rank == 1 ? Engine.Reshape(x, new[] { x.Shape[1], x.Shape[2] }) : x;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        input = ToEncoderRate(input);
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        if (_network is not null) return Unbatch(input, _network.Forward(input, training: false, _random).Hidden);
        var c = input; foreach (var l in Layers) c = l.Forward(c); return c;
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        input = ToEncoderRate(input);
        if (_network is null) return base.ForwardForTraining(input);
        int samples = input.Rank == 1 ? input.Shape[0]
            : input.Rank == 2 ? input.Shape[1]
            : input.Length / Math.Max(1, input.Shape[0]);
        int minUnobliteratedFrames = _network.Configuration.MaskTimeLength * Math.Max(1, _network.Configuration.MaskTimeMinMasks);
        double? maskProbability = _network.Frames(samples) > minUnobliteratedFrames ? (double?)null : 0.0;
        return Unbatch(input, _network.Forward(input, training: true, _random, maskProbability: maskProbability).Hidden);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => rawAudio;
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "HuBERT-Native" : "HuBERT-ONNX",
            Description = $"HuBERT {_options.Variant} self-supervised speech model (Hsu et al., 2021)",
            Complexity = _options.NumLayers
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["HiddenDim"] = _options.HiddenDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(HuBERT<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing) OnnxEncoder?.Dispose();
        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}
