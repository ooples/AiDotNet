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
/// WavLM self-supervised speech representation model from Microsoft.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// WavLM (Chen et al., 2022, Microsoft) extends HuBERT with gated relative position bias
/// and denoising pre-training objectives. It achieves state-of-the-art on the SUPERB benchmark
/// and is particularly strong for speaker-related tasks due to its denoising training.
/// </para>
/// <para>
/// <b>For Beginners:</b> WavLM improves on HuBERT by also learning to handle noisy audio.
/// During training, it was given audio with added noise and had to understand it anyway. This
/// makes it especially good at tasks in real-world noisy conditions, like telling speakers
/// apart in a meeting or understanding speech in a crowded room.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1, outputSize: 768);
/// var model = new WavLM&lt;float&gt;(arch, "wavlm_base.onnx");
/// var embeddings = model.ExtractEmbeddings(audioWaveform);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.Denoising)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing", "https://arxiv.org/abs/2110.13900", Year = 2022, Authors = "Sanyuan Chen, Chengyi Wang, Zhengyang Chen, Yu Wu, Shujie Liu, Zhuo Chen, Jinyu Li, Naoyuki Kanda, Takuya Yoshioka, Xiong Xiao, Jian Wu, Long Zhou, Shuo Ren, Yanmin Qian, Yao Qian, Jian Wu, Michael Zeng, Xiangzhan Yu, Furu Wei")]
[PaperOptimizer(OptimizerKind.Adam, Beta1 = 0.9, Beta2 = 0.98,
                LearningRate = 5e-4, WarmupSteps = 32000,
                Variant = "base",
                Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                Source = "Chen et al. 2022, Table VII (Appendix A) states learning rate and warmup steps per variant and says they are adapted from HuBERT [6]; the optimizer (Adam, beta 0.9/0.98) and the linear ramp then linear decay come from that paper, Hsu et al. 2021 Sec. IV-A, since WavLM states neither itself. Batch size is given in seconds of audio, not samples, so no reference batch is declared. This row is the base column.")]
[PaperOptimizer(OptimizerKind.Adam, Beta1 = 0.9, Beta2 = 0.98,
                LearningRate = 5e-4, WarmupSteps = 96000,
                Variant = "base+",
                Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                Source = "Chen et al. 2022, Table VII (Appendix A) states learning rate and warmup steps per variant and says they are adapted from HuBERT [6]; the optimizer (Adam, beta 0.9/0.98) and the linear ramp then linear decay come from that paper, Hsu et al. 2021 Sec. IV-A, since WavLM states neither itself. Batch size is given in seconds of audio, not samples, so no reference batch is declared. This row is the base+ column.")]
[PaperOptimizer(OptimizerKind.Adam, Beta1 = 0.9, Beta2 = 0.98,
                LearningRate = 1.5e-3, WarmupSteps = 32000,
                Variant = "large",
                Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear, MinLearningRate = 0,
                Source = "Chen et al. 2022, Table VII (Appendix A) states learning rate and warmup steps per variant and says they are adapted from HuBERT [6]; the optimizer (Adam, beta 0.9/0.98) and the linear ramp then linear decay come from that paper, Hsu et al. 2021 Sec. IV-A, since WavLM states neither itself. Batch size is given in seconds of audio, not samples, so no reference batch is declared. This row is the large column.")]
public partial class WavLM<T> : AudioNeuralNetworkBase<T>, IAudioFoundationModel<T>, IPaperOptimizerVariant
{
    /// <inheritdoc />
    /// <remarks>
    /// Measured: <c>PredictCore</c> folds <c>Layers</c> and <c>PostprocessOutput</c> is the identity.
    /// <see cref="WavLmNetwork{T}"/> ends with the Transformer encoder and adds no head, so Predict
    /// returns hidden states at <c>_options.HiddenDim</c> - <c>FeatureEncoderDim</c> is the
    /// convolutional feature encoder's width, projected to <c>HiddenDim</c> before the encoder runs.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.HiddenDim;

    #region Fields

    private readonly WavLMOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    // The paper network on the native path; null in ONNX mode or with custom layers.
    private WavLmNetwork<T>? _network;
    private Random _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    #endregion

    #region IAudioFoundationModel Properties

    /// <inheritdoc />
    public int EmbeddingDimension => _options.HiddenDim;

    /// <inheritdoc />
    public int NumLayers => _options.NumLayers;

    #endregion

    #region Constructors

    public WavLM(NeuralNetworkArchitecture<T> architecture, string modelPath, WavLMOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new WavLMOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public WavLM(NeuralNetworkArchitecture<T> architecture, WavLMOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new WavLMOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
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

    internal static async Task<WavLM<T>> CreateAsync(WavLMOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new WavLMOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("wavlm", $"wavlm_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: 1, outputSize: options.HiddenDim);
        return new WavLM<T>(arch, mp, options);
    }

    #endregion

    #region IAudioFoundationModel

    /// <inheritdoc />
    public Tensor<T> ExtractEmbeddings(Tensor<T> audio)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is null)
            throw new InvalidOperationException("ONNX encoder is not loaded. Provide a valid model path.");
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(audio) : Predict(audio);
    }

    /// <inheritdoc />
    public Task<Tensor<T>> ExtractEmbeddingsAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
        => Task.Run(() => ExtractEmbeddings(audio), cancellationToken);

    /// <inheritdoc />
    public Tensor<T> ExtractLayerFeatures(Tensor<T> audio, int layerIndex = -1)
    {
        ThrowIfDisposed();
        if (IsOnnxMode) return ExtractEmbeddings(audio);
        int targetLayer = layerIndex < 0 ? _options.NumLayers + layerIndex : layerIndex;
        if (targetLayer < 0 || targetLayer >= _options.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(layerIndex), $"Layer index must be between -{_options.NumLayers} and {_options.NumLayers - 1}.");
        // transformers' hidden_states: entry i + 1 follows layer i (with the stable layout, the last is normalized).
        if (_network is not null) return States(audio, null, targetLayer + 1);
        var c = audio; int currentLayer = 0;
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
        if (IsOnnxMode) return ExtractEmbeddings(audio);
        var layerOutputs = new List<Tensor<T>>();
        var c = audio;
        if (_network is not null)
            for (int i = 1; i <= _options.NumLayers; i++) layerOutputs.Add(States(audio, null, i));
        else
            foreach (var l in Layers) { c = l.Forward(c); if (l is TransformerEncoderBlock<T>) layerOutputs.Add(c); }
        if (layerOutputs.Count == 0) return c;
        var result = new Tensor<T>(layerOutputs[0].Shape.ToArray());
        int count = layerOutputs.Count;
        var uniform = NumOps.FromDouble(1.0 / count);
        for (int li = 0; li < count; li++)
        {
            T w = layerWeights is not null && li < layerWeights.Length
                ? layerWeights[li]
                : uniform;
            var layerOut = layerOutputs[li];
            if (layerOut.Length == result.Length && layerOut.Rank == result.Rank)
            {
                var scaled = Engine.TensorMultiplyScalar(layerOut, w);
                result = Engine.TensorAdd(result, scaled);
            }
            else
            {
                result = AudioEngineOps.AddPrefix(Engine, result, Engine.TensorMultiplyScalar(layerOut, w));
            }
        }
        return result;
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        _network = null;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) { Layers.AddRange(Architecture.Layers); return; }
        // The paper network: wav2vec 2.0's convolutional feature encoder over the raw waveform and Transformer, with the
        // gated relative position bias in every attention layer (Chen et al. 2022). It used to be a generic template with
        // the feature encoder approximated and no relative position bias (#2321).
        var layers = new List<LayerBase<T>>();
        _network = new WavLmNetwork<T>(Engine, layers, _options.ToConfiguration());
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
    }

    /// <summary>Loads a transformers <c>WavLMModel</c> state dict (its unprefixed names).</summary>
    /// <param name="read">Returns the named tensor's values, row-major, for the shape given.</param>
    /// <param name="has">Whether the state dict holds the named tensor.</param>
    public void LoadTorchWeights(Func<string, int[], double[]> read, Func<string, bool> has) =>
        LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read), has);

    /// <summary>Loads a transformers <c>WavLMModel</c> state dict straight from <paramref name="source"/>.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, Func<string, bool>? has = null)
    {
        if (_network is null) throw new InvalidOperationException("Weights load into the native WavLM network.");
        _network.LoadTorchWeights(source, has);
    }

    // Hidden-state entry `index` per utterance: [frames, hidden] for [samples], [batch, frames, hidden] for [batch, samples].
    private Tensor<T> States(Tensor<T> audio, WavLmRegularization? regularization, int index)
    {
        if (_network is null) throw new InvalidOperationException("The native network is not initialized.");
        if (audio.Rank == 1) return _network.HiddenStates(audio, regularization)[index];
        int rows = audio.Shape[0], samples = audio.Length / rows;
        var flat = Engine.Reshape(audio, new[] { rows, samples });
        var outputs = new Tensor<T>[rows];
        for (int r = 0; r < rows; r++)
            outputs[r] = _network.HiddenStates(Engine.Reshape(Engine.TensorSlice(flat, new[] { r, 0 }, new[] { 1, samples }), new[] { samples }),
                regularization)[index];
        return Engine.TensorStack(outputs, 0);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        if (_network is not null) return States(input, null, _options.NumLayers);
        var c = input; foreach (var l in Layers) c = l.Forward(c); return c;
    }

    /// <inheritdoc />
    /// <remarks>True when LayerDrop is positive: a skipped layer is not stepped that step.</remarks>
    private protected override bool TrainingForwardSkipsLayersPerStep => _network is not null && _options.LayerDrop > 0;

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
        => _network is null ? base.ForwardForTraining(input) : States(input, _options.ToRegularization(_random), _options.NumLayers);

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
            Name = _useNativeMode ? "WavLM-Native" : "WavLM-ONNX",
            Description = $"WavLM {_options.Variant} self-supervised speech model (Chen et al., 2022)",
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["HiddenDim"] = _options.HiddenDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(WavLM<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
