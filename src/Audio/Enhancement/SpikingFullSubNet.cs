using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Spiking-FullSubNet speech enhancement model using spiking neural networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Spiking-FullSubNet (2024) replaces conventional RNNs with spiking neural network (SNN)
/// layers in the FullSubNet architecture. SNNs use biologically-inspired binary spike events
/// instead of continuous activations, achieving comparable speech enhancement quality with
/// significantly reduced energy consumption, making it suitable for neuromorphic hardware.
/// </para>
/// <para>
/// <b>For Beginners:</b> Spiking-FullSubNet cleans up noisy audio using a brain-inspired approach.
/// Instead of traditional neural networks that pass numbers between layers, it uses "spikes"
/// (on/off signals) like real neurons. This means it can run much more efficiently on
/// specialized hardware while still producing clean, clear speech.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 257, outputSize: 257);
/// var model = new SpikingFullSubNet&lt;float&gt;(arch, "spiking_fullsubnet.onnx");
/// var clean = model.Enhance(noisyAudio);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Enhancement)]
[ModelTask(ModelTask.Denoising)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The waveform becomes a spectrogram before the network runs, so Layers[0] never sees the raw samples.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width)]
[ResearchPaper("Towards Ultra-Low-Power Neuromorphic Speech Enhancement with Spiking-FullSubNet", "https://arxiv.org/abs/2410.04785", Year = 2024, Authors = "Xiang Hao, Chenxiang Ma, Qu Yang, Jibin Wu, Kay Chen Tan")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, WeightDecay = 0.01,
                Source = "Hao et al. 2024, and the authors' training code: AdamW with a learning rate of 1e-3.")]
public partial class SpikingFullSubNet<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    /// <inheritdoc />
    /// <remarks>The options set the number of frequencies.</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    protected override int OutputFeatureWidth => 0;

    // The clipping of the authors' training configuration.
    private const double PublishedGradientNorm = 10;

    #region Fields

    private readonly SpikingFullSubNetOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly SpectrumEnhancement<T> _enhancement;
    // Mean magnitude of the noise at every frequency.
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Tensor<T>? _noiseProfile;
    private bool _useNativeMode;
    private readonly StreamingEnhancer<T> _streaming;
    private bool _disposed;

    #endregion

    #region Constructors

    /// <summary>Creates a Spiking-FullSubNet model in ONNX inference mode.</summary>
    public SpikingFullSubNet(NeuralNetworkArchitecture<T> architecture, string modelPath, SpikingFullSubNetOptions? options = null)
        : base(architecture, LossFor(options ?? new SpikingFullSubNetOptions()), PublishedGradientNorm)
    {
        _options = options ?? new SpikingFullSubNetOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, _options.FftSize);
        _options.ModelPath = modelPath;
        _enhancement = new SpectrumEnhancement<T>(_options.FftSize, _options.HopLength, int.MaxValue, 1, phase: false, plain: true, silentEnds: true);
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a Spiking-FullSubNet model in native training mode.</summary>
    public SpikingFullSubNet(NeuralNetworkArchitecture<T> architecture, SpikingFullSubNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, LossFor(options ?? new SpikingFullSubNetOptions()), PublishedGradientNorm)
    {
        _options = options ?? new SpikingFullSubNetOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, _options.FftSize);
        _enhancement = new SpectrumEnhancement<T>(_options.FftSize, _options.HopLength, int.MaxValue, 1, phase: false, plain: true, silentEnds: true);
        InitializeLayers();
    }

    private static SpikingFullSubNetLoss<T> LossFor(SpikingFullSubNetOptions options) => new(options.FftSize, options.HopLength);

    internal static async Task<SpikingFullSubNet<T>> CreateAsync(SpikingFullSubNetOptions? options = null,
        IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new SpikingFullSubNetOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("spiking_fullsubnet", "spiking_fullsubnet.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new SpikingFullSubNet<T>(arch, mp, options);
    }

    #endregion

    #region IAudioEnhancer Properties

    /// <inheritdoc />
    public int NumChannels { get; } = 1;

    /// <inheritdoc />
    public double EnhancementStrength
    {
        get => _options.EnhancementStrength;
        set => _options.EnhancementStrength = Math.Max(0, Math.Min(1, value));
    }

    /// <inheritdoc />
    public int LatencySamples => _streaming.Latency;

    #endregion

    #region IAudioEnhancer Methods

    /// <inheritdoc />
    public Tensor<T> Enhance(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var result = _enhancement.Enhance(audio, Run, _noiseProfile);
        return EnhancementStrength < 1.0
            ? Engine.TensorAdd(Engine.TensorMultiplyScalar(result, NumOps.FromDouble(EnhancementStrength)),
                Engine.TensorMultiplyScalar(audio, NumOps.FromDouble(1.0 - EnhancementStrength)))
            : result;
    }

    private Tensor<T> Run(Tensor<T> spectrogram)
        => IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(spectrogram) : Predict(spectrogram);

    /// <inheritdoc />
    public Tensor<T> EnhanceWithReference(Tensor<T> audio, Tensor<T> reference)
    {
        EstimateNoiseProfile(reference);
        return Enhance(audio);
    }

    /// <inheritdoc />
    public Tensor<T> ProcessChunk(Tensor<T> audioChunk)
    {
        ThrowIfDisposed();
        return _streaming.Process(audioChunk);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        base.ResetState();
        _streaming.Reset();
    }

    /// <inheritdoc />
    public void EstimateNoiseProfile(Tensor<T> noiseOnlyAudio)
    {
        ThrowIfDisposed();
        _noiseProfile = _enhancement.Profile(noiseOnlyAudio);
    }

    #endregion

    #region NeuralNetworkBase Implementation

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
            Layers.AddRange(Architecture.Layers);
        else
            Layers.AddRange(LayerHelper<T>.CreateSpikingFullSubNetLayers(_options));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        return base.PredictCore(input);
    }

    /// <inheritdoc />
    /// <remarks>What the spikes cost, in operations: the authors train the network to fire little.</remarks>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss()
    {
        Tensor<T>? operations = null;
        foreach (var layer in Layers)
            if (layer is SpikingFullSubNetNetworkLayer<T> network) operations = network.TakeOperations();
        return operations is null || _options.SynapticOperationWeight == 0
            ? null
            : Engine.TensorMultiplyScalar(operations, NumOps.FromDouble(_options.SynapticOperationWeight));
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => _enhancement.Spectrogram(rawAudio);
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "SpikingFullSubNet-Native" : "SpikingFullSubNet-ONNX",
            Description = "Spiking-FullSubNet speech enhancement with spiking neural networks (2024)",
            Complexity = _options.NumFullBandLayers + _options.NumSubBandLayers
        };
        m.AdditionalInfo["SpikingThreshold"] = _options.SpikingThreshold.ToString();
        m.AdditionalInfo["FullBandHidden"] = _options.FullBandHiddenSize.ToString();
        m.AdditionalInfo["SubBandHidden"] = _options.SubBandHiddenSize.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(SpikingFullSubNet<T>));
    }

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
