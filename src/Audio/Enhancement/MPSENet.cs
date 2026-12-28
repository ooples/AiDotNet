using AiDotNet.LearningRateSchedulers;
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
/// MP-SENet, speech enhancement with parallel denoising of magnitude and phase spectra (Lu et al., 2023).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MP-SENet reads the compressed magnitude and the phase of noisy speech. A dilated dense encoder halves the frequencies,
/// transformers with GRUs in their feed-forward networks run along frequency and along time in turn, and two decoders write a mask
/// for the magnitude and the clean phase. This is the network of the authors' extended paper and released weights; the first paper
/// had conformers in the place of the transformers. Networks take and return <c>[batch, 2, frequencies, frames]</c>.
/// </para>
/// <para>
/// The metric discriminator, which scores the result by its estimated PESQ and contributes a twentieth of the paper's loss, is not
/// implemented. Training uses the other losses, so a model trained here can score lower on PESQ than the paper reports.
/// </para>
/// <para>
/// <b>For Beginners:</b> Sound has two components: loudness (magnitude) and timing (phase). Most enhancers only fix loudness and
/// keep the noisy timing. MP-SENet predicts both at once, which sounds cleaner.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 201, outputSize: 201);
/// var model = new MPSENet&lt;float&gt;(arch, "mpsenet.onnx");
/// var clean = model.Enhance(noisyAudio);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Enhancement)]
[ModelTask(ModelTask.Denoising)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra", "https://doi.org/10.48550/arXiv.2305.13686", Year = 2023, Authors = "Ye-Xin Lu, Yang Ai, Zhen-Hua Ling")]
[ResearchPaper("Explicit Estimation of Magnitude and Phase Spectra in Parallel for High-Quality Speech Enhancement", "https://arxiv.org/abs/2308.08926", Year = 2023, Authors = "Ye-Xin Lu, Yang Ai, Zhen-Hua Ling")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.0005, Beta1 = 0.8, Beta2 = 0.99, WeightDecay = 0.01,
                Schedule = LearningRateSchedulerType.Exponential, ScheduleStepMode = SchedulerStepMode.StepPerEpoch, DecayRate = 0.99,
                Source = "Lu et al. 2023 (arXiv 2308.08926), Sec. IV-A: AdamW with betas 0.8 and 0.99 and weight decay 0.01; the learning rate starts at 0.0005 and decays by 0.99 every epoch.")]
public partial class MPSENet<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    /// <inheritdoc />
    /// <remarks>The options set the number of frequencies.</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    protected override int OutputFeatureWidth => 0;

    #region Fields

    private readonly MPSENetOptions _options;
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

    public MPSENet(NeuralNetworkArchitecture<T> architecture, string modelPath, MPSENetOptions? options = null)
        : base(architecture, new MPSENetLoss<T>((options ?? new MPSENetOptions()).FFTSize, (options ?? new MPSENetOptions()).HopLength, (options ?? new MPSENetOptions()).PowerLawCompressionExponent))
    {
        _options = options ?? new MPSENetOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, _options.FFTSize);
        _options.ModelPath = modelPath;
        _enhancement = new SpectrumEnhancement<T>(_options.FFTSize, _options.HopLength, (int)(_options.SegmentSeconds * _options.SampleRate),
            _options.PowerLawCompressionExponent, phase: true);
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public MPSENet(NeuralNetworkArchitecture<T> architecture, MPSENetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new MPSENetLoss<T>((options ?? new MPSENetOptions()).FFTSize, (options ?? new MPSENetOptions()).HopLength, (options ?? new MPSENetOptions()).PowerLawCompressionExponent))
    {
        _options = options ?? new MPSENetOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, _options.FFTSize);
        _enhancement = new SpectrumEnhancement<T>(_options.FFTSize, _options.HopLength, (int)(_options.SegmentSeconds * _options.SampleRate),
            _options.PowerLawCompressionExponent, phase: true);
        InitializeLayers();
    }

    internal static async Task<MPSENet<T>> CreateAsync(MPSENetOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new MPSENetOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("mpsenet", $"mpsenet_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new MPSENet<T>(arch, mp, options);
    }

    #endregion

    #region IAudioEnhancer Properties

    /// <inheritdoc />
    public int NumChannels { get; } = 1;

    /// <inheritdoc />
    public double EnhancementStrength { get; set; } = 1.0;

    /// <inheritdoc />
    public int LatencySamples => _streaming.Latency;

    #endregion

    #region IAudioEnhancer Methods

    /// <inheritdoc />
    public Tensor<T> Enhance(Tensor<T> noisyAudio)
    {
        ThrowIfDisposed();
        var result = _enhancement.Enhance(noisyAudio, Run, _noiseProfile);
        return EnhancementStrength < 1.0
            ? Engine.TensorAdd(Engine.TensorMultiplyScalar(result, NumOps.FromDouble(EnhancementStrength)),
                Engine.TensorMultiplyScalar(noisyAudio, NumOps.FromDouble(1.0 - EnhancementStrength)))
            : result;
    }

    private Tensor<T> Run(Tensor<T> spectrogram)
        => IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(spectrogram) : Predict(spectrogram);

    /// <inheritdoc />
    public Task<Tensor<T>> EnhanceAsync(Tensor<T> noisyAudio, CancellationToken cancellationToken = default)
        => Task.Run(() => Enhance(noisyAudio), cancellationToken);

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

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateSpectrumEnhancerLayers(
            bins: _options.NumFreqBins, channels: _options.HiddenDim, blocks: _options.NumLayers, heads: _options.NumAttentionHeads,
            kernelSize: 1, units: _options.FeedForwardDim, dropoutRate: _options.DropoutRate, phase: true));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        return base.PredictCore(input);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => _enhancement.Spectrogram(rawAudio);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> enhancedMagnitude) => enhancedMagnitude;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "MP-SENet-Native" : "MP-SENet-ONNX",
            Description = $"MP-SENet {_options.Variant} speech enhancement (Lu et al., 2023)",
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["HiddenDim"] = _options.HiddenDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(MPSENet<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
