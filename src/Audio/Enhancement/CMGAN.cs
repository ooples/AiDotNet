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
/// CMGAN (Conformer-based Metric GAN) for speech enhancement.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CMGAN (Cao et al., INTERSPEECH 2022) reads the real part, imaginary part and magnitude of a compressed spectrogram. A dilated
/// dense encoder halves the frequencies, two-stage conformers run along time and along frequency in turn, and two decoders write a
/// mask for the magnitude and a complex correction. Networks take and return <c>[batch, 2, frequencies, frames]</c>.
/// </para>
/// <para>
/// The metric discriminator, which scores the result by its estimated PESQ and contributes a twentieth of the paper's loss, is not
/// implemented. Training uses the other losses, so a model trained here can score lower on PESQ than the paper reports.
/// </para>
/// <para>
/// <b>For Beginners:</b> The model looks at a picture of the sound, with time across and pitch upward, and cleans it. One half turns
/// noisy spots down; the other repairs what turning down alone cannot, such as the exact timing of each wave.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 201, outputSize: 201);
/// var model = new CMGAN&lt;float&gt;(arch, "cmgan_voicebank.onnx");
/// var clean = model.Enhance(noisyAudio);
/// </code>
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "CMGAN: Conformer-based Metric GAN for Speech Enhancement" (Cao et al., INTERSPEECH 2022)</item>
/// <item>Repository: https://github.com/ruizhecao96/CMGAN</item>
/// </list>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.GAN)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Enhancement)]
[ModelTask(ModelTask.Denoising)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("CMGAN: Conformer-based Metric GAN for Speech Enhancement", "https://arxiv.org/abs/2203.15149", Year = 2022, Authors = "Ruizhe Cao, Sherif Abdulatif, Bin Yang")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-4,
                Schedule = LearningRateSchedulerType.Step, ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                StepSize = 30, DecayRate = 0.5,
                Source = "Cao et al. 2022, Sec. 3.2 names AdamW; the authors' train.py starts at 5e-4 and halves the rate every 30 epochs.")]
public partial class CMGAN<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    /// <inheritdoc />
    /// <remarks>The options set the number of frequencies.</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    protected override int OutputFeatureWidth => 0;

    #region Fields

    private readonly CMGANOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly SpectrumEnhancement<T> _enhancement;
    // Mean magnitude of the noise at every frequency.
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Tensor<T>? _noiseProfile;
    private bool _useNativeMode;
    private bool _disposed;
    private List<T>? _streamingBuffer;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a CMGAN model in ONNX inference mode.
    /// </summary>
    public CMGAN(NeuralNetworkArchitecture<T> architecture, string modelPath, CMGANOptions? options = null)
        : base(architecture, new CMGANLoss<T>((options ?? new CMGANOptions()).FftSize, (options ?? new CMGANOptions()).HopLength, (options ?? new CMGANOptions()).PowerLawCompressionExponent))
    {
        _options = options ?? new CMGANOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        _enhancement = new SpectrumEnhancement<T>(_options.FftSize, _options.HopLength, (int)(_options.SegmentSeconds * _options.SampleRate),
            _options.PowerLawCompressionExponent, phase: false);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a CMGAN model in native training mode.
    /// </summary>
    public CMGAN(NeuralNetworkArchitecture<T> architecture, CMGANOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new CMGANLoss<T>((options ?? new CMGANOptions()).FftSize, (options ?? new CMGANOptions()).HopLength, (options ?? new CMGANOptions()).PowerLawCompressionExponent))
    {
        _options = options ?? new CMGANOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                { InitialLearningRate = _options.LearningRate, WeightDecay = _options.WeightDecay });
        base.SampleRate = _options.SampleRate;
        _enhancement = new SpectrumEnhancement<T>(_options.FftSize, _options.HopLength, (int)(_options.SegmentSeconds * _options.SampleRate),
            _options.PowerLawCompressionExponent, phase: false);
        InitializeLayers();
    }

    /// <summary>
    /// Downloads and creates a CMGAN model asynchronously.
    /// </summary>
    internal static async Task<CMGAN<T>> CreateAsync(
        CMGANOptions? options = null,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new CMGANOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("cmgan", "cmgan_voicebank.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new CMGAN<T>(arch, mp, options);
    }

    #endregion

    #region IAudioEnhancer Properties

    /// <inheritdoc />
    public int NumChannels { get; } = 1;

    /// <inheritdoc />
    public double EnhancementStrength
    {
        get => _options.EnhancementStrength;
        set => _options.EnhancementStrength = value;
    }

    /// <inheritdoc />
    public int LatencySamples => _options.FftSize;

    #endregion

    #region IAudioEnhancer Methods

    /// <inheritdoc />
    public Tensor<T> Enhance(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var result = _enhancement.Enhance(audio, Run, _noiseProfile, keepPhase: !_options.EnhancePhase);
        double strength = _options.EnhancementStrength;
        return strength < 1.0
            ? Engine.TensorAdd(Engine.TensorMultiplyScalar(result, NumOps.FromDouble(strength)), Engine.TensorMultiplyScalar(audio, NumOps.FromDouble(1.0 - strength)))
            : result;
    }

    private Tensor<T> Run(Tensor<T> spectrogram)
        => IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(spectrogram) : Predict(spectrogram);

    /// <inheritdoc />
    public Tensor<T> EnhanceWithReference(Tensor<T> audio, Tensor<T> reference)
    {
        // Use the reference signal as a noise profile estimate before enhancement
        EstimateNoiseProfile(reference);
        return Enhance(audio);
    }

    /// <inheritdoc />
    public Tensor<T> ProcessChunk(Tensor<T> audioChunk)
    {
        ThrowIfDisposed();
        _streamingBuffer ??= [];
        _streamingBuffer.AddRange(audioChunk.ToArray());
        int frameSize = _options.FftSize;
        if (_streamingBuffer.Count < frameSize) return new Tensor<T>([0]);
        var frame = new Tensor<T>(_streamingBuffer.GetRange(0, frameSize).ToArray(), [frameSize]);
        _streamingBuffer.RemoveRange(0, _options.HopLength);
        return Enhance(frame);
    }

    /// <inheritdoc />
    public override void ResetState() { base.ResetState(); _streamingBuffer = null; }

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
            Layers.AddRange(LayerHelper<T>.CreateSpectrumEnhancerLayers(
                bins: _options.NumFreqBins, channels: _options.ConformerDim, blocks: _options.NumConformerLayers,
                heads: _options.NumAttentionHeads, kernelSize: _options.ConformerKernelSize, units: 0,
                dropoutRate: _options.DropoutRate, phase: false));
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
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "CMGAN-Native" : "CMGAN-ONNX",
            Description = "CMGAN Conformer-based Metric GAN (Cao et al., INTERSPEECH 2022)",
            FeatureCount = _options.NumFreqBins,
            Complexity = _options.NumConformerLayers
        };
        m.AdditionalInfo["Architecture"] = "CMGAN";
        m.AdditionalInfo["ConformerDim"] = _options.ConformerDim.ToString();
        m.AdditionalInfo["NumConformerLayers"] = _options.NumConformerLayers.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(CMGAN<T>)); }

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
