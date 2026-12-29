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
/// FRCRN (Frequency Recurrence CRN) speech enhancement model (Zhao et al., ICASSP 2022).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// FRCRN is a complex convolutional encoder-decoder with memory networks that run from low to high frequencies after every block and
/// over time in the middle. It predicts a complex mask for the spectrogram. This is the network of the authors' released 16 kHz
/// model, which stacks two of the paper's networks and has seven stages and 40 ms windows where the paper has six and 20 ms.
/// Networks take and return the real and imaginary parts, <c>[batch, 2, frequencies, frames]</c>.
/// </para>
/// <para>
/// <b>For Beginners:</b> FRCRN processes audio frequencies in sequence (low to high),
/// so each frequency "knows" about its neighbors. This helps it tell speech from noise
/// because speech frequencies appear in related patterns, while noise is more random.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 321, outputSize: 321);
/// var model = new FRCRN&lt;float&gt;(arch, "frcrn_base.onnx");
/// var clean = model.Enhance(noisyAudio);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Enhancement)]
[ModelTask(ModelTask.Denoising)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FRCRN: Boosting Feature Representation Using Frequency Recurrence for Monaural Speech Enhancement", "https://arxiv.org/abs/2206.07293", Year = 2022, Authors = "Shengkui Zhao, Bin Ma, Karn N. Watcharasupat, Woon-Seng Gan")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3,
                Schedule = LearningRateSchedulerType.Exponential, ScheduleStepMode = SchedulerStepMode.StepPerEpoch, DecayRate = 0.98,
                Source = "Zhao et al. 2022, Sec. 3.1: Adam with an initial learning rate of 1e-3 with a decay of 0.98.")]
public partial class FRCRN<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    /// <inheritdoc />
    /// <remarks>The options set the number of frequencies.</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    protected override int OutputFeatureWidth => 0;

    // The clipping of the authors' training configuration.
    private const double PublishedGradientNorm = 10;

    #region Fields

    private readonly FRCRNOptions _options;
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

    public FRCRN(NeuralNetworkArchitecture<T> architecture, string modelPath, FRCRNOptions? options = null)
        : base(architecture, new FRCRNLoss<T>((options ?? new FRCRNOptions()).FFTSize, (options ?? new FRCRNOptions()).HopLength), PublishedGradientNorm)
    {
        _options = options ?? new FRCRNOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, _options.FFTSize);
        _options.ModelPath = modelPath;
        _enhancement = new SpectrumEnhancement<T>(_options.FFTSize, _options.HopLength, int.MaxValue, 1, phase: false, framed: true);
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public FRCRN(NeuralNetworkArchitecture<T> architecture, FRCRNOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new FRCRNLoss<T>((options ?? new FRCRNOptions()).FFTSize, (options ?? new FRCRNOptions()).HopLength), PublishedGradientNorm)
    {
        _options = options ?? new FRCRNOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, _options.FFTSize);
        _enhancement = new SpectrumEnhancement<T>(_options.FFTSize, _options.HopLength, int.MaxValue, 1, phase: false, framed: true);
        InitializeLayers();
    }

    internal static async Task<FRCRN<T>> CreateAsync(FRCRNOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new FRCRNOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("frcrn", $"frcrn_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new FRCRN<T>(arch, mp, options);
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
        else Layers.AddRange(LayerHelper<T>.CreateDefaultFRCRNLayers(
            encoderChannels: _options.EncoderChannels, numStages: _options.NumStages, lstmHiddenSize: _options.LstmHiddenSize,
            numFreqBins: _options.NumFreqBins));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        return base.PredictCore(input);
    }

    /// <inheritdoc />
    /// <remarks>The noisy spectrogram follows the clean one: the published loss compares masks, which are ratios of the two.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        var clean = base.ForwardForTraining(input);
        return input.Rank == 4 && input.Shape[1] == 2 && clean.Shape.ToArray().SequenceEqual(input.Shape.ToArray())
            ? Engine.TensorConcatenate(new[] { clean, input }, 1)
            : clean;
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
            Name = _useNativeMode ? "FRCRN-Native" : "FRCRN-ONNX",
            Description = $"FRCRN {_options.Variant} speech enhancement (Zhao et al., 2022)",
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["EncoderChannels"] = _options.EncoderChannels.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(FRCRN<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
