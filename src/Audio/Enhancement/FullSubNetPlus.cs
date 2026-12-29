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
/// FullSubNet+ (Full-Band and Sub-Band Fusion Network Plus) for speech enhancement.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// FullSubNet+ (Chen et al., ICASSP 2022) improves upon FullSubNet by using channel-attention-based
/// full-band models and redesigned sub-band inputs. It achieves PESQ 3.25 and STOI 0.96 on the
/// DNS Challenge dataset at 16 kHz.
/// </para>
/// <para>
/// <b>Architecture:</b>
/// <list type="number">
/// <item><b>Full-band model</b>: LSTM with channel attention across all frequency bins</item>
/// <item><b>Sub-band model</b>: LSTM processing local frequency neighborhoods</item>
/// <item><b>Fusion</b>: Full-band output guides sub-band processing</item>
/// <item><b>Complex mask estimation</b>: Predicts both magnitude and phase corrections</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> FullSubNet+ is a two-part system for cleaning up noisy speech:
/// one part looks at the big picture (all frequencies), and another focuses on fine details
/// (small frequency groups). Together they produce cleaner audio than either alone.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 257, outputSize: 257);
/// var model = new FullSubNetPlus&lt;float&gt;(arch, "fullsubnet_plus.onnx");
/// var clean = model.Enhance(noisyAudio);
/// </code>
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "FullSubNet+: Channel Attention FullSubNet with Complex Spectrograms" (Chen et al., ICASSP 2022)</item>
/// <item>Repository: https://github.com/RookieJunChen/FullSubNet-plus</item>
/// </list>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Enhancement)]
[ModelTask(ModelTask.Denoising)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The waveform becomes a spectrogram before the network runs, so Layers[0] never sees the raw samples.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width)]
[ResearchPaper("FullSubNet+: Channel Attention FullSubNet with Complex Spectrograms for Speech Enhancement", "https://arxiv.org/abs/2203.12188", Year = 2022, Authors = "Jun Chen, Zilin Wang, Deyi Tuo, Zhiyong Wu, Shiyin Kang, Helen Meng")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3,
                Source = "Chen et al. 2022: Adam with a learning rate of 1e-3.")]
public partial class FullSubNetPlus<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    /// <inheritdoc />
    /// <remarks>The options set the number of frequencies.</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    protected override int OutputFeatureWidth => 0;

    // The clipping of the authors' training configuration.
    private const double PublishedGradientNorm = 10;
    // Compressed masks count up to this value.
    private const double MaskLimit = 9.9;

    #region Fields

    private readonly FullSubNetPlusOptions _options;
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

    /// <summary>
    /// Creates a FullSubNet+ model in ONNX inference mode.
    /// </summary>
    public FullSubNetPlus(NeuralNetworkArchitecture<T> architecture, string modelPath, FullSubNetPlusOptions? options = null)
        : base(architecture, new FullSubNetPlusLoss<T>((options ?? new FullSubNetPlusOptions()).TrainingBandGroups), PublishedGradientNorm)
    {
        _options = options ?? new FullSubNetPlusOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, _options.FftSize);
        _options.ModelPath = modelPath;
        _enhancement = new SpectrumEnhancement<T>(_options.FftSize, _options.HopLength, int.MaxValue, 1, phase: false, plain: true);
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a FullSubNet+ model in native training mode.
    /// </summary>
    public FullSubNetPlus(NeuralNetworkArchitecture<T> architecture, FullSubNetPlusOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new FullSubNetPlusLoss<T>((options ?? new FullSubNetPlusOptions()).TrainingBandGroups), PublishedGradientNorm)
    {
        _options = options ?? new FullSubNetPlusOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                { InitialLearningRate = _options.LearningRate, WeightDecay = _options.WeightDecay });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, _options.FftSize);
        _enhancement = new SpectrumEnhancement<T>(_options.FftSize, _options.HopLength, int.MaxValue, 1, phase: false, plain: true);
        InitializeLayers();
    }

    /// <summary>
    /// Downloads and creates a FullSubNet+ model asynchronously.
    /// </summary>
    internal static async Task<FullSubNetPlus<T>> CreateAsync(
        FullSubNetPlusOptions? options = null,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new FullSubNetPlusOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("fullsubnetplus", "fullsubnet_plus_16k.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new FullSubNetPlus<T>(arch, mp, options);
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

    /// <summary>
    /// Enhances audio using a reference noise sample for spectral subtraction before neural enhancement.
    /// The reference audio is used to estimate the noise spectrum, which is then subtracted from the
    /// input STFT before applying the neural mask.
    /// </summary>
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
            Layers.AddRange(LayerHelper<T>.CreateFullSubNetPlusLayers(
                _options.NumFreqBins, _options.FullBandHiddenSize, _options.FullBandLayers,
                _options.UseChannelAttention ? _options.AttentionKernelSizes : [], _options.UseComplexSpectrogram, _options.NumNeighborSubBands,
                _options.SubBandHiddenSize, _options.SubBandLayers, _options.LookAheadFrames, _options.TrainingBandGroups));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null)
            return OnnxEncoder.Run(input);
        var mask = base.PredictCore(input);
        return IsMaskOf(mask, input) ? Masked(input, mask) : mask;
    }

    /// <inheritdoc />
    /// <remarks>The masks themselves, followed by the noisy spectrogram: the published loss compares masks.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        var mask = base.ForwardForTraining(input);
        if (!IsMaskOf(mask, input)) return mask;
        var noisy = mask.Shape[2] < input.Shape[2] ? FullSubNetNetworkLayer<T>.Bands(input, _options.TrainingBandGroups) : input;
        return Engine.TensorConcatenate(new[] { mask, noisy }, 1);
    }

    // Layers of the caller's own may return something else.
    private bool IsMaskOf(Tensor<T> output, Tensor<T> input)
        => Layers.Count == 1 && Layers[0] is FullSubNetNetworkLayer<T> && output.Rank == 4 && input.Rank == 4;

    /// <summary>The spectrogram times the complex mask, once that is no longer compressed.</summary>
    private Tensor<T> Masked(Tensor<T> noisy, Tensor<T> mask)
    {
        var limit = NumOps.FromDouble(FullSubNetPlusLoss<T>.Limit);
        mask = Engine.TensorClamp(mask, NumOps.FromDouble(-MaskLimit), NumOps.FromDouble(MaskLimit));
        mask = Engine.TensorMultiplyScalar(Engine.TensorLog(Engine.TensorDivide(
            Engine.TensorAddScalar(mask, limit), Engine.TensorAddScalar(Engine.TensorNegate(mask), limit))), limit);
        var half = noisy.Shape.ToArray();
        half[1] = 1;
        Tensor<T> Part(Tensor<T> of, int part) => Engine.TensorSlice(of, new[] { 0, part, 0, 0 }, half);
        Tensor<T> xr = Part(noisy, 0), xi = Part(noisy, 1), mr = Part(mask, 0), mi = Part(mask, 1);
        return Engine.TensorConcatenate(new[]
        {
            Engine.TensorSubtract(Engine.TensorMultiply(mr, xr), Engine.TensorMultiply(mi, xi)),
            Engine.TensorAdd(Engine.TensorMultiply(mi, xr), Engine.TensorMultiply(mr, xi)),
        }, 1);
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
            Name = _useNativeMode ? "FullSubNet+-Native" : "FullSubNet+-ONNX",
            Description = "FullSubNet+ Channel Attention Speech Enhancement (Chen et al., ICASSP 2022)",
            FeatureCount = _options.NumFreqBins,
            Complexity = _options.FullBandLayers + _options.SubBandLayers
        };
        m.AdditionalInfo["Architecture"] = "FullSubNet+";
        m.AdditionalInfo["FullBandHidden"] = _options.FullBandHiddenSize.ToString();
        m.AdditionalInfo["SubBandHidden"] = _options.SubBandHiddenSize.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(FullSubNetPlus<T>)); }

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
