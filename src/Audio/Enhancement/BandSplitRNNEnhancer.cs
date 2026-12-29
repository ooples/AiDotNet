using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Audio.SourceSeparation;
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
/// Band-Split RNN speech enhancement model (Yu et al., 2023).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Band-split RNN splits the complex spectrogram of noisy speech into bands of frequencies and runs residual bidirectional LSTMs
/// in turn over the frames of each band and over the bands of each frame. The clean speech is the spectrogram times a complex
/// mask plus a second spectrogram the network writes, which repairs what a mask alone distorts. This is the paper's offline
/// model without a target speaker, trained with its multi-resolution loss.
/// </para>
/// <para>
/// <b>For Beginners:</b> Imagine multiple specialized listeners, each focused on a different
/// pitch range (bass, midrange, treble). Each cleans up their range independently, then
/// they combine results. This divide-and-conquer approach works well because different
/// types of noise affect different frequency ranges differently.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 257, outputSize: 257);
/// var model = new BandSplitRNNEnhancer&lt;float&gt;(arch, "bsrnn_enhancer.onnx");
/// var clean = model.Enhance(noisyAudio);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Enhancement)]
[ModelTask(ModelTask.SourceSeparation)]
[ModelTask(ModelTask.Denoising)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The waveform becomes a spectrogram before the network runs, so Layers[0] never sees the raw samples.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width)]
[ResearchPaper("High Fidelity Speech Enhancement with Band-split RNN", "https://arxiv.org/abs/2212.00406", Year = 2023, Authors = "Jianwei Yu, Hangting Chen, Yi Luo, Rongzhi Gu, Chao Weng")]
[ResearchPaper("Music Source Separation with Band-Split RNN", "https://arxiv.org/abs/2209.15174", Year = 2023, Authors = "Yi Luo, Jianwei Yu")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3,
                Schedule = LearningRateSchedulerType.Step, ScheduleStepMode = SchedulerStepMode.StepPerBatch,
                StepSize = 20000, DecayRate = 0.98,
                Source = "Yu et al. 2023, Sec. 4.3: Adam with an initial learning rate of 1e-3, decayed by 0.98 every 20k updates.")]
public partial class BandSplitRNNEnhancer<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    /// <inheritdoc />
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    /// <remarks>The last axis holds frames.</remarks>
    protected override int OutputFeatureWidth => 0;

    #region Fields

    private readonly BandSplitRNNEnhancerOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly SpectrogramSeparation<T> _separation;
    // Mean magnitude of the noise at every frequency.
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Tensor<T>? _noiseProfile;
    private bool _useNativeMode;
    private readonly StreamingEnhancer<T> _streaming;
    private bool _disposed;

    #endregion

    #region Constructors

    public BandSplitRNNEnhancer(NeuralNetworkArchitecture<T> architecture, string modelPath, BandSplitRNNEnhancerOptions? options = null)
        : base(architecture, CreateLoss(options ?? new BandSplitRNNEnhancerOptions()))
    {
        _options = options is null ? new BandSplitRNNEnhancerOptions() : new BandSplitRNNEnhancerOptions(options);
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, NextPowerOfTwo(_options.FFTSize));
        _options.ModelPath = modelPath;
        _separation = CreateSeparation();
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public BandSplitRNNEnhancer(NeuralNetworkArchitecture<T> architecture, BandSplitRNNEnhancerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, CreateLoss(options ?? new BandSplitRNNEnhancerOptions()))
    {
        _options = options is null ? new BandSplitRNNEnhancerOptions() : new BandSplitRNNEnhancerOptions(options);
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, NextPowerOfTwo(_options.FFTSize));
        _separation = CreateSeparation();
        InitializeLayers();
    }

    internal static async Task<BandSplitRNNEnhancer<T>> CreateAsync(BandSplitRNNEnhancerOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new BandSplitRNNEnhancerOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("bsrnn_enhancer", $"bsrnn_enhancer_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new BandSplitRNNEnhancer<T>(arch, mp, options);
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
        var result = _separation.Separate(noisyAudio).GetSource(Speech);
        if (EnhancementStrength < 1.0)
        {
            result = Engine.TensorAdd(Engine.TensorMultiplyScalar(result, NumOps.FromDouble(EnhancementStrength)),
                Engine.TensorMultiplyScalar(noisyAudio, NumOps.FromDouble(1.0 - EnhancementStrength)));
        }

        return result;
    }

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
        _noiseProfile = Engine.ReduceMean(Magnitude(_separation.Spectrogram(noiseOnlyAudio)), new[] { 0, 1, 3 }, keepDims: false);
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateBandSplitRNNLayers(
            audioChannels: 1, bandWidths: new[] { Bands() }, channels: _options.FusionDim, depth: _options.NumRnnLayers,
            bandUnits: _options.BandRnnHiddenSize, frameUnits: _options.BandRnnHiddenSize, maskHidden: _options.MaskHiddenDim,
            residual: true));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        // The native enhancer is the sequential Layers graph. Use the
        // canonical executor for deterministic evaluation, streaming weight
        // lifetimes, and per-layer inference scratch recycling.
        return base.PredictCore(input);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => _separation.Spectrogram(rawAudio);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> enhancedMagnitude) => enhancedMagnitude;

    private const string Speech = "speech";

    private Tensor<T> Run(Tensor<T> spectrogram)
    {
        if (_noiseProfile is not null) spectrogram = SubtractNoise(spectrogram, _noiseProfile);
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(spectrogram) : Predict(spectrogram);
    }

    /// <summary>Takes half of the noise's mean magnitude from every frequency and keeps the phase.</summary>
    private Tensor<T> SubtractNoise(Tensor<T> spectrogram, Tensor<T> noise)
    {
        var shape = spectrogram.Shape.ToArray();
        var magnitude = Magnitude(spectrogram);
        var floor = Engine.TensorBroadcastTo(Engine.TensorMultiplyScalar(Engine.Reshape(noise, new[] { 1, 1, shape[2], 1 }), NumOps.FromDouble(0.5)),
            magnitude.Shape.ToArray());
        var left = Engine.ReLU(Engine.TensorSubtract(magnitude, floor));
        return Engine.TensorMultiply(spectrogram, Engine.TensorBroadcastTo(Engine.TensorDivide(left, magnitude), shape));
    }

    /// <summary>The magnitudes <c>[1, 1, F, T]</c> of a complex spectrogram <c>[1, 2, F, T]</c>, never zero.</summary>
    private Tensor<T> Magnitude(Tensor<T> spectrogram)
        => Engine.TensorSqrt(Engine.TensorAddScalar(Engine.ReduceSum(Engine.TensorSquare(spectrogram), new[] { 1 }, keepDims: true), NumOps.FromDouble(1e-16)));

    private SpectrogramSeparation<T> CreateSeparation()
    {
        var stft = new ShortTimeFourierTransform<T>(nFft: NextPowerOfTwo(_options.FFTSize), hopLength: _options.HopLength, windowLength: _options.FFTSize);
        return new SpectrogramSeparation<T>(stft, _options.HopLength, Run, new[] { Speech }, 1, 1, _options.SampleRate,
            _options.SegmentSeconds, _options.SegmentOverlap, scale: 1, fade: false, evenFrames: false);
    }

    private static BandSplitRNNEnhancerLoss<T> CreateLoss(BandSplitRNNEnhancerOptions options)
        => new(NextPowerOfTwo(options.FFTSize), options.HopLength, options.FFTSize, options.SampleRate);

    private int[] Bands()
    {
        var widths = _options.ResolvedBandWidths;
        if (widths.Sum() != _options.NumFreqBins)
            throw new ArgumentException($"The bands hold {widths.Sum()} frequencies, but a spectrogram has {_options.NumFreqBins}. Set BandWidths to match FFTSize.");
        return widths;
    }

    private static int NextPowerOfTwo(int v)
    {
        v--;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        return v + 1;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "BandSplitRNN-Enhancer-Native" : "BandSplitRNN-Enhancer-ONNX",
            Description = $"Band-Split RNN {_options.Variant} enhancement (Yu et al., 2023)",
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["NumBands"] = _options.ResolvedBandWidths.Length.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(BandSplitRNNEnhancer<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
