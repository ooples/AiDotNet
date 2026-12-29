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
/// TF-GridNet (Time-Frequency GridNet) for speech enhancement and separation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TF-GridNet (Wang et al., ICASSP 2023) applies alternating attention along the time and frequency
/// axes in a grid pattern, achieving 23.4 dB SI-SNRi on WSJ0-2mix and PESQ 3.41 on DNS Challenge.
/// </para>
/// <para>
/// <b>Architecture:</b>
/// <list type="number">
/// <item><b>Input embedding</b>: a convolution turns the real and imaginary parts of the spectrogram into a vector per time-frequency unit</item>
/// <item><b>Intra-frame</b>: a bidirectional LSTM over the frequencies of every frame</item>
/// <item><b>Sub-band</b>: a bidirectional LSTM over the frames of every frequency</item>
/// <item><b>Cross-frame</b>: self-attention between whole frames</item>
/// <item><b>Output</b>: a transposed convolution writes the real and imaginary parts of every source</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> TF-GridNet cleans audio by processing a time-frequency grid in two
/// alternating directions: across frequencies (understanding harmonic structure) and across
/// time (tracking how sounds evolve). This grid approach captures both local and global patterns.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 257, outputSize: 257);
/// var model = new TFGridNet&lt;float&gt;(arch, "tfgridnet_16k.onnx");
/// var clean = model.Enhance(noisyAudio);
/// </code>
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "TF-GridNet: Making Time-Frequency Domain Models Great Again" (Wang et al., ICASSP 2023)</item>
/// <item>Repository: https://github.com/espnet/espnet</item>
/// </list>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Enhancement)]
[ModelTask(ModelTask.SourceSeparation)]
[ModelTask(ModelTask.Denoising)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The waveform becomes a spectrogram before the network runs, so Layers[0] never sees the raw samples.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width)]
[ResearchPaper("TF-GridNet: Making Time-Frequency Domain Models Great Again for Monaural Speaker Separation", "https://arxiv.org/abs/2209.03952", Year = 2023, Authors = "Zhong-Qiu Wang, Samuele Cornell, Shukjae Choi, Younglo Lee, Byeong-Yeol Kim, Shinji Watanabe")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, WeightDecay = 0, MaxGradientNorm = 1,
                Source = "Wang et al. 2023, Sec. 3: Adam starting at 1e-3, with the L2 norm of the gradients clipped to 1. Without weight decay AdamW is Adam.")]
public partial class TFGridNet<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    /// <inheritdoc />
    /// <remarks>The options set the number of frequencies.</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    protected override int OutputFeatureWidth => 0;

    private const double PublishedGradientNorm = 1;

    #region Fields

    private readonly TFGridNetOptions _options;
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
    /// Creates a TF-GridNet model in ONNX inference mode.
    /// </summary>
    public TFGridNet(NeuralNetworkArchitecture<T> architecture, string modelPath, TFGridNetOptions? options = null)
        : base(architecture, CreateLoss(options ?? new TFGridNetOptions()), PublishedGradientNorm)
    {
        _options = options ?? new TFGridNetOptions();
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
    /// Creates a TF-GridNet model in native training mode.
    /// </summary>
    public TFGridNet(NeuralNetworkArchitecture<T> architecture, TFGridNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, CreateLoss(options ?? new TFGridNetOptions()), PublishedGradientNorm)
    {
        _options = options ?? new TFGridNetOptions();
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

    private static SourceRatioLoss<T> CreateLoss(TFGridNetOptions options) => new(options.FftSize, options.HopLength, options.NumSources);

    /// <summary>
    /// Downloads and creates a TF-GridNet model asynchronously.
    /// </summary>
    internal static async Task<TFGridNet<T>> CreateAsync(
        TFGridNetOptions? options = null,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new TFGridNetOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("tfgridnet", "tfgridnet_16k.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumFreqBins, outputSize: options.NumFreqBins);
        return new TFGridNet<T>(arch, mp, options);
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
    {
        var sources = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(spectrogram) : Predict(spectrogram);
        return sources.Rank == 4 && sources.Shape[1] > 2
            ? Engine.TensorSlice(sources, new[] { 0, 0, 0, 0 }, new[] { sources.Shape[0], 2, sources.Shape[2], sources.Shape[3] })
            : sources;
    }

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
            Layers.AddRange(LayerHelper<T>.CreateTFGridNetLayers(
                _options.NumFreqBins, _options.NumSources, _options.EmbeddingDim, _options.NumBlocks, _options.IntraFrameHiddenSize,
                _options.InterFrameHiddenSize, _options.NumAttentionHeads, _options.AttentionDim, _options.WindowSize, _options.WindowStride));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);

        return Leveled(input, x =>
        {
            foreach (var layer in Layers) x = layer.Forward(x);
            return x;
        });
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Leveled(input, base.ForwardForTraining);

    /// <summary>
    /// Runs the network on recordings of unit variance and gives the result the level of each recording again (Wang et al. 2023,
    /// Sec. 2.1), so that louder in is louder out and silence stays silent. The level is a constant for the gradients.
    /// </summary>
    private Tensor<T> Leveled(Tensor<T> input, Func<Tensor<T>, Tensor<T>> run)
    {
        if (input.Length == 0) return run(input);
        int rows = input.Rank > 3 ? input.Shape[0] : 1;
        Tensor<T> Wide(Tensor<T> level, Tensor<T> like)
            => Engine.TensorBroadcastTo(Engine.Reshape(level, Enumerable.Repeat(1, like.Rank - 1).Prepend(rows).ToArray()), like.Shape.ToArray());

        // Samples of unit variance have real and imaginary parts of this deviation under a Hann window, whose mean square is 3/8.
        var level = Engine.StopGradient(Engine.TensorMultiplyScalar(RootMeanSquares(input, rows), NumOps.FromDouble(4 / Math.Sqrt(3.0 * _options.FftSize))));

        var output = run(Engine.TensorDivide(input, Wide(OneIfZero(level), input)));
        return Engine.TensorMultiply(output, Wide(level, output));
    }

    private Tensor<T> OneIfZero(Tensor<T> x)
        => Engine.TensorAdd(x, Engine.TensorAddScalar(Engine.TensorNegate(Engine.TensorGreaterThan(x, NumOps.Zero)), NumOps.One));

    /// <summary>The root mean square of every row.</summary>
    private Tensor<T> RootMeanSquares(Tensor<T> input, int rows)
    {
        // Divided by the peak first: a sum of squares can pass the largest value of a narrow type long before its root does.
        var flat = Engine.Reshape(input.Contiguous(), new[] { rows, input.Length / rows });
        var peak = Engine.ReduceMax(Engine.TensorAbs(flat), new[] { 1 }, true);
        var unit = Engine.TensorDivide(flat, Engine.TensorBroadcastTo(OneIfZero(peak), flat.Shape.ToArray()));
        return Engine.TensorMultiply(peak, Engine.TensorSqrt(Engine.ReduceMean(Engine.TensorSquare(unit), new[] { 1 }, keepDims: true)));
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
            Name = _useNativeMode ? "TF-GridNet-Native" : "TF-GridNet-ONNX",
            Description = "TF-GridNet Time-Frequency Grid Enhancement (Wang et al., ICASSP 2023)",
            FeatureCount = _options.NumFreqBins,
            Complexity = _options.NumBlocks
        };
        m.AdditionalInfo["Architecture"] = "TF-GridNet";
        m.AdditionalInfo["NumBlocks"] = _options.NumBlocks.ToString();
        m.AdditionalInfo["EmbeddingDim"] = _options.EmbeddingDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(TFGridNet<T>)); }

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
