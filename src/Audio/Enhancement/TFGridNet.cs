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
/// <item><b>Input embedding</b>: Maps complex STFT to per-bin embeddings</item>
/// <item><b>Grid blocks</b>: Each block has intra-frame (frequency) and inter-frame (time) modules</item>
/// <item><b>Intra-frame</b>: LSTM/attention across frequency bins for each time frame</item>
/// <item><b>Inter-frame</b>: LSTM/attention across time frames for each frequency bin</item>
/// <item><b>Output</b>: Reconstructs complex STFT for synthesis</item>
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
[ResearchPaper("TF-GridNet: Making Time-Frequency Domain Models Great Again for Monaural Speaker Separation", "https://arxiv.org/abs/2209.03952", Year = 2023, Authors = "Zhong-Qiu Wang, Samuele Cornell, Shukjae Choi, Younglo Lee, Byeong-Yeol Kim, Shinji Watanabe")]
public partial class TFGridNet<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Measured: <c>PredictCore</c> RMS-normalizes, folds <c>Layers</c>, then rescales by the same
    /// scalar - <c>TensorMultiplyScalar</c> leaves the shape untouched - and <c>PostprocessOutput</c>
    /// is the identity. The last layer of <c>CreateDefaultTFGridNetLayers</c> is
    /// <c>DenseLayer&lt;T&gt;(numFreqBins * 2)</c>, the reconstructed complex STFT (real + imaginary
    /// per bin), wired from <c>_options.NumFreqBins</c>. The helper's local <c>outDim</c> (the clamped
    /// <c>embeddingDim * 4</c> grid width) is computed and then NOT used by that layer.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.NumFreqBins * 2;

    #region Fields

    private readonly TFGridNetOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ShortTimeFourierTransform<T> _stft;
    [Scratch]
    private Tensor<T>? _lastPhase;
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Tensor<T>? _noiseProfile;
    private bool _useNativeMode;
    private bool _disposed;
    private List<T>? _streamingBuffer;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TF-GridNet model in ONNX inference mode.
    /// </summary>
    public TFGridNet(NeuralNetworkArchitecture<T> architecture, string modelPath, TFGridNetOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new TFGridNetOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        int nFft = NextPowerOfTwo(_options.FftSize);
        _stft = new ShortTimeFourierTransform<T>(nFft: nFft, hopLength: _options.HopLength,
            windowLength: _options.FftSize <= nFft ? _options.FftSize : null);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a TF-GridNet model in native training mode.
    /// </summary>
    public TFGridNet(NeuralNetworkArchitecture<T> architecture, TFGridNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new TFGridNetOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });
        base.SampleRate = _options.SampleRate;
        int nFft = NextPowerOfTwo(_options.FftSize);
        _stft = new ShortTimeFourierTransform<T>(nFft: nFft, hopLength: _options.HopLength,
            windowLength: _options.FftSize <= nFft ? _options.FftSize : null);
        InitializeLayers();
    }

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
    public int LatencySamples => _options.FftSize;

    #endregion

    #region IAudioEnhancer Methods

    /// <inheritdoc />
    public Tensor<T> Enhance(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var stft = ComputeSTFT(audio);

        // Apply spectral subtraction if noise profile is available (per-bin comparison)
        if (_noiseProfile is not null)
            stft = AudioEngineOps.SubtractNoiseClampPrefix(Engine, stft, _noiseProfile);

        Tensor<T> output;
        if (IsOnnxMode && OnnxEncoder is not null)
            output = OnnxEncoder.Run(stft);
        else
            output = Predict(stft);

        // Apply enhancement strength blending
        var result = ComputeISTFT(output, audio.Length);
        double strength = EnhancementStrength;
        if (strength < 1.0)
        {
            T s = NumOps.FromDouble(strength);
            T inv = NumOps.FromDouble(1.0 - strength);
            result = AudioEngineOps.BlendPrefix(Engine, result, audio, s, inv);
        }

        return result;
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
        _stft.MagnitudeAndPhase(noiseOnlyAudio, out var magnitude, out _);
        _noiseProfile = magnitude;
    }

    #endregion

    #region NeuralNetworkBase Implementation

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
            Layers.AddRange(Architecture.Layers);
        else
            Layers.AddRange(LayerHelper<T>.CreateDefaultTFGridNetLayers(
                numFreqBins: _options.NumFreqBins,
                hiddenDim: _options.HiddenDim,
                embeddingDim: _options.EmbeddingDim,
                numBlocks: _options.NumBlocks,
                numAttentionHeads: _options.NumAttentionHeads,
                dropoutRate: _options.DropoutRate));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);

        // Utterance-level scale normalization (Wang et al. 2023, "TF-GridNet"). The grid stack is
        // LayerNorm-heavy and therefore scale-INVARIANT: without re-applying the input's overall
        // magnitude the model erases it and returns an identical result for a quiet signal and the
        // same signal 10x louder (ScaledInput_ShouldChangeOutput). Normalize the input by its RMS so
        // the stack sees a stable scale, run the layers, then multiply the output by that same scale —
        // making the enhancement front-end scale-EQUIVARIANT (louder in -> louder out), which a
        // separation/enhancement model must be. TensorMultiplyScalar is a tape op, so the scale
        // in/out threads gradients through for training; the RMS itself is a detached constant
        // derived from the (supervision-free) input, so it does not disturb the backward graph.
        double rms = ComputeRms(input);

        // Silent/zero input: skip scaling to avoid div-by-zero; the stack still runs deterministically.
        if (rms <= 1e-12)
        {
            var c0 = input;
            foreach (var l in Layers) c0 = l.Forward(c0);
            return c0;
        }

        T scale = NumOps.FromDouble(rms);
        T invScale = NumOps.FromDouble(1.0 / rms);
        var c = Engine.TensorMultiplyScalar(input, invScale);
        foreach (var l in Layers) c = l.Forward(c);
        return Engine.TensorMultiplyScalar(c, scale);
    }

    /// <summary>
    /// Mirrors <see cref="PredictCore"/>'s utterance-level RMS scale normalization on the TRAINING
    /// forward path so training and inference see the same preprocessing. Without this, TrainWithTape
    /// walks the (LayerNorm-heavy, scale-invariant) grid stack on the raw tensor while inference feeds
    /// it an RMS-normalized tensor — a train/serve skew. Delegates the actual layer walk to
    /// <c>base.ForwardForTraining</c> so the base's dropout seed-wiring is preserved; the RMS scale is
    /// applied via tape ops (<see cref="Engine"/>.TensorMultiplyScalar), so it threads gradients, while
    /// the RMS value itself is a detached constant derived from the (supervision-free) input.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input.Length == 0) return base.ForwardForTraining(input);
        // The same RMS as ComputeRms, as a detached [1] tensor on the engine, so a compiled training step traces it. A
        // silent input scales by 1, which is the inference path's unscaled walk.
        int n = input.Length;
        var flat = Engine.Reshape(input.Contiguous(), new[] { n });
        // Divide by the peak before squaring. A sum of squares formed in T overflows a narrow element type (4096 Half
        // values of 8 need 262144, above Half.MaxValue), and no wider accumulation inside the reduction can repair a
        // result tensor of T. With |x| / peak <= 1 every square and their mean lie in [0, 1], so the only value formed
        // at full scale is the final RMS = peak * sqrt(mean), which is no larger than the peak itself.
        var peak = Engine.Reshape(Engine.ReduceMax(Engine.TensorAbs(flat), new[] { 0 }, false), new[] { 1 });
        var nonzero = Engine.TensorGreaterThan(peak, NumOps.Zero);
        // An all-zero input divides by 1; its RMS is then 0 and the scale below falls back to 1.
        var divisor = Engine.TensorAdd(peak,
            Engine.TensorAddScalar(Engine.TensorMultiplyScalar(nonzero, NumOps.FromDouble(-1.0)), NumOps.One));
        var unit = Engine.TensorDivide(flat, Wide(divisor, flat));
        var rms = Engine.TensorMultiply(divisor, Engine.TensorSqrt(
            Engine.Reshape(Engine.ReduceMean(Engine.TensorSquare(unit), new[] { 0 }, false), new[] { 1 })));
        var audible = Engine.TensorGreaterThan(rms, NumOps.FromDouble(1e-12));
        var scale = Engine.StopGradient(Engine.TensorAdd(Engine.TensorMultiply(audible, rms),
            Engine.TensorAddScalar(Engine.TensorMultiplyScalar(audible, NumOps.FromDouble(-1.0)), NumOps.One)));

        var normalized = Engine.TensorDivide(input, Wide(scale, input));
        var output = base.ForwardForTraining(normalized);
        return Engine.TensorMultiply(output, Wide(scale, output));
    }

    private Tensor<T> Wide(Tensor<T> statistic, Tensor<T> like)
        => Engine.TensorBroadcastTo(Engine.Reshape(statistic, Enumerable.Repeat(1, like.Rank).ToArray()), like._shape);

    /// <summary>
    /// Root-mean-square magnitude of the input, used by both the inference (<see cref="PredictCore"/>)
    /// and training (<see cref="ForwardForTraining"/>) paths for the shared utterance-level scale
    /// normalization. Kept in one place so a future threshold/formula tweak can't drift between the two
    /// paths and silently reintroduce train/serve skew.
    /// </summary>
    private double ComputeRms(Tensor<T> input)
    {
        int n = input.Length;
        if (n == 0) return 0.0;
        // Summed in double: a Half spectrogram's sum of squares passes 65504 long before its RMS does.
        double sumSq = TensorReductionHelper.SumOfSquaresAsDouble(Engine, input);
        return Math.Sqrt(sumSq / n);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => ComputeSTFT(rawAudio);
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
        m.AdditionalInfo["HiddenDim"] = _options.HiddenDim.ToString();
        m.AdditionalInfo["NumBlocks"] = _options.NumBlocks.ToString();
        m.AdditionalInfo["EmbeddingDim"] = _options.EmbeddingDim.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    private Tensor<T> ComputeSTFT(Tensor<T> audio)
    {
        _stft.MagnitudeAndPhase(audio, out var magnitude, out var phase);
        _lastPhase = phase;
        return magnitude;
    }

    private Tensor<T> ComputeISTFT(Tensor<T> magnitude, int originalLength)
    {
        if (_lastPhase is null)
            throw new InvalidOperationException("Phase not available. Call ComputeSTFT first.");
        return _stft.InverseFromMagnitudeAndPhase(magnitude, _lastPhase, originalLength);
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
