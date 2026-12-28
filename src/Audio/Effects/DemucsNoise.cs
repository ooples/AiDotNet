using AiDotNet.Audio.Enhancement;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.Effects;

/// <summary>
/// Demucs for Noise - real-time noise suppression using the Demucs architecture (Defossez et al., 2020, Meta).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Demucs for Noise adapts the Demucs U-Net encoder-decoder architecture for real-time speech
/// denoising. Operating in the time domain with skip connections and LSTM bottleneck, it
/// achieves high-quality noise removal at 40ms latency. It was developed at Meta for
/// real-time communication applications.
/// </para>
/// <para>
/// <b>For Beginners:</b> Demucs for Noise works like a music separator, but instead of
/// separating instruments, it separates clean speech from background noise. Feed it a noisy
/// recording and it outputs just the clean speech.
///
/// How it works:
/// 1. Encoder: Progressively compresses audio into a compact representation
/// 2. LSTM bottleneck: Captures temporal patterns in the compressed audio
/// 3. Decoder: Reconstructs clean audio with skip connections from the encoder
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1, outputSize: 0);
/// var model = new DemucsNoise&lt;float&gt;(arch, "demucs_noise.onnx");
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
[PreprocessesInput("The [batch, samples] waveform becomes [batch, 1, samples] before the network runs.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time)]
[ResearchPaper("Real Time Speech Enhancement in the Waveform Domain", "https://doi.org/10.48550/arXiv.2006.12847", Year = 2020, Authors = "Alexandre Défossez, Gabriel Synnaeve, Yossi Adi")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 3e-4, Beta1 = 0.9, Beta2 = 0.999,
                Source = "Defossez et al. 2020, Sec. 4: the Adam optimizer with a step size of 3e-4, a "
                        + "momentum beta1 of 0.9 and a denominator momentum beta2 of 0.999. The paper's "
                        + "word momentum here names the Adam betas, not a separate momentum term.")]
public partial class DemucsNoise<T> : AudioNeuralNetworkBase<T>, IAudioEnhancer<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Measured: <c>PredictCore</c> folds <c>Layers</c> in order and <c>PostprocessOutput</c> is the
    /// identity. <c>CreateDefaultDemucsNoiseLayers</c> ends its decoder with the "output projection
    /// back to 1 channel (mono clean audio)" layer, <c>FullyConnectedLayer&lt;T&gt;(1)</c>, so the
    /// feature axis is 1. <c>_options.HiddenChannels</c> / <c>LSTMHiddenSize</c> size interior blocks
    /// only.
    /// </remarks>
    protected override int OutputFeatureWidth => 0;

    /// <inheritdoc />
    /// <remarks>The options set the number of channels.</remarks>
    protected override bool SizesLayersFromOptions => true;

    #region Fields

    private readonly DemucsNoiseOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private readonly StreamingEnhancer<T> _streaming;
    private bool _disposed;

    #endregion

    #region IAudioEnhancer Properties

    /// <inheritdoc />
    public int NumChannels => _options.NumChannels;

    /// <inheritdoc />
    public double EnhancementStrength { get; set; } = 1.0;

    /// <inheritdoc />
    public int LatencySamples => _streaming.Latency;

    #endregion

    #region Constructors

    /// <summary>Creates a Demucs Noise model in ONNX inference mode.</summary>
    public DemucsNoise(NeuralNetworkArchitecture<T> architecture, string modelPath, DemucsNoiseOptions? options = null)
        : base(architecture, new DemucsNoiseLoss<T>())
    {
        _options = options ?? new DemucsNoiseOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, DemucsNoiseNetworkLayer<T>.ValidLength(1, _options.Depth, _options.KernelSize, _options.Stride, _options.Resample));
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a Demucs Noise model in native training mode.</summary>
    public DemucsNoise(NeuralNetworkArchitecture<T> architecture, DemucsNoiseOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new DemucsNoiseLoss<T>())
    {
        _options = options ?? new DemucsNoiseOptions();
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
        _streaming = new StreamingEnhancer<T>(Enhance, _options.SampleRate, DemucsNoiseNetworkLayer<T>.ValidLength(1, _options.Depth, _options.KernelSize, _options.Stride, _options.Resample));
        InitializeLayers();
    }

    internal static async Task<DemucsNoise<T>> CreateAsync(DemucsNoiseOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new DemucsNoiseOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("demucs_noise", $"demucs_noise_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: 1, outputSize: 0);
        return new DemucsNoise<T>(arch, mp, options);
    }

    #endregion

    #region IAudioEnhancer

    /// <inheritdoc />
    public Tensor<T> Enhance(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var clean = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(audio) : Predict(audio);
        return EnhancementStrength < 1.0
            ? Engine.TensorAdd(Engine.TensorMultiplyScalar(clean, NumOps.FromDouble(EnhancementStrength)),
                Engine.TensorMultiplyScalar(audio, NumOps.FromDouble(1.0 - EnhancementStrength)))
            : clean;
    }

    /// <inheritdoc />
    public Tensor<T> EnhanceWithReference(Tensor<T> audio, Tensor<T> reference)
    {
        // Demucs learns noise characteristics implicitly during training.
        // The reference parameter is not used as the model handles noise internally.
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
        // Demucs uses end-to-end learned noise modeling rather than explicit
        // noise profiles. The model inherently separates noise from signal.
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateDemucsNoiseLayers(
            _options.NumChannels, _options.HiddenChannels, _options.Depth, _options.KernelSize, _options.Stride,
            _options.ChannelGrowth, _options.NumLSTMLayers, _options.Resample));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        return Batched(input, x =>
        {
            foreach (var layer in Layers) x = layer.Forward(x);
            return x;
        });
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Batched(input, base.ForwardForTraining);

    /// <summary>Runs the network on samples in the last axis as <c>[batch, channels, samples]</c>, and returns them as they came.</summary>
    private Tensor<T> Batched(Tensor<T> input, Func<Tensor<T>, Tensor<T>> run)
    {
        if (input.Length == 0 || Layers.Count == 0 || Layers[0] is not DemucsNoiseNetworkLayer<T>) return run(input);
        int samples = input.Shape[input.Rank - 1], rows = input.Length / samples, channels = _options.NumChannels;
        if (rows % channels != 0 || (input.Rank > 2 && input.Shape[input.Rank - 2] != channels))
            throw new ArgumentException($"Expected recordings [batch, {channels}, samples], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        return Engine.Reshape(run(Engine.Reshape(input, new[] { rows / channels, channels, samples })), input.Shape.ToArray());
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
            Name = _useNativeMode ? "DemucsNoise-Native" : "DemucsNoise-ONNX",
            Description = $"Demucs for Noise {_options.Variant} (Defossez et al., 2020, Meta)",
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["Depth"] = _options.Depth.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(DemucsNoise<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
