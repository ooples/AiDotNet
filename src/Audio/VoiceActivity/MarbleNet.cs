using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.VoiceActivity;

/// <summary>
/// MarbleNet lightweight 1D separable convolutional VAD model (NVIDIA NeMo).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MarbleNet (Jia et al., 2021, NVIDIA NeMo) is a lightweight 1D time-channel separable
/// convolutional model for voice activity detection. It uses depth-wise separable convolutions
/// with sub-word modeling to achieve state-of-the-art accuracy while being fast enough for
/// real-time streaming on edge devices.
/// </para>
/// <para>
/// <b>For Beginners:</b> MarbleNet is NVIDIA's efficient voice activity detector. It uses a
/// special neural network layer (separable convolutions) that makes it very fast while still
/// being accurate. Think of it as a "speech or not?" classifier that can run in real-time
/// even on a phone or small device.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 64, outputSize: 1);
/// var model = new MarbleNet&lt;float&gt;(arch, "marblenet.onnx");
/// bool isSpeech = model.DetectSpeech(audioFrame);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The waveform becomes [batch, features, frames] before the network runs, so Layers[0] never sees the raw samples.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time)]
[ResearchPaper("MarbleNet: Deep 1D Time-Channel Separable Convolutional Neural Network for Voice Activity Detection", "https://arxiv.org/abs/2010.13886", Year = 2021, Authors = "Fei Jia, Somshubra Majumdar, Boris Ginsburg")]
[PaperOptimizer(OptimizerKind.SgdMomentum, Momentum = 0.9, WeightDecay = 0.001,
                LearningRate = 0.01, MinLearningRate = 0.001,
                Schedule = LearningRateSchedulerType.TriStage, WarmupFraction = 0.05,
                HoldFraction = 0.45, DecayRate = 2.0, ReferenceBatchSize = 64,
                Source = "Jia et al. 2021, Sec. 3: SGD with momentum 0.9 and weight decay 0.001, the Warmup-Hold-Decay schedule with a 5% warm-up ratio, a 45% hold ratio and a 2nd-order polynomial decay over the remaining 50%, maximum learning rate 0.01 and minimum 0.001, batch size 64.")]
public partial class MarbleNet<T> : AudioNeuralNetworkBase<T>, IVoiceActivityDetector<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Measured from the output construction: <c>PredictCore</c> folds the whole <c>Layers</c> chain and
    /// <c>PostprocessOutput</c> is the identity, so the width is the final layer's output dimension.
    /// <c>LayerHelper.CreateDefaultMarbleNetLayers</c> ends its epilogue with
    /// <c>new FullyConnectedLayer&lt;T&gt;(1, identity)</c>, commented "reduce to binary
    /// classification". VAD emits ONE speech score per frame, so the width is a structural 1 - not
    /// <c>NumMels</c> (the input width) and not <c>InitialFilters</c> (an interior channel count).
    /// </remarks>
    protected override int OutputFeatureWidth => 2;

    #region Fields

    private readonly MarbleNetOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _speechFrameCount;
    private int _silenceFrameCount;

    /// <summary>The paper classifies segments of 0.63 s, so a frame is judged with the audio around it.</summary>
    private const double SegmentSeconds = 0.63;

    private Tensor<T>? _streamed;

    #endregion

    #region IVoiceActivityDetector Properties

    /// <inheritdoc />
    public int FrameSize => _options.SampleRate * _options.FrameDurationMs / 1000;

    /// <inheritdoc />
    public double Threshold { get; set; }

    /// <inheritdoc />
    public int MinSpeechDurationMs { get; set; }

    /// <inheritdoc />
    public int MinSilenceDurationMs { get; set; }

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a MarbleNet model in ONNX inference mode.
    /// </summary>
    public MarbleNet(NeuralNetworkArchitecture<T> architecture, string modelPath, MarbleNetOptions? options = null)
        : base(architecture, new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new MarbleNetOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        Threshold = _options.Threshold;
        MinSpeechDurationMs = _options.MinSpeechDurationMs;
        MinSilenceDurationMs = _options.MinSilenceDurationMs;
        InitializeLayers();
    }

    /// <summary>
    /// Creates a MarbleNet model in native training mode.
    /// </summary>
    public MarbleNet(NeuralNetworkArchitecture<T> architecture, MarbleNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new MarbleNetOptions();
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
        base.SampleRate = _options.SampleRate;
        Threshold = _options.Threshold;
        MinSpeechDurationMs = _options.MinSpeechDurationMs;
        MinSilenceDurationMs = _options.MinSilenceDurationMs;
        InitializeLayers();
    }

    internal static async Task<MarbleNet<T>> CreateAsync(MarbleNetOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new MarbleNetOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("marblenet", "marblenet.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumMels, outputSize: 1);
        return new MarbleNet<T>(arch, mp, options);
    }

    #endregion

    #region IVoiceActivityDetector

    /// <inheritdoc />
    public bool DetectSpeech(Tensor<T> audioFrame)
    {
        ThrowIfDisposed();
        var prob = GetSpeechProbability(audioFrame);
        return NumOps.ToDouble(prob) >= Threshold;
    }

    /// <inheritdoc />
    public T GetSpeechProbability(Tensor<T> audioFrame)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audioFrame);
        Tensor<T> output = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);
        if (output.Length != 2)
            throw new InvalidOperationException($"MarbleNet returns background and speech logits, but got {output.Length} values.");
        var logits = AudioEngineOps.Flatten(Engine, output);
        return NumOps.FromDouble(1.0 / (1.0 + Math.Exp(NumOps.ToDouble(logits[0]) - NumOps.ToDouble(logits[1]))));
    }

    /// <inheritdoc />
    public IReadOnlyList<(int StartSample, int EndSample)> DetectSpeechSegments(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var segments = new List<(int, int)>();
        if (audio.Length < FrameSize) return segments;
        int minSpeechFrames = Math.Max(1, MinSpeechDurationMs * SampleRate / (1000 * FrameSize));
        int minSilenceFrames = Math.Max(1, MinSilenceDurationMs * SampleRate / (1000 * FrameSize));

        int? segmentStart = null;
        int speechCount = 0, silenceCount = 0;
        bool inSpeech = false;

        var probabilities = Tensor<T>.FromVector(new Vector<T>(GetFrameProbabilities(audio))).Cast<double>().ToArray();
        for (int i = 0; i + FrameSize <= audio.Length; i += FrameSize)
        {
            bool isSpeech = probabilities[i / FrameSize] >= Threshold;

            if (isSpeech)
            {
                speechCount++; silenceCount = 0;
                if (!inSpeech && speechCount >= minSpeechFrames)
                {
                    inSpeech = true;
                    segmentStart = i - (speechCount - 1) * FrameSize;
                }
            }
            else
            {
                silenceCount++; speechCount = 0;
                if (inSpeech && silenceCount >= minSilenceFrames)
                {
                    inSpeech = false;
                    if (segmentStart.HasValue) { segments.Add((segmentStart.Value, i - (silenceCount - 1) * FrameSize)); segmentStart = null; }
                }
            }
        }
        if (inSpeech && segmentStart.HasValue) segments.Add((segmentStart.Value, audio.Length));
        return segments;
    }

    /// <inheritdoc />
    public T[] GetFrameProbabilities(Tensor<T> audio)
    {
        ThrowIfDisposed();
        int numFrames = audio.Length / FrameSize;
        var probs = new T[numFrames];
        ResetVadState();
        int segment = SegmentSamples;
        var padded = Engine.TensorConstantPad(AudioEngineOps.Flatten(Engine, audio), new[] { segment / 2, segment }, NumOps.Zero);
        for (int i = 0; i < numFrames; i++)
        {
            probs[i] = GetSpeechProbability(VadEngineOps.Frame(padded, (i * FrameSize) + (FrameSize / 2), segment));
        }
        return probs;
    }

    /// <inheritdoc />
    public (bool IsSpeech, T Probability) ProcessChunk(Tensor<T> audioChunk)
    {
        ThrowIfDisposed();
        var chunk = AudioEngineOps.Flatten(Engine, audioChunk);
        var heard = _streamed is null ? chunk : Engine.TensorConcatenate(new[] { _streamed, chunk }, 0);
        int keep = Math.Min(heard.Length, Math.Max(SegmentSamples, chunk.Length));
        _streamed = Engine.TensorSlice(heard, new[] { heard.Length - keep }, new[] { keep });
        var prob = GetSpeechProbability(_streamed);
        bool isSpeech = NumOps.ToDouble(prob) >= Threshold;
        if (isSpeech) { _speechFrameCount++; _silenceFrameCount = 0; }
        else { _silenceFrameCount++; _speechFrameCount = 0; }
        return (isSpeech, prob);
    }

    /// <inheritdoc />
    void IVoiceActivityDetector<T>.ResetState() => ResetVadState();

    private void ResetVadState()
    {
        _speechFrameCount = 0;
        _silenceFrameCount = 0;
        _streamed = null;
    }

    private int SegmentSamples => (int)(SegmentSeconds * SampleRate);

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateMarbleNetLayers(
            numMels: _options.NumMels, initialFilters: _options.InitialFilters,
            numBlocks: _options.NumBlocks, subBlocksPerBlock: _options.SubBlocksPerBlock,
            kernelSize: _options.KernelSize,
            dropoutRate: _options.DropoutRate));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        var c = input; foreach (var l in Layers) c = l.Forward(c); return c;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <inheritdoc />
    /// <summary>marblenet_3x2x64.yaml's MFCCs of 25 ms windows, as <c>[1, NumMels, time]</c>.</summary>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        var extractor = new Features.MfccExtractor<T>(new Features.MfccOptions
        {
            SampleRate = _options.SampleRate,
            NumMels = _options.NumMels,
            NumCoefficients = _options.NumMels,
            IncludeEnergy = false,
            FftSize = _options.FftSize,
            WindowLength = Math.Min(_options.FftSize, _options.SampleRate / 40),
            HopLength = _options.HopLength
        });
        var mfcc = Engine.TensorTranspose(extractor.Extract(AudioEngineOps.Flatten(Engine, rawAudio)));
        return Engine.Reshape(mfcc, new[] { 1, mfcc.Shape[0], mfcc.Shape[1] });
    }

    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "MarbleNet-Native" : "MarbleNet-ONNX",
            Description = "MarbleNet separable convolutional VAD (Jia et al., 2021, NVIDIA NeMo)",
            Complexity = _options.NumBlocks * _options.SubBlocksPerBlock
        };
        m.AdditionalInfo["NumBlocks"] = _options.NumBlocks.ToString();
        m.AdditionalInfo["InitialFilters"] = _options.InitialFilters.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(MarbleNet<T>)); }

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
