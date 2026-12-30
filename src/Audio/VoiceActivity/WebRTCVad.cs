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
/// WebRTC's voice activity detector: six frequency bands, two Gaussians each for noise and for speech, and a likelihood ratio test.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The detector works without training, and its decisions are those of the original C code. It takes frames of 10, 20 or 30 ms at 8,
/// 16, 32 or 48 kHz, with samples from -1 to 1. It adapts to the background while it listens, so frames go in order and
/// every call moves it on by a frame; <c>ResetState</c> starts it anew. It decides and does not estimate, so
/// its speech probability is 1 or 0.
/// </para>
/// <para>
/// <c>Predict</c> gives the logit of the likelihood ratio test for frames on their own, without memory. <c>Train</c> fits the Gaussians to labeled
/// frames, and the detector starts from the fitted ones after the next reset.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the very fast "is someone talking?" check used in video calls. It looks at tiny pieces of sound and
/// says yes or no.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 480, outputSize: 1);
/// var model = new WebRTCVad&lt;float&gt;(arch);
/// var segments = model.DetectSpeechSegments(audio);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Low)]
[PreprocessesInput("Every frame of samples becomes its six band energies before the likelihood ratio test runs.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Features)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("WebRTC Voice Activity Detector", "https://webrtc.googlesource.com/src/+/refs/heads/main/common_audio/vad/")]
public partial class WebRTCVad<T> : AudioNeuralNetworkBase<T>, IVoiceActivityDetector<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// One logit per frame.
    /// </remarks>
    protected override int OutputFeatureWidth => 1;

    #region Fields

    private readonly WebRTCVadOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    // The running fixed-point detector; none until the first frame after a reset.
    private WebRtcVadCore? _detector;
    private int _speechFrameCount;
    private int _silenceFrameCount;

    #endregion

    #region IVoiceActivityDetector Properties

    /// <inheritdoc />
    public int FrameSize => _options.SampleRate * _options.FrameDurationMs / 1000;

    /// <inheritdoc />
    public double Threshold { get => _options.Threshold; set => _options.Threshold = value; }

    /// <inheritdoc />
    public int MinSpeechDurationMs { get => _options.MinSpeechDurationMs; set => _options.MinSpeechDurationMs = value; }

    /// <inheritdoc />
    public int MinSilenceDurationMs { get => _options.MinSilenceDurationMs; set => _options.MinSilenceDurationMs = value; }

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a WebRTC VAD model in ONNX inference mode.
    /// </summary>
    public WebRTCVad(NeuralNetworkArchitecture<T> architecture, string modelPath, WebRTCVadOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new WebRTCVadOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a WebRTC VAD model in native training mode.
    /// </summary>
    public WebRTCVad(NeuralNetworkArchitecture<T> architecture, WebRTCVadOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, architecture?.Layers is { Count: > 0 } ? null : new AiDotNet.LossFunctions.BinaryCrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new WebRTCVadOptions();
        if (architecture?.Layers is not { Count: > 0 })
        {
            if (_options.SampleRate is not (8000 or 16000 or 32000 or 48000))
                throw new ArgumentOutOfRangeException(nameof(options), _options.SampleRate, "WebRTC's detector takes 8, 16, 32 or 48 kHz.");
            if (_options.FrameDurationMs is not (10 or 20 or 30))
                throw new ArgumentOutOfRangeException(nameof(options), _options.FrameDurationMs, "WebRTC's detector takes frames of 10, 20 or 30 ms.");
            if (_options.AggressivenessMode is < 0 or > 3)
                throw new ArgumentOutOfRangeException(nameof(options), _options.AggressivenessMode, "The aggressiveness is 0, 1, 2 or 3.");
        }

        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<WebRTCVad<T>> CreateAsync(WebRTCVadOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new WebRTCVadOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("webrtc_vad", "webrtc_vad.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        int frameSize = options.SampleRate * options.FrameDurationMs / 1000;
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: frameSize, outputSize: 1);
        return new WebRTCVad<T>(arch, mp, options);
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
        if (Network is { } network)
        {
            _detector ??= network.CreateDetector();
            return _detector.Process(Frames(Mono(audioFrame), 1)[0], SampleRate) ? NumOps.One : NumOps.Zero;
        }

        Tensor<T> output = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(audioFrame) : Predict(audioFrame);
        double v = output.Length > 0 ? NumOps.ToDouble(output[0]) : 0;
        double prob = 1.0 / (1.0 + Math.Exp(-v));
        return NumOps.FromDouble(prob);
    }

    /// <inheritdoc />
    public IReadOnlyList<(int StartSample, int EndSample)> DetectSpeechSegments(Tensor<T> audio)
    {
        ThrowIfDisposed();
        audio = Mono(audio);
        return OnItsOwn(() => Segments(audio));
    }

    private IReadOnlyList<(int StartSample, int EndSample)> Segments(Tensor<T> audio)
    {
        var segments = new List<(int, int)>();
        int minSpeechFrames = Math.Max(1, MinSpeechDurationMs * SampleRate / (1000 * FrameSize));
        int minSilenceFrames = Math.Max(1, MinSilenceDurationMs * SampleRate / (1000 * FrameSize));

        int? segmentStart = null;
        int speechCount = 0, silenceCount = 0;
        bool inSpeech = false;

        for (int i = 0; i + FrameSize <= audio.Length; i += FrameSize)
        {
            var frame = VadEngineOps.Frame(audio, i, FrameSize);
            bool isSpeech = DetectSpeech(frame);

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
        audio = Mono(audio);
        return OnItsOwn(() => Enumerable.Range(0, audio.Length / FrameSize)
            .Select(i => GetSpeechProbability(VadEngineOps.Frame(audio, i * FrameSize, FrameSize))).ToArray());
    }

    // A whole recording is read by a detector of its own: the one of a running stream carries on afterwards.
    private TResult OnItsOwn<TResult>(Func<TResult> read)
    {
        var running = _detector;
        _detector = null;
        try
        {
            return read();
        }
        finally
        {
            _detector = running;
        }
    }

    // The mean of the channels of [channels, samples].
    private Tensor<T> Mono(Tensor<T> audio)
        => Network is not null && audio is { Rank: 2 } && audio.Shape[0] > 1 ? Engine.ReduceMean(audio, new[] { 0 }, keepDims: false) : audio;

    /// <inheritdoc />
    public (bool IsSpeech, T Probability) ProcessChunk(Tensor<T> audioChunk)
    {
        ThrowIfDisposed();
        var prob = GetSpeechProbability(audioChunk);
        bool isSpeech = NumOps.ToDouble(prob) >= Threshold;
        if (isSpeech) { _speechFrameCount++; _silenceFrameCount = 0; }
        else { _silenceFrameCount++; _speechFrameCount = 0; }
        return (isSpeech, prob);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        base.ResetState();
        _speechFrameCount = 0;
        _silenceFrameCount = 0;
        _detector = null;
    }

    private WebRtcVadMixtureLayer<T>? Network => Layers.Count > 0 ? Layers[0] as WebRtcVadMixtureLayer<T> : null;

    // The frames' samples in sixteen bits.
    private short[][] Frames(Tensor<T> input, int most = int.MaxValue)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int size = FrameSize;
        if (input.Length == 0 || input.Shape[input.Rank - 1] != size || input.Length / size > most)
            throw new ArgumentException($"Expected frames of {size} samples, got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        var samples = ConversionsHelper.ToDoubles<T>(input.ToArray());
        return Enumerable.Range(0, samples.Length / size).Select(row => Enumerable.Range(row * size, size)
            .Select(i => (short)Math.Max(short.MinValue, Math.Min(short.MaxValue, Math.Floor((samples[i] * 32768) + 0.5)))).ToArray()).ToArray();
    }

    // The band energies in decibels of every frame on its own, [frames, 6].
    private Tensor<T> BandEnergies(Tensor<T> input)
    {
        var rows = Frames(input).Select(frame => new WebRtcVadCore(_options.AggressivenessMode).Features(frame, SampleRate, out _)).ToArray();
        return new Tensor<double>(rows.SelectMany(row => row.Select(v => v / 16.0)).ToArray(), new[] { rows.Length, WebRtcVadCore.Bands }).Cast<T>();
    }

    private Tensor<T> Scored(Tensor<T> input, Func<Tensor<T>, Tensor<T>> run)
    {
        if (Network is null) return run(input);
        var logits = run(BandEnergies(input));
        return input.Rank == 1 ? Engine.Reshape(logits, new[] { 1 }) : logits;
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateWebRTCVadLayers(_options.AggressivenessMode, _options.FrameDurationMs));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        return Scored(input, c =>
        {
            foreach (var l in Layers) c = l.Forward(c);
            return c;
        });
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Scored(input, base.ForwardForTraining);

    /// <inheritdoc />
    /// <remarks>
    /// <see cref="BandEnergies"/> reads each batch's audio samples on the host through the 16-bit integer
    /// WebRTC filterbank before feeding <see cref="WebRtcVadMixtureLayer{T}"/>, so a compile-once fused plan
    /// would freeze step 1's band energies as a constant tensor on later batches.
    /// </remarks>
    private protected override bool HostPreprocessesTrainingInput => Network is not null;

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
            Name = _useNativeMode ? "WebRTCVad-Native" : "WebRTCVad-ONNX",
            Description = "WebRTC's Gaussian mixture voice activity detector",
            Complexity = 1
        };
        m.AdditionalInfo["FrameDurationMs"] = _options.FrameDurationMs.ToString();
        m.AdditionalInfo["AggressivenessMode"] = _options.AggressivenessMode.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(WebRTCVad<T>)); }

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
