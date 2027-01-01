using AiDotNet.Attributes;
using AiDotNet.Audio.Features;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// FDY-SED (Frequency Dynamic Sound Event Detection) model for DCASE-winning SED.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// FDY-SED (Nam et al., ICASSP 2022) introduces frequency-dynamic convolutions for sound event
/// detection, where convolution kernels are dynamically generated based on the frequency band
/// being processed. Combined with mean-teacher semi-supervised training, it achieves DCASE
/// challenge-winning results on the DESED (Domestic Environment Sound Event Detection) dataset.
/// </para>
/// <para>
/// <b>Architecture:</b>
/// <list type="number">
/// <item><b>Frequency-dynamic CNN</b>: 7 blocks, of which all but the first mix a few basis kernels into one kernel per
/// frequency. Context gating follows each of them.</item>
/// <item><b>Bidirectional GRU</b>: 2 layers that follow the sounds through time.</item>
/// <item><b>Classifier</b>: the probability of every event in every frame, and an attention that sums them up for the clip.</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> FDY-SED is like having a team of audio specialists:
///
/// - A bass expert identifies low rumbles (washing machines, traffic, thunder)
/// - A midrange expert identifies speech, barks, and music
/// - A treble expert identifies high-pitched sounds (birds, alarms, glass breaking)
///
/// Each expert has their own set of filters optimized for their frequency range, then they
/// combine their findings to produce the final detection.
///
/// <b>Usage:</b>
/// <code>
/// var result = await new AiModelBuilder()
///     .WithAudioEventDetection(options => options.ModelPath = "fdysed.onnx")
///     .BuildAsync&lt;float&gt;();
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The waveform becomes a one-channel [batch, 1, frames, mels] image of log-mel features before the network runs, so Layers[0] never sees the raw samples.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width)]
[ResearchPaper("Frequency Dynamic Convolution: Frequency-Adaptive Pattern Recognition for Sound Event Detection", "https://arxiv.org/abs/2203.15296", Year = 2022, Authors = "Hyeonuk Nam, Seong-Hu Kim, Byeong-Yun Ko, Yong-Hwa Park")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3,
                Source = "Nam et al. 2022, and the authors' training code: Adam with a learning rate of 1e-3.")]
public partial class FDYSED<T> : AudioClassifierBase<T>, IAudioEventDetector<T>
{
    /// <inheritdoc />
    /// <remarks>The options set the mel bands and the events.</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    protected override int OutputFeatureWidth => 0;

    // The authors' feature extraction: the smallest amplitude, and the range of its decibels.
    private const double LeastAmplitude = 1e-5;
    private const double LeastDecibels = -50;
    private const double MostDecibels = 80;

    #region Fields

    private readonly FDYSEDOptions _options;
    private readonly MelSpectrogram<T> _melSpectrogram;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    // True when the layers came from Architecture.Layers: Detect gives them the flattened window, as it always has.
    private bool _customWindowLayers;
    private bool _disposed;

    /// <summary>AudioSet-527 standard event labels.</summary>
    public static readonly string[] AudioSetLabels = BEATs<T>.AudioSetLabels;

    #endregion

    #region Constructors

    /// <summary>Creates an FDY-SED model for ONNX inference mode.</summary>
    public FDYSED(NeuralNetworkArchitecture<T> architecture, string modelPath, FDYSEDOptions? options = null)
        : base(architecture, new FDYSEDLoss<T>((options ?? new FDYSEDOptions()).LabelSmoothing))
    {
        _options = options ?? new FDYSEDOptions();
        AudioEventDetectionOps.CheckWindowOverlap(_options.WindowOverlap);
        Options = _options;
        ValidateOptions(_options);
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        base.NumMels = _options.NumMels;
        _melSpectrogram = MelFor(_options);
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        ClassLabels = _options.CustomLabels ?? AudioSetLabels;
        InitializeLayers();
    }

    /// <summary>Creates a FDYSED for native training mode with the default objective.</summary>
    /// <remarks>
    /// Kept as its own three-parameter constructor rather than relying on the defaulted
    /// parameter below: a defaulted parameter is a compile-time convenience but only ONE CLR
    /// signature, so adding it removed the arity already-compiled callers bind to and they
    /// would fail with MissingMethodException.
    /// </remarks>
    public FDYSED(
        NeuralNetworkArchitecture<T> architecture,
        FDYSEDOptions? options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
        : this(architecture, options, optimizer, null)
    {
    }

    /// <summary>Creates an FDY-SED model for native training mode.</summary>
    public FDYSED(NeuralNetworkArchitecture<T> architecture, FDYSEDOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new FDYSEDLoss<T>((options ?? new FDYSEDOptions()).LabelSmoothing))
    {
        _options = options ?? new FDYSEDOptions();
        AudioEventDetectionOps.CheckWindowOverlap(_options.WindowOverlap);
        Options = _options;
        ValidateOptions(_options);
        _useNativeMode = true;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        base.NumMels = _options.NumMels;
        ClassLabels = _options.CustomLabels ?? AudioSetLabels;
        _melSpectrogram = MelFor(_options);
        InitializeLayers();
    }

    // Mel bands of the magnitudes, as torchaudio builds them.
    private static MelSpectrogram<T> MelFor(FDYSEDOptions options) => new(sampleRate: options.SampleRate, nMels: options.NumMels,
        nFft: options.FftSize, hopLength: options.HopLength, fMin: options.FMin, fMax: options.FMax,
        windowFunction: new AiDotNet.WindowFunctions.HammingWindow<T>(), logMel: false, normalization: MelFilterNormalization.None);

    internal static async Task<FDYSED<T>> CreateAsync(FDYSEDOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new FDYSEDOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("fdy_sed", $"fdy_sed_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        int outputSize = (options.CustomLabels ?? AudioSetLabels).Length;
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumMels, outputSize: outputSize);
        return new FDYSED<T>(arch, mp, options);
    }

    #endregion

    #region IAudioEventDetector Properties

    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedEvents => ClassLabels;
    /// <inheritdoc/>
    public IReadOnlyList<string> EventLabels => ClassLabels;
    /// <inheritdoc/>
    public double TimeResolution => _options.DetectionWindowSize * (1 - _options.WindowOverlap);

    #endregion

    #region IAudioEventDetector Methods

    /// <inheritdoc/>
    public AudioEventResult<T> Detect(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return Detect(audio, NumOps.FromDouble(_options.Threshold));
    }

    /// <inheritdoc/>
    public AudioEventResult<T> Detect(Tensor<T> audio, T threshold)
    {
        ThrowIfDisposed();
        double totalDuration = audio.Length / (double)_options.SampleRate;
        var windows = SplitIntoWindows(audio);
        var allEvents = new List<AudioEvent<T>>();

        for (int windowIdx = 0; windowIdx < windows.Count; windowIdx++)
        {
            double startTime = windowIdx * TimeResolution;
            var features = Features(windows[windowIdx]);
            if (_useNativeMode && IsPublishedNetwork)
            {
                allEvents.AddRange(EventsIn(features, startTime, totalDuration, NumOps.ToDouble(threshold)));
                continue;
            }

            var scores = ClassifyWindow(features);
            foreach (int i in AudioEventDetectionOps.IndicesAtOrAbove(Engine, scores, ClassLabels.Count, threshold))
            {
                allEvents.Add(new AudioEvent<T>
                {
                    EventType = ClassLabels[i],
                    Confidence = scores[i],
                    StartTime = startTime,
                    EndTime = Math.Min(startTime + _options.DetectionWindowSize, totalDuration),
                    PeakTime = startTime + _options.DetectionWindowSize / 2
                });
            }
        }

        var mergedEvents = MergeEvents(allEvents);
        var eventStats = ComputeEventStatistics(mergedEvents);

        return new AudioEventResult<T>
        {
            Events = mergedEvents,
            TotalDuration = totalDuration,
            DetectedEventTypes = mergedEvents.Select(e => e.EventType).Distinct().ToList(),
            EventStats = eventStats
        };
    }

    /// <inheritdoc/>
    public Task<AudioEventResult<T>> DetectAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
        => Task.Run(() => Detect(audio), cancellationToken);

    /// <inheritdoc/>
    public AudioEventResult<T> DetectSpecific(Tensor<T> audio, IReadOnlyList<string> eventTypes)
        => DetectSpecific(audio, eventTypes, NumOps.FromDouble(_options.Threshold));

    /// <inheritdoc/>
    public AudioEventResult<T> DetectSpecific(Tensor<T> audio, IReadOnlyList<string> eventTypes, T threshold)
    {
        var result = Detect(audio, threshold);
        var eventTypeSet = new HashSet<string>(eventTypes, StringComparer.OrdinalIgnoreCase);
        var filteredEvents = result.Events.Where(e => eventTypeSet.Contains(e.EventType)).ToList();
        return new AudioEventResult<T>
        {
            Events = filteredEvents,
            TotalDuration = result.TotalDuration,
            DetectedEventTypes = filteredEvents.Select(e => e.EventType).Distinct().ToList(),
            EventStats = ComputeEventStatistics(filteredEvents)
        };
    }

    /// <inheritdoc/>
    public Tensor<T> GetEventProbabilities(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var windows = SplitIntoWindows(audio);
        var rows = new List<Tensor<T>>(windows.Count);
        for (int w = 0; w < windows.Count; w++)
        {
            rows.Add(AudioEventDetectionOps.ScoreRow(ClassifyWindow(Features(windows[w])), ClassLabels.Count));
        }
        return AudioEventDetectionOps.StackScoreRows(Engine, rows, ClassLabels.Count);
    }

    /// <inheritdoc/>
    public IStreamingEventDetectionSession<T> StartStreamingSession()
        => StartStreamingSession(_options.SampleRate, NumOps.FromDouble(_options.Threshold));

    /// <inheritdoc/>
    public IStreamingEventDetectionSession<T> StartStreamingSession(int sampleRate, T threshold)
        => new FDYSEDStreamingSession(this, sampleRate, threshold);

    #endregion

    #region NeuralNetworkBase Implementation

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        _customWindowLayers = Architecture.Layers is not null && Architecture.Layers.Count > 0;
        if (_customWindowLayers) Layers.AddRange(Architecture.Layers!);
        else Layers.AddRange(LayerHelper<T>.CreateFDYSEDLayers(_options.NumMels, _options.CNNChannels, _options.NumFrequencyGroups,
            _options.AttentionTemperature, _options.NumTimePoolings, _options.RNNHiddenSize, _options.NumRNNLayers, ClassLabels.Count, _options.DropoutRate));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        // Several events can sound at once, so each has a probability of its own.
        var clips = ToSpectrograms(input);
        var output = Scores(clips);
        if (!IsPublishedNetwork) return Engine.Sigmoid(output);
        var probabilities = Engine.Sigmoid(FrequencyDynamicNetworkLayer<T>.Frames(output));
        return clips.Rank > 2 ? probabilities : Engine.Reshape(probabilities, new[] { probabilities.Shape[1], probabilities.Shape[2] });
    }

    /// <inheritdoc />
    /// <remarks>Scores before the sigmoid. The published loss also needs the shares of the frames; any other gets the scores alone.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!IsPublishedNetwork) return base.ForwardForTraining(input);
        var output = base.ForwardForTraining(Clips(ToSpectrograms(input)));
        return LossFunction is FDYSEDLoss<T> ? output : FrequencyDynamicNetworkLayer<T>.Frames(output);
    }

    private Tensor<T> Scores(Tensor<T> input) => base.PredictCore(IsPublishedNetwork ? Clips(input) : input);

    // Layers of the caller's own take and return what they like.
    private bool IsPublishedNetwork => Layers.Count == 1 && Layers[0] is FrequencyDynamicNetworkLayer<T>;

    /// <inheritdoc />
    private protected override int? SpectrogramBands => IsPublishedNetwork ? _options.NumMels : null;

    /// <inheritdoc />
    private protected override int ShortestRecording => _options.FftSize;

    /// <summary>Clips <c>[B, 1, T, F]</c> of <c>[B, T, F]</c> or <c>[T, F]</c>.</summary>
    private Tensor<T> Clips(Tensor<T> input)
    {
        if (input.Rank > 3 || input.Length == 0 || input.Length % _options.NumMels != 0) return input;
        int batch = input.Rank == 3 ? input.Shape[0] : 1;
        return Engine.Reshape(input, new[] { batch, 1, input.Length / batch / _options.NumMels, _options.NumMels });
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        return Features(rawAudio);
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
        => AudioEventDetectionOps.SigmoidDetached(Engine, modelOutput);

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "FDY-SED-Native" : "FDY-SED-ONNX",
            Description = $"FDY-SED: Frequency Dynamic Sound Event Detection {_options.Variant} (Nam et al., ICASSP 2022)",
            Complexity = _options.CNNChannels.Length + _options.NumRNNLayers
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["NumFrequencyGroups"] = _options.NumFrequencyGroups.ToString();
        m.AdditionalInfo["NumClasses"] = ClassLabels.Count.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    private static void ValidateOptions(FDYSEDOptions options)
    {
        if (options.SampleRate <= 0)
            throw new ArgumentException("SampleRate must be positive.", nameof(options));
        if (options.DetectionWindowSize <= 0)
            throw new ArgumentException("DetectionWindowSize must be positive.", nameof(options));
        if (options.MedianFilterFrames <= 0)
            throw new ArgumentException("MedianFilterFrames must be positive.", nameof(options));
    }

    /// <summary>
    /// The network's input <c>[T, F]</c> for a recording: mel bands in decibels, each scaled to reach from 0 to 1 within the clip.
    /// </summary>
    internal Tensor<T> Features(Tensor<T> audio)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var x = Engine.Reshape(audio, new[] { audio.Length });
        // The peak stays a tensor: a compiled plan has to find it again in every recording.
        var peak = Engine.TensorAddScalar(Engine.ReduceMax(Engine.TensorAbs(x), new[] { 0 }, keepDims: true), NumOps.FromDouble(1e-10));
        _melSpectrogram.STFT.MagnitudeAndPhase(Engine.TensorDivide(x, Engine.TensorBroadcastTo(peak, x.Shape.ToArray())), out var magnitude, out _);
        var bands = Engine.TensorMax(_melSpectrogram.FromPowerSpectrogram(magnitude), NumOps.FromDouble(LeastAmplitude));
        bands = Engine.TensorClamp(Engine.TensorMultiplyScalar(Engine.TensorLog(bands), NumOps.FromDouble(20 / Math.Log(10))),
            NumOps.FromDouble(LeastDecibels), NumOps.FromDouble(MostDecibels));
        var time = new[] { 0 };
        var shape = bands.Shape.ToArray();
        var least = Engine.TensorNegate(Engine.ReduceMax(Engine.TensorNegate(bands), time, keepDims: true));
        var range = Engine.TensorAddScalar(Engine.TensorSubtract(Engine.ReduceMax(bands, time, keepDims: true), least), NumOps.FromDouble(1e-8));
        return Engine.TensorDivide(Engine.TensorSubtract(bands, Engine.TensorBroadcastTo(least, shape)), Engine.TensorBroadcastTo(range, shape));
    }

    /// <summary>
    /// The events of a window with their own times: an event that the clip's probability confirms lasts for as long as its frames' probabilities
    /// stay above the threshold.
    /// </summary>
    private IEnumerable<AudioEvent<T>> EventsIn(Tensor<T> features, double startTime, double totalDuration, double threshold)
    {
        var output = Scores(features);
        double[] clip = FrequencyDynamicNetworkLayer<T>.Clip(output).Present.Cast<double>().ToArray();
        double[] frames = Engine.Sigmoid(FrequencyDynamicNetworkLayer<T>.Frames(output)).Cast<double>().ToArray();
        double step = (double)_options.HopLength * (1 << Math.Min(_options.NumTimePoolings, _options.CNNChannels.Length)) / _options.SampleRate;
        return AudioEventDetectionOps.EventsInFrames<T>(clip, frames, ClassLabels, startTime, step, totalDuration, threshold, _options.MedianFilterFrames);
    }

    private T[] ClassifyWindow(Tensor<T> melSpec)
    {
        // Layers of the caller's own get the flattened window they have always been given.
        var frames = AudioEventDetectionOps.Frames(Engine, melSpec);
        Tensor<T> probabilities;
        if (IsOnnxMode && OnnxEncoder is not null)
        {
            probabilities = Engine.Sigmoid(OnnxEncoder.Run(Engine.Reshape(frames, [1, 1, frames.Shape[0], frames.Shape[1]])));
        }
        else if (_useNativeMode && IsPublishedNetwork)
        {
            // The clip's own probabilities.
            return AudioEventDetectionOps.HeadScores(Engine, FrequencyDynamicNetworkLayer<T>.Clip(Scores(melSpec)).Present, ClassLabels.Count);
        }
        else if (_useNativeMode)
        {
            // PredictCore already applies the per-class sigmoid.
            probabilities = Predict(AudioEventDetectionOps.WindowInput(Engine, Layers, melSpec, _customWindowLayers));
        }
        else
        {
            throw new InvalidOperationException(
                "No model available for classification. Provide an ONNX model path or use native training mode.");
        }

        return AudioEventDetectionOps.WindowScores(Engine, probabilities, ClassLabels.Count);
    }

    private List<Tensor<T>> SplitIntoWindows(Tensor<T> audio)
    {
        int windowSamples = (int)(_options.DetectionWindowSize * _options.SampleRate);
        int hopSamples = (int)(windowSamples * (1 - _options.WindowOverlap));
        if (hopSamples <= 0) hopSamples = 1;
        const double MinTailWindowFraction = 0.1;
        return AudioEventDetectionOps.SplitIntoWindows(Engine, audio, windowSamples, hopSamples, windowSamples * MinTailWindowFraction);
    }

    private List<AudioEvent<T>> MergeEvents(List<AudioEvent<T>> events)
        => AudioEventDetectionOps.MergeEvents(Engine, events, 0.1);

    private Dictionary<string, EventStatistics<T>> ComputeEventStatistics(IReadOnlyList<AudioEvent<T>> events)
        => AudioEventDetectionOps.ComputeEventStatistics(Engine, events);

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(FDYSED<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing) OnnxEncoder?.Dispose();
        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion

    #region Streaming Session

    private sealed class FDYSEDStreamingSession : IStreamingEventDetectionSession<T>
    {
        private readonly FDYSED<T> _detector;
        private readonly int _sampleRate;
        private readonly T _threshold;
        private readonly List<T> _buffer;
        private readonly List<AudioEvent<T>> _newEvents;
        private readonly Dictionary<string, T> _currentState;
        private readonly int _windowSamples;
        private double _processedTime;
        private volatile bool _disposed;
        private readonly object _lock = new object();
        public event EventHandler<AudioEvent<T>>? EventDetected;

        public FDYSEDStreamingSession(FDYSED<T> detector, int sampleRate, T threshold)
        {
            _detector = detector; _sampleRate = sampleRate; _threshold = threshold;
            _buffer = []; _newEvents = []; _currentState = new Dictionary<string, T>();
            _windowSamples = (int)(detector._options.DetectionWindowSize * sampleRate);
            foreach (var label in detector.ClassLabels) _currentState[label] = detector.NumOps.Zero;
        }

        public void FeedAudio(Tensor<T> audioChunk)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(FDYSEDStreamingSession));
            List<AudioEvent<T>>? eventsToRaise = null;
            lock (_lock)
            {
                if (_disposed) throw new ObjectDisposedException(nameof(FDYSEDStreamingSession));
                _buffer.AddRange(audioChunk.ToArray());
                while (_buffer.Count >= _windowSamples)
                {
                    var window = new Tensor<T>(_buffer.GetRange(0, _windowSamples).ToArray(), [_windowSamples]);
                    var scores = _detector.ClassifyWindow(_detector.Features(window));
                    int classCount = Math.Min(scores.Length, _detector.ClassLabels.Count);
                    for (int i = 0; i < classCount; i++)
                        _currentState[_detector.ClassLabels[i]] = scores[i];
                    foreach (int i in AudioEventDetectionOps.IndicesAtOrAbove(_detector.Engine, scores, classCount, _threshold))
                    {
                        var evt = new AudioEvent<T>
                        {
                            EventType = _detector.ClassLabels[i],
                            Confidence = scores[i],
                            StartTime = _processedTime,
                            EndTime = _processedTime + _detector._options.DetectionWindowSize,
                            PeakTime = _processedTime + _detector._options.DetectionWindowSize / 2
                        };
                        _newEvents.Add(evt);
                        eventsToRaise ??= new List<AudioEvent<T>>();
                        eventsToRaise.Add(evt);
                    }
                    int hopSamples = (int)(_windowSamples * (1 - _detector._options.WindowOverlap));
                    if (hopSamples <= 0) hopSamples = 1;
                    _buffer.RemoveRange(0, hopSamples);
                    _processedTime += hopSamples / (double)_sampleRate;
                }
            }
            if (eventsToRaise is not null) foreach (var evt in eventsToRaise) EventDetected?.Invoke(this, evt);
        }

        public IReadOnlyList<AudioEvent<T>> GetNewEvents()
        {
            lock (_lock) { var events = _newEvents.ToList(); _newEvents.Clear(); return events; }
        }

        public IReadOnlyDictionary<string, T> GetCurrentState()
        {
            lock (_lock) { return new Dictionary<string, T>(_currentState); }
        }

        public void Dispose()
        {
            if (_disposed) return;
            lock (_lock) { if (_disposed) return; _disposed = true; _buffer.Clear(); _newEvents.Clear(); _currentState.Clear(); }
        }
    }

    #endregion
}
