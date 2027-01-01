using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Audio.Features;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// HTS-AT (Hierarchical Token-Semantic Audio Transformer) model for efficient audio classification.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// HTS-AT (Chen et al., ICASSP 2022) is a hierarchical Transformer architecture that uses
/// Swin Transformer blocks with a token-semantic module for efficient audio classification.
/// It achieves 47.1% mAP on AudioSet-2M with only 30M parameters, making it more parameter-efficient
/// than models like AST (87M parameters) while achieving higher accuracy.
/// </para>
/// <para>
/// <b>Architecture:</b> HTS-AT processes audio spectrograms hierarchically through four stages:
/// <list type="number">
/// <item><b>Patch embedding</b>: 4x4 patch embedding of the mel spectrogram</item>
/// <item><b>Stage 1</b>: 2 Swin blocks at 96-dim with local window attention</item>
/// <item><b>Stage 2</b>: 2 Swin blocks at 192-dim (patch merging doubles channels, halves resolution)</item>
/// <item><b>Stage 3</b>: 6 Swin blocks at 384-dim (the deepest processing stage)</item>
/// <item><b>Stage 4</b>: 2 Swin blocks at 768-dim</item>
/// <item><b>Token-semantic module</b>: Groups tokens by semantic meaning for global context</item>
/// <item><b>Classification head</b>: Projects to class logits with sigmoid for multi-label</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> HTS-AT is like reading a book at different zoom levels. First it
/// reads individual words (small patches), then sentences (merged patches), then paragraphs
/// (further merged), and finally understands the whole story. At each level, it uses "window
/// attention" - looking at nearby patches first, which is much faster than looking at everything.
///
/// <b>Usage with ONNX (recommended):</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 96, outputSize: 527);
/// var htsat = new HTSAT&lt;float&gt;(arch, "htsat_audioset.onnx");
/// var result = htsat.Detect(audioTensor);
/// </code>
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "HTS-AT: A Hierarchical Token-Semantic Audio Transformer" (Chen et al., ICASSP 2022)</item>
/// <item>Repository: https://github.com/RetroCirce/HTS-Audio-Transformer</item>
/// </list>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("HTS-AT: A Hierarchical Token-Semantic Audio Transformer for Sound Classification and Detection", "https://arxiv.org/abs/2202.00874", Year = 2022, Authors = "Ke Chen, Xingjian Du, Bilei Zhu, Zejun Ma, Taylor Berg-Kirkpatrick, Shlomo Dubnov")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.999, Epsilon = 1e-8, LearningRate = 1e-4,
                WeightDecay = 0.05, ReferenceBatchSize = 128, DecayRate = 0.5,
                StepSize = 10, Schedule = LearningRateSchedulerType.Step,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Chen et al. 2022, Sec. 3.1.1: AdamW with beta1 0.9, beta2 0.999, eps 1e-8 and "
                        + "a decay of 0.05, at a batch size of 128, halving the learning rate every ten "
                        + "epochs. The paper only gives multipliers for the learning rate. The authors' "
                        + "configuration multiplies 1e-3 by at most 0.1.")]
public partial class HTSAT<T> : AudioClassifierBase<T>, IAudioEventDetector<T>
{
    /// <inheritdoc />
    /// <remarks>The options set the mel bands and the events.</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc />
    protected override int OutputFeatureWidth => 0;

    #region Fields

    private readonly HTSATOptions _options;

    private readonly AiDotNet.Audio.Fingerprinting.ClapAudioFrontEnd<T> _frontEnd;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    /// <summary>
    /// AudioSet-527 standard event labels.
    /// </summary>
    public static readonly string[] AudioSetLabels = BEATs<T>.AudioSetLabels;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an HTS-AT model for ONNX inference mode.
    /// </summary>
    public HTSAT(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        HTSATOptions? options = null)
        : base(architecture, new SmoothedEventLoss<T>((options ?? new HTSATOptions()).LabelSmoothing))
    {
        _options = options ?? new HTSATOptions();
        AudioEventDetectionOps.CheckWindowOverlap(_options.WindowOverlap);
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        base.NumMels = _options.NumMels;

        _frontEnd = FrontEndFor(_options);

        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        ClassLabels = _options.CustomLabels ?? AudioSetLabels;
        InitializeLayers();
    }

    /// <summary>
    /// Creates an HTS-AT model for native training mode.
    /// </summary>
    public HTSAT(
        NeuralNetworkArchitecture<T> architecture,
        HTSATOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new SmoothedEventLoss<T>((options ?? new HTSATOptions()).LabelSmoothing))
    {
        _options = options ?? new HTSATOptions();
        AudioEventDetectionOps.CheckWindowOverlap(_options.WindowOverlap);
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        base.NumMels = _options.NumMels;
        ClassLabels = _options.CustomLabels ?? AudioSetLabels;

        _frontEnd = FrontEndFor(_options);

        InitializeLayers();
    }

    /// <summary>
    /// Creates an HTS-AT model asynchronously with optional model download.
    /// </summary>
    internal static async Task<HTSAT<T>> CreateAsync(
        HTSATOptions? options = null,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new HTSATOptions();
        string modelPath = options.ModelPath ?? string.Empty;

        if (string.IsNullOrEmpty(modelPath))
        {
            var downloader = new OnnxModelDownloader();
            modelPath = await downloader.DownloadAsync("htsat", "htsat_audioset.onnx",
                progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = modelPath;
        }

        var architecture = new NeuralNetworkArchitecture<T>(
            inputFeatures: options.NumMels,
            outputSize: (options.CustomLabels ?? AudioSetLabels).Length);

        return new HTSAT<T>(architecture, modelPath, options);
    }

    #endregion

    #region IAudioEventDetector Properties

    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedEvents => ClassLabels;
    /// <inheritdoc/>
    public IReadOnlyList<string> EventLabels => ClassLabels;
    /// <inheritdoc/>
    public double TimeResolution => WindowSeconds * (1 - _options.WindowOverlap);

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
                    EndTime = Math.Min(startTime + WindowSeconds, totalDuration),
                    PeakTime = startTime + WindowSeconds / 2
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
    {
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Sample rate must be positive.");
        if (sampleRate != _options.SampleRate)
            throw new ArgumentException($"Sample rate {sampleRate} does not match model's configured sample rate {_options.SampleRate}. Resample audio before streaming.", nameof(sampleRate));
        return new HTSATStreamingSession(this, sampleRate, threshold);
    }

    #endregion

    #region NeuralNetworkBase Implementation

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateHTSATLayers(_options.NumMels, _options.NumSemanticGroups, _options.PatchSize, _options.EmbeddingDim,
                _options.NumLayersPerStage, _options.NumHeadsPerStage, _options.WindowSize, _options.FeedForwardRatio, _options.DropPathRate,
                _options.DropoutRate, _options.TimeMaskWidth, _options.FrequencyMaskWidth, _options.UseTokenSemanticModule, ClassLabels.Count));
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        if (!IsPublishedNetwork) return base.PredictCore(input);
        // Several events can sound at once, so each has a probability of its own.
        var spectrograms = ToSpectrograms(input);
        var clip = Engine.Sigmoid(Engine.ReduceMean(base.PredictCore(Images(spectrograms, out _)), new[] { 1 }, keepDims: false));
        return spectrograms.Rank > 2 ? clip : Engine.Reshape(clip, new[] { clip.Length });
    }

    /// <inheritdoc />
    /// <remarks>Every event's score in the clip, before the sigmoid.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
        => IsPublishedNetwork
            ? Engine.ReduceMean(base.ForwardForTraining(Images(ToSpectrograms(input), out _)), new[] { 1 }, keepDims: false)
            : base.ForwardForTraining(input);

    /// <summary>Every event's probability at every step in time, <c>[B, steps, events]</c>.</summary>
    internal Tensor<T> StepProbabilities(Tensor<T> input) => Engine.Sigmoid(base.PredictCore(Images(ToSpectrograms(input), out _)));

    // Layers of the caller's own take and return what they like.
    private bool IsPublishedNetwork => Layers.Count > 0 && Layers[Layers.Count - 1] is TokenSemanticLayer<T>;

    /// <inheritdoc />
    private protected override int? SpectrogramBands => IsPublishedNetwork ? _options.NumMels : null;

    /// <inheritdoc />
    private protected override int ShortestRecording => _options.FftSize;

    /// <summary>
    /// Spectrograms <c>[B, 1, T, F]</c> of themselves, <c>[B, T, F]</c> or <c>[T, F]</c>. One that fits into the image more than once
    /// is repeated, as the authors do.
    /// </summary>
    private Tensor<T> Images(Tensor<T> input, out int repeats)
    {
        int bins = _options.NumMels;
        repeats = 1;
        if (input.Length == 0 || input.Length % bins != 0 || (input.Rank == 4 && (input.Shape[1] != 1 || input.Shape[3] != bins))) return input;
        int batch = input.Rank >= 3 ? input.Shape[0] : 1, frames = input.Length / batch / bins;
        var x = Engine.Reshape(input, new[] { batch, 1, frames, bins });
        repeats = Math.Max(1, bins * _options.NumSemanticGroups * _options.NumSemanticGroups / frames);
        return repeats == 1 ? x : Engine.TensorConcatenate(Enumerable.Repeat(x, repeats).ToArray(), 2);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc/>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        return Features(rawAudio);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
        => AudioEventDetectionOps.SigmoidDetached(Engine, modelOutput);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "HTS-AT-Native" : "HTS-AT-ONNX",
            Description = "HTS-AT: Hierarchical Token-Semantic Audio Transformer (Chen et al., ICASSP 2022)",
            Complexity = _options.NumLayersPerStage.Sum()
        };
        metadata.AdditionalInfo["Architecture"] = "HTS-AT";
        metadata.AdditionalInfo["EmbeddingDim"] = _options.EmbeddingDim.ToString();
        metadata.AdditionalInfo["NumStages"] = _options.NumLayersPerStage.Length.ToString();
        metadata.AdditionalInfo["WindowSize"] = _options.WindowSize.ToString();
        metadata.AdditionalInfo["SampleRate"] = _options.SampleRate.ToString();
        metadata.AdditionalInfo["NumMels"] = _options.NumMels.ToString();
        metadata.AdditionalInfo["NumClasses"] = ClassLabels.Count.ToString();
        return metadata;
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region Private Helpers

    // librosa's mel bands of the power, in decibels: what the authors share with LAION's CLAP.
    private static AiDotNet.Audio.Fingerprinting.ClapAudioFrontEnd<T> FrontEndFor(HTSATOptions options) => new(new CLAPModelOptions
    {
        SampleRate = options.SampleRate,
        StftWindowSize = options.FftSize,
        HopLength = options.HopLength,
        NumMelBands = options.NumMels,
        MelMinFrequency = options.FMin,
        MelMaxFrequency = options.FMax,
        EnableFeatureFusion = false,
    });

    /// <summary>The network's input <c>[T, F]</c> for a recording: mel bands in decibels.</summary>
    internal Tensor<T> Features(Tensor<T> audio)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var bands = _frontEnd.LogMel(Engine, Engine.Reshape(audio, new[] { 1, audio.Length }));
        return Engine.Reshape(bands, new[] { bands.Shape[1], bands.Shape[2] });
    }

    private IEnumerable<AudioEvent<T>> EventsIn(Tensor<T> features, double startTime, double totalDuration, double threshold)
    {
        var scores = base.PredictCore(Images(features, out int repeats));
        double[] clip = Engine.Sigmoid(Engine.ReduceMean(scores, new[] { 1 }, keepDims: false)).Cast<double>().ToArray();
        double[] steps = Engine.Sigmoid(scores).Cast<double>().ToArray();
        // A repeated window fills the image several times over. Its first copy has all there is to know.
        int count = steps.Length / clip.Length, first = ((count - 1) / repeats) + 1;
        return AudioEventDetectionOps.EventsInFrames<T>(clip, steps.Take(first * clip.Length).ToArray(), ClassLabels, startTime,
            WindowSeconds * repeats / count, Math.Min(totalDuration, startTime + WindowSeconds), threshold, medianFrames: 1);
    }

    private T[] ClassifyWindow(Tensor<T> melSpec)
    {
        Tensor<T> output;
        if (IsOnnxMode && OnnxEncoder is not null)
        {
            output = OnnxEncoder.Run(Engine.Reshape(melSpec, [1, 1, melSpec.Shape[0], melSpec.Shape[1]]));
        }
        else if (_useNativeMode && IsPublishedNetwork)
        {
            return AudioEventDetectionOps.HeadScores(Engine, Predict(melSpec), ClassLabels.Count);
        }
        else if (_useNativeMode)
        {
            output = Predict(AudioEventDetectionOps.Flatten(Engine, melSpec));
        }
        else
        {
            throw new InvalidOperationException(
                "No model available for classification. Provide an ONNX model path or use native training mode.");
        }

        return AudioEventDetectionOps.SigmoidScores(Engine, output, ClassLabels.Count);
    }

    // The image holds a certain number of frames, so a longer window is cut to those.
    private double WindowSeconds => IsPublishedNetwork
        ? Math.Min(_options.DetectionWindowSize, ((_options.NumMels * _options.NumSemanticGroups * _options.NumSemanticGroups) - 1) * (double)_options.HopLength / _options.SampleRate)
        : _options.DetectionWindowSize;

    private List<Tensor<T>> SplitIntoWindows(Tensor<T> audio)
    {
        int windowSamples = (int)(WindowSeconds * _options.SampleRate);
        int hopSamples = (int)(windowSamples * (1 - _options.WindowOverlap));
        if (hopSamples <= 0) hopSamples = 1;
        return AudioEventDetectionOps.SplitIntoWindows(Engine, audio, windowSamples, hopSamples, windowSamples / 10);
    }

    private List<AudioEvent<T>> MergeEvents(List<AudioEvent<T>> events)
        => AudioEventDetectionOps.MergeEvents(Engine, events, 0.1);

    private Dictionary<string, EventStatistics<T>> ComputeEventStatistics(IReadOnlyList<AudioEvent<T>> events)
        => AudioEventDetectionOps.ComputeEventStatistics(Engine, events);

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(HTSAT<T>)); }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing) OnnxEncoder?.Dispose();
        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion

    #region Streaming Session

    private sealed class HTSATStreamingSession : IStreamingEventDetectionSession<T>
    {
        private readonly HTSAT<T> _detector;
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

        public HTSATStreamingSession(HTSAT<T> detector, int sampleRate, T threshold)
        {
            _detector = detector; _sampleRate = sampleRate; _threshold = threshold;
            _buffer = []; _newEvents = []; _currentState = new Dictionary<string, T>();
            _windowSamples = (int)(detector.WindowSeconds * sampleRate);
            foreach (var label in detector.ClassLabels) _currentState[label] = detector.NumOps.Zero;
        }

        public void FeedAudio(Tensor<T> audioChunk)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(HTSATStreamingSession));
            List<AudioEvent<T>>? eventsToRaise = null;
            lock (_lock)
            {
                if (_disposed) throw new ObjectDisposedException(nameof(HTSATStreamingSession));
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
                            EndTime = _processedTime + _detector.WindowSeconds,
                            PeakTime = _processedTime + _detector.WindowSeconds / 2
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
