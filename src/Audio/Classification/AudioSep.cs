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
/// AudioSep - foundation model for open-vocabulary audio separation and sound event detection
/// (Liu et al., ICML 2024).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// AudioSep (Liu et al. 2024) separates the sound that a natural-language query describes from a mixture. The text encoder of
/// CLAP (Contrastive Language-Audio Pretraining) turns the query into an embedding, and the embedding steers a
/// residual U-Net that masks the mixture's spectrogram and turns its phase.
/// </para>
/// <para>
/// <b>Architecture:</b>
/// <list type="number">
/// <item><b>Query</b>: an embedding of 512 numbers, for example from <see cref="AiDotNet.Audio.Fingerprinting.CLAPModel{T}"/>.</item>
/// <item><b>Separation network</b>: a U-Net with six levels over the magnitude spectrogram. After every normalization the
/// query shifts each channel.</item>
/// <item><b>Mask</b>: for every time and frequency, the share of the magnitude to keep and a turn of the phase.</item>
/// </list>
/// </para>
/// <para>
/// The paper separates sounds and does not detect events. As a detector, this class separates every window once per label and scores the label by the
/// share of the window's level that is left.
/// </para>
/// <para>
/// <b>For Beginners:</b> AudioSep is an assistant that takes a recording and a description, such as "a dog barking", and
/// gives back only that part of the sound. You are not limited to a fixed list of sounds.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 32000, outputSize: 32000);
/// var model = new AudioSep&lt;float&gt;(arch);
/// var dog = model.Separate(mixture, clap.EncodeText(new[] { "a dog barking" }, tokenizer));
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.SourceSeparation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[PreprocessesInput("The query's embedding goes in front of each recording's samples before the network runs.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Time)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Separate Anything You Describe", "https://arxiv.org/abs/2308.05037", Year = 2024, Authors = "Xubo Liu, Qiuqiang Kong, Yan Zhao, Haohe Liu, Yi Yuan, Yuzhuo Liu, Rui Xia, Yuxuan Wang, Mark D. Plumbley, Wenwu Wang")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, ReferenceBatchSize = 96,
                Source = "Liu et al. 2023, Sec. 4.1: an Adam optimizer with a learning rate of 1e-3 and "
                        + "a batch size of 96.")]
public partial class AudioSep<T> : AudioClassifierBase<T>, IAudioEventDetector<T>
{
    #region Fields

    private readonly AudioSepOptions _options;
    private MelSpectrogram<T>? _melSpectrogram;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    // True when the layers came from Architecture.Layers: Detect gives them the flattened window, as it always has.
    private bool _customWindowLayers;
    private bool _disposed;
    // What Predict and Train separate, [1 or batch, width]; none is an embedding of zeros.
    private Tensor<T>? _query;
    // One embedding per label.
    private Tensor<T>? _eventQueries;

    /// <summary>AudioSet-527 standard event labels.</summary>
    public static readonly string[] AudioSetLabels = BEATs<T>.AudioSetLabels;

    #endregion

    #region Constructors

    /// <summary>Creates an AudioSep model for ONNX inference mode.</summary>
    public AudioSep(NeuralNetworkArchitecture<T> architecture, string modelPath, AudioSepOptions? options = null)
        : base(architecture, new AiDotNet.LossFunctions.BinaryCrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new AudioSepOptions();
        ValidateWindow(_options);
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        base.NumMels = _options.NumMels;
        _melSpectrogram = new MelSpectrogram<T>(sampleRate: _options.SampleRate, nMels: _options.NumMels,
            nFft: _options.FftSize, hopLength: _options.HopLength, fMin: _options.FMin, fMax: _options.FMax, logMel: true);
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        ClassLabels = _options.CustomLabels ?? AudioSetLabels;
        InitializeLayers();
    }

    /// <summary>Creates an AudioSep model for native training mode.</summary>
    public AudioSep(NeuralNetworkArchitecture<T> architecture, AudioSepOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, architecture?.Layers is { Count: > 0 }
            ? new AiDotNet.LossFunctions.BinaryCrossEntropyWithLogitsLoss<T>()
            : new AiDotNet.LossFunctions.MeanAbsoluteErrorLoss<T>())
    {
        _options = options ?? new AudioSepOptions();
        ValidateWindow(_options);
        Options = _options;
        _useNativeMode = true;
        if (_options.WarmupSteps < 0) throw new ArgumentOutOfRangeException(nameof(options), _options.WarmupSteps, "WarmupSteps cannot be negative.");
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                WeightDecay = 0,
                UseAMSGrad = true,
                LearningRateScheduler = _options.WarmupSteps == 0 ? null : new LinearWarmupScheduler(
                    _options.LearningRate, _options.WarmupSteps, decayMode: LinearWarmupScheduler.DecayMode.Constant),
                SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        base.NumMels = _options.NumMels;
        ClassLabels = _options.CustomLabels ?? AudioSetLabels;
        _melSpectrogram = new MelSpectrogram<T>(sampleRate: _options.SampleRate, nMels: _options.NumMels,
            nFft: _options.FftSize, hopLength: _options.HopLength, fMin: _options.FMin, fMax: _options.FMax, logMel: true);
        InitializeLayers();
    }

    // An overlap of 1 or more never advances the window: detection would copy a whole window for every sample.
    private static void ValidateWindow(AudioSepOptions options)
    {
        double samples = options.DetectionWindowSize * options.SampleRate;
        if (double.IsNaN(samples) || samples < 1.0 || samples > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(options.DetectionWindowSize), options.DetectionWindowSize,
                "DetectionWindowSize must span between 1 and Int32.MaxValue samples.");
        if (double.IsNaN(options.WindowOverlap) || options.WindowOverlap < 0.0 || options.WindowOverlap >= 1.0
            || (int)((int)samples * (1 - options.WindowOverlap)) < 1)
            throw new ArgumentOutOfRangeException(nameof(options.WindowOverlap), options.WindowOverlap,
                "WindowOverlap must lie in [0, 1) and leave a step of at least one sample.");
    }

    internal static async Task<AudioSep<T>> CreateAsync(AudioSepOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new AudioSepOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("audiosep", $"audiosep_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        int outputSize = (options.CustomLabels ?? AudioSetLabels).Length;
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.CLAPEmbeddingDim, outputSize: outputSize);
        return new AudioSep<T>(arch, mp, options);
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
            var scores = ClassifyWindow(windows[windowIdx]);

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
            rows.Add(AudioEventDetectionOps.ScoreRow(ClassifyWindow(windows[w]), ClassLabels.Count));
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
        return new AudioSepStreamingSession(this, sampleRate, threshold);
    }

    #endregion

    #region Separation

    /// <summary>Separates the sound a query describes.</summary>
    /// <param name="mixture">Recordings, <c>[samples]</c> or <c>[batch, samples]</c>.</param>
    /// <param name="query">The query's embedding, <c>[width]</c>, or one per recording, <c>[batch, width]</c>.</param>
    /// <returns>The sound alone, in the mixture's shape.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Turn a description such as "a dog barking" into an embedding with CLAP's
    /// <c>EncodeText</c>, and pass it here with the recording.</para>
    /// </remarks>
    public Tensor<T> Separate(Tensor<T> mixture, Tensor<T> query)
    {
        ThrowIfDisposed();
        RequireNetwork();
        var before = _query;
        SetQuery(query ?? throw new ArgumentNullException(nameof(query)));
        try
        {
            return Predict(mixture);
        }
        finally
        {
            _query = before;
        }
    }

    /// <summary>One training step towards the sounds that the queries describe.</summary>
    /// <param name="mixtures">Recordings, <c>[batch, samples]</c>.</param>
    /// <param name="queries">One embedding per recording, <c>[batch, width]</c>.</param>
    /// <param name="sounds">What to separate from each recording, <c>[batch, samples]</c>.</param>
    public void TrainSeparation(Tensor<T> mixtures, Tensor<T> queries, Tensor<T> sounds)
    {
        ThrowIfDisposed();
        RequireNetwork();
        var before = _query;
        SetQuery(queries ?? throw new ArgumentNullException(nameof(queries)));
        try
        {
            Train(mixtures, sounds);
        }
        finally
        {
            _query = before;
        }
    }

    /// <summary>Sets what <c>Predict</c> and <c>Train</c> separate.</summary>
    /// <param name="query">An embedding for all recordings, <c>[width]</c>, or one per recording, <c>[batch, width]</c>; null for none.</param>
    /// <remarks>A copy of the model starts without a query.</remarks>
    public void SetQuery(Tensor<T>? query)
    {
        ThrowIfDisposed();
        RequireNetwork();
        _query = query is null ? null : Embeddings(query, nameof(query));
    }

    /// <summary>Sets the events to detect.</summary>
    /// <param name="labels">The events' names.</param>
    /// <param name="embeddings">One embedding per name, <c>[labels, width]</c>.</param>
    /// <remarks>A copy of the model starts without them.</remarks>
    public void SetEventQueries(IReadOnlyList<string> labels, Tensor<T> embeddings)
    {
        ThrowIfDisposed();
        RequireNetwork();
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (embeddings is null) throw new ArgumentNullException(nameof(embeddings));
        var rows = Embeddings(embeddings, nameof(embeddings));
        if (labels.Count != rows.Shape[0])
            throw new ArgumentException($"{labels.Count} labels need as many embeddings, got {rows.Shape[0]}.", nameof(embeddings));
        _eventQueries = rows;
        ClassLabels = labels.ToArray();
    }

    /// <summary>Loads the authors' weights.</summary>
    /// <param name="read">Returns the values of a parameter of their <c>ResUNet30</c>, given its name (the checkpoint puts
    /// <c>ss_model.</c> in front) and shape.</param>
    public void LoadTorchWeights(Func<string, int[], double[]> read)
    {
        ThrowIfDisposed();
        if (Network is not { } network) throw new InvalidOperationException("Only the published network can load the authors' weights.");
        network.LoadTorchWeights(new TorchStateDictLoader<T>(read, Engine));
    }

    // A loaded graph and layers of the caller's own never read a query.
    private void RequireNetwork()
    {
        if (Network is null) throw new NotSupportedException("Only the published network separates by a query.");
    }

    private AudioSepNetworkLayer<T>? Network => Layers.Count > 0 ? Layers[0] as AudioSepNetworkLayer<T> : null;

    private Tensor<T> Embeddings(Tensor<T> x, string name)
    {
        int width = _options.CLAPEmbeddingDim;
        if (x.Length == 0 || x.Rank > 2 || x.Shape[x.Rank - 1] != width)
            throw new ArgumentException($"Expected embeddings of {width} numbers, got [{string.Join(",", x.Shape.ToArray())}].", name);
        return Engine.Reshape(x, new[] { x.Length / width, width });
    }

    // Puts the query in front of every recording and gives the result the recordings' shape.
    private Tensor<T> Separated(Tensor<T> input, Func<Tensor<T>, Tensor<T>> run)
    {
        if (Network is not { } network || input.Length == 0) return run(input);
        int samples = input.Shape[input.Rank - 1], rows = input.Length / samples, width = network.ConditionSize;
        var query = _query ?? new Tensor<T>(new[] { 1, width });
        if (query.Shape[0] != rows)
        {
            if (query.Shape[0] != 1) throw new ArgumentException($"{query.Shape[0]} queries do not fit {rows} recordings.", nameof(input));
            query = Engine.TensorBroadcastTo(query, new[] { rows, width }).Contiguous();
        }

        var separated = run(Engine.TensorConcatenate(new[] { query, Engine.Reshape(input, new[] { rows, samples }) }, 1));
        return Engine.Reshape(separated, input.Shape.ToArray());
    }

    #endregion

    #region NeuralNetworkBase Implementation

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        _customWindowLayers = Architecture.Layers is not null && Architecture.Layers.Count > 0;
        if (_customWindowLayers) Layers.AddRange(Architecture.Layers!);
        else Layers.AddRange(LayerHelper<T>.CreateAudioSepLayers(
            _options.FftSize, _options.HopLength, _options.EncoderChannels, _options.CLAPEmbeddingDim));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        if (Network is not null)
        {
            return Separated(input, x =>
            {
                foreach (var layer in Layers) x = layer.Forward(x);
                return x;
            });
        }

        // Layers of the caller's own give per-class logits, then a per-class sigmoid: sound event detection is multi-label, so inference returns
        // each event's presence probability, which Detect compares with Options.Threshold. Training runs on the raw
        // logits with BCE-with-logits (the train-on-logits, predict-with-sigmoid pattern of AudioEventDetector).
        var current = input; foreach (var layer in Layers) current = layer.Forward(current);
        return Engine.Sigmoid(current);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Separated(input, base.ForwardForTraining);

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        if (Network is not null) return rawAudio;
        if (_melSpectrogram is null) throw new InvalidOperationException("MelSpectrogram not initialized.");
        return _melSpectrogram.Forward(rawAudio);
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
        => Network is not null ? modelOutput : AudioEventDetectionOps.SigmoidDetached(Engine, modelOutput);

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "AudioSep-Native" : "AudioSep-ONNX",
            Description = $"AudioSep: Open-Vocabulary Audio Separation {_options.Variant} (Liu et al., ICML 2024)",
            Complexity = _options.EncoderChannels.Length
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["CLAPEmbeddingDim"] = _options.CLAPEmbeddingDim.ToString();
        m.AdditionalInfo["NumClasses"] = ClassLabels.Count.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    private T[] ClassifyWindow(Tensor<T> window)
    {
        if (Network is not null) return Shares(window);
        // Layers of the caller's own get the flattened window of mel bands they have always been given; a loaded graph gets
        // [1, 1, frames, bands]. A class's window score is its largest frame probability.
        var melSpec = _melSpectrogram?.Forward(window) ??
            throw new InvalidOperationException("MelSpectrogram not initialized.");
        var frames = AudioEventDetectionOps.Frames(Engine, melSpec);
        Tensor<T> probabilities;
        if (IsOnnxMode && OnnxEncoder is not null)
        {
            probabilities = Engine.Sigmoid(OnnxEncoder.Run(Engine.Reshape(frames, [1, 1, frames.Shape[0], frames.Shape[1]])));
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

    // How much of the window's level is left when each label's sound is separated from it.
    private T[] Shares(Tensor<T> window)
    {
        if (_eventQueries is not { } queries)
            throw new InvalidOperationException("AudioSep detects the events it has embeddings for: call SetEventQueries first, for example with CLAPModel.EncodeText.");
        double Level(Tensor<T> x) => Math.Sqrt(NumOps.ToDouble(Engine.ReduceSum(Engine.TensorSquare(Engine.Reshape(x, new[] { x.Length })),
            new[] { 0 }, keepDims: false).ToArray()[0]));
        double whole = Level(window);
        var shares = new double[queries.Shape[0]];
        for (int i = 0; whole > 0 && i < shares.Length; i++)
        {
            var query = Engine.TensorSlice(queries, new[] { i, 0 }, new[] { 1, queries.Shape[1] });
            shares[i] = Math.Min(1, Level(Separate(window, query)) / whole);
        }

        return new Tensor<double>(shares, new[] { shares.Length }).Cast<T>().ToArray();
    }

    private List<Tensor<T>> SplitIntoWindows(Tensor<T> audio)
    {
        int windowSamples = (int)(_options.DetectionWindowSize * _options.SampleRate);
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

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(AudioSep<T>)); }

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

    private sealed class AudioSepStreamingSession : IStreamingEventDetectionSession<T>
    {
        private readonly AudioSep<T> _detector;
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

        public AudioSepStreamingSession(AudioSep<T> detector, int sampleRate, T threshold)
        {
            _detector = detector; _sampleRate = sampleRate; _threshold = threshold;
            _buffer = []; _newEvents = []; _currentState = new Dictionary<string, T>();
            _windowSamples = (int)(detector._options.DetectionWindowSize * sampleRate);
            foreach (var label in detector.ClassLabels) _currentState[label] = detector.NumOps.Zero;
        }

        public void FeedAudio(Tensor<T> audioChunk)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(AudioSepStreamingSession));
            List<AudioEvent<T>>? eventsToRaise = null;
            lock (_lock)
            {
                if (_disposed) throw new ObjectDisposedException(nameof(AudioSepStreamingSession));
                _buffer.AddRange(audioChunk.ToArray());
                while (_buffer.Count >= _windowSamples)
                {
                    var window = new Tensor<T>(_buffer.GetRange(0, _windowSamples).ToArray(), [_windowSamples]);
                    var scores = _detector.ClassifyWindow(window);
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
