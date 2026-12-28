using AiDotNet.Attributes;
using AiDotNet.Audio.Features;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// CRNN (Convolutional Recurrent Neural Network) model for Sound Event Detection.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CRNN for SED (Cakir et al., 2017) is the standard baseline architecture for the DCASE
/// Sound Event Detection challenge. It combines CNN layers for spectral feature extraction
/// with bidirectional GRU/LSTM layers for temporal modeling, producing frame-level event
/// probabilities. Despite its simplicity compared to Transformer-based models, CRNN remains
/// competitive and is widely used as a strong baseline.
/// </para>
/// <para>
/// <b>Architecture:</b>
/// <list type="number">
/// <item><b>CNN blocks</b>: three convolutional blocks (256 channels, 5x5 kernels) with batch normalization,
/// ReLU activation, and pooling over frequency by 5, 4 and 2. Extracts local spectro-temporal features.</item>
/// <item><b>RNN layer</b>: a GRU (256 hidden units) that models temporal dependencies across frames.</item>
/// <item><b>Classification head</b>: Frame-level linear projection with sigmoid activation
/// for multi-label detection (multiple events can occur simultaneously).</item>
/// </list>
/// </para>
/// <para>
/// <b>For Beginners:</b> CRNN is like a two-stage sound detective:
///
/// Stage 1 (CNN): Looks at short moments of the spectrogram and identifies spectral patterns.
/// "This frequency pattern looks like a door slam" or "These harmonics look like speech."
///
/// Stage 2 (RNN): Reads those patterns over time like a story.
/// "The door slam pattern appeared briefly at 2.3 seconds and ended at 2.5 seconds."
///
/// Together, they can tell you WHAT sounds happened and WHEN they happened.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 40, outputSize: 527);
/// var model = new CRNNEventDetector&lt;float&gt;(arch, "crnn_sed.onnx");
/// var result = model.Detect(audioTensor);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[PreprocessesInput("Logits lays the [frames, mels] or [batch, frames, mels] log mel spectrogram out as a "
    + "one-channel [batch, 1, frames, mels] image before the convolutional blocks run, so Layers[0] sees rank 4.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Title corrected to the published plural form ("Networks"). The arXiv id was already correct — this
// entry surfaced in the citation audit only because the recorded title did not match arXiv's exactly.
[ResearchPaper("Convolutional Recurrent Neural Networks for Polyphonic Sound Event Detection", "https://arxiv.org/abs/1702.06286", Year = 2017, Authors = "Emre Cakir, Giambattista Parascandolo, Toni Heittola, Heikki Huttunen, Tuomas Virtanen")]
public partial class CRNNEventDetector<T> : AudioClassifierBase<T>, IAudioEventDetector<T>
{
    #region Fields

    private readonly CRNNEventDetectorOptions _options;
    private MelSpectrogram<T>? _melSpectrogram;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    // True when the architecture supplied the layers; they then run in sequence on the input.
    // True when Architecture.Layers is a custom stack that is not laid out as the CRNN graph: it runs in sequence and
    // Detect gives it the flattened window, as it always has.
    private bool _sequentialLayers;
    // Set once the lazy layers have been sized by a pass through the real graph.
    private bool _shapesWarmed;
    // True while that sizing pass runs, so the training-mode switch inside it cannot start it again.
    private bool _warmingShapes;
    // The graph settings the installed layers were built and checked for, captured when they were installed: the
    // options object stays mutable, and reading Bidirectional, PoolSizes or NumMels from it afterwards would walk the
    // installed layers as a different graph (a backward GRU that was never installed, a classifier sized for other bins).
    private bool _graphBidirectional;
    private int[] _graphPoolSizes = Array.Empty<int>();
    private int _graphNumMels;
    private bool _disposed;

    /// <summary>AudioSet-527 standard event labels.</summary>
    public static readonly string[] AudioSetLabels = BEATs<T>.AudioSetLabels;

    #endregion

    #region Constructors

    /// <summary>Creates a CRNN SED model for ONNX inference mode.</summary>
    public CRNNEventDetector(NeuralNetworkArchitecture<T> architecture, string modelPath, CRNNEventDetectorOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new CRNNEventDetectorOptions();
        ValidateOptions(_options);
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

    /// <summary>Creates a CRNNEventDetector for native training mode with the default objective.</summary>
    /// <remarks>
    /// Kept as its own three-parameter constructor rather than relying on the defaulted
    /// parameter below: a defaulted parameter is a compile-time convenience but only ONE CLR
    /// signature, so adding it removed the arity already-compiled callers bind to and they
    /// would fail with MissingMethodException.
    /// </remarks>
    public CRNNEventDetector(
        NeuralNetworkArchitecture<T> architecture,
        CRNNEventDetectorOptions? options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
        : this(architecture, options, optimizer, null)
    {
    }

    /// <summary>Creates a CRNN SED model for native training mode.</summary>
    public CRNNEventDetector(NeuralNetworkArchitecture<T> architecture, CRNNEventDetectorOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new BinaryCrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new CRNNEventDetectorOptions();
        ValidateOptions(_options);
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        base.NumMels = _options.NumMels;
        ClassLabels = _options.CustomLabels ?? AudioSetLabels;
        _melSpectrogram = new MelSpectrogram<T>(sampleRate: _options.SampleRate, nMels: _options.NumMels,
            nFft: _options.FftSize, hopLength: _options.HopLength, fMin: _options.FMin, fMax: _options.FMax, logMel: true);
        InitializeLayers();
    }

    internal static async Task<CRNNEventDetector<T>> CreateAsync(CRNNEventDetectorOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new CRNNEventDetectorOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("crnn_sed", $"crnn_sed_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        int outputSize = (options.CustomLabels ?? AudioSetLabels).Length;
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.CNNChannels[^1], outputSize: outputSize);
        return new CRNNEventDetector<T>(arch, mp, options);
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
            var melSpec = _melSpectrogram?.Forward(windows[windowIdx]) ??
                throw new InvalidOperationException("MelSpectrogram not initialized.");
            var scores = ClassifyWindow(melSpec);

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
            var melSpec = _melSpectrogram?.Forward(windows[w]) ??
                throw new InvalidOperationException("MelSpectrogram not initialized.");
            rows.Add(AudioEventDetectionOps.ScoreRow(ClassifyWindow(melSpec), ClassLabels.Count));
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
        return new CRNNStreamingSession(this, sampleRate, threshold);
    }

    #endregion

    #region NeuralNetworkBase Implementation

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        var custom = Architecture.Layers is { Count: > 0 } supplied ? supplied : null;
        int blocks = _options.CNNChannels.Length;
        _graphBidirectional = _options.Bidirectional;
        _graphPoolSizes = (int[])_options.PoolSizes.Clone();
        _graphNumMels = _options.NumMels;
        _sequentialLayers = custom is not null && !IsCrnnLayout(custom, _graphBidirectional, out blocks);

        // The frequency pooling only runs in the CRNN graph, so only that graph has to leave a bin after every block.
        // Checked before Layers is touched, so a rejected model never claims the architecture's layers.
        if (!_sequentialLayers && Enumerable.Range(0, blocks).Aggregate(_graphNumMels, (bins, block) => bins / PoolSize(block)) < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.PoolSizes), string.Join(", ", _graphPoolSizes),
                $"Pooling {_graphNumMels} mel bins by these factors in {blocks} blocks leaves no bins.");

        if (custom is not null) Layers.AddRange(custom);
        else Layers.AddRange(LayerHelper<T>.CreateDefaultCRNNEventDetectorLayers(
            cnnChannels: _options.CNNChannels, rnnHiddenSize: _options.RNNHiddenSize,
            numRNNLayers: _options.NumRNNLayers, numClasses: ClassLabels.Count,
            dropoutRate: _options.DropoutRate, cnnKernelSize: _options.CNNKernelSize,
            poolSize: _graphPoolSizes[0], bidirectional: _graphBidirectional));
    }

    private int PoolSize(int block) => _graphPoolSizes[Math.Min(block, _graphPoolSizes.Length - 1)];

    /// <summary>
    /// Whether <paramref name="layers"/> is laid out as the CRNN graph that
    /// <c>LayerHelper&lt;T&gt;.CreateDefaultCRNNEventDetectorLayers</c> builds:
    /// convolution, batch-norm and activation blocks (each optionally followed by dropout; every convolution has stride
    /// one and "same" padding, so it keeps every frame), recurrent layers (a GRU,
    /// paired with a reversed-frame GRU when <paramref name="bidirectional"/>, optionally followed by dropout; every
    /// GRU returning the whole sequence), and a
    /// final frame-wise linear layer. Such a list runs through the CRNN graph; any other list runs in sequence.
    /// </summary>
    private static bool IsCrnnLayout(IReadOnlyList<ILayer<T>> layers, bool bidirectional, out int blocks)
    {
        int i = 0, count = layers.Count, recurrent = 0;
        blocks = 0;
        while (i < count && layers[i] is ConvolutionalLayer<T> conv)
        {
            // The graph promises one prediction per input frame, so a convolution that strides or pads differently
            // (and so changes the frame count) belongs to a different model and keeps the sequential route.
            if (conv.Stride != 1 || conv.KernelSize % 2 == 0 || conv.Padding != conv.KernelSize / 2)
                return false;
            if (i + 2 >= count || layers[i + 1] is not BatchNormalizationLayer<T> || layers[i + 2] is not ActivationLayer<T>)
                return false;
            i += 3;
            blocks++;
            if (i < count && layers[i] is DropoutLayer<T>) i++;
        }

        // Every GRU must return the whole sequence: the graph is frame-level, so a final-state GRU belongs to a
        // different model and keeps the sequential route.
        while (i < count && layers[i] is GRULayer<T> { ReturnsSequences: true })
        {
            i++;
            if (bidirectional)
            {
                if (i >= count || layers[i] is not GRULayer<T> { ReturnsSequences: true }) return false;
                i++;
            }

            recurrent++;
            if (i < count && layers[i] is DropoutLayer<T>) i++;
        }

        return blocks > 0 && recurrent > 0 && i == count - 1 && layers[i] is FullyConnectedLayer<T> or DenseLayer<T>;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        // Frame-level logits, then a per-class sigmoid (Cakir et al. 2017): sound event detection is multi-label,
        // so inference returns each event's presence probability, which Detect compares with Options.Threshold.
        // Training runs on the raw logits with BCE-with-logits, as AudioEventDetector and FDYSED do.
        return Engine.Sigmoid(Logits(input));
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Logits(input);

    /// <summary>
    /// Smooths the frame-level targets by <see cref="CRNNEventDetectorOptions.LabelSmoothing"/>: each binary label y
    /// becomes y (1 - e) + e / 2, so a sigmoid output is never pushed to exactly 0 or 1.
    /// </summary>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
    {
        double smoothing = _options.LabelSmoothing;
        if (target is null || smoothing <= 0.0) return (input, target);
        return (input, Engine.TensorAddScalar(Engine.TensorMultiplyScalar(target, NumOps.FromDouble(1.0 - smoothing)),
            NumOps.FromDouble(smoothing / 2.0)));
    }

    /// <summary>
    /// The frame-level logits of a log mel spectrogram: [frames, mels] gives [frames, classes] and
    /// [batch, frames, mels] gives [batch, frames, classes].
    /// </summary>
    /// <remarks>
    /// Cakir et al. (2017, section 3): convolutional blocks whose max pooling acts on the frequency axis only, so
    /// every frame survives; the feature maps of each frame are stacked into one vector; recurrent layers run over
    /// the frames (a forward GRU, plus a GRU over the reversed frames when bidirectional, concatenated); a
    /// frame-wise classifier gives one logit per class.
    /// </remarks>
    private Tensor<T> Logits(Tensor<T> input)
    {
        if (_sequentialLayers)
        {
            var chained = input;
            foreach (var layer in Layers) chained = layer.Forward(chained);
            return chained;
        }

        int rank = input.Shape.Length;
        if (rank is < 2 or > 4)
            throw new ArgumentException($"CRNNEventDetector expects a [frames, mels] or [batch, frames, mels] log mel spectrogram; got rank {rank}.", nameof(input));
        var x = rank switch
        {
            2 => Engine.Reshape(input, new[] { 1, 1, input.Shape[0], input.Shape[1] }),
            3 => Engine.Reshape(input, new[] { input.Shape[0], 1, input.Shape[1], input.Shape[2] }),
            _ => input,
        };
        if (x.Shape[3] != _graphNumMels)
            throw new ArgumentException(
                $"CRNNEventDetector was configured for {_graphNumMels} mel bins (NumMels) but received {x.Shape[3]}.", nameof(input));

        // The layout is checked when the layers are installed (IsCrnnLayout), so the walk goes by layer type.
        int cursor = 0, block = 0;
        while (Layers[cursor] is ConvolutionalLayer<T>)
        {
            x = Layers[cursor++].Forward(x);   // convolution
            // Absent once inference has folded it into the convolution (NeuralNetworkBase.FoldBatchNormForInference).
            if (Layers[cursor] is BatchNormalizationLayer<T>) x = Layers[cursor++].Forward(x);
            x = Layers[cursor++].Forward(x);   // ReLU
            x = PoolFrequency(x, PoolSize(block++));
            if (Layers[cursor] is DropoutLayer<T>) x = Layers[cursor++].Forward(x);
        }

        int batch = x.Shape[0], channels = x.Shape[1], frames = x.Shape[2], bins = x.Shape[3];
        x = Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 1, 3 }), new[] { batch, frames, channels * bins });

        while (Layers[cursor] is GRULayer<T>)
        {
            var forward = Layers[cursor++].Forward(x);
            if (_graphBidirectional)
            {
                var backward = Engine.TensorFlip(Layers[cursor++].Forward(Engine.TensorFlip(x, new[] { 1 })), new[] { 1 });
                forward = Engine.TensorConcatenate(new[] { forward, backward }, 2);
            }

            x = forward;
            if (Layers[cursor] is not DropoutLayer<T>) continue;
            // The units left out stay the same along a sequence (Gal and Ghahramani, as the paper has it).
            var kept = Layers[cursor++].Forward(Tensor<T>.CreateDefault(new[] { batch, 1, x.Shape[2] }, NumOps.One));
            if (IsTrainingMode) x = Engine.TensorMultiply(x, Engine.TensorBroadcastTo(kept, x._shape));
        }

        var logits = Layers[cursor].Forward(x);
        return rank == 2 ? Engine.Reshape(logits, new[] { logits.Shape[1], logits.Shape[2] }) : logits;
    }

    /// <summary>
    /// Sizes every lazy layer with one pass of a single silent frame through the real graph. The base walk feeds the
    /// architecture's shape through <see cref="NeuralNetworkBase{T}.Layers"/> in sequence, which is wrong here: the
    /// frequency pooling, the frame stacking and the backward GRU's concatenation sit between the layers, so the walk
    /// would size the classifier for one direction's width.
    /// </summary>
    protected override void ResolveLazyLayerShapes()
    {
        if (_shapesWarmed || _warmingShapes || _options is null || !_useNativeMode) return;
        if (_sequentialLayers)
        {
            // The base resolver keeps its own state: a pass it defers or that fails stays eligible to run again.
            base.ResolveLazyLayerShapes();
            return;
        }

        _warmingShapes = true; // the training-mode switch below cannot re-enter
        try
        {
            bool wasTraining = IsTrainingMode;
            if (wasTraining) SetTrainingMode(false);
            try
            {
                using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                Logits(new Tensor<T>(new[] { 1, 1, _graphNumMels }));
            }
            finally
            {
                if (wasTraining) SetTrainingMode(true);
            }

            // Only a pass that completed (mode restored included) sizes the layers; a failed one runs again next time.
            _shapesWarmed = true;
        }
        finally
        {
            _warmingShapes = false;
        }
    }

    /// <summary>
    /// Max pooling over the frequency axis of [batch, channels, frames, bins] by <paramref name="poolSize"/>, frames
    /// untouched; trailing bins that do not fill a window are dropped (floor mode).
    /// </summary>
    private Tensor<T> PoolFrequency(Tensor<T> x, int poolSize)
    {
        if (poolSize == 1) return x;
        int batch = x.Shape[0], channels = x.Shape[1], frames = x.Shape[2], bins = x.Shape[3];
        int pooled = bins / poolSize;
        if (pooled == 0)
            throw new InvalidOperationException(
                $"Frequency pooling by {poolSize} leaves no bins of {bins}; use more mel bins, smaller PoolSizes or fewer blocks.");
        if (pooled * poolSize != bins)
            x = Engine.TensorSlice(x, new[] { 0, 0, 0, 0 }, new[] { batch, channels, frames, pooled * poolSize });
        var windows = Engine.Reshape(x, new[] { batch, channels, frames, pooled, poolSize });
        return Engine.ReduceMax(windows, new[] { 4 }, keepDims: false);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        if (_melSpectrogram is null) throw new InvalidOperationException("MelSpectrogram not initialized.");
        return _melSpectrogram.Forward(rawAudio);
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
        => AudioEventDetectionOps.SigmoidDetached(Engine, modelOutput);

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "CRNNEventDetector-Native" : "CRNNEventDetector-ONNX",
            Description = $"CRNN for Sound Event Detection {_options.Variant} (Cakir et al., 2017)",
            Complexity = _options.CNNChannels.Length + _options.NumRNNLayers
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["CNNChannels"] = string.Join(",", _options.CNNChannels);
        m.AdditionalInfo["RNNHiddenSize"] = _options.RNNHiddenSize.ToString();
        m.AdditionalInfo["NumClasses"] = ClassLabels.Count.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    /// <summary>
    /// The window's score per class: the largest frame-level probability of the class in the window.
    /// </summary>
    private T[] ClassifyWindow(Tensor<T> melSpec)
    {
        // The CRNN graph takes the window's frames; a custom sequential stack takes the flattened window, the input
        // it has always been given.
        var frames = AudioEventDetectionOps.Frames(Engine, melSpec);
        Tensor<T> probabilities;
        if (IsOnnxMode && OnnxEncoder is not null)
        {
            probabilities = Engine.Sigmoid(OnnxEncoder.Run(Engine.Reshape(frames, [1, 1, frames.Shape[0], frames.Shape[1]])));
        }
        else if (_useNativeMode)
        {
            // PredictCore already applies the per-class sigmoid.
            probabilities = Predict(_sequentialLayers ? AudioEventDetectionOps.Flatten(Engine, melSpec) : frames);
        }
        else
        {
            throw new InvalidOperationException(
                "No model available for classification. Provide an ONNX model path or use native training mode.");
        }

        return AudioEventDetectionOps.WindowScores(Engine, probabilities, ClassLabels.Count);
    }

    /// <summary>
    /// Throws when an option cannot produce a working detector.
    /// </summary>
    private static void ValidateOptions(CRNNEventDetectorOptions options)
    {
        static void Positive(int value, string name)
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        }
        static void UnitInterval(double value, string name, bool includeOne)
        {
            if (double.IsNaN(value) || value < 0.0 || (includeOne ? value > 1.0 : value >= 1.0))
                throw new ArgumentOutOfRangeException(name, value, $"{name} must lie in [0, 1{(includeOne ? "]" : ")")}.");
        }

        Positive(options.SampleRate, nameof(options.SampleRate));
        Positive(options.FftSize, nameof(options.FftSize));
        Positive(options.HopLength, nameof(options.HopLength));
        Positive(options.NumMels, nameof(options.NumMels));
        if (options.FMin < 0 || options.FMin >= options.FMax || options.FMax > options.SampleRate / 2)
            throw new ArgumentOutOfRangeException(nameof(options.FMax), options.FMax,
                $"The mel band must satisfy 0 <= FMin ({options.FMin}) < FMax ({options.FMax}) <= SampleRate / 2 ({options.SampleRate / 2}).");
        if (options.CNNChannels is null || options.CNNChannels.Length == 0 || options.CNNChannels.Any(c => c <= 0))
            throw new ArgumentException("CNNChannels must hold at least one positive channel count.", nameof(options.CNNChannels));
        if (options.CNNKernelSize <= 0 || options.CNNKernelSize % 2 == 0)
            throw new ArgumentOutOfRangeException(nameof(options.CNNKernelSize), options.CNNKernelSize,
                "CNNKernelSize must be a positive odd number, so \"same\" padding keeps every frame.");
        if (options.PoolSizes is null || options.PoolSizes.Length == 0 || options.PoolSizes.Any(p => p <= 0))
            throw new ArgumentException("PoolSizes must hold at least one positive factor.", nameof(options.PoolSizes));
        Positive(options.RNNHiddenSize, nameof(options.RNNHiddenSize));
        Positive(options.NumRNNLayers, nameof(options.NumRNNLayers));
        UnitInterval(options.Threshold, nameof(options.Threshold), includeOne: true);
        // Batch and streaming detection both convert the window to an int sample count, so it must fit in one.
        double windowSamples = options.DetectionWindowSize * options.SampleRate;
        if (double.IsNaN(windowSamples) || windowSamples < 1.0 || windowSamples > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(options.DetectionWindowSize), options.DetectionWindowSize,
                "DetectionWindowSize must span between 1 and Int32.MaxValue samples.");
        UnitInterval(options.WindowOverlap, nameof(options.WindowOverlap), includeOne: false);
        UnitInterval(options.DropoutRate, nameof(options.DropoutRate), includeOne: false);
        UnitInterval(options.LabelSmoothing, nameof(options.LabelSmoothing), includeOne: false);
        if (double.IsNaN(options.LearningRate) || double.IsInfinity(options.LearningRate) || options.LearningRate <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(options.LearningRate), options.LearningRate,
                "LearningRate must be finite and positive.");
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

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(CRNNEventDetector<T>)); }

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

    private sealed class CRNNStreamingSession : IStreamingEventDetectionSession<T>
    {
        private readonly CRNNEventDetector<T> _detector;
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

        public CRNNStreamingSession(CRNNEventDetector<T> detector, int sampleRate, T threshold)
        {
            _detector = detector; _sampleRate = sampleRate; _threshold = threshold;
            _buffer = []; _newEvents = []; _currentState = new Dictionary<string, T>();
            _windowSamples = (int)(detector._options.DetectionWindowSize * sampleRate);
            foreach (var label in detector.ClassLabels) _currentState[label] = detector.NumOps.Zero;
        }

        public void FeedAudio(Tensor<T> audioChunk)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(CRNNStreamingSession));
            List<AudioEvent<T>>? eventsToRaise = null;
            lock (_lock)
            {
                if (_disposed) throw new ObjectDisposedException(nameof(CRNNStreamingSession));
                _buffer.AddRange(audioChunk.ToArray());
                while (_buffer.Count >= _windowSamples)
                {
                    var window = new Tensor<T>(_buffer.GetRange(0, _windowSamples).ToArray(), [_windowSamples]);
                    var melSpec = _detector._melSpectrogram?.Forward(window) ??
                        throw new InvalidOperationException("MelSpectrogram not initialized.");
                    var scores = _detector.ClassifyWindow(melSpec);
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
