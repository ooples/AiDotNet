using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Speaker;

/// <summary>
/// pyannote 3.x end-to-end speaker diarization model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// pyannote.audio 3.x (Plaquet &amp; Bredin, ASRU 2023) is a state-of-the-art speaker
/// diarization pipeline using end-to-end neural segmentation with PyanNet architecture.
/// It segments audio into speaker turns, supports overlapping speech detection, and
/// achieves 11.2% DER on AMI Mix-Headset benchmark.
/// </para>
/// <para>
/// <b>For Beginners:</b> pyannote figures out "who spoke when" in a recording with
/// multiple speakers. It's like automatically labeling a meeting transcript with
/// "Speaker A: 0:00-0:15, Speaker B: 0:15-0:45..." It can even detect when two people
/// talk at the same time (overlapping speech).
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 160000, outputSize: 7);
/// var model = new PyAnnote&lt;float&gt;(arch, "pyannote_segmentation.onnx");
/// var result = model.Diarize(meetingAudio);
/// foreach (var seg in result.Segments) Console.WriteLine($"{seg.Speaker}: {seg.StartTime:F1}s - {seg.EndTime:F1}s");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Powerset Multi-class Cross Entropy Loss for Neural Speaker Diarization", "https://doi.org/10.48550/arXiv.2310.13025", Year = 2023, Authors = "Alexis Plaquet, Hervé Bredin")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.001, DecayRate = 0.5,
                StepSize = 30,
                Schedule = LearningRateSchedulerType.ReduceOnPlateau, ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Plaquet and Bredin 2023, Sec. 4: speaker segmentation models are trained "
                        + "using the Adam optimizer at an initial learning rate of 1e-3, with a "
                        + "scheduler that divides the learning rate by 2 after 30 epochs with no "
                        + "improvement on the validation metric (the plateau schedule's patience, not a stopping rule: "
                        + "training runs for at most one hundred hours and keeps the best checkpoint). This model defaults to AdamW; declaring "
                        + "the paper's Adam is not a downgrade here, because with no weight decay stated "
                        + "the two are numerically identical.")]
public partial class PyAnnote<T> : SpeakerRecognitionBase<T>, ISpeakerDiarizer<T>
{
    #region Fields

    private readonly PyAnnoteOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly SpeakerPowerset _powerset;
    private ISpeakerEmbeddingExtractor<T>? _embedder;
    private SpeakerEmbeddingExtractor<T>? _ownEmbedder;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region ISpeakerDiarizer Properties

    /// <inheritdoc />
    public new int SampleRate => _options.SampleRate;
    /// <inheritdoc />
    public double MinSegmentDuration => _options.MinSegmentDuration;
    /// <inheritdoc />
    public bool SupportsOverlapDetection => _options.EnableOverlapDetection;
    /// <inheritdoc />
    public new bool IsOnnxMode => !_useNativeMode && OnnxEncoder is not null;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a pyannote diarization model in ONNX inference mode.
    /// </summary>
    public PyAnnote(NeuralNetworkArchitecture<T> architecture, string modelPath, PyAnnoteOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new PyAnnoteOptions();
        _powerset = new SpeakerPowerset(_options.MaxSpeakersPerChunk);
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        EmbeddingDimension = _options.EmbeddingDim;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a pyannote diarization model in native training mode.
    /// </summary>
    public PyAnnote(NeuralNetworkArchitecture<T> architecture, PyAnnoteOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, architecture?.Layers is { Count: > 0 } ? null
            : new PowersetDiarizationLoss<T>(new SpeakerPowerset((options ?? new PyAnnoteOptions()).MaxSpeakersPerChunk)))
    {
        _options = options ?? new PyAnnoteOptions();
        _powerset = new SpeakerPowerset(_options.MaxSpeakersPerChunk);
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
        EmbeddingDimension = _options.EmbeddingDim;
        InitializeLayers();
    }

    internal static async Task<PyAnnote<T>> CreateAsync(PyAnnoteOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new PyAnnoteOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("pyannote", "pyannote_segmentation.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: (int)Math.Round(options.ChunkDurationSeconds * options.SampleRate),
            outputSize: new SpeakerPowerset(options.MaxSpeakersPerChunk).Sets.Count);
        return new PyAnnote<T>(arch, mp, options);
    }

    #endregion

    #region ISpeakerDiarizer

    /// <inheritdoc />
    /// <remarks>
    /// <para>pyannote's pipeline: overlapping chunks are segmented, the speakers of all chunks are clustered by their voices, and the chunks are laid
    /// over each other. Without a network for voices (<see cref="SetEmbedder"/>, <c>EmbeddingModelPath</c>) speakers are followed from chunk to
    /// chunk by who talks when, so someone who comes back after a pause longer than a chunk counts as new.</para>
    /// <para>The network has to be trained, or loaded with the authors' weights, before its answers mean anything.</para>
    /// </remarks>
    public DiarizationResult<T> Diarize(Tensor<T> audio, int? numSpeakers = null, int minSpeakers = 1, int maxSpeakers = 10)
    {
        ThrowIfDisposed();
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        int most = numSpeakers ?? _options.MaxSpeakers ?? maxSpeakers, fewest = numSpeakers ?? Math.Min(minSpeakers, most);
        if (most < 1) throw new ArgumentOutOfRangeException(nameof(maxSpeakers), most, "A recording needs at least one speaker.");
        var samples = audio.ToArray();
        var segments = samples.Length == 0 ? new List<SpeakerSegment<T>>() : Segments(samples, fewest, most);

        double totalDuration = (double)samples.Length / _options.SampleRate;
        var speakerLabels = segments.Select(s => s.Speaker).Distinct().ToList();
        return new DiarizationResult<T>
        {
            Segments = segments,
            NumSpeakers = speakerLabels.Count,
            SpeakerLabels = speakerLabels,
            TotalDuration = totalDuration,
            OverlapRegions = _options.EnableOverlapDetection ? DetectOverlaps(segments) : Array.Empty<OverlapRegion<T>>(),
            SpeakerStats = ComputeSpeakerStatistics(segments, totalDuration)
        };
    }

    [AiDotNet.Attributes.ScalarKernel("One confidence per turn of a speaker.")]
    private List<SpeakerSegment<T>> Segments(T[] samples, int fewest, int most)
    {
        int rate = _options.SampleRate, size = (int)Math.Round(_options.ChunkDurationSeconds * rate), hop = (int)Math.Round(_options.ChunkStepSeconds * rate);
        if (size <= 0) throw new InvalidOperationException($"ChunkDurationSeconds must be positive, got {_options.ChunkDurationSeconds}.");
        if (hop <= 0 || hop > size) throw new InvalidOperationException($"ChunkStepSeconds must be positive and at most a chunk, got {_options.ChunkStepSeconds}.");
        var starts = new List<int> { 0 };
        while (starts[^1] + size < samples.Length) starts.Add(starts[^1] + hop);

        // The last chunk is filled up with silence.
        var active = new bool[starts.Count][][];
        for (int c = 0; c < starts.Count; c++)
        {
            var chunk = new T[size];
            Array.Copy(samples, starts[c], chunk, 0, Math.Min(size, samples.Length - starts[c]));
            active[c] = Activity(new Tensor<T>(chunk, new[] { size }));
        }

        // Samples from one frame to the next, and those of a frame.
        int count = active[0].Length;
        bool published = count == PyanNetLayer<T>.Frames(size);
        double step = published ? PyanNetLayer<T>.FrameStep : (double)size / count, length = published ? PyanNetLayer<T>.FrameLength : step;
        if (!active.Any(chunk => chunk.Any(row => row.Any(on => on)))) return new List<SpeakerSegment<T>>();

        var first = starts.Select(start => (int)Math.Round(start / step)).ToArray();
        int[][] owners;
        if (Embedder() is { } embedder)
        {
            var voices = active.Select((chunk, c) => Enumerable.Range(0, chunk[0].Length)
                .Select(s => Voice(embedder, samples, starts[c], chunk, s, step, length)).ToArray()).ToArray();
            owners = PowersetDiarization.Cluster(voices, _options.ClusteringThreshold, fewest, most);
        }
        else
        {
            owners = PowersetDiarization.Stitch(active, first, most);
        }

        int frames = (int)Math.Round(samples.Length / step) + 1, together = _options.EnableOverlapDetection ? most : 1;
        double end = (double)samples.Length / rate;
        double Time(int frame) => Math.Min(end, ((frame * step) + (length / 2)) / rate);
        var names = new List<int>();
        var segments = new List<SpeakerSegment<T>>();
        foreach (var turn in PowersetDiarization.Reconstruct(active, first, owners, frames, together))
        {
            var (from, to) = (Time(turn.Start), Time(turn.End));
            if (to <= from || to - from < _options.MinSegmentDuration) continue;
            if (!names.Contains(turn.Speaker)) names.Add(turn.Speaker);
            segments.Add(new SpeakerSegment<T>
            {
                Speaker = $"Speaker_{names.IndexOf(turn.Speaker)}",
                StartTime = from,
                EndTime = to,
                Confidence = NumOps.FromDouble(turn.Confidence)
            });
        }

        return segments;
    }

    // Who talks in every frame of a chunk.
    private bool[][] Activity(Tensor<T> chunk)
    {
        var scores = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(Engine.Reshape(chunk, new[] { 1, 1, chunk.Length })) : Predict(PreprocessAudio(chunk));
        int classes = scores.Shape[scores.Rank - 1];
        if (scores.Length == 0) throw new InvalidOperationException("The segmentation network returned no frames.");
        var values = ConversionsHelper.ToDoubles<T>(scores.ToArray());
        if (classes == _powerset.Sets.Count) return _powerset.Decode(values);

        // One score per speaker: the probability to be talking.
        return Enumerable.Range(0, scores.Length / classes).Select(f => Enumerable.Range(0, classes).Select(s => values[(f * classes) + s] > 0.5).ToArray()).ToArray();
    }

    // The embedding of what one speaker says in a chunk: where nobody else talks, if that is half a second or more.
    private double[]? Voice(ISpeakerEmbeddingExtractor<T> embedder, T[] samples, int start, bool[][] chunk, int speaker, double step, double length)
    {
        List<T> Said(Func<bool[], bool> counts)
        {
            var said = new List<T>();
            for (int f = 0; f < chunk.Length; f++)
            {
                if (!counts(chunk[f])) continue;
                double middle = start + (f * step) + (length / 2);
                int from = f == 0 ? start : (int)Math.Round(middle - (step / 2));
                int to = f == chunk.Length - 1 ? start + (int)Math.Round((f * step) + length) : (int)Math.Round(middle + (step / 2));
                for (int n = from; n < Math.Min(to, samples.Length); n++) said.Add(samples[n]);
            }

            return said;
        }

        int least = _options.SampleRate / 2;
        var voice = Said(row => row[speaker] && row.Count(on => on) == 1);
        if (voice.Count < least) voice = Said(row => row[speaker]);
        if (voice.Count == 0) return null;
        // Less than half a second is repeated until it is that long.
        for (int n = 0; voice.Count < least; n++) voice.Add(voice[n]);
        return ConversionsHelper.ToDoubles<T>(embedder.ExtractEmbedding(new Tensor<T>(voice.ToArray(), new[] { voice.Count })).ToArray());
    }

    /// <summary>Sets the network that turns a voice into an embedding, by which the same speaker is found again.</summary>
    /// <param name="embedder">The network, for the same sample rate; null for the one at <c>EmbeddingModelPath</c>, if any.</param>
    /// <remarks>
    /// <para>The caller keeps the network and disposes of it. A copy of this model starts without it.</para>
    /// <para><b>For Beginners:</b> An embedding is a fingerprint of a voice. With it, someone who speaks at the start and again an hour later
    /// is recognized as the same person.</para>
    /// </remarks>
    public void SetEmbedder(ISpeakerEmbeddingExtractor<T>? embedder)
    {
        ThrowIfDisposed();
        _embedder = embedder;
    }

    /// <summary>Loads the authors' weights.</summary>
    /// <param name="read">Returns the values of a parameter of their <c>PyanNet</c>, given its name and shape.</param>
    public void LoadTorchWeights(Func<string, int[], double[]> read)
    {
        ThrowIfDisposed();
        if (Network is not { } network) throw new InvalidOperationException("Only the published network can load the authors' weights.");
        network.LoadTorchWeights(new TorchStateDictLoader<T>(read, Engine));
    }

    private PyanNetLayer<T>? Network => Layers.Count > 0 ? Layers[0] as PyanNetLayer<T> : null;

    private ISpeakerEmbeddingExtractor<T>? Embedder()
    {
        if (_embedder is not null || _options.EmbeddingModelPath is not { Length: > 0 } path) return _embedder;
        return _ownEmbedder ??= new SpeakerEmbeddingExtractor<T>(
            new NeuralNetworkArchitecture<T>(inputFeatures: _options.EmbeddingDim, outputSize: _options.EmbeddingDim), path,
            new SpeakerEmbeddingOptions { SampleRate = _options.SampleRate, EmbeddingDimension = _options.EmbeddingDim, OnnxOptions = _options.OnnxOptions });
    }

    // Recordings [batch, samples]; one alone or a channel axis is taken too.
    private Tensor<T> Scored(Tensor<T> input, Func<Tensor<T>, Tensor<T>> run)
    {
        if (Network is null) return run(input);
        int length = input.Shape[input.Rank - 1];
        if (input.Rank == 2) return run(input);
        var scores = run(Engine.Reshape(input, new[] { length == 0 ? 1 : input.Length / length, length }));
        return input.Rank > 1 ? scores : Engine.Reshape(scores, new[] { scores.Shape[1], scores.Shape[2] });
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Scored(input, base.ForwardForTraining);

    /// <inheritdoc />
    public Task<DiarizationResult<T>> DiarizeAsync(Tensor<T> audio, int? numSpeakers = null, int minSpeakers = 1, int maxSpeakers = 10, CancellationToken cancellationToken = default)
        => Task.Run(() => { cancellationToken.ThrowIfCancellationRequested(); return Diarize(audio, numSpeakers, minSpeakers, maxSpeakers); }, cancellationToken);

    /// <inheritdoc />
    public DiarizationResult<T> DiarizeWithKnownSpeakers(Tensor<T> audio, IReadOnlyList<SpeakerProfile<T>> knownSpeakers, bool allowUnknownSpeakers = true)
    {
        ThrowIfDisposed();
        // First diarize without known speakers
        var result = Diarize(audio, maxSpeakers: Math.Max(knownSpeakers.Count, 10));

        // Extract embeddings for each detected speaker
        var speakerEmbeddings = ExtractSpeakerEmbeddings(audio, result);

        // Match detected speakers to known profiles
        var labelMap = new Dictionary<string, string>();
        int unknownCount = 0;
        // The clusters' distance as a cosine similarity.
        var threshold = Tensor<T>.CreateDefault([1], NumOps.FromDouble(1 - (_options.ClusteringThreshold * _options.ClusteringThreshold / 2)));
        foreach (var kvp in speakerEmbeddings)
        {
            string bestMatch = allowUnknownSpeakers ? $"Unknown_{unknownCount++}" : "Unknown";

            // The first known profile whose cosine similarity beats the clustering threshold and every
            // earlier profile (NaN never wins)
            var sims = new T[knownSpeakers.Count];
            for (int k = 0; k < sims.Length; k++)
                sims[k] = ComputeCosineSimilarity(kvp.Value, knownSpeakers[k].Embedding);
            if (sims.Length > 0)
            {
                int best = AudioEngineOps.FirstArgMaxSequential(
                    Engine, Engine.Concat(new[] { threshold, new Tensor<T>(sims, [sims.Length]) }, 0));
                if (best > 0)
                    bestMatch = knownSpeakers[best - 1].SpeakerId;
            }
            labelMap[kvp.Key] = bestMatch;
        }

        // Remap segment labels
        var remappedSegments = result.Segments.Select(s => new SpeakerSegment<T>
        {
            Speaker = labelMap.TryGetValue(s.Speaker, out var mapped) ? mapped : s.Speaker,
            StartTime = s.StartTime,
            EndTime = s.EndTime,
            Confidence = s.Confidence
        }).ToList();

        var newLabels = remappedSegments.Select(s => s.Speaker).Distinct().ToList();
        double totalDuration = (double)audio.Length / _options.SampleRate;
        return new DiarizationResult<T>
        {
            Segments = remappedSegments,
            NumSpeakers = newLabels.Count,
            SpeakerLabels = newLabels,
            TotalDuration = totalDuration,
            OverlapRegions = result.OverlapRegions,
            SpeakerStats = ComputeSpeakerStatistics(remappedSegments, totalDuration)
        };
    }

    /// <inheritdoc />
    public IReadOnlyDictionary<string, Tensor<T>> ExtractSpeakerEmbeddings(Tensor<T> audio, DiarizationResult<T> diarizationResult)
    {
        ThrowIfDisposed();
        var embedder = Embedder() ?? throw new InvalidOperationException(
            "Segmentation does not tell voices apart: call SetEmbedder or set EmbeddingModelPath to extract speaker embeddings.");
        var result = new Dictionary<string, Tensor<T>>();
        foreach (var label in diarizationResult.SpeakerLabels)
        {
            var speakerSegs = diarizationResult.Segments.Where(s => s.Speaker == label).ToList();
            var embeddings = new List<Tensor<T>>();
            foreach (var seg in speakerSegs)
            {
                int start = (int)(seg.StartTime * _options.SampleRate);
                int end = Math.Min((int)(seg.EndTime * _options.SampleRate), audio.Length);
                int len = end - start;
                if (len < _options.SampleRate * 0.5) continue;
                var segAudio = AudioSpan(audio, start, len);
                Tensor<T> emb = embedder.ExtractEmbedding(segAudio);
                embeddings.Add(emb);
            }
            if (embeddings.Count == 0 && Joined(audio, speakerSegs) is { } joined) embeddings.Add(embedder.ExtractEmbedding(joined));
            if (embeddings.Count > 0) result[label] = AggregateEmbeddings(embeddings);
        }
        return result;
    }

    // Someone who never talks for half a second: their turns one after another, repeated until they are that long.
    private Tensor<T>? Joined(Tensor<T> audio, List<SpeakerSegment<T>> turns)
    {
        var samples = audio.ToArray();
        var said = turns.SelectMany(turn =>
        {
            int from = (int)(turn.StartTime * _options.SampleRate);
            return samples.Skip(from).Take((int)(turn.EndTime * _options.SampleRate) - from);
        }).ToList();
        if (said.Count == 0) return null;
        for (int n = 0; said.Count < _options.SampleRate / 2; n++) said.Add(said[n]);
        return new Tensor<T>(said.ToArray(), new[] { said.Count });
    }

    /// <inheritdoc />
    public DiarizationResult<T> RefineDiarization(Tensor<T> audio, DiarizationResult<T> previousResult, T mergeThreshold)
    {
        ThrowIfDisposed();
        double threshold = NumOps.ToDouble(mergeThreshold);

        // Re-diarize with adjusted clustering
        var origThreshold = _options.ClusteringThreshold;
        _options.ClusteringThreshold = threshold;
        try
        {
            return Diarize(audio);
        }
        finally
        {
            _options.ClusteringThreshold = origThreshold;
        }
    }

    #endregion

    #region NeuralNetworkBase

    /// <summary>
    /// Serializes native execution, so only one caller at a time is inside a forward or a training
    /// step on this instance.
    /// </summary>
    /// <remarks>
    /// IsTrainingMode is state SHARED BY EVERY LAYER of the instance, and both <c>PredictCore</c> and
    /// <c>Train</c> write it and then restore it. Two concurrent calls interleave those writes:
    /// <c>Train</c>'s <c>finally</c> can set the mode back while a <c>PredictCore</c> is midway through
    /// its layer loop, so dropout switches on partway through an inference and the result depends on
    /// timing. <c>DiarizeAsync</c> makes that reachable -- nothing stops a caller from awaiting several
    /// diarizations of the same model at once.
    ///
    /// A <c>NoGradScope</c> does not help here: it governs whether the tape records, not what mode the
    /// layers are in. The gate has to be a real lock, and it has to be the SAME lock for both methods.
    /// </remarks>
    private readonly object _executionGate = new();

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreatePyAnnoteLayers(
            _options.SampleRate, _options.SincNetFilters, _options.LSTMHiddenSize, _options.NumLSTMLayers, _options.LinearDim,
            _powerset.Sets.Count, _options.DropoutRate));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);

        // Predict means inference: flip to eval mode so stateful layers behave deterministically. The
        // network may drop out between its LSTMs, and IsTrainingMode is
        // true on construction, so without this two Predict calls on the same input return different
        // embeddings (SameInput_SameEmbedding). The base PredictCore applies this guard, but this
        // override replaces it, so it must repeat it. Restore the prior mode so a Predict mid-training
        // does not permanently flip the network out of training mode. Mirrors PyTorch nn.Module.eval().
        // Under _executionGate for the reason in its declaration: IsTrainingMode is per-instance
        // state, so the save/restore below is only safe if nothing else is executing on this instance.
        // NoGradScope does not cover it -- that governs tape recording, not layer mode.
        lock (_executionGate)
        {
            using var _noGrad = new NoGradScope<T>();
            bool wasTraining = IsTrainingMode;
            if (wasTraining) SetTrainingMode(false);
            try
            {
                return Scored(input, c =>
                {
                    foreach (var l in Layers) c = l.Forward(c);
                    return c;
                });
            }
            finally
            {
                if (wasTraining) SetTrainingMode(true);
            }
        }
    }

    /// <inheritdoc/>
    /// <remarks>A training step holds the execution gate, so it never interleaves with an inference on another thread.</remarks>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        System.Threading.Monitor.Enter(_executionGate);
    }

    /// <inheritdoc/>
    protected override void OnTrainingStepEnded(bool succeeded)
    {
        System.Threading.Monitor.Exit(_executionGate);
        base.OnTrainingStepEnded(succeeded);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        if (MfccExtractor is not null) return MfccExtractor.Extract(rawAudio);
        return rawAudio;
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "PyAnnote-Native" : "PyAnnote-ONNX",
            Description = "pyannote.audio 3.x Speaker Diarization (Plaquet & Bredin, ASRU 2023)",
            Complexity = _options.NumLSTMLayers
        };
        m.AdditionalInfo["MaxSpeakersPerChunk"] = _options.MaxSpeakersPerChunk.ToString();
        m.AdditionalInfo["OverlapDetection"] = _options.EnableOverlapDetection.ToString();
        m.AdditionalInfo["ChunkDuration"] = _options.ChunkDurationSeconds.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    /// <summary>
    /// A fresh copy of the <paramref name="length"/> samples (row-major) from <paramref name="start"/>;
    /// a read outside the audio throws as the indexer does.
    /// </summary>
    private Tensor<T> AudioSpan(Tensor<T> audio, int start, int length)
    {
        if (length <= 0)
            return new Tensor<T>([length]);
        if (start < 0 || start + length > audio.Length)
            throw new ArgumentOutOfRangeException("flatIndex", "Flat index is out of range.");
        using var noGrad = new NoGradScope<T>();
        return Engine.TensorSlice(AudioEngineOps.Flatten(Engine, audio), [start], [length]);
    }

    private IReadOnlyDictionary<string, SpeakerStatistics<T>> ComputeSpeakerStatistics(
        IReadOnlyList<SpeakerSegment<T>> segments, double totalDuration)
    {
        var stats = new Dictionary<string, SpeakerStatistics<T>>();
        var grouped = segments.GroupBy(s => s.Speaker);
        foreach (var group in grouped)
        {
            var segs = group.ToList();
            double speakingTime = segs.Sum(s => s.Duration);
            stats[group.Key] = new SpeakerStatistics<T>
            {
                TotalSpeakingTime = speakingTime,
                NumTurns = segs.Count,
                AverageTurnDuration = segs.Count > 0 ? speakingTime / segs.Count : 0,
                SpeakingPercentage = totalDuration > 0 ? (speakingTime / totalDuration) * 100 : 0
            };
        }
        return stats;
    }

    private static IReadOnlyList<OverlapRegion<T>> DetectOverlaps(IReadOnlyList<SpeakerSegment<T>> segments)
    {
        var overlaps = new List<OverlapRegion<T>>();
        for (int i = 0; i < segments.Count; i++)
        {
            for (int j = i + 1; j < segments.Count; j++)
            {
                if (segments[i].Speaker == segments[j].Speaker) continue;
                double overlapStart = Math.Max(segments[i].StartTime, segments[j].StartTime);
                double overlapEnd = Math.Min(segments[i].EndTime, segments[j].EndTime);
                if (overlapEnd > overlapStart)
                {
                    overlaps.Add(new OverlapRegion<T>
                    {
                        StartTime = overlapStart,
                        EndTime = overlapEnd,
                        Speakers = new[] { segments[i].Speaker, segments[j].Speaker }
                    });
                }
            }
        }
        return overlaps;
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(PyAnnote<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing)
        {
            OnnxEncoder?.Dispose();
            _ownEmbedder?.Dispose();
        }

        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}
