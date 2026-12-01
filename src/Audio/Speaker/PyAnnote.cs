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
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 80, outputSize: 7);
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
                EarlyStoppingPatience = 30,
                Schedule = LearningRateSchedulerType.ReduceOnPlateau,
                Source = "Plaquet and Bredin 2023, Sec. 4: speaker segmentation models are trained "
                        + "using the Adam optimizer at an initial learning rate of 1e-3, with a "
                        + "scheduler that divides the learning rate by 2 after 30 epochs with no "
                        + "improvement on the validation metric. This model defaults to AdamW; declaring "
                        + "the paper's Adam is not a downgrade here, because with no weight decay stated "
                        + "the two are numerically identical.")]
public partial class PyAnnote<T> : SpeakerRecognitionBase<T>, ISpeakerDiarizer<T>
{
    #region Fields

    private readonly PyAnnoteOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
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
        : base(architecture)
    {
        _options = options ?? new PyAnnoteOptions();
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
        int numPowersetClasses = 1 + options.MaxSpeakersPerChunk + (options.MaxSpeakersPerChunk * (options.MaxSpeakersPerChunk - 1)) / 2;
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumMels, outputSize: numPowersetClasses);
        return new PyAnnote<T>(arch, mp, options);
    }

    #endregion

    #region ISpeakerDiarizer

    /// <inheritdoc />
    public DiarizationResult<T> Diarize(Tensor<T> audio, int? numSpeakers = null, int minSpeakers = 1, int maxSpeakers = 10)
    {
        ThrowIfDisposed();
        int effectiveMax = numSpeakers ?? _options.MaxSpeakers ?? maxSpeakers;

        // Segment audio into overlapping chunks
        var chunks = SegmentIntoChunks(audio);

        // Run segmentation model on each chunk to get per-frame speaker activity
        var chunkActivations = new List<Tensor<T>>();
        foreach (var chunk in chunks)
        {
            var features = PreprocessAudio(chunk.Audio);
            Tensor<T> activations = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);
            chunkActivations.Add(activations);
        }

        // Aggregate chunk-level activations into global speaker segments
        var segments = AggregateChunkActivations(chunks, chunkActivations, audio.Length, effectiveMax);

        // Compute statistics
        double totalDuration = (double)audio.Length / _options.SampleRate;
        var speakerLabels = segments.Select(s => s.Speaker).Distinct().ToList();
        var stats = ComputeSpeakerStatistics(segments, totalDuration);
        var overlaps = _options.EnableOverlapDetection ? DetectOverlaps(segments) : Array.Empty<OverlapRegion<T>>();

        return new DiarizationResult<T>
        {
            Segments = segments,
            NumSpeakers = speakerLabels.Count,
            SpeakerLabels = speakerLabels,
            TotalDuration = totalDuration,
            OverlapRegions = overlaps,
            SpeakerStats = stats
        };
    }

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
        var threshold = Tensor<T>.CreateDefault([1], NumOps.FromDouble(_options.ClusteringThreshold));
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
                var features = PreprocessAudio(segAudio);
                Tensor<T> emb = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);
                embeddings.Add(emb);
            }
            if (embeddings.Count > 0) result[label] = AggregateEmbeddings(embeddings);
        }
        return result;
    }

    /// <inheritdoc />
    public DiarizationResult<T> RefineDiarization(Tensor<T> audio, DiarizationResult<T> previousResult, T mergeThreshold)
    {
        ThrowIfDisposed();
        double threshold = NumOps.ToDouble(mergeThreshold);

        // Re-diarize with adjusted clustering
        var origThreshold = _options.ClusteringThreshold;
        _options.ClusteringThreshold = threshold;
        var result = Diarize(audio);
        _options.ClusteringThreshold = origThreshold;
        return result;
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
        else Layers.AddRange(LayerHelper<T>.CreateDefaultPyAnnoteLayers(
            numMels: _options.NumMels, lstmHiddenSize: _options.LSTMHiddenSize,
            numLSTMLayers: _options.NumLSTMLayers, linearDim: _options.LinearDim,
            maxSpeakersPerChunk: _options.MaxSpeakersPerChunk, dropoutRate: _options.DropoutRate));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);

        // Predict means inference: flip to eval mode so stateful layers behave deterministically. The
        // default PyAnnote stack (CreateDefaultPyAnnoteLayers) includes Dropout, and IsTrainingMode is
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
                var c = input;
                foreach (var l in Layers) c = l.Forward(c);
                return c;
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

    private List<AudioChunk<T>> SegmentIntoChunks(Tensor<T> audio)
    {
        var chunks = new List<AudioChunk<T>>();
        int chunkSamples = (int)(_options.ChunkDurationSeconds * _options.SampleRate);
        int stepSamples = (int)(_options.ChunkStepSeconds * _options.SampleRate);

        for (int start = 0; start + chunkSamples <= audio.Length; start += stepSamples)
        {
            var chunk = AudioSpan(audio, start, chunkSamples);
            chunks.Add(new AudioChunk<T> { Audio = chunk, StartSample = start, StartTime = start / (double)_options.SampleRate, EndTime = (start + chunkSamples) / (double)_options.SampleRate });
        }

        // Handle tail if audio doesn't divide evenly
        if (chunks.Count == 0 || chunks[^1].StartSample + chunkSamples < audio.Length)
        {
            int start = Math.Max(0, audio.Length - chunkSamples);
            int len = Math.Min(chunkSamples, audio.Length - start);
            var chunk = AudioSpan(audio, start, len);
            chunks.Add(new AudioChunk<T> { Audio = chunk, StartSample = start, StartTime = start / (double)_options.SampleRate, EndTime = audio.Length / (double)_options.SampleRate });
        }

        return chunks;
    }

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

    private List<SpeakerSegment<T>> AggregateChunkActivations(List<AudioChunk<T>> chunks, List<Tensor<T>> activations, int totalSamples, int maxSpeakers)
    {
        double totalDuration = (double)totalSamples / _options.SampleRate;
        double frameStep = _options.ChunkStepSeconds;
        int numFrames = (int)(totalDuration / frameStep) + 1;
        int maxSpk = Math.Min(maxSpeakers, _options.MaxSpeakersPerChunk);

        // Create per-frame speaker scores
        if (numFrames < 0 || maxSpk < 0)
            throw new OverflowException("Arithmetic operation resulted in an overflow.");
        var frameScores = new Tensor<T>([numFrames, maxSpk]);
        var frameCounts = new int[numFrames];

        // Real per-frame aggregation across overlapping sliding-window chunks
        // (Bredin et al. 2020 "pyannote.audio" §3 — frame-level posteriograms
        // are accumulated by adding each chunk's frame activation to the
        // corresponding global frame, then averaging by overlap count).
        //
        // Each chunk's `activations[ci]` is the model output for that chunk.
        // For PyAnnote, this is shape [batch=1, chunkFrames, numSpeakers].
        // We map each local chunk frame to its global frame index and
        // accumulate per-speaker scores there.
        var chunkScores = new List<Tensor<T>>();
        var chunkFrameIndex = new List<int>();
        for (int ci = 0; ci < chunks.Count && ci < activations.Count; ci++)
        {
            var act = activations[ci];
            int rank = act.Shape.Length;

            // Detect frame-axis layout. Shape conventions handled:
            //   [chunkFrames, numSpeakers]                 (most PyAnnote ONNX exports)
            //   [batch, chunkFrames, numSpeakers]          (with leading batch axis)
            //   [numSpeakers] / [batch, numSpeakers]       (chunk-level scalar fallback)
            // Reject unsupported ranks and non-batch=1 rank-3 outputs at
            // the boundary so a malformed ONNX export surfaces here
            // instead of silently mis-aggregating diarization scores.
            if (rank is < 1 or > 3)
            {
                throw new InvalidOperationException(
                    $"PyAnnote activation has unsupported rank {rank}. Expected 1, 2, or 3.");
            }
            if (rank == 3 && act.Shape[0] != 1)
            {
                throw new InvalidOperationException(
                    $"PyAnnote rank-3 activation must have batch=1; got batch={act.Shape[0]}.");
            }
            int batchOffset = rank >= 3 ? 1 : 0;
            int chunkFrames = rank >= 2 + batchOffset ? act.Shape[batchOffset] : 1;
            int speakerAxis = rank - 1;
            int chunkSpk = act.Shape[speakerAxis];
            if (chunkFrames <= 0 || chunkSpk <= 0 || Math.Min(maxSpk, chunkSpk) <= 0)
            {
                // Without frames or speakers there is no evidence to attribute; reject the output
                // instead of letting the empty score matrix name Speaker_0.
                throw new InvalidOperationException(
                    $"PyAnnote activation must contain at least one frame and one speaker; got {chunkFrames} frame(s) and {chunkSpk} speaker(s).");
            }

            double chunkDuration = chunks[ci].EndTime - chunks[ci].StartTime;
            double chunkFrameStep = chunkDuration / Math.Max(1, chunkFrames);

            // Global frame of each local chunk frame
            var globalFrames = new int[chunkFrames];
            for (int f = 0; f < chunkFrames; f++)
            {
                double globalTime = chunks[ci].StartTime + f * chunkFrameStep;
                int globalFrameIdx = (int)(globalTime / frameStep);
                if (globalFrameIdx < 0) globalFrameIdx = 0;
                if (globalFrameIdx >= numFrames) globalFrameIdx = numFrames - 1;
                globalFrames[f] = globalFrameIdx;
                frameCounts[globalFrameIdx]++;
            }

            // Collect the chunk's [chunkFrames, speakers] scores (the first maxSpk speakers) and their
            // global frames; all chunks are added to the global frames in one scatter below
            int usedSpk = Math.Min(maxSpk, chunkSpk);
            var scores = Engine.Reshape(
                AudioEngineOps.FitLength(Engine, act, chunkFrames * chunkSpk), [chunkFrames, chunkSpk]);
            if (usedSpk < chunkSpk)
                scores = Engine.TensorSlice(scores, [0, 0], [chunkFrames, usedSpk]);
            if (usedSpk < maxSpk)
                scores = Engine.Concat(new[] { scores, new Tensor<T>([chunkFrames, maxSpk - usedSpk]) }, 1);
            chunkScores.Add(scores);
            chunkFrameIndex.AddRange(globalFrames);
        }

        if (chunkScores.Count > 0)
        {
            var allScores = chunkScores.Count == 1 ? chunkScores[0] : Engine.Concat(chunkScores.ToArray(), 0);
            frameScores = Engine.TensorAdd(
                frameScores,
                Engine.ScatterAdd(allScores, new Tensor<int>(chunkFrameIndex.ToArray(), [chunkFrameIndex.Count]), 0, numFrames));
        }

        // Normalize and find dominant speaker per frame (the first speaker with the largest mean score)
        int[] dominant = new int[numFrames];
        if (numFrames > 0 && maxSpk > 0)
        {
            var counts = new int[numFrames];
            for (int f = 0; f < numFrames; f++) counts[f] = Math.Max(1, frameCounts[f]);
            var meanScores = Engine.TensorDivide(
                frameScores,
                Engine.TensorBroadcastTo(Engine.Reshape(new Tensor<int>(counts, [numFrames]).Cast<T>(), [numFrames, 1]), [numFrames, maxSpk]));
            dominant = AudioEngineOps.RowFirstArgMax(Engine, meanScores);
        }

        var segments = new List<SpeakerSegment<T>>();
        int currentSpeaker = -1;
        double segStart = 0;
        T confidence = NumOps.FromDouble(1.0);

        for (int f = 0; f < numFrames; f++)
        {
            int bestSpk = dominant[f];

            if (bestSpk != currentSpeaker)
            {
                if (currentSpeaker >= 0)
                {
                    double segEnd = f * frameStep;
                    if (segEnd - segStart >= _options.MinSegmentDuration)
                    {
                        segments.Add(new SpeakerSegment<T>
                        {
                            Speaker = $"Speaker_{currentSpeaker}",
                            StartTime = segStart,
                            EndTime = segEnd,
                            Confidence = confidence
                        });
                    }
                }
                currentSpeaker = bestSpk;
                segStart = f * frameStep;
            }
        }

        // Add final segment
        if (currentSpeaker >= 0 && totalDuration - segStart >= _options.MinSegmentDuration)
        {
            segments.Add(new SpeakerSegment<T>
            {
                Speaker = $"Speaker_{currentSpeaker}",
                StartTime = segStart,
                EndTime = totalDuration,
                Confidence = confidence
            });
        }

        return segments;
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
        if (disposing) OnnxEncoder?.Dispose();
        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}

/// <summary>
/// Represents an audio chunk for pyannote processing.
/// </summary>
internal class AudioChunk<T>
{
    public required Tensor<T> Audio { get; set; }
    public int StartSample { get; set; }
    public double StartTime { get; set; }
    public double EndTime { get; set; }
}
