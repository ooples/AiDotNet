using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Fingerprinting;

/// <summary>
/// GraFPrint graph neural network-based audio fingerprinting model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// GraFPrint uses graph neural networks to model spectro-temporal relationships in audio for
/// robust fingerprinting. It constructs a graph from spectrogram features where nodes represent
/// time-frequency points and edges capture local relationships, then applies GNN layers to
/// produce compact fingerprint embeddings.
/// </para>
/// <para>
/// <b>For Beginners:</b> GraFPrint treats a song's spectrogram as a network (graph) of connected
/// sound points, then uses a graph neural network to turn that network into a fingerprint.
/// This captures how different parts of the sound relate to each other, making it robust to
/// distortions like noise or tempo changes.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 256, outputSize: 128);
/// var model = new GraFPrint&lt;float&gt;(arch, "grafprint.onnx");
/// var fp = model.Fingerprint(audioClip);
/// double similarity = model.ComputeSimilarity(fp, referenceFp);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("GraFPrint: A GNN-Based Approach for Audio Identification", "https://arxiv.org/abs/2410.10994", Year = 2025, Authors = "Aditya Bhattacharjee, Shubhr Singh, Emmanouil Benetos")]
internal partial class GraFPrint<T> : AudioNeuralNetworkBase<T>, IAudioFingerprinter<T>
{
    #region Fields

    private readonly GraFPrintOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly NTXentLoss<T> _contrastiveLoss;
    private Tensor<T>? _filters, _window;
    // Whether a training batch is two views, each of which has its own batch statistics.
    private bool _pairedViews;
    private bool _useNativeMode;
    private bool _disposed;

    internal IReadOnlyList<ILayer<T>> NativeLayers => Layers;

    private int EffectiveEmbeddingDim => Architecture.OutputSize > 0
        ? Architecture.OutputSize
        : _options.EmbeddingDim;

    /// <inheritdoc />
    public override double MaxGradNormValue => _options?.MaxGradNorm ?? 0.0;

    /// <summary>
    /// Return the paper-faithful Adam + cosine-annealing optimizer instead
    /// of the default Adam that the base class falls back to. Without this
    /// override the constructor-wired <see cref="_optimizer"/> sits unused —
    /// <see cref="NeuralNetworkBase{T}.TrainWithTape(Tensor{T}, Tensor{T})"/>
    /// resolves the optimizer via <see cref="NeuralNetworkBase{T}.GetOrCreateBaseOptimizer"/>
    /// which creates a fresh default AdamOptimizer (no scheduler, no
    /// paper-tuned LR) and our cosine schedule + LR=1e-4 silently never
    /// engage during training.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
    {
        if (_optimizer is not null) return _optimizer;
        return base.GetOrCreateBaseOptimizer();
    }

    #endregion

    #region IAudioFingerprinter Properties

    /// <inheritdoc />
    public string Name => "GraFPrint";

    /// <inheritdoc />
    public int FingerprintLength => _options.EmbeddingDim;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a GraFPrint model in ONNX inference mode.
    /// </summary>
    public GraFPrint(NeuralNetworkArchitecture<T> architecture, string modelPath, GraFPrintOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = options ?? new GraFPrintOptions();
        Options = _options;
        _contrastiveLoss = new NTXentLoss<T>(_options.Temperature, normalize: true);
        NormalizeEmbeddingDimFromArchitecture();
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a GraFPrint model in native training mode.
    /// </summary>
    public GraFPrint(NeuralNetworkArchitecture<T> architecture, GraFPrintOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new GraFPrintOptions();
        Options = _options;
        _contrastiveLoss = new NTXentLoss<T>(_options.Temperature, normalize: true);
        NormalizeEmbeddingDimFromArchitecture();
        _useNativeMode = true;
        // Official training uses Adam (not AdamW) and cosine annealing from
        // 8e-5 to 7e-7 over 400 epochs.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                LearningRateScheduler = new AiDotNet.LearningRateSchedulers.CosineAnnealingLRScheduler(
                    baseLearningRate: _options.LearningRate,
                    tMax: _options.LRSchedulerTMax,
                    etaMin: _options.MinimumLearningRate),
            });
        base.SampleRate = _options.SampleRate;

        InitializeLayers();
    }

    internal static async Task<GraFPrint<T>> CreateAsync(GraFPrintOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new GraFPrintOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("grafprint", "grafprint.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumMels, outputSize: options.EmbeddingDim);
        return new GraFPrint<T>(arch, mp, options);
    }

    #endregion

    #region IAudioFingerprinter

    /// <inheritdoc />
    public AudioFingerprint<T> Fingerprint(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audio);
        Tensor<T> embedding = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);

        // Every segment's embedding has length one.
        int width = Math.Max(1, _options.EmbeddingDim);
        embedding = Engine.Reshape(embedding, [embedding.Length / width, width]);
        var norms = Engine.TensorSqrt(Engine.TensorClampMin(Engine.ReduceSum(Engine.TensorMultiply(embedding, embedding), new[] { 1 }, keepDims: true), NumOps.FromDouble(1e-24)));
        var data = Engine.TensorDivide(embedding, Engine.TensorBroadcastTo(norms, embedding._shape)).ToArray();

        return new AudioFingerprint<T>
        {
            Data = data,
            Duration = audio.Length / (double)_options.SampleRate,
            SampleRate = _options.SampleRate,
            Algorithm = "GraFPrint",
            FrameCount = Math.Max(1, data.Length / Math.Max(1, _options.EmbeddingDim))
        };
    }

    /// <inheritdoc />
    public AudioFingerprint<T> Fingerprint(Vector<T> audio)
    {
        var tensor = new Tensor<T>([audio.Length], audio);
        return Fingerprint(tensor);
    }

    /// <inheritdoc />
    public double ComputeSimilarity(AudioFingerprint<T> fp1, AudioFingerprint<T> fp2)
    {
        ThrowIfDisposed();
        // The mean cosine of the segments both have.
        int width = Math.Max(1, _options.EmbeddingDim), length = Math.Min(fp1.Data.Length, fp2.Data.Length) / width * width;
        if (length == 0) return 0;
        var (a, b) = (new Vector<T>(fp1.Data.Take(length).ToArray()), new Vector<T>(fp2.Data.Take(length).ToArray()));
        double dot = NumOps.ToDouble(VectorHelper.DotProduct(a, b)) * width / length;
        return Math.Max(0, Math.Min(1, (dot + 1.0) / 2.0));
    }

    /// <inheritdoc />
    public IReadOnlyList<FingerprintMatch> FindMatches(AudioFingerprint<T> query, AudioFingerprint<T> reference, int minMatchLength = 10)
    {
        ThrowIfDisposed();
        if (minMatchLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(minMatchLength), "Minimum match length must be positive.");
        var matches = new List<FingerprintMatch>();

        // Sliding window matching: compare sub-fingerprint segments
        int embDim = _options.EmbeddingDim;
        int queryFrames = query.Data.Length / Math.Max(1, embDim);
        int refFrames = reference.Data.Length / Math.Max(1, embDim);

        if (queryFrames <= 0 || refFrames <= 0)
            return matches;

        double threshold = _options.MatchThreshold;

        // For each position in reference, compute similarity with query
        var scores = AudioEngineOps.SlidingCosineScores(Engine, query.Data, reference.Data, embDim, minMatchLength);
        for (int rStart = 0; rStart < scores.Length; rStart++)
        {
            int matchLen = Math.Min(queryFrames, refFrames - rStart);
            double cosSim = scores[rStart];

            if (cosSim >= threshold && matchLen >= minMatchLength)
            {
                double timePerFrame = SegmentStep * _options.HopLength / (double)_options.SampleRate;
                matches.Add(new FingerprintMatch
                {
                    QueryStartTime = 0,
                    ReferenceStartTime = rStart * timePerFrame,
                    // From the first segment's start to the last one's end, as far as both recordings go.
                    Duration = Math.Min(((matchLen - 1) * timePerFrame) + _options.SegmentDurationSec,
                        Math.Min(query.Duration, reference.Duration - (rStart * timePerFrame))),
                    Confidence = cosSim,
                    MatchCount = matchLen
                });
                rStart += matchLen - 1; // Skip past matched region
            }
        }
        return matches;
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultGraFPrintLayers(
                numMels: _options.NumMels, gnnHiddenDim: _options.GnnHiddenDim,
                numGnnLayers: _options.NumGnnLayers,
                embeddingDim: _options.EmbeddingDim, dropoutRate: _options.DropoutRate,
                kNeighbors: _options.KNeighbors, peakFilters: _options.PeakFilters,
                peakStride: _options.PeakStride, peakKernelSize: _options.PeakKernelSize,
                encoderEmbeddingDim: _options.EncoderEmbeddingDim,
                projectionExpansion: _options.ProjectionExpansion));
        }

        // Per-layer deterministic seeding when the architecture pins a seed.
        // Each layer gets a distinct derived seed (base ⊕ index) so weights
        // differ across layers while staying reproducible across processes —
        // mirrors LayerHelper.Wire's seedRng.Next() pattern but inline here
        // since GraFPrint constructs its layers directly. Without this,
        // layer init falls back to RandomHelper.ThreadSafeRandom's
        // process-global counter, which advances based on construction
        // order across tests and produces different init weights every run.
        if (Architecture.RandomSeed.HasValue)
        {
            var seedRng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Architecture.RandomSeed.Value);
            for (int i = 0; i < Layers.Count; i++)
            {
                if (Layers[i] is AiDotNet.NeuralNetworks.Layers.LayerBase<T> lb)
                    lb.RandomSeed = seedRng.Next();
            }
        }
    }

    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);

        // Auto-flip to eval mode for the forward, matching the base
        // NeuralNetworkBase.Predict contract that mirrors PyTorch's
        // model.eval(). The base class's auto-flip is bypassed by this
        // override, so without an explicit flip here BatchNorm consumes
        // single-sample batch statistics (degenerate, ~0 variance) and
        // DropoutLayer samples a random mask per Predict call — both
        // make output non-deterministic across two Predict calls on the
        // same input, which is exactly what the generated
        // SimilarInputs_ProduceSimilarEmbeddings invariant catches
        // (cosine ~0.31 between embeddings of inputs differing by 1e-6).
        // Restore the prior training mode in finally so a Predict-inside-
        // a-training-loop call doesn't permanently flip the network.
        bool wasTraining = IsTrainingMode;
        if (wasTraining) SetTrainingMode(false);
        try
        {

            // The paper-faithful chain uses BatchNormalizationLayer between every
            // conv. BN's inference broadcast in this codebase
            // (BatchNormalizationLayer.ApplyInferenceAnyRank) assumes the
            // canonical NCHW layout — dim 0 = batch, dim 1 = channels. For a
            // rank-3 unbatched [C, H, W] image the broadcast picks the wrong
            // axis and the shape mismatches at the first BN. Force a leading
            // batch dim so the entire chain stays in [B, C, H, W] form,
            // matching what NeuralNetworkBase.NormalizeBatchDim would emit for
            // Train's tape forward — inference and training shape-consistent.
            var batched = input.Rank == 3
                ? Engine.Reshape(input, [1, input.Shape[0], input.Shape[1], input.Shape[2]])
                : input;

            var c = batched;
            foreach (var l in Layers) c = l.Forward(c);

            // Paper's graph_encoder.py finishes with
            //   x = self.proj(x)            # [B, C, N, 1]
            //   x = torch.mean(x, dim=2)    # [B, C, 1]
            //   x = x.squeeze(-1).squeeze(-1)  # [B, C]
            // i.e. the public output is rank-2 [B, embeddingDim]. GlobalPooling
            // with keepDims=true yields rank-4 [B, embeddingDim, 1, 1]; squeeze
            // trailing singleton dims so the base test class's warm-up infers
            // a rank-2 EffectiveOutputShape that downstream
            // CreateRandomTargetTensor calls can use without a rank mismatch
            // against the loss target.
            while (c.Rank > 2 && c.Shape[c.Rank - 1] == 1)
            {
                var newShape = new int[c.Rank - 1];
                for (int i = 0; i < c.Rank - 1; i++) newShape[i] = c.Shape[i];
                c = Engine.Reshape(c, newShape);
            }
            return c;

        }
        finally
        {
            if (wasTraining) SetTrainingMode(true);
        }
    }

    /// <inheritdoc/>
    /// <remarks>A single <c>[C, H, W]</c> spectrogram is batched.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (input.Rank == 3 ? Engine.Reshape(input, [1, input.Shape[0], input.Shape[1], input.Shape[2]]) : input, target);

    /// <summary>
    /// Trains GraFPrint on two augmented views using the paper's NT-Xent objective.
    /// </summary>
    /// <param name="firstView">First augmented spectrogram batch [B,1,H,W].</param>
    /// <param name="secondView">Second augmented spectrogram batch [B,1,H,W].</param>
    /// <returns>The scalar NT-Xent loss before the optimizer update.</returns>
    public T TrainContrastive(Tensor<T> firstView, Tensor<T> secondView)
    {
        if (IsOnnxMode)
            throw new NotSupportedException("Contrastive training is not supported in ONNX mode.");
        if (firstView is null) throw new ArgumentNullException(nameof(firstView));
        if (secondView is null) throw new ArgumentNullException(nameof(secondView));

        var first = PromoteSingleSpectrogram(firstView);
        var second = PromoteSingleSpectrogram(secondView);
        if (!first.Shape.ToArray().SequenceEqual(second.Shape.ToArray()))
            throw new ArgumentException(
                "GraFPrint contrastive views must have identical [B,C,H,W] shapes.",
                nameof(secondView));
        if (first.Shape[0] < 2)
            throw new ArgumentException(
                "NT-Xent requires at least two paired samples so each anchor has negatives.",
                nameof(firstView));

        int pairBatch = first.Shape[0];
        var combined = Engine.TensorConcatenate(new[] { first, second }, axis: 0);
        _pairedViews = true;
        try
        {
            return TrainWithCustomLoss(
                combined,
                embeddings =>
                {
                    if (embeddings.Rank != 2 || embeddings.Shape[0] != pairBatch * 2)
                        throw new InvalidOperationException(
                            $"GraFPrint projector must emit [2B,D]; received [{string.Join(",", embeddings.Shape)}].");

                    int[] firstIndices = Enumerable.Range(0, pairBatch).ToArray();
                    int[] secondIndices = Enumerable.Range(pairBatch, pairBatch).ToArray();
                    var z1 = Engine.TensorGather(
                        embeddings, new Tensor<int>(firstIndices, [pairBatch]), axis: 0);
                    var z2 = Engine.TensorGather(
                        embeddings, new Tensor<int>(secondIndices, [pairBatch]), axis: 0);
                    return _contrastiveLoss.ComputeLoss(z1, z2);
                },
                _optimizer);
        }
        finally
        {
            _pairedViews = false;
        }
    }

    /// <summary>Computes the paper's NT-Xent objective without updating parameters.</summary>
    public T ComputeContrastiveLoss(Tensor<T> firstView, Tensor<T> secondView)
    {
        var first = PromoteSingleSpectrogram(firstView);
        var second = PromoteSingleSpectrogram(secondView);
        if (!first.Shape.ToArray().SequenceEqual(second.Shape.ToArray()))
            throw new ArgumentException(
                "GraFPrint contrastive views must have identical [B,C,H,W] shapes.",
                nameof(secondView));
        if (first.Shape[0] < 2)
            throw new ArgumentException(
                "NT-Xent requires at least two paired samples so each anchor has negatives.",
                nameof(firstView));

        // The objective TrainContrastive minimizes: one forward for each view, BatchNorm normalizing with that
        // view's statistics. Two separate Predict calls measured a different quantity -
        // each view alone, under the running statistics - which trail the weights after a short run, so the value
        // could rise while the trained objective fell. Every other layer stays in eval, so the value is
        // deterministic, and the running statistics are restored, so measuring changes nothing.
        int pairBatch = first.Shape[0];
        var combined = Engine.TensorConcatenate(new[] { first, second }, axis: 0);
        var batchNorms = BatchNormalizationLayersOf(Layers).ToList();
        var statistics = batchNorms.SelectMany(bn => new[] { bn.GetRunningMean(), bn.GetRunningVariance() }).ToArray();
        var savedStatistics = AiDotNet.Training.TensorCheckpoint<T>.Capture(statistics);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        _pairedViews = true;
        try
        {
            foreach (var batchNorm in batchNorms) batchNorm.SetTrainingMode(true);
            Tensor<T> embeddings;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                embeddings = ForwardForTraining(combined);
            while (embeddings.Rank > 2 && embeddings.Shape[embeddings.Rank - 1] == 1)
                embeddings = Engine.Reshape(embeddings, embeddings.Shape.ToArray().Take(embeddings.Rank - 1).ToArray());
            var z1 = Engine.TensorGather(embeddings, new Tensor<int>(Enumerable.Range(0, pairBatch).ToArray(), [pairBatch]), axis: 0);
            var z2 = Engine.TensorGather(embeddings, new Tensor<int>(Enumerable.Range(pairBatch, pairBatch).ToArray(), [pairBatch]), axis: 0);
            return _contrastiveLoss.ComputeLoss(z1, z2)[0];
        }
        finally
        {
            _pairedViews = false;
            AiDotNet.Training.TensorCheckpoint<T>.Restore(statistics, savedStatistics);
            foreach (var batchNorm in batchNorms) batchNorm.SetTrainingMode(false);
            SetTrainingMode(wasTraining);
        }
    }

    private static IEnumerable<AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<T>> BatchNormalizationLayersOf(
        IEnumerable<ILayer<T>> layers)
    {
        foreach (var layer in layers)
        {
            if (layer is AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<T> batchNorm) yield return batchNorm;
            var subLayers = layer.GetSubLayers();
            if (subLayers is null) continue;
            foreach (var nested in BatchNormalizationLayersOf(subLayers)) yield return nested;
        }
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_pairedViews) return base.ForwardForTraining(input);
        int pairs = input.Shape[0] / 2;
        Tensor<T> View(int first)
        {
            var (start, length) = (new int[input.Rank], input.Shape.ToArray());
            start[0] = first;
            length[0] = pairs;
            return base.ForwardForTraining(Engine.TensorSlice(input, start, length));
        }

        return Engine.TensorConcatenate(new[] { View(0), View(pairs) }, axis: 0);
    }

    /// <summary>Loads the weights and statistics of the authors' PyTorch model by the names of its state dictionary.</summary>
    internal void LoadTorchWeights(Func<string, int[], double[]> read)
    {
        if (!_useNativeMode || Architecture.Layers is { Count: > 0 }) throw new InvalidOperationException("Only the native GraFPrint can load these weights.");
        // The layers take their sizes from the first input.
        Predict(new Tensor<T>([1, 1, _options.NumMels, SegmentFrames]));
        var loader = new TorchStateDictLoader<T>(read, Engine);
        int stage = 0, convolution = 0, dense = 0, last = Layers.OfType<ConvolutionalLayer<T>>().Count() - 1;
        string prefix = string.Empty;
        foreach (var layer in Layers)
        {
            switch (layer)
            {
                case ConvolutionalLayer<T> conv:
                    prefix = convolution == 1 ? "encoder.stem" : $"encoder.backbone.{stage}.conv";
                    loader.Conv2d(conv, convolution == 0 ? "peak_extractor.convs.0" : convolution == last ? "encoder.proj" : prefix + ".0");
                    if (convolution > 1) stage++;
                    convolution++;
                    break;
                case BatchNormalizationLayer<T> norm:
                    loader.BatchNorm(norm, prefix + ".1");
                    break;
                case GraFPrintGraphBlockLayer<T> block:
                    block.LoadTorchWeights(loader, $"encoder.backbone.{stage++}");
                    break;
                case DenseLayer<T> linear:
                    loader.Linear(linear, dense++ == 0 ? "projector.0" : "projector.2");
                    break;
            }
        }
    }

    // Steps in time of a segment, and from the start of one to the next.
    private int SegmentFrames => 1 + (Math.Max(1, (int)Math.Round(_options.SampleRate * _options.SegmentDurationSec)) / Math.Max(1, _options.HopLength));
    private int SegmentStep => Math.Max(1, (int)(SegmentFrames * (1 - _options.SegmentOverlap)));

    /// <summary>
    /// The spectrograms of a recording's segments in decibels, <c>[segments, 1, mels, frames]</c>: torchaudio's mel power spectrogram of the whole
    /// recording, cut into pieces. What is left over at the end is not used.
    /// </summary>
    internal Tensor<T> Segments(Tensor<T> recording)
    {
        int size = _options.FftSize, hop = _options.HopLength, bins = (size / 2) + 1, mels = _options.NumMels, length = SegmentFrames, step = SegmentStep;
        if (_filters is null || _window is null)
        {
            using var kept = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
            var weights = AiDotNet.Audio.Codecs.CodecSignal.HtkMelFilterbank(bins, 0, _options.SampleRate / 2, mels, _options.SampleRate);
            var values = new double[bins * mels];
            Buffer.BlockCopy(weights, 0, values, 0, values.Length * sizeof(double));
            _filters = new Tensor<double>(values, new[] { bins, mels }).Cast<T>();
            _window = Engine.TensorHannWindow<T>(size, periodic: true);
        }

        int samples = recording.Length, needed = Math.Max((length - 1) * hop, size);
        var audio = Engine.Reshape(recording, new[] { 1, samples });
        if (samples < needed) audio = Engine.PadNd(audio, new[] { 0, needed - samples }, AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);
        Engine.STFT(audio, size, hop, _window, center: true, out var magnitude, out _);
        int frames = magnitude.Length / bins;
        var power = Engine.Reshape(Engine.TensorMultiply(magnitude, magnitude), new[] { bins, frames });
        var mel = Engine.TensorMatMul(Engine.TensorTranspose(_filters), power);
        var decibels = Engine.TensorMultiplyScalar(Engine.TensorLog(Engine.TensorClampMin(mel, NumOps.FromDouble(1e-10))), NumOps.FromDouble(10 / Math.Log(10)));
        int count = 1 + ((frames - length) / step);
        return Engine.Reshape(
            Engine.TensorConcatenate(Enumerable.Range(0, count).Select(i => Engine.TensorSlice(decibels, new[] { 0, i * step }, new[] { mels, length })).ToArray(), axis: 0),
            new[] { count, 1, mels, length });
    }

    private Tensor<T> PromoteSingleSpectrogram(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank == 4) return input;
        if (input.Rank == 3)
            return Engine.Reshape(input, [1, input.Shape[0], input.Shape[1], input.Shape[2]]);
        throw new ArgumentException(
            $"GraFPrint expects rank-3 [C,H,W] or rank-4 [B,C,H,W] spectrograms; received rank {input.Rank}.",
            nameof(input));
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => Segments(rawAudio);

    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "GraFPrint-Native" : "GraFPrint-ONNX",
            Description = "GraFPrint graph neural network audio fingerprinting",
            Complexity = _options.NumGnnLayers
        };
        m.AdditionalInfo["EmbeddingDim"] = _options.EmbeddingDim.ToString();
        m.AdditionalInfo["GnnHiddenDim"] = _options.GnnHiddenDim.ToString();
        return m;
    }





    private void NormalizeEmbeddingDimFromArchitecture()
    {
        int embeddingDim = EffectiveEmbeddingDim;
        if (embeddingDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(_options.EmbeddingDim), embeddingDim, "EmbeddingDim must be greater than 0.");

        _options.EmbeddingDim = embeddingDim;
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(GraFPrint<T>)); }

    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing) OnnxEncoder?.Dispose();
        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}
