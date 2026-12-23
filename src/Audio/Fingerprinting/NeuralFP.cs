using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Audio.Features;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Fingerprinting;

/// <summary>
/// Neural Audio Fingerprint (NeuralFP) model for learned audio fingerprinting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// NeuralFP (Chang et al., 2021) generates compact, fixed-length audio embeddings using
/// a convolutional neural network trained with contrastive learning. The embeddings serve
/// as audio fingerprints: similar audio produces similar vectors, enabling large-scale
/// audio retrieval and identification robust to noise, compression, and pitch shifting.
/// </para>
/// <para>
/// <b>For Beginners:</b> NeuralFP is an AI-powered audio identification system. Think of
/// Shazam but using a neural network. You give it a short clip of audio and it produces
/// a compact "fingerprint" vector. To identify a song, you compare its fingerprint against
/// a database of known fingerprints. Matching fingerprints mean matching songs.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 256, outputSize: 128);
/// var model = new NeuralFP&lt;float&gt;(arch, "neural_fp.onnx");
/// var fp = model.Fingerprint(audioClip);
/// double similarity = model.ComputeSimilarity(fp, referenceFp);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[PreprocessesInput("The [batch, frames, mels] spectrograms become one-channel [batch, 1, mels, frames] images before the first convolution.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning", "https://arxiv.org/abs/2010.11910", Year = 2021, Authors = "Sungkyun Chang, Donmoon Lee, Jeongsoo Park, Hyungui Lim, Kyogu Lee, Karam Ko, Yoonchang Han")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, ReferenceBatchSize = 640,
                MinLearningRate = 1e-7,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Chang et al. 2021: an initial learning rate of 1e-4 * N/640 with cosine decay, no warmup or restarts, reaching 1e-7 in 100 epochs. The paper states its own linear scaling against a reference batch of 640, which is what the reference batch here records.")]
internal partial class NeuralFP<T> : AudioNeuralNetworkBase<T>, IAudioFingerprinter<T>
{
    #region Fields

    private readonly NeuralFPOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private FingerprintConvLayer<T>[] _convolutions = Array.Empty<FingerprintConvLayer<T>>();
    private DivideAndEncodeLayer<T>? _encode;
    private Tensor<T>? _filters, _window;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IAudioFingerprinter Properties

    /// <inheritdoc />
    public string Name => "NeuralFP";

    /// <inheritdoc />
    public int FingerprintLength => EffectiveEmbeddingDim;

    /// <summary>
    /// The single effective embedding width used CONSISTENTLY across the model — the projection-head
    /// layers, the reported <see cref="FingerprintLength"/>, the <c>FrameCount</c>, and the metadata.
    /// The architecture's <c>OutputSize</c> wins when the caller specified one (the head is built to
    /// that width, see InitializeLayers); otherwise the option default. Reading it everywhere prevents
    /// the model from EMITTING an OutputSize-wide embedding while REPORTING <c>_options.EmbeddingDim</c>,
    /// which corrupted FrameCount and the fingerprint length whenever the two disagreed.
    /// </summary>
    private int EffectiveEmbeddingDim => Architecture.OutputSize > 0 ? Architecture.OutputSize : _options.EmbeddingDim;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a NeuralFP model in ONNX inference mode.
    /// </summary>
    public NeuralFP(NeuralNetworkArchitecture<T> architecture, string modelPath, NeuralFPOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = options ?? new NeuralFPOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a NeuralFP model in native training mode.
    /// </summary>
    public NeuralFP(NeuralNetworkArchitecture<T> architecture, NeuralFPOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new NeuralFPOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = _options.LearningRate });
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<NeuralFP<T>> CreateAsync(NeuralFPOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new NeuralFPOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("neural_fp", "neural_fp.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumMels, outputSize: options.EmbeddingDim);
        return new NeuralFP<T>(arch, mp, options);
    }

    #endregion

    #region IAudioFingerprinter

    /// <inheritdoc />
    /// <remarks>One fingerprint for every segment, a second long and half a second after the one before by default.</remarks>
    public AudioFingerprint<T> Fingerprint(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audio);
        var data = Normalized(Predict(features)).ToArray();
        return new AudioFingerprint<T>
        {
            Data = data,
            Duration = audio.Length / (double)_options.SampleRate,
            SampleRate = _options.SampleRate,
            Algorithm = "NeuralFP",
            FrameCount = Math.Max(1, data.Length / Math.Max(1, EffectiveEmbeddingDim))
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
        // Every segment's fingerprint has length one, so the mean of the products is the mean cosine.
        int width = EffectiveEmbeddingDim, length = Math.Min(fp1.Data.Length, fp2.Data.Length) / width * width;
        if (length == 0) return 0;
        var (a, b) = (new Vector<T>(fp1.Data.Take(length).ToArray()), new Vector<T>(fp2.Data.Take(length).ToArray()));
        double dot = NumOps.ToDouble(VectorHelper.DotProduct(a, b)) * width / length;
        return Math.Max(0, Math.Min(1, (dot + 1.0) / 2.0)); // Map [-1,1] to [0,1]
    }

    /// <inheritdoc />
    public IReadOnlyList<FingerprintMatch> FindMatches(
        AudioFingerprint<T> query, AudioFingerprint<T> reference, int minMatchLength = 10)
    {
        ThrowIfDisposed();
        if (minMatchLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(minMatchLength), "Minimum match length must be positive.");
        var matches = new List<FingerprintMatch>();
        int embDim = EffectiveEmbeddingDim;
        int queryFrames = query.Data.Length / Math.Max(1, embDim);
        int refFrames = reference.Data.Length / Math.Max(1, embDim);
        if (queryFrames <= 0 || refFrames <= 0) return matches;

        double threshold = _options.MatchThreshold;
        var scores = AudioEngineOps.SlidingCosineScores(Engine, query.Data, reference.Data, embDim, minMatchLength);
        for (int rStart = 0; rStart < scores.Length; rStart++)
        {
            int matchLen = Math.Min(queryFrames, refFrames - rStart);
            double cosSim = scores[rStart];
            if (cosSim >= threshold && matchLen >= minMatchLength)
            {
                double timePerFrame = _options.SegmentHopSec;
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
                rStart += matchLen - 1;
            }
        }
        return matches;
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
            throw new ArgumentException("NeuralFP builds the published fingerprinter; custom layers in the architecture are not supported.");
        int width = EffectiveEmbeddingDim, blocks = _options.NumConvBlocks;
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(_options.NumConvBlocks));
        if (_options.BaseFilters <= 0) throw new ArgumentOutOfRangeException(nameof(_options.BaseFilters));
        var convolutions = new List<FingerprintConvLayer<T>>();
        IReadOnlyList<int> map = new[] { 1, _options.NumMels, Frames };
        for (int i = 0; i < blocks; i++)
        {
            // The channels double every two blocks. Time halves in the first four blocks and then in every other one, the bands always.
            int channels = checked(_options.BaseFilters << (i / 2));
            if (i == blocks - 1) channels = (channels + width - 1) / width * width;
            convolutions.Add(new FingerprintConvLayer<T>(map[0], channels, map[1], map[2], alongTime: true, stride: i < 4 || i % 2 == 1 ? 2 : 1));
            map = convolutions[^1].OutputMap;
            convolutions.Add(new FingerprintConvLayer<T>(channels, channels, map[1], map[2], alongTime: false, stride: 2));
            map = convolutions[^1].OutputMap;
        }

        _encode = new DivideAndEncodeLayer<T>(map[0] * map[1] * map[2], width, _options.SliceHiddenDim);
        _convolutions = convolutions.ToArray();
        Layers.AddRange(_convolutions);
        Layers.Add(_encode);
    }

    internal IReadOnlyList<FingerprintConvLayer<T>> Convolutions => _convolutions;

    private int SegmentSamples => Math.Max(1, (int)Math.Round(_options.SampleRate * _options.SegmentDurationSec));

    // Steps in time of a segment's spectrogram.
    private int Frames => 1 + (SegmentSamples / Math.Max(1, _options.HopLength));

    /// <summary>
    /// Loads weights of the authors' TensorFlow network. The names are <c>front.{block}.{conv1x3|norm1x3|conv3x1|norm3x1}.{kernel|bias|gamma|beta}</c>
    /// and <c>div.{slice}.{0|1}.{kernel|bias}</c>, the shapes those of Keras.
    /// </summary>
    internal void LoadKerasWeights(Func<string, int[], double[]> read)
    {
        if (_encode is null) throw new InvalidOperationException("The native network is not initialized.");
        Tensor<T> Read(string name, int[] shape, params int[] order)
        {
            var values = new Tensor<double>(read(name, shape), shape).Cast<T>();
            return order.Length == 0 ? values : Engine.TensorPermute(values, order).Contiguous();
        }

        void Set(Tensor<T> target, Tensor<T> values)
        {
            values.AsSpan().CopyTo(target.AsWritableSpan());
            Engine.InvalidatePersistentTensor(target);
        }

        for (int i = 0; i < _convolutions.Length; i++)
        {
            var layer = _convolutions[i];
            string block = $"front.{i / 2}.", size = i % 2 == 0 ? "1x3" : "3x1";
            int[] kernel = layer.Weights._shape, map = layer.OutputMap.ToArray();
            Set(layer.Weights, Read($"{block}conv{size}.kernel", new[] { kernel[2], kernel[3], kernel[1], kernel[0] }, 3, 2, 0, 1));
            Set(layer.Bias, Read($"{block}conv{size}.bias", new[] { map[0] }));
            Set(layer.Gain, Read($"{block}norm{size}.gamma", new[] { map[1], map[2], map[0] }, 2, 0, 1));
            Set(layer.Offset, Read($"{block}norm{size}.beta", new[] { map[1], map[2], map[0] }, 2, 0, 1));
        }

        for (int part = 0; part < 4; part++)
        {
            var target = _encode.Weights[part];
            int slices = target.Shape[0], rows = target.Shape[1], columns = target.Shape[2];
            string name = $".{part / 2}.{(part % 2 == 0 ? "kernel" : "bias")}";
            var all = Enumerable.Range(0, slices).SelectMany(s => read($"div.{s}{name}", part % 2 == 0 ? new[] { rows, columns } : new[] { columns })).ToArray();
            Set(target, new Tensor<double>(all, target._shape).Cast<T>());
        }
    }

    // Spectrograms [.., frames, mels] to fingerprints of length one, [B, EmbeddingDim].
    private Tensor<T> Embed(Tensor<T> input)
    {
        if (_encode is null) throw new InvalidOperationException("The native network is not initialized.");
        int frames = Frames, mels = _options.NumMels;
        if (input.Length % (frames * mels) != 0)
            throw new ArgumentException($"Expected spectrograms of {frames} steps and {mels} bands, got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Length / (frames * mels);
        var x = Engine.TensorPermute(Engine.Reshape(input, new[] { batch, 1, frames, mels }), new[] { 0, 1, 3, 2 }).Contiguous();
        foreach (var layer in _convolutions) x = layer.Forward(x);
        // Keras flattens with the channels last.
        x = Engine.TensorPermute(x, new[] { 0, 2, 3, 1 }).Contiguous();
        x = _encode.Forward(Engine.Reshape(x, new[] { batch, x.Length / batch }));
        return Normalized(x);
    }

    // Every fingerprint at length one, [segments, width].
    internal Tensor<T> Normalized(Tensor<T> x)
    {
        int width = EffectiveEmbeddingDim;
        if (x.Rank != 2) x = Engine.Reshape(x, new[] { x.Length / width, width });
        var squares = Engine.TensorClampMin(Engine.ReduceSum(Engine.TensorMultiply(x, x), new[] { 1 }, keepDims: true), NumOps.FromDouble(1e-12));
        return Engine.TensorDivide(x, Engine.TensorBroadcastTo(Engine.TensorSqrt(squares), x._shape));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Embed(input);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Embed(input);
    }

    /// <inheritdoc />
    /// <remarks>The forward is not a fold of <c>Layers</c>; the activations are those the network computes.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _useNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

    /// <summary>
    /// Trains the fingerprinter as published: the fingerprints of a segment and of its replica (noise, echo, a shift in time) move together, and away
    /// from those of all other segments.
    /// </summary>
    /// <param name="originals">Spectrograms of at least two segments, <c>[B, frames, mels]</c>.</param>
    /// <param name="replicas">Those of their replicas, in the same order.</param>
    /// <returns>The loss before the update.</returns>
    public T TrainContrastive(Tensor<T> originals, Tensor<T> replicas)
    {
        if (IsOnnxMode) throw new NotSupportedException("Contrastive training is not supported in ONNX mode.");
        var pairs = Pairs(originals, replicas);
        return TrainWithCustomLoss(pairs, Contrast, _optimizer);
    }

    /// <summary>The loss of <see cref="TrainContrastive"/> without an update.</summary>
    public T ComputeContrastiveLoss(Tensor<T> originals, Tensor<T> replicas)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Contrast(PredictCore(Pairs(originals, replicas)))[0];
    }

    private Tensor<T> Pairs(Tensor<T> originals, Tensor<T> replicas)
    {
        if (originals is null) throw new ArgumentNullException(nameof(originals));
        if (replicas is null) throw new ArgumentNullException(nameof(replicas));
        if (!originals.Shape.ToArray().SequenceEqual(replicas.Shape.ToArray())) throw new ArgumentException("Every segment needs one replica of the same shape.", nameof(replicas));
        if (originals.Rank < 3 || originals.Shape[0] < 2) throw new ArgumentException("The contrast needs at least two segments.", nameof(originals));
        return Engine.TensorConcatenate(new[] { originals, replicas }, axis: 0);
    }

    private Tensor<T> Contrast(Tensor<T> embeddings)
    {
        int count = embeddings.Shape[0] / 2, width = embeddings.Shape[1];
        return new NTXentLoss<T>(_options.Temperature, normalize: false).ComputeLoss(
            Engine.TensorSlice(embeddings, new[] { 0, 0 }, new[] { count, width }), Engine.TensorSlice(embeddings, new[] { count, 0 }, new[] { count, width }));
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <remarks>The spectrograms of a recording's segments, <c>[segments, frames, mels]</c>. What is left over at the end is not used.</remarks>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        int length = SegmentSamples, hop = Math.Max(1, (int)Math.Round(_options.SampleRate * _options.SegmentHopSec)), samples = rawAudio.Length;
        var audio = Engine.Reshape(rawAudio, new[] { 1, samples });
        if (samples < length) audio = Engine.PadNd(audio, new[] { 0, length - samples }, AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);
        int count = 1 + ((audio.Length - length) / hop);
        return Spectrograms(Engine.TensorConcatenate(Enumerable.Range(0, count).Select(i => Engine.TensorSlice(audio, new[] { 0, i * hop }, new[] { 1, length })).ToArray(), axis: 0));
    }

    /// <summary>
    /// The authors' spectrogram of segments <c>[B, samples]</c>: magnitudes of a transform with silence before and after the segment, on Slaney's mel
    /// scale, the logarithm of the value plus 0.06, less the segment's largest.
    /// </summary>
    internal Tensor<T> Spectrograms(Tensor<T> segments)
    {
        int size = _options.FftSize, bins = (size / 2) + 1, mels = _options.NumMels, batch = segments.Shape[0];
        if (_filters is null || _window is null)
        {
            using var kept = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
            var weights = MelFilterbanks.Slaney(_options.SampleRate, size, mels, _options.FMin, Math.Min(_options.FMax, _options.SampleRate / 2.0));
            var values = new double[mels * bins];
            Buffer.BlockCopy(weights, 0, values, 0, values.Length * sizeof(double));
            _filters = Engine.TensorTranspose(new Tensor<double>(values, new[] { mels, bins }).Cast<T>()).Contiguous();
            _window = Engine.TensorHannWindow<T>(size, periodic: true);
        }

        var padded = Engine.PadNd(segments, new[] { size / 2, size / 2 }, AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);
        Engine.STFT(padded, size, _options.HopLength, _window, center: false, out var magnitude, out _);
        int frames = magnitude.Length / (batch * bins);
        var x = Engine.TensorPermute(Engine.Reshape(magnitude, new[] { batch, bins, frames }), new[] { 0, 2, 1 }).Contiguous();
        x = Engine.TensorMatMul(Engine.Reshape(x, new[] { batch * frames, bins }), _filters);
        x = Engine.TensorMultiplyScalar(Engine.TensorLog(Engine.TensorAddScalar(x, NumOps.FromDouble(0.06))), NumOps.FromDouble(1 / Math.Log(10)));
        x = Engine.Reshape(x, new[] { batch, frames, mels });
        return Engine.TensorSubtract(x, Engine.TensorBroadcastTo(Engine.ReduceMax(x, new[] { 1, 2 }, keepDims: true), x._shape));
    }

    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "NeuralFP-Native" : "NeuralFP-ONNX",
            Description = "Neural Audio Fingerprint for learned audio identification (Chang et al., 2021)",
            Complexity = _options.NumConvBlocks
        };
        m.AdditionalInfo["EmbeddingDim"] = EffectiveEmbeddingDim.ToString();
        m.AdditionalInfo["BaseFilters"] = _options.BaseFilters.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(NeuralFP<T>)); }

    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing) OnnxEncoder?.Dispose();
        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}
