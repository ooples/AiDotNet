using AiDotNet.LearningRateSchedulers;
using System.Collections.Concurrent;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Speaker;

/// <summary>
/// TitaNet speaker verification and embedding extraction model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TitaNet (Koluguri et al., ICASSP 2022) is NVIDIA's speaker embedding model based on
/// 1D depth-wise separable convolutions with Squeeze-Excitation and global context.
/// TitaNet-L achieves 0.68% EER on VoxCeleb1-O, outperforming ECAPA-TDNN.
/// </para>
/// <para>
/// <b>For Beginners:</b> TitaNet is NVIDIA's advanced voice fingerprinting model. It listens
/// to someone speaking and creates a compact vector that uniquely identifies their voice.
/// You can use it to verify a speaker's identity or find who's speaking among known voices.
/// It comes in three sizes: Small (6M params), Medium (13M params), and Large (25M params).
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 80, outputSize: 192);
/// var model = new TitaNet&lt;float&gt;(arch, "titanet_large.onnx");
/// var embedding = ((ISpeakerEmbeddingExtractor&lt;float&gt;)model).ExtractEmbedding(audio);
/// var result = model.Verify(testAudio, enrolledEmbedding);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The waveform becomes [batch, features, frames] before the network runs, so Layers[0] never sees the raw samples.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time)]
[ResearchPaper("TitaNet: Neural Model for Speaker Representation with 1D Depth-wise Separable Convolutions and Global Context", "https://arxiv.org/abs/2110.04410", Year = 2022, Authors = "Nithin Rao Koluguri, Taejin Park, Boris Ginsburg")]
[PaperOptimizer(OptimizerKind.SgdMomentum, LearningRate = 0.08, MinLearningRate = 0, Momentum = 0.9, WeightDecay = 2e-4,
                Schedule = LearningRateSchedulerType.CosineAnnealing, WarmupFraction = 0.1, MaxGradientNorm = 1.0,
                Source = "Koluguri et al. 2022: SGD with an initial learning rate of 0.08 under a cosine annealing scheduler, over 250 epochs. NeMo's titanet-large.yaml: momentum 0.9, weight decay 2e-4, 10% warm-up, gradient clipping at 1.0.")]
public partial class TitaNet<T> : SpeakerRecognitionBase<T>, ISpeakerVerifier<T>, ISpeakerEmbeddingExtractor<T>
{
    #region Fields

    private readonly TitaNetOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private Features.NeMoLogMelFrontEnd<T>? _frontEnd;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Properties

    /// <inheritdoc />
    public T DefaultThreshold { get; }
    /// <inheritdoc />
    public ISpeakerEmbeddingExtractor<T> EmbeddingExtractor => this;
    /// <inheritdoc />
    public new bool IsOnnxMode => !_useNativeMode && OnnxEncoder is not null;
    /// <inheritdoc />
    public double MinimumDurationSeconds => _options.MinDurationSeconds;
    public double VerificationThreshold => NumOps.ToDouble(DefaultThreshold);

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TitaNet speaker model in ONNX inference mode.
    /// </summary>
    public TitaNet(NeuralNetworkArchitecture<T> architecture, string modelPath, TitaNetOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new TitaNetOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        EmbeddingDimension = _options.EmbeddingDim;
        DefaultThreshold = NumOps.FromDouble(_options.DefaultThreshold);
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a TitaNet speaker model in native training mode.
    /// </summary>
    public TitaNet(NeuralNetworkArchitecture<T> architecture, TitaNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new TitaNetOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
        learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        EmbeddingDimension = _options.EmbeddingDim;
        DefaultThreshold = NumOps.FromDouble(_options.DefaultThreshold);
        InitializeLayers();
    }

    internal static async Task<TitaNet<T>> CreateAsync(TitaNetOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new TitaNetOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("titanet", "titanet_large.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumMels, outputSize: options.EmbeddingDim);
        return new TitaNet<T>(arch, mp, options);
    }

    #endregion

    #region ISpeakerVerifier

    /// <inheritdoc />
    public SpeakerVerificationResult<T> Verify(Tensor<T> audio, Tensor<T> referenceEmbedding)
        => Verify(audio, referenceEmbedding, DefaultThreshold);

    /// <inheritdoc />
    public SpeakerVerificationResult<T> Verify(Tensor<T> audio, Tensor<T> referenceEmbedding, T threshold)
    {
        ThrowIfDisposed();
        var testEmb = ExtractEmbedding(audio);
        var score = ComputeCosineSimilarity(testEmb, referenceEmbedding);
        bool isAccepted = NumOps.GreaterThanOrEquals(score, threshold);
        var confidence = NumOps.Abs(NumOps.Subtract(score, threshold));
        return new SpeakerVerificationResult<T> { IsAccepted = isAccepted, Score = score, Threshold = threshold, Confidence = confidence };
    }

    /// <inheritdoc />
    public SpeakerVerificationResult<T> VerifyWithReferenceAudio(Tensor<T> audio, Tensor<T> referenceAudio)
    {
        ThrowIfDisposed();
        return Verify(audio, ExtractEmbedding(referenceAudio));
    }

    /// <inheritdoc />
    public Task<SpeakerVerificationResult<T>> VerifyAsync(Tensor<T> audio, Tensor<T> referenceEmbedding, CancellationToken cancellationToken = default)
        => Task.Run(() => Verify(audio, referenceEmbedding), cancellationToken);

    /// <inheritdoc />
    public SpeakerProfile<T> Enroll(IReadOnlyList<Tensor<T>> enrollmentAudio)
    {
        ThrowIfDisposed();
        if (enrollmentAudio.Count == 0) throw new ArgumentException("At least one audio sample required for enrollment.");
        var embeddings = enrollmentAudio.Select(a => ExtractEmbedding(a)).ToList();
        var aggregated = AggregateEmbeddings(embeddings);
        double totalDuration = enrollmentAudio.Sum(a => (double)a.Length / SampleRate);
        return new SpeakerProfile<T>
        {
            SpeakerId = Guid.NewGuid().ToString(),
            Embedding = aggregated,
            NumEnrollmentSamples = enrollmentAudio.Count,
            TotalEnrollmentDuration = totalDuration,
            CreatedAt = DateTime.UtcNow,
            UpdatedAt = DateTime.UtcNow
        };
    }

    /// <inheritdoc />
    public SpeakerProfile<T> Enroll(Tensor<T> enrollmentAudio) => Enroll([enrollmentAudio]);

    /// <inheritdoc />
    public SpeakerProfile<T> UpdateProfile(SpeakerProfile<T> existingProfile, Tensor<T> newAudio)
    {
        ThrowIfDisposed();
        var newEmb = ExtractEmbedding(newAudio);
        var aggregated = AggregateEmbeddings([existingProfile.Embedding, newEmb]);
        return new SpeakerProfile<T>
        {
            SpeakerId = existingProfile.SpeakerId,
            Embedding = aggregated,
            NumEnrollmentSamples = existingProfile.NumEnrollmentSamples + 1,
            TotalEnrollmentDuration = existingProfile.TotalEnrollmentDuration + ((double)newAudio.Length / SampleRate),
            CreatedAt = existingProfile.CreatedAt,
            UpdatedAt = DateTime.UtcNow
        };
    }

    /// <inheritdoc />
    public T ComputeScore(Tensor<T> audio, Tensor<T> referenceEmbedding)
    {
        ThrowIfDisposed();
        return ComputeCosineSimilarity(ExtractEmbedding(audio), referenceEmbedding);
    }

    /// <inheritdoc />
    public T GetThresholdForFAR(double targetFAR)
    {
        double threshold = 0.85 - Math.Log10(1.0 / targetFAR) * 0.1;
        threshold = Math.Max(0.3, Math.Min(0.95, threshold));
        return NumOps.FromDouble(threshold);
    }

    #endregion

    #region ISpeakerEmbeddingExtractor

    /// <inheritdoc />
    public Tensor<T> ExtractEmbedding(Tensor<T> audio)
    {
        ThrowIfDisposed();
        // Every recording of a batch has a voice print of length 1.
        if (audio.Rank == 2 && audio.Shape[0] > 1)
        {
            return Engine.TensorConcatenate(Enumerable.Range(0, audio.Shape[0]).Select(row =>
            {
                var embedding = ExtractEmbedding(Engine.TensorSlice(audio, new[] { row, 0 }, new[] { 1, audio.Shape[1] }));
                return Engine.Reshape(embedding, new[] { 1, embedding.Length });
            }).ToArray(), 0);
        }

        var features = PreprocessAudio(audio);
        Tensor<T> raw = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);
        return NormalizeEmbedding(raw);
    }

    /// <inheritdoc />
    public Task<Tensor<T>> ExtractEmbeddingAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
        => Task.Run(() => ExtractEmbedding(audio), cancellationToken);

    /// <inheritdoc />
    public IReadOnlyList<Tensor<T>> ExtractEmbeddings(IReadOnlyList<Tensor<T>> audioSegments)
        => audioSegments.Select(a => ExtractEmbedding(a)).ToList();

    /// <inheritdoc />
    public T ComputeSimilarity(Tensor<T> embedding1, Tensor<T> embedding2)
        => ComputeCosineSimilarity(embedding1, embedding2);

    Tensor<T> ISpeakerEmbeddingExtractor<T>.AggregateEmbeddings(IReadOnlyList<Tensor<T>> embeddings)
        => AggregateEmbeddings(embeddings);

    Tensor<T> ISpeakerEmbeddingExtractor<T>.NormalizeEmbedding(Tensor<T> embedding)
        => NormalizeEmbedding(embedding);

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateTitaNetLayers(
            numMels: _options.NumMels, encoderDim: _options.EncoderDim, epilogDim: _options.EpilogDim,
            embeddingDim: _options.EmbeddingDim, numBlocks: _options.NumEncoderBlocks,
            kernelSize: _options.ConvKernelSize, squeezeReduction: _options.SEReductionRatio,
            attentivePoolingDim: _options.AttentivePoolingDim, dropoutRate: _options.DropoutRate));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        return RunLayers(input);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => RunLayers(input);

    /// <summary>The embedding <c>[batch, EmbeddingDim]</c> of features <c>[batch, mels, frames]</c>.</summary>
    private Tensor<T> RunLayers(Tensor<T> input)
    {
        var x = input;
        foreach (var layer in Layers) x = layer.Forward(x);
        return x;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        if (rawAudio.Rank == 3) return rawAudio;   // already [batch, mels, frames]
        _frontEnd ??= new Features.NeMoLogMelFrontEnd<T>(_options.SampleRate, _options.FftSize,
            Math.Min(_options.FftSize, _options.SampleRate / 40), _options.HopLength, _options.NumMels);
        return _frontEnd.Extract(Engine, rawAudio);
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => NormalizeEmbedding(o);

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "TitaNet-Native" : "TitaNet-ONNX",
            Description = $"TitaNet-{_options.Variant} Speaker Embedding (Koluguri et al., ICASSP 2022)",
            Complexity = _options.NumEncoderBlocks
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["EmbeddingDim"] = _options.EmbeddingDim.ToString();
        m.AdditionalInfo["EncoderDim"] = _options.EncoderDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(TitaNet<T>)); }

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
