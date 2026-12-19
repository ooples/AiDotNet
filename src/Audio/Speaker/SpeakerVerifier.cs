using System.Collections.Concurrent;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Speaker;

/// <summary>
/// Verifies speaker identity by comparing embeddings against enrolled speakers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Speaker verification answers the question "Is this the person they claim to be?"
/// by comparing a test utterance against enrolled speaker embeddings.
/// </para>
/// <para><b>For Beginners:</b> Speaker verification is like voice-based password checking:
/// 1. First, you "enroll" a speaker by recording their voice samples
/// 2. Later, when someone claims to be that person, you record them and compare
/// 3. If the voices match closely enough, the identity is verified
///
/// Usage (ONNX Mode):
/// <code>
/// var verifier = new SpeakerVerifier&lt;float&gt;(
///     architecture,
///     embeddingModelPath: "speaker_model.onnx");
/// var result = verifier.Verify(audio, referenceEmbedding);
/// </code>
///
/// Usage (Native Training Mode):
/// <code>
/// var verifier = new SpeakerVerifier&lt;float&gt;(architecture);
/// verifier.Train(audioInput, expectedOutput);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("X-Vectors: Robust DNN Embeddings for Speaker Recognition", "https://doi.org/10.1109/ICASSP.2018.8461375")]
[AiDotNet.Attributes.PreprocessesInput("The verifier runs its extractor's XVectorNetwork, which transposes [batch, frames, features] to channel-first [B, features, frames] before the first TDNN convolution.")]
[AiDotNet.Attributes.StackInputLayout(AiDotNet.Enums.TensorAxis.Batch, AiDotNet.Enums.TensorAxis.Channels, AiDotNet.Enums.TensorAxis.Time)]
public partial class SpeakerVerifier<T> : SpeakerRecognitionBase<T>, ISpeakerVerifier<T>
{
    #region Execution Mode

    /// <summary>
    /// Whether the model is operating in native training mode.
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    #region ONNX Mode Fields

    /// <summary>
    /// Path to the speaker embedding model ONNX file.
    /// </summary>
    private readonly string? _embeddingModelPath;

    #endregion

    #region Shared Fields

    /// <summary>
    /// Speaker embedding extractor.
    /// </summary>
    private readonly SpeakerEmbeddingExtractor<T> _embeddingExtractor;

    /// <summary>
    /// Optimizer for training.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    /// <summary>
    /// Loss function for training.
    /// </summary>
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Enrolled speakers dictionary.
    /// </summary>
    private readonly ConcurrentDictionary<string, SpeakerProfile<T>> _enrolledSpeakers;

    /// <summary>
    /// Whether the model has been disposed.
    /// </summary>
    private bool _disposed;

    #endregion

    #region Model Architecture Parameters

    /// <summary>
    /// Hidden dimension for encoder layers.
    /// </summary>
    private readonly int _hiddenDim;

    /// <summary>
    /// Number of encoder layers.
    /// </summary>
    private readonly int _numEncoderLayers;

    /// <summary>
    /// The resolved configuration this instance was built from.
    /// </summary>
    private readonly SpeakerVerifierOptions _options;

    #endregion

    #region Public Properties

    /// <summary>
    /// Gets the default verification threshold.
    /// </summary>
    public T DefaultThreshold { get; }

    /// <summary>
    /// Gets the underlying speaker embedding extractor.
    /// </summary>
    public ISpeakerEmbeddingExtractor<T> EmbeddingExtractor => _embeddingExtractor;

    /// <summary>
    /// Gets whether the model is in ONNX inference mode.
    /// </summary>
    public new bool IsOnnxMode => !_useNativeMode && _embeddingExtractor.IsOnnxMode;

    /// <summary>
    /// Gets the number of enrolled speakers.
    /// </summary>
    public int EnrolledCount => _enrolledSpeakers.Count;

    /// <summary>
    /// Gets the verification threshold.
    /// </summary>
    public double VerificationThreshold => NumOps.ToDouble(DefaultThreshold);

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a SpeakerVerifier with default settings for native training mode.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the simplest way to create a speaker verifier.
    /// It uses default settings suitable for most use cases.
    /// </para>
    /// </remarks>
    public SpeakerVerifier()
        : this(
            new NeuralNetworkArchitecture<T>(
                inputFeatures: 256,
                outputSize: 256))
    {
    }

    /// <summary>
    /// Creates a SpeakerVerifier for ONNX inference with a pretrained model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="embeddingModelPath">Required path to speaker embedding ONNX model.</param>
    /// <param name="options">Configuration options; null uses the published defaults.</param>
    public SpeakerVerifier(
        NeuralNetworkArchitecture<T> architecture,
        string embeddingModelPath,
        SpeakerVerifierOptions? options = null)
        : base(architecture)
    {
        if (embeddingModelPath is null)
            throw new ArgumentNullException(nameof(embeddingModelPath));

        // Copied rather than held by reference: the path is recorded on the instance below, and
        // that must not mutate an options object the caller still holds.
        _options = options is null ? new SpeakerVerifierOptions() : new SpeakerVerifierOptions(options);
        Options = _options;
        _options.Validate();

        _useNativeMode = false;
        _embeddingModelPath = embeddingModelPath;

        // Store parameters
        SampleRate = _options.SampleRate;
        EmbeddingDimension = _options.EmbeddingDimension;
        DefaultThreshold = NumOps.FromDouble(_options.VerificationThreshold);
        _hiddenDim = _options.HiddenDim;
        _numEncoderLayers = _options.NumEncoderLayers;

        // Create embedding extractor
        _embeddingExtractor = new SpeakerEmbeddingExtractor<T>(
            architecture,
            embeddingModelPath,
            new SpeakerEmbeddingOptions
            {
                SampleRate = _options.SampleRate,
                EmbeddingDimension = _options.EmbeddingDimension,
                HiddenDim = _options.HiddenDim,
                NumEncoderLayers = _options.NumEncoderLayers,
                OnnxOptions = _options.OnnxOptions
            });

        // Initialize enrolled speakers
        _enrolledSpeakers = new ConcurrentDictionary<string, SpeakerProfile<T>>();

        // Default loss function (MSE is standard for speaker verification)
        _lossFunction = new MeanSquaredErrorLoss<T>();

        // Initialize layers (empty for ONNX mode)
        InitializeLayers();
    }

    /// <summary>
    /// Creates a SpeakerVerifier for native training mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="optimizer">Optimizer for training. If null, AdamW is used.</param>
    /// <param name="lossFunction">Loss function for training. If null, MSE loss is used.</param>
    public SpeakerVerifier(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        SpeakerVerifierOptions? options = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new SpeakerVerifierOptions();
        Options = _options;
        _options.Validate();

        _useNativeMode = true;
        _embeddingModelPath = null;

        // Store parameters
        SampleRate = _options.SampleRate;
        EmbeddingDimension = _options.EmbeddingDimension;
        DefaultThreshold = NumOps.FromDouble(_options.VerificationThreshold);
        _hiddenDim = _options.HiddenDim;
        _numEncoderLayers = _options.NumEncoderLayers;

        // Create embedding extractor in native mode
        _embeddingExtractor = new SpeakerEmbeddingExtractor<T>(
            architecture,
            options: new SpeakerEmbeddingOptions
            {
                SampleRate = _options.SampleRate,
                EmbeddingDimension = _options.EmbeddingDimension,
                HiddenDim = _options.HiddenDim,
                NumEncoderLayers = _options.NumEncoderLayers,
                // The extractor owns the weights, so the seed has to reach it (as SpeakerDiarizer passes it).
                Seed = _options.Seed
            });

        // Initialize enrolled speakers
        _enrolledSpeakers = new ConcurrentDictionary<string, SpeakerProfile<T>>();

        // Initialize optimizer and loss function
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        SetBaseTrainOptimizer(_optimizer);

        // Initialize layers
        InitializeLayers();
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the layers for the speaker verifier.
    /// </summary>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;

        // The verifier and its public extractor must be two views over the SAME trainable
        // X-Vector layers. Previously each built an independent random stack: Predict used
        // the extractor while Train/GetParameters used the verifier stack, so training could
        // never affect verification. Sharing the layer instances preserves custom layers too.
        Layers.AddRange(_embeddingExtractor.Layers);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        // Delegate to the extractor's paper-required temporal pooling path. A raw traversal
        // leaves [batch, frames, embedding] and cannot be trained against one embedding target.
        return _embeddingExtractor.ForwardForTraining(input);
    }

    #endregion

    #region ISpeakerVerifier Implementation

    /// <summary>
    /// Verifies if audio matches a reference speaker embedding.
    /// </summary>
    public SpeakerVerificationResult<T> Verify(Tensor<T> audio, Tensor<T> referenceEmbedding)
    {
        return Verify(audio, referenceEmbedding, DefaultThreshold);
    }

    /// <summary>
    /// Verifies if audio matches a reference speaker embedding with custom threshold.
    /// </summary>
    public SpeakerVerificationResult<T> Verify(Tensor<T> audio, Tensor<T> referenceEmbedding, T threshold)
    {
        ThrowIfDisposed();

        // Extract embedding from test audio
        var testEmbedding = _embeddingExtractor.ExtractEmbedding(audio);

        // Compute similarity
        var score = ComputeCosineSimilarity(testEmbedding, referenceEmbedding);

        // Make decision (score >= threshold)
        var isAccepted = NumOps.GreaterThanOrEquals(score, threshold);

        // Compute confidence (distance from threshold)
        var scoreDiff = NumOps.Subtract(score, threshold);
        var confidence = NumOps.Abs(scoreDiff);

        return new SpeakerVerificationResult<T>
        {
            IsAccepted = isAccepted,
            Score = score,
            Threshold = threshold,
            Confidence = confidence
        };
    }

    /// <summary>
    /// Verifies if audio matches reference audio of a claimed speaker.
    /// </summary>
    public SpeakerVerificationResult<T> VerifyWithReferenceAudio(Tensor<T> audio, Tensor<T> referenceAudio)
    {
        ThrowIfDisposed();

        // Extract embedding from reference audio
        var referenceEmbedding = _embeddingExtractor.ExtractEmbedding(referenceAudio);

        // Verify against the extracted embedding
        return Verify(audio, referenceEmbedding);
    }

    /// <summary>
    /// Verifies if audio matches a reference speaker embedding asynchronously.
    /// </summary>
    public Task<SpeakerVerificationResult<T>> VerifyAsync(
        Tensor<T> audio,
        Tensor<T> referenceEmbedding,
        CancellationToken cancellationToken = default)
    {
        return Task.Run(() => Verify(audio, referenceEmbedding), cancellationToken);
    }

    /// <summary>
    /// Enrolls a speaker by creating a reference embedding from audio samples.
    /// </summary>
    public SpeakerProfile<T> Enroll(IReadOnlyList<Tensor<T>> enrollmentAudio)
    {
        ThrowIfDisposed();

        if (enrollmentAudio.Count == 0)
            throw new ArgumentException("At least one audio sample required for enrollment.");

        // Extract embeddings from all samples
        var embeddings = enrollmentAudio.Select(a => _embeddingExtractor.ExtractEmbedding(a)).ToList();

        // Aggregate embeddings
        var aggregatedEmbedding = ((ISpeakerEmbeddingExtractor<T>)_embeddingExtractor).AggregateEmbeddings(embeddings);

        // Compute total duration
        double totalDuration = enrollmentAudio.Sum(a => (double)a.Length / SampleRate);

        return new SpeakerProfile<T>
        {
            SpeakerId = Guid.NewGuid().ToString(),
            Embedding = aggregatedEmbedding,
            NumEnrollmentSamples = enrollmentAudio.Count,
            TotalEnrollmentDuration = totalDuration,
            CreatedAt = DateTime.UtcNow,
            UpdatedAt = DateTime.UtcNow
        };
    }

    /// <summary>
    /// Enrolls a speaker by creating a reference embedding from a single audio sample.
    /// </summary>
    public SpeakerProfile<T> Enroll(Tensor<T> enrollmentAudio)
    {
        return Enroll([enrollmentAudio]);
    }

    /// <summary>
    /// Updates an existing speaker profile with additional audio.
    /// </summary>
    public SpeakerProfile<T> UpdateProfile(SpeakerProfile<T> existingProfile, Tensor<T> newAudio)
    {
        ThrowIfDisposed();

        // Extract new embedding
        var newEmbedding = _embeddingExtractor.ExtractEmbedding(newAudio);

        // Aggregate with existing
        var aggregatedEmbedding = ((ISpeakerEmbeddingExtractor<T>)_embeddingExtractor).AggregateEmbeddings([existingProfile.Embedding, newEmbedding]);

        return new SpeakerProfile<T>
        {
            SpeakerId = existingProfile.SpeakerId,
            Embedding = aggregatedEmbedding,
            NumEnrollmentSamples = existingProfile.NumEnrollmentSamples + 1,
            TotalEnrollmentDuration = existingProfile.TotalEnrollmentDuration + ((double)newAudio.Length / SampleRate),
            CreatedAt = existingProfile.CreatedAt,
            UpdatedAt = DateTime.UtcNow
        };
    }

    /// <summary>
    /// Computes the verification score between audio and a reference.
    /// </summary>
    public T ComputeScore(Tensor<T> audio, Tensor<T> referenceEmbedding)
    {
        ThrowIfDisposed();

        var testEmbedding = _embeddingExtractor.ExtractEmbedding(audio);
        return ComputeCosineSimilarity(testEmbedding, referenceEmbedding);
    }

    /// <summary>
    /// Gets the recommended threshold for a target false accept rate.
    /// </summary>
    public T GetThresholdForFAR(double targetFAR)
    {
        // Approximate threshold based on typical speaker verification systems
        // Higher FAR tolerance = lower threshold
        double threshold = 0.85 - Math.Log10(1.0 / targetFAR) * 0.1;
        threshold = Math.Max(0.3, Math.Min(0.95, threshold));
        return NumOps.FromDouble(threshold);
    }

    #endregion

    #region AudioNeuralNetworkBase Implementation

    /// <summary>
    /// Preprocesses raw audio for model input.
    /// </summary>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        if (MfccExtractor is not null)
        {
            return MfccExtractor.Extract(rawAudio);
        }
        return rawAudio;
    }

    /// <summary>
    /// Postprocesses model output into the final result format.
    /// </summary>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        return NormalizeEmbedding(modelOutput);
    }

    /// <summary>
    /// Makes a prediction using the model.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // For speaker verifier, prediction returns the embedding
        return _embeddingExtractor.ExtractEmbedding(input);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "SpeakerVerifier-Native" : "SpeakerVerifier-ONNX",
            Description = "Speaker verification model for voice authentication",
            FeatureCount = EmbeddingDimension,
            Complexity = 1
        };
        metadata.AdditionalInfo["InputFormat"] = $"Audio ({SampleRate}Hz)";
        metadata.AdditionalInfo["OutputFormat"] = "Verification Decision";
        metadata.AdditionalInfo["Mode"] = _useNativeMode ? "Native Training" : "ONNX Inference";
        return metadata;
    }

    /// <summary>
    /// Serializes network-specific data.
    /// </summary>


    /// <summary>
    /// Deserializes network-specific data.
    /// </summary>


    #endregion

    #region Legacy API Support

    /// <summary>
    /// Enrolls a speaker with one or more embeddings (legacy API).
    /// </summary>
    public void Enroll(string speakerId, params SpeakerEmbedding<T>[] embeddings)
    {
        if (embeddings.Length == 0)
            throw new ArgumentException("At least one embedding required for enrollment.", nameof(embeddings));

        // Convert to tensor embeddings and aggregate
        var tensorEmbeddings = embeddings
            .Select(e => new Tensor<T>((T[])e.Vector.Clone(), [e.Vector.Length]))
            .ToList();

        var aggregatedEmbedding = ((ISpeakerEmbeddingExtractor<T>)_embeddingExtractor).AggregateEmbeddings(tensorEmbeddings);

        var profile = new SpeakerProfile<T>
        {
            SpeakerId = speakerId,
            Embedding = aggregatedEmbedding,
            NumEnrollmentSamples = embeddings.Length,
            TotalEnrollmentDuration = embeddings.Sum(e => e.Duration),
            CreatedAt = DateTime.UtcNow,
            UpdatedAt = DateTime.UtcNow
        };

        _enrolledSpeakers[speakerId] = profile;
    }

    /// <summary>
    /// Verifies if a test embedding matches an enrolled speaker (legacy API).
    /// </summary>
    public VerificationResult Verify(string speakerId, SpeakerEmbedding<T> testEmbedding)
    {
        if (!_enrolledSpeakers.TryGetValue(speakerId, out var profile))
        {
            return new VerificationResult
            {
                ClaimedSpeakerId = speakerId,
                IsVerified = false,
                Score = 0,
                Threshold = NumOps.ToDouble(DefaultThreshold),
                ErrorMessage = "Speaker not enrolled"
            };
        }

        // Convert test embedding to tensor
        var testTensor = new Tensor<T>((T[])testEmbedding.Vector.Clone(), [testEmbedding.Vector.Length]);

        // Compute similarity
        double score = NumOps.ToDouble(ComputeCosineSimilarity(testTensor, profile.Embedding));

        return new VerificationResult
        {
            ClaimedSpeakerId = speakerId,
            IsVerified = score >= NumOps.ToDouble(DefaultThreshold),
            Score = score,
            Threshold = NumOps.ToDouble(DefaultThreshold)
        };
    }

    /// <summary>
    /// Each row of the <c>[rows, cols]</c> <paramref name="values"/> divided by its largest absolute entry; a row
    /// whose largest entry is zero (or not finite) is left as it is.
    /// </summary>
    private Tensor<T> ScaleRowsToUnitMax(Tensor<T> values)
    {
        if (values.Length == 0)
        {
            return values;
        }

        int rows = values.Shape[0], cols = values.Shape[1];
        var largest = Engine.ReduceMax(Engine.TensorAbs(values), [1], true);
        var usable = Engine.TensorMultiply(
            Engine.TensorGreaterThan(largest, NumOps.Zero),
            Engine.TensorLessThan(largest, NumOps.FromDouble(double.PositiveInfinity)));
        var ones = new Tensor<T>([rows, 1]);
        ones.Fill(NumOps.One);
        var divisor = Engine.TensorWhere(Engine.TensorEquals(usable, NumOps.One), largest, ones);
        return Engine.TensorDivide(values, Engine.TensorBroadcastTo(divisor, [rows, cols]));
    }

    /// <summary>
    /// Identifies the most likely speaker from enrolled set (legacy API).
    /// </summary>
    public IdentificationResult Identify(SpeakerEmbedding<T> testEmbedding)
    {
        var scores = new List<(string speakerId, double score)>();

        // Score every enrolled profile at once: stack the profiles into an [n, d] matrix, take the
        // dot products with one matmul and divide by the norm products (zero norm product -> 0).
        var profiles = _enrolledSpeakers.ToArray();
        int dim = testEmbedding.Vector.Length;
        if (profiles.Length > 0)
        {
            var stackedData = new T[profiles.Length * dim];
            for (int p = 0; p < profiles.Length; p++)
            {
                var embedding = profiles[p].Value.Embedding;
                if (embedding.Length != dim)
                {
                    throw new ArgumentException("Embeddings must have the same dimension.");
                }

                Array.Copy(embedding.ToArray(), 0, stackedData, p * dim, dim);
            }

            // Cosine is scale invariant, so every profile and the test vector are each divided by their own largest
            // magnitude first: the squares then stay at most 1 and cannot overflow T (65504 in Half).
            var stacked = ScaleRowsToUnitMax(new Tensor<T>(stackedData, [profiles.Length, dim]));
            var testTensor = ScaleRowsToUnitMax(new Tensor<T>((T[])testEmbedding.Vector.Clone(), [1, dim])).Reshape([dim, 1]);
            var dots = Engine.TensorMatMul(stacked, testTensor);
            var profileNorms = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(stacked), [1], true));
            T testNorm = NumOps.Sqrt(Engine.TensorSum(Engine.TensorSquare(testTensor)));
            var normProducts = Engine.TensorMultiplyScalar(profileNorms, testNorm);
            var zeroNorm = Engine.TensorEquals(normProducts, NumOps.Zero);
            var cosine = Engine.TensorWhere(
                zeroNorm,
                new Tensor<T>([profiles.Length, 1]),
                Engine.TensorDivide(dots, normProducts));
            var scoreValues = cosine.Cast<double>().ToArray();

            for (int p = 0; p < profiles.Length; p++)
            {
                scores.Add((profiles[p].Key, scoreValues[p]));
            }
        }

        var ranked = scores.OrderByDescending(s => s.score).ToList();

        var result = new IdentificationResult
        {
            Matches = ranked.Select(s => new SpeakerMatch
            {
                SpeakerId = s.speakerId,
                Score = s.score
            }).ToList(),
            // The threshold reported is the one applied just below, so a caller reading it back
            // sees the rule that actually decided the result.
            Threshold = _options.IdentificationThreshold
        };

        if (ranked.Count > 0 && ranked[0].score >= _options.IdentificationThreshold)
        {
            result.IdentifiedSpeakerId = ranked[0].speakerId;
            result.TopScore = ranked[0].score;
        }

        return result;
    }

    /// <summary>
    /// Checks if a speaker is enrolled.
    /// </summary>
    public bool IsEnrolled(string speakerId) => _enrolledSpeakers.ContainsKey(speakerId);

    /// <summary>
    /// Gets all enrolled speaker IDs.
    /// </summary>
    public IReadOnlyList<string> GetEnrolledSpeakers() => _enrolledSpeakers.Keys.ToList();

    /// <summary>
    /// Removes a speaker's enrollment.
    /// </summary>
    public bool Unenroll(string speakerId)
    {
        return _enrolledSpeakers.TryRemove(speakerId, out _);
    }

    #endregion

    #region Private Methods

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName);
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes the model and releases resources.
    /// </summary>
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;

        if (disposing)
        {
            _embeddingExtractor?.Dispose();
        }

        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}

/// <summary>
/// Represents an enrolled speaker (legacy API).
/// </summary>
internal class EnrolledSpeaker<T>
{
    public string SpeakerId { get; set; } = string.Empty;
    public required SpeakerEmbedding<T> Centroid { get; set; }
    public List<SpeakerEmbedding<T>> Embeddings { get; set; } = [];
    public DateTime EnrollmentTime { get; set; }
}
