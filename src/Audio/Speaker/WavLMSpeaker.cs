using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Audio.Foundations;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Speaker;

/// <summary>
/// WavLM-based speaker verification and embedding extraction model (Chen et al., 2022).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// WavLM is a self-supervised speech model that, when fine-tuned for speaker verification,
/// achieves 0.59% EER on VoxCeleb1—among the best results for any single model. Its
/// Transformer encoder is pre-trained with masked speech prediction and denoising, making
/// it robust to noise and reverberation.
/// </para>
/// <para>
/// <b>For Beginners:</b> WavLM first learned to understand speech generally by "listening"
/// to thousands of hours of audio. Then it was specialized to recognize individual voices.
/// Because of this broad training, it handles noisy phone calls, different microphones, and
/// room echoes much better than models trained only on clean speech.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1, outputSize: 256);
/// var model = new WavLMSpeaker&lt;float&gt;(arch, "wavlm_speaker.onnx");
/// var embedding = ((ISpeakerEmbeddingExtractor&lt;float&gt;)model).ExtractEmbedding(audio);
/// var result = model.Verify(testAudio, enrolledEmbedding);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing", "https://arxiv.org/abs/2110.13900", Year = 2022, Authors = "Sanyuan Chen, Chengyi Wang, Zhengyang Chen, Yu Wu, Shujie Liu, Zhuo Chen, Jinyu Li, Naoyuki Kanda, Takuya Yoshioka, Xiong Xiao, Jian Wu, Long Zhou, Shuo Ren, Yanmin Qian, Yao Qian, Jian Wu, Michael Zeng, Xiangzhan Yu, Furu Wei")]
public partial class WavLMSpeaker<T> : SpeakerRecognitionBase<T>, ISpeakerVerifier<T>, ISpeakerEmbeddingExtractor<T>
{
    #region Fields

    private readonly WavLMSpeakerOptions _options;
    private WavLmNetwork<T>? _network;
    private UtteranceHead<T>? _head;
    private Random _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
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

    public WavLMSpeaker(NeuralNetworkArchitecture<T> architecture, string modelPath, WavLMSpeakerOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new WavLMSpeakerOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        EmbeddingDimension = _options.EmbeddingDim;
        DefaultThreshold = NumOps.FromDouble(_options.DefaultThreshold);
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Builds the native WavLM encoder and X-vector speaker head.</summary>
    /// <param name="architecture">Audio architecture without custom layers.</param>
    /// <param name="options">Encoder and speaker-head dimensions and training settings.</param>
    /// <param name="optimizer">The optimizer to use for training, or null to create AdamW.</param>
    /// <remarks>Earlier versions accepted custom layers. Remove them from the architecture and configure
    /// the native network through <see cref="WavLMSpeakerOptions"/>.</remarks>
    /// <exception cref="ArgumentException">The architecture contains custom layers.</exception>
    public WavLMSpeaker(NeuralNetworkArchitecture<T> architecture, WavLMSpeakerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new WavLMSpeakerOptions();
        if (_options.NumTrainingSpeakers < 0)
            throw new ArgumentOutOfRangeException(nameof(options), _options.NumTrainingSpeakers, "NumTrainingSpeakers cannot be negative.");
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, WeightDecay = _options.WeightDecay, EnableGradientClipping = false });
        // Neither the paper nor released training code gives a clipping norm, so the gradients are not clipped.
        MaxGradNorm = NumOps.Zero;
        base.SampleRate = _options.SampleRate;
        EmbeddingDimension = _options.EmbeddingDim;
        DefaultThreshold = NumOps.FromDouble(_options.DefaultThreshold);
        InitializeLayers();
    }

    internal static async Task<WavLMSpeaker<T>> CreateAsync(WavLMSpeakerOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new WavLMSpeakerOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("wavlm_speaker", $"wavlm_speaker_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: 1, outputSize: options.EmbeddingDim);
        return new WavLMSpeaker<T>(arch, mp, options);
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
        var testEmbedding = ExtractEmbedding(audio);
        var score = ComputeCosineSimilarity(testEmbedding, referenceEmbedding);
        bool isAccepted = NumOps.GreaterThanOrEquals(score, threshold);
        var confidence = NumOps.Abs(NumOps.Subtract(score, threshold));
        return new SpeakerVerificationResult<T> { IsAccepted = isAccepted, Score = score, Threshold = threshold, Confidence = confidence };
    }

    /// <inheritdoc />
    public SpeakerVerificationResult<T> VerifyWithReferenceAudio(Tensor<T> audio, Tensor<T> referenceAudio)
    {
        ThrowIfDisposed();
        var refEmb = ExtractEmbedding(referenceAudio);
        return Verify(audio, refEmb);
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
        var testEmb = ExtractEmbedding(audio);
        return ComputeCosineSimilarity(testEmb, referenceEmbedding);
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
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        if (audio.Rank > 1 && audio.Shape[0] != 1)
            throw new ArgumentException("ExtractEmbedding accepts one clip. Use ExtractEmbeddings for several clips.", nameof(audio));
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
        var native = BuildNativeLayers(Architecture, _options, Engine);
        _network = native.Network;
        _head = native.Head;
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(unchecked(ResolveWaveformSeed(Architecture, _options.Seed) + 1));
        Layers.AddRange(native.Layers);
    }

    /// <summary>Constructs the native encoder and head in parameter order for the model and its layer factory.</summary>
    internal static (List<LayerBase<T>> Layers, WavLmNetwork<T> Network, UtteranceHead<T> Head) BuildNativeLayers(
        NeuralNetworkArchitecture<T> architecture, WavLMSpeakerOptions options, IEngine engine)
    {
        if (architecture is null) throw new ArgumentNullException(nameof(architecture));
        UtteranceHead<T>.ValidateDropout(options.DropoutRate, nameof(options.DropoutRate));
        UtteranceHead<T>.ValidateProbability(options.LayerDropRate, nameof(options.LayerDropRate));
        UtteranceHead<T>.ValidateProbability(options.MaskTimeProbability, nameof(options.MaskTimeProbability));
        UtteranceHead<T>.ValidateDelayWidths(options.DelayWidths);
        if (architecture.Layers is not null && architecture.Layers.Count > 0)
            throw new ArgumentException("WavLMForXVector builds its published network; custom layers in the architecture are not supported.");
        var layers = new List<LayerBase<T>>();
        // Extract waveform features and encode their context across the clip.
        var network = new WavLmNetwork<T>(engine, layers, new WavLmConfiguration
        {
            ConvDims = Enumerable.Repeat(options.FeatureEncoderDim, 7).ToArray(),
            HiddenSize = options.HiddenDim,
            Layers = options.NumLayers,
            Heads = options.NumAttentionHeads,
            IntermediateSize = options.FeedForwardDim,
            UseMaskEmbedding = true,
        });

        // Combine encoder states and pool time-delay features into the speaker embedding.
        var head = new UtteranceHead<T>(engine, layers, options.NumLayers + 1, options.HiddenDim, options.DelayWidths[0], options.EmbeddingDim, options.DelayWidths,
            options.NumTrainingSpeakers);
        var seed = Tensors.Helpers.RandomHelper.CreateSeededRandom(ResolveWaveformSeed(architecture, options.Seed));
        network.InitializeLikeReference(seed);
        head.InitializeLikeReference(seed);
        return (layers, network, head);
    }

    internal WavLmNetwork<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");
    internal UtteranceHead<T> Head => _head ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <summary>Loads WavLMForXVector weights using the parametrized positional convolution names
    /// <c>parametrizations.weight.original0</c> and <c>parametrizations.weight.original1</c>.</summary>
    /// <remarks>For legacy <c>weight_g</c> and <c>weight_v</c> keys in <c>microsoft/wavlm-base-plus-sv</c>,
    /// supply the two-argument overload with a key lookup, or use a reader that maps these names.</remarks>
    /// <param name="read">Gives a tensor's values by its name and shape.</param>
    public void LoadTorchWeights(Func<string, int[], double[]> read)
        => LoadTorchWeights(read, null);

    /// <summary>Loads a WavLM checkpoint with either legacy or parametrized weight normalization.</summary>
    /// <param name="read">Reads a tensor by its full checkpoint key and expected shape.</param>
    /// <param name="has">Tests a full checkpoint key for existence. Omit for modern parametrized checkpoints.</param>
    public void LoadTorchWeights(Func<string, int[], double[]> read, Func<string, bool>? has)
    {
        if (read is null) throw new ArgumentNullException(nameof(read));
        const string prefix = "wavlm.encoder.pos_conv_embed.conv.";
        bool modern = has is null || has(prefix + "parametrizations.weight.original0");
        if (has is not null && (modern
            ? !has(prefix + "parametrizations.weight.original1")
            : !has(prefix + "weight_g") || !has(prefix + "weight_v")))
            throw new ArgumentException("The positional convolution weight normalization pair is incomplete.", nameof(has));

        try
        {
            Network.LoadTorchWeights((name, shape) => read("wavlm." + name, shape),
                name => has?.Invoke("wavlm." + name) ?? true);
            Head.LoadTorchWeights(read);
        }
        finally
        {
            // A later invalid tensor can interrupt the import after earlier weights were already replaced.
            InvalidateCachesAfterParameterWrite();
        }
    }

    // Every waveform's hidden states, [1 or B, L, H] each.
    private IEnumerable<IReadOnlyList<Tensor<T>>> States(Tensor<T> audio, bool training)
    {
        var (rows, samples) = MonoWaveformDimensions(audio);
        var clips = Engine.Reshape(audio, new[] { rows, samples });
        double dropout = _options.DropoutRate;
        if (training) UtteranceHead<T>.ValidateDropout(dropout, nameof(_options.DropoutRate));
        var regularization = training ? new WavLmRegularization(_random, dropout, dropout, 0, dropout, _options.LayerDropRate, _options.MaskTimeProbability) : null;
        for (int r = 0; r < rows; r++)
        {
            var clip = Engine.Reshape(Engine.TensorSlice(clips, new[] { r, 0 }, new[] { 1, samples }), new[] { samples });
            yield return Network.HiddenStates(clip, regularization).Select(h => Engine.Reshape(h, new[] { 1, h.Shape[0], h.Shape[1] })).ToArray();
        }
    }

    private Tensor<T> Described(Tensor<T> audio, bool training)
    {
        var clips = States(audio, training).Select(s => Head.Forward(s)).ToArray();
        return audio.Rank == 1 ? Engine.Reshape(clips[0], new[] { clips[0].Length }) : Engine.TensorConcatenate(clips, 0);
    }


    /// <inheritdoc />
    /// <remarks>The speaker embedding (x-vector), <c>[EmbeddingDim]</c> for a waveform and <c>[B, EmbeddingDim]</c> for several.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Described(input, training: false);
    }

    /// <inheritdoc />
    /// <remarks>
    /// With <see cref="WavLMSpeakerOptions.NumTrainingSpeakers"/>, a one-hot speaker row per recording
    /// takes transformers' margin loss. Any other target is an embedding, trained with the model's loss function.
    /// </remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
    {
        if (!LearningRuleTakesStep(input, target)) return false;
        TrainWithCustomLoss(input, SpeakerObjective(input, target), _optimizer);
        return true;
    }

    /// <inheritdoc />
    private protected override T HeldOutObjective(Tensor<T> input, Tensor<T> target, ILossFunction<T> loss)
        => LearningRuleTakesStep(input, target)
            ? EvaluateOnTrainingForward(input, SpeakerObjective(input, target))
            : base.HeldOutObjective(input, target, loss);

    // The margin loss is defined on speaker scores, even when the embedding has the same width.
    private Func<Tensor<T>, Tensor<T>> SpeakerObjective(Tensor<T> input, Tensor<T> target)
    {
        int rows = input.Rank == 1 ? 1 : input.Shape[0];
        var speakers = Engine.Reshape(target, new[] { rows, _options.NumTrainingSpeakers });
        return embeddings => Head.SpeakerLoss(
            Engine.Reshape(embeddings, new[] { rows, _options.EmbeddingDim }), speakers);
    }

    /// <inheritdoc />
    // The condition under which the rule above takes the step.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> target)
    {
        int speakers = _options.NumTrainingSpeakers;
        if (!_useNativeMode || speakers <= 0 || input.Rank == 0 || target.Rank == 0) return false;
        int rows = input.Rank == 1 ? 1 : input.Shape[0];
        if (rows == 0 || target.Length != (long)rows * speakers || target.Shape[^1] != speakers) return false;

        // An embedding can have the same width. Check binary values and one selection per row on
        // the engine so dispatch only needs scalar results, even for a large speaker vocabulary.
        var labels = Engine.Reshape(target, new[] { rows, speakers });
        var binary = Engine.TensorFloor(Engine.TensorClamp(labels, NumOps.Zero, NumOps.One));
        if (!Engine.TensorEqual(labels, binary)) return false;
        var counts = Engine.ReduceSum(labels, new[] { 1 });
        return Engine.TensorCountNonzero(Engine.TensorSubtractScalar(counts, NumOps.One)) == 0;
    }

    /// <inheritdoc />
    /// <remarks>True when LayerDrop is positive: a skipped layer is not stepped that step.</remarks>
    private protected override bool TrainingForwardSkipsLayersPerStep => _options.LayerDropRate > 0;

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Described(input, training: IsTrainingMode);
    }

    /// <inheritdoc />
    /// <remarks>The forward is not a fold of <c>Layers</c>; the activations are those the network computes.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _useNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph, so the base refuses to write them.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <inheritdoc />
    /// <remarks>The network reads the waveform itself.</remarks>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => rawAudio;

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => NormalizeEmbedding(o);

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "WavLM-Speaker-Native" : "WavLM-Speaker-ONNX",
            Description = $"WavLM {_options.Variant} Speaker Embedding (Chen et al., 2022)",
            Complexity = _options.NumLayers
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["EmbeddingDim"] = _options.EmbeddingDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(WavLMSpeaker<T>)); }
    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
