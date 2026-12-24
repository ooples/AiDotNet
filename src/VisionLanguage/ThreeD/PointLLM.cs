using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.VisionLanguage.Grounding;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// PointLLM (Xu et al. 2024): a language model that answers questions about a coloured 3D point cloud.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>A frozen Point-BERT turns the cloud into 513 features, a projector turns those into tokens of the language model's
/// width, and Vicuna reads them between <c>&lt;p_start&gt;</c> and <c>&lt;p_end&gt;</c> ahead of the question.</para>
/// <para>This implementation is built from the paper and from the published Point-BERT and LLaMA code, not from the authors'
/// PointLLM code, whose license is non-commercial. The paper gives the vocabulary size (32003) but not the order of the added
/// tokens, so the released PointLLM weights are not claimed to load.</para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "PointLLM: Empowering Large Language Models to Understand Point Clouds" (Xu et al., ECCV
/// 2024)</item><item>Paper: "Point-BERT: Pre-training 3D Point Cloud Transformers with Masked Point Modeling" (Yu et al., CVPR
/// 2022)</item></list></para>
/// <para><b>For Beginners:</b> Give it a 3D scan as a list of points, each with a position and a colour, and ask about it in
/// words. Train it with <c>AiModelBuilder.Build(samples)</c> on conversations about scans.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 8192, inputWidth: 6, outputSize: 4096);
///
/// var model = new PointLLM&lt;float&gt;(architecture, new PointLLMOptions
/// {
///     Tokenizer = AutoTokenizer.FromPretrained("vicuna-7b-v1.1"),   // a directory with Vicuna's tokenizer.model
/// });
/// var cloud = Tensor&lt;float&gt;.CreateRandom(8192, 6);   // [points, x y z red green blue]
/// string answer = model.Chat(cloud, "What is this?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The cloud is centred, scaled to the unit sphere and divided into groups of points before the point encoder's first layer.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features)]
[ResearchPaper(
    "PointLLM: Empowering Large Language Models to Understand Point Clouds",
    "https://arxiv.org/abs/2308.16911",
    Year = 2024,
    Authors = "Xu et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-3, ReferenceBatchSize = 128,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Phase = TrainingPhase.PreTraining,
                Source = "Xu et al. 2024, supplementary C: AdamW with a cosine learning rate schedule; the feature "
                        + "alignment stage trains for 3 epochs at a batch size of 128 and a learning rate of 2e-3.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-5, ReferenceBatchSize = 32,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Phase = TrainingPhase.FineTuning,
                Source = "Xu et al. 2024, supplementary C: the instruction tuning stage trains for 3 epochs at a "
                        + "batch size of 32 and a learning rate of 2e-5, under the same optimizer and schedule.")]
public partial class PointLLM<T> : VisionLanguageModelBase<T>, IThreeDVisionLanguageModel<T>, ISampleObjectiveModel<T, VisualConversation<T>>
{
    private const string PointPrefix = "<p_start><image><p_end>";   // <image> is where the point tokens go

    /// <summary>The system prompt of Vicuna v1.1, the paper's language model.</summary>
    private const string SystemPrompt = "A chat between a curious user and an artificial intelligence assistant. "
        + "The assistant gives helpful, detailed, and polite answers to the user's questions.";

    // The paper's vocabulary is LLaMA's 32000 pieces and three more: padding and the two marks around the point tokens.
    private static readonly string[] AddedTokens = { "[PAD]", "<p_start>", "<p_end>" };

    private readonly PointLLMOptions _options;
    private readonly PointLLMTrainingStage _trainingStage;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private bool _disposed;
    private PointLlmNetwork<T>? _network;
    private GlammTokenizer? _tokenizer;
    private HashSet<Tensor<T>>? _trainable;
    // Keep a stable parameter identity for the optimizer. The full token table remains the checkpoint format.
    private Tensor<T>? _alignmentMarkers;

    /// <summary>Creates PointLLM with freshly initialized weights.</summary>
    /// <param name="architecture">The network's input and output sizes; custom layers are not supported.</param>
    /// <param name="options">The options; the paper's 7B model when null.</param>
    /// <param name="optimizer">The optimizer; the paper's for the chosen training stage when null.</param>
    public PointLLM(NeuralNetworkArchitecture<T> architecture, PointLLMOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options?.Clone() ?? new PointLLMOptions();
        _trainingStage = _options.TrainingStage;
        Options = _options;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
                phase: _trainingStage == PointLLMTrainingStage.FeatureAlignment ? TrainingPhase.PreTraining : TrainingPhase.FineTuning)
            ?? throw new InvalidOperationException("PointLLM declares its paper recipe.");
        base.EmbeddingDim = _options.LlmHidden;
        InitializeLayers();
    }

    internal PointLlmNetwork<T> Network => _network ?? throw new InvalidOperationException("The network is not initialized.");

    internal GlammTokenizer Tokenizer => _tokenizer ??= LoadTokenizer();

    // Vicuna's tokenizer with PointLLM's tokens; its text splitting follows the LLaMA tokenizer Vicuna was trained with.
    private GlammTokenizer LoadTokenizer()
    {
        var given = _options.Tokenizer ?? throw new InvalidOperationException(
            "PointLLM needs a tokenizer for text: set PointLLMOptions.Tokenizer to Vicuna's.");
        if (given is not SentencePieceModelTokenizer { Model: { IsBpe: true } model })
            throw new InvalidOperationException("PointLLM reads Vicuna's SentencePiece BPE tokenizer: set PointLLMOptions.Tokenizer to a "
                + $"SentencePieceModelTokenizer over its tokenizer.model, not a {given.GetType().Name}.");
        var tokenizer = new GlammTokenizer(model, AddedTokens);
        if (tokenizer.VocabularySize != _options.VocabSize)
            throw new InvalidOperationException($"The tokenizer has {model.Count} tokens and PointLLM adds {AddedTokens.Length}, but the network "
                + $"embeds PointLLMOptions.VocabSize = {_options.VocabSize}.");
        return tokenizer;
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("PointLLM builds the paper's network; custom layers are not supported.");
        var o = _options;
        if ((long)o.MaxSequenceLength <= (long)o.PointGroups + 1)
            throw new ArgumentOutOfRangeException(nameof(o.MaxSequenceLength), o.MaxSequenceLength,
                "The sequence needs room for the point groups, the class token and at least one text token.");
        if (o.MaxGenerationLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(o.MaxGenerationLength), o.MaxGenerationLength,
                "At least one generation token must be allowed.");
        if (o.MaxPoints < Math.Max(o.PointGroups, o.PointGroupSize))
            throw new ArgumentException($"MaxPoints ({o.MaxPoints}) must cover PointGroups ({o.PointGroups}) and PointGroupSize ({o.PointGroupSize}).");
        if (o.VocabSize <= AddedTokens.Length)
            throw new ArgumentException($"VocabSize ({o.VocabSize}) must exceed PointLLM's {AddedTokens.Length} added tokens.");
        if (o.Tokenizer is not null) _tokenizer = LoadTokenizer();   // a tokenizer that does not fit fails here, not at the first question
        var layers = new List<NeuralNetworks.Layers.LayerBase<T>>();
        _network = new PointLlmNetwork<T>(Engine, layers,
            new PointBertConfiguration
            {
                Channels = o.PointChannels, Groups = o.PointGroups, GroupSize = o.PointGroupSize, GroupDim = o.PointGroupDim,
                Hidden = o.PointEncoderDim, Layers = o.PointEncoderLayers, Heads = o.PointEncoderHeads,
            },
            o.ProjectorHiddenDims,
            new LlamaConfiguration
            {
                VocabSize = o.VocabSize, Hidden = o.LlmHidden, Layers = o.LlmLayers,
                Heads = o.LlmHeads, KeyValueHeads = o.LlmKeyValueHeads, Intermediate = o.LlmIntermediate,
            });
        _network.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(o.Seed ?? 42));
        if (_trainingStage == PointLLMTrainingStage.FeatureAlignment)
            _alignmentMarkers = new Tensor<T>(new[] { 2, o.LlmHidden });
        Layers.AddRange(layers);
    }

    /// <summary>Loads a state dict: Point-BERT's official names, the projector's, and Hugging Face's LLaMA names.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source) => Network.LoadTorchWeights(source);

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <inheritdoc />
    public int EmbeddingDimension => _options.LlmHidden;

    /// <inheritdoc />
    public int DecoderEmbeddingDim => _options.LlmHidden;

    /// <inheritdoc />
    public int MaxGenerationLength => _options.MaxGenerationLength;

    /// <inheritdoc />
    public int MaxPoints => _options.MaxPoints;

    /// <inheritdoc />
    public int PointChannels => _options.PointChannels;

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        if (_network is null) return;
        _network.Llm.Training = isTraining;
        _network.Encoder.Freeze();
    }

    /// <summary>The parts the chosen stage trains: the projector with the two point markers, or the projector with the whole language
    /// model. The point encoder never trains.</summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> candidates)
    {
        if (_trainable is null)
        {
            var layers = new List<NeuralNetworks.Layers.LayerBase<T>>(Network.Projector);
            if (_trainingStage == PointLLMTrainingStage.InstructionTuning) layers.AddRange(Network.LanguageLayers);
            _trainable = new HashSet<Tensor<T>>(AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(layers),
                TensorReferenceComparer<Tensor<T>>.Instance);
        }
        var selected = candidates.Where(_trainable.Contains).ToList();
        if (_alignmentMarkers is { } markers) selected.Add(markers);
        return selected;
    }

    private NeuralNetworks.Layers.BiasFreeLinearLayer<T> TokenTable
        => Network.Llm.Embeddings ?? throw new InvalidOperationException("PointLLM's LLaMA has a token table.");

    // A batch of clouds [B, N, C], each reduced to MaxPoints spread-out points, centred and scaled to the unit sphere.
    private Tensor<T> Prepared(Tensor<T> clouds)
    {
        int channels = _options.PointChannels;
        if (clouds is null) throw new ArgumentNullException(nameof(clouds));
        if (clouds.Rank is not (2 or 3) || clouds.Shape[clouds.Rank - 1] != channels)
            throw new ArgumentException($"PointLLM reads a point cloud [points, {channels}] or [B, points, {channels}]; got "
                + $"[{string.Join(", ", clouds.Shape.ToArray())}].", nameof(clouds));
        int batch = clouds.Rank == 3 ? clouds.Shape[0] : 1, given = clouds.Shape[clouds.Rank - 2], kept = Math.Min(given, _options.MaxPoints);
        var values = ConversionsHelper.ToDoubles<T>(clouds.ToArray());
        var prepared = new double[batch * kept * channels];
        for (int b = 0; b < batch; b++)
        {
            var cloud = new double[given * channels];
            Array.Copy(values, b * cloud.Length, cloud, 0, cloud.Length);
            var chosen = given > kept ? PointBertEncoder<T>.FarthestPoints(cloud, channels, kept) : Enumerable.Range(0, given).ToArray();
            var centre = new double[3];
            foreach (int p in chosen)
                for (int axis = 0; axis < 3; axis++) centre[axis] += cloud[p * channels + axis] / kept;
            double radius = 0;
            foreach (int p in chosen)
            {
                double x = cloud[p * channels] - centre[0], y = cloud[p * channels + 1] - centre[1], z = cloud[p * channels + 2] - centre[2];
                radius = Math.Max(radius, Math.Sqrt(x * x + y * y + z * z));
            }
            if (!(radius > 0)) radius = 1;   // every point in one place
            for (int k = 0; k < kept; k++)
            {
                int to = (b * kept + k) * channels;
                Array.Copy(cloud, chosen[k] * channels, prepared, to, channels);
                for (int axis = 0; axis < 3; axis++) prepared[to + axis] = (prepared[to + axis] - centre[axis]) / radius;
            }
        }
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(prepared), new[] { batch, kept, channels });
    }

    /// <summary>
    /// The tokens the language model reads for a point cloud: <c>[PointGroups + 1, LlmHidden]</c> for one cloud
    /// <c>[points, channels]</c>, with a leading batch axis for a batch of clouds.
    /// </summary>
    public Tensor<T> EncodePoints(Tensor<T> pointCloud)
    {
        ThrowIfDisposed();
        var tokens = Network.EncodePoints(Prepared(pointCloud));
        return pointCloud.Rank == 3 ? tokens : Engine.Reshape(tokens, new[] { tokens.Shape[1], tokens.Shape[2] });
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => EncodePoints(input);

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => EncodePoints(input);

    /// <summary>Answers a question about a point cloud.</summary>
    /// <param name="pointCloud">One cloud <c>[points, channels]</c>.</param>
    /// <param name="question">The question or instruction.</param>
    /// <param name="maxNewTokens">The most tokens to write; <see cref="PointLLMOptions.MaxGenerationLength"/> when null.</param>
    /// <param name="history">The earlier questions and answers about the same cloud, in order; none when null.</param>
    /// <returns>The answer.</returns>
    public string Chat(Tensor<T> pointCloud, string question, int? maxNewTokens = null, IReadOnlyList<VisualConversationTurn<T>>? history = null)
        => Tokenizer.Decode(Answer(pointCloud, question, history ?? Array.Empty<VisualConversationTurn<T>>(), maxNewTokens)
            .Where(id => id != Tokenizer.EosId)).Trim();

    /// <summary>Returns one vector of unnormalized token logits per greedy decoding step for a single cloud.</summary>
    /// <returns>A tensor <c>[steps, vocabulary]</c>. The final row includes the end-of-sentence decision when
    /// generation stops at that token. For decoded text, use <see cref="Chat"/>.</returns>
    public Tensor<T> GenerateFrom3D(Tensor<T> pointCloud, string prompt)
    {
        var rows = new List<Tensor<T>>();
        Answer(pointCloud, prompt, Array.Empty<VisualConversationTurn<T>>(), null, rows);
        return Engine.TensorStack(rows.ToArray(), 0);
    }

    // Greedy decoding, the paper's equation 2: the likeliest token each time, until </s>.
    private List<int> Answer(Tensor<T> pointCloud, string question, IReadOnlyList<VisualConversationTurn<T>> history,
        int? maxNewTokens, List<Tensor<T>>? stepLogits = null)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(question)) throw new ArgumentException("The question is empty.", nameof(question));
        int limit = maxNewTokens ?? _options.MaxGenerationLength;
        if (limit <= 0) throw new ArgumentOutOfRangeException(nameof(maxNewTokens), limit, "At least one token must be allowed.");
        if (history.Any(t => t.Inputs is { Count: > 0 }))
            throw new ArgumentException("A conversation is about one point cloud: pass it as pointCloud, and leave Inputs of the earlier turns empty.", nameof(history));
        var turns = history.Select(t => (t.Question, (string?)t.Answer)).Append((question, null)).ToList();
        var ids = Tokenizer.EncodeWithImage(Conversation(turns));
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        var (embeddings, _) = Network.Sequence(ids, null, Single(Network.Project(Features(pointCloud))));
        int length = embeddings.Shape[1];
        if (length >= _options.MaxSequenceLength)
            throw new ArgumentException($"The conversation and the point cloud take {length} tokens; the model reads {_options.MaxSequenceLength}.", nameof(question));
        limit = Math.Min(limit, _options.MaxSequenceLength - length);
        var cache = new LlamaCache<T>();
        var answer = new List<int>();
        while (true)
        {
            var (_, logits) = Network.Llm.Forward(embeddings, null, null, cache, lastLogitsOnly: true);
            var scores = logits ?? throw new InvalidOperationException("PointLLM's LLaMA has a head.");
            stepLogits?.Add(Engine.Reshape(scores, new[] { scores.Length }));
            int next = Audio.AudioEngineOps.FirstArgMaxSequential(Engine, scores);
            answer.Add(next);
            if (next == Tokenizer.EosId || answer.Count >= limit) return answer;
            embeddings = Network.Llm.Embed(new[,] { { next } });
        }
    }

    private Tensor<T> Features(Tensor<T> pointCloud)
    {
        if (pointCloud is { Rank: 3 } && pointCloud.Shape[0] != 1) throw new ArgumentException("A conversation is about one point cloud.", nameof(pointCloud));
        return Network.Features(Prepared(pointCloud));
    }

    private Tensor<T> Single(Tensor<T> tokens) => Engine.Reshape(tokens, new[] { tokens.Shape[1], tokens.Shape[2] });

    // The one cloud a sample is about, which its first turn shows.
    private static Tensor<T> Cloud(VisualConversation<T> sample)
        => sample.Turns[0].Inputs is { Count: 1 } first && sample.Turns.Skip(1).All(t => t.Inputs is not { Count: > 0 })
            ? first[0]
            : throw new ArgumentException("PointLLM's conversations are about one point cloud: put it in the first turn's Inputs, and none in later turns.", nameof(sample));

    // The paper's table 1: the point tokens open the first question.
    private static string Conversation(IReadOnlyList<(string User, string? Assistant)> turns)
        => GlammTokenizer.Conversation(turns.Select((t, i) => (i == 0 ? PointPrefix + t.User : t.User, t.Assistant)).ToList(), SystemPrompt);

    // The ids and labels of a sample: only the answers and their </s> are scored.
    private (List<int> Ids, int[] Labels) Supervision(VisualConversation<T> sample)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        if (sample.Turns is null || sample.Turns.Count == 0) throw new ArgumentException("A sample needs at least one question and answer.", nameof(sample));
        var conversation = Conversation(sample.Turns.Select(t => (t.Question, (string?)t.Answer)).ToList());
        var ids = Tokenizer.EncodeWithImage(conversation);
        var labels = Tokenizer.MaskInstructions(conversation, ids);
        int keep = _options.MaxSequenceLength - Network.Encoder.Tokens + 1;
        if (ids.Count > keep)
        {
            if (keep <= 0 || labels.Take(keep).All(label => label == GlammTokenizer.IgnoreIndex))
                throw new ArgumentException($"Nothing of the answers is left within MaxSequenceLength ({_options.MaxSequenceLength}).", nameof(sample));
            ids = ids.Take(keep).ToList();
            labels = labels.Take(keep).ToArray();
        }
        return (ids, labels);
    }

    private Tensor<T> Loss(Tensor<T> features, List<int> ids, int[] labels, Tensor<T>? markers = null)
    {
        var (embeddings, stretched) = Network.Sequence(ids, labels, Single(Network.Project(features)), markers);
        var (_, logits) = Network.Llm.ForwardWithLogits(embeddings);
        return Network.Llm.CausalLmLoss(logits, stretched ?? throw new InvalidOperationException("The labels were not stretched."));
    }

    /// <summary>One training step of the chosen stage on a conversation about a point cloud, with the paper's loss: the
    /// cross-entropy of the answers' tokens.</summary>
    /// <returns>The loss of the step.</returns>
    public T Train(VisualConversation<T> sample)
    {
        ThrowIfDisposed();
        if (_options.TrainingStage != _trainingStage)
            throw new InvalidOperationException($"This PointLLM was initialized for {_trainingStage}. Construct a new model to change the training stage and its optimizer.");
        var (ids, labels) = Supervision(sample);
        var features = Features(Cloud(sample));   // the encoder is frozen: once per step, outside the differentiated part
        if (_alignmentMarkers is not { } markers)
            return TrainWithCustomObjective(features, features, (x, _) => Loss(x, ids, labels), _optimizer);

        // A checkpoint restore or SetParameters can replace the table between calls.
        // Only its final two rows participate in alignment, including adaptive optimizer state.
        var table = LlamaNetwork<T>.Paged(TokenTable.Weights);
        int offset = table.Length - markers.Length;
        table.AsSpan().Slice(offset).CopyTo(markers.AsWritableSpan());
        markers.IncrementVersion();
        Engine.InvalidatePersistentTensor(markers);
        T loss = TrainWithCustomObjective(features, features, (x, _) => Loss(x, ids, labels, markers), _optimizer);
        markers.AsSpan().CopyTo(table.AsWritableSpan().Slice(offset));
        table.IncrementVersion();
        Engine.InvalidatePersistentTensor(table);
        return loss;
    }

    /// <summary>The paper's loss on a conversation about a point cloud, without training.</summary>
    public T EvaluateTrainingObjective(VisualConversation<T> sample)
    {
        ThrowIfDisposed();
        var (ids, labels) = Supervision(sample);
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        return Loss(Features(Cloud(sample)), ids, labels)[0];
    }

    /// <summary>PointLLM trains on conversations, which a tensor target cannot carry.</summary>
    /// <exception cref="NotSupportedException">Always: use <see cref="Train(VisualConversation{T})"/>.</exception>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected) => throw new NotSupportedException(
        "PointLLM trains on conversations about point clouds: use AiModelBuilder.Build(samples) or Train(sample) with VisualConversation.");

    Tensor<T> IVisualEncoder<T>.EncodeImage(Tensor<T> image) => throw ReadsPoints();

    Tensor<T> IGenerativeVisionLanguageModel<T>.GenerateFromImage(Tensor<T> image, string? prompt) => throw ReadsPoints();

    // It reads no images, so their size and channels are zero.
    int IVisualEncoder<T>.ImageSize => 0;

    int IVisualEncoder<T>.ImageChannels => 0;

    private static NotSupportedException ReadsPoints() => new("PointLLM reads point clouds, not images: use Chat, GenerateFrom3D or EncodePoints.");

    /// <inheritdoc />
    /// <remarks>Every layer is sized at construction and <see cref="NeuralNetworkBase{T}.Layers"/> is not a chain.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => true;

    /// <summary>The cloud as the point encoder reads it: at most MaxPoints points, centred and scaled to the unit sphere.</summary>
    protected override Tensor<T> PreprocessImage(Tensor<T> image) => Prepared(image);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "PointLLM",
            Description = "PointLLM (Xu et al., 2024): a language model that answers questions about coloured point clouds.",
            FeatureCount = _options.PointChannels,
            Complexity = _options.PointEncoderLayers + _options.LlmLayers,
        };
        m.AdditionalInfo["Architecture"] = "PointLLM";
        m.AdditionalInfo["TrainingStage"] = _trainingStage.ToString();
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(PointLLM<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        if (disposing) _alignmentMarkers?.Dispose();
        base.Dispose(disposing);
    }
}
