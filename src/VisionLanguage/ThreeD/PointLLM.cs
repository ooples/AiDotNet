using AiDotNet.Agentic.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Grounding;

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
/// string answer = model.Answer(new[] { cloud }, "What is this?");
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
public partial class PointLLM<T> : VisualChatModelBase<T>
{
    private const string PointPrefix = "<p_start><image><p_end>";   // <image> is where the point tokens go

    /// <summary>The system prompt of Vicuna v1.1, the paper's language model.</summary>
    private const string SystemPrompt = "A chat between a curious user and an artificial intelligence assistant. "
        + "The assistant gives helpful, detailed, and polite answers to the user's questions.";

    // The paper's vocabulary is LLaMA's 32000 pieces and three more: padding and the two marks around the point tokens.
    private static readonly string[] AddedTokens = { "[PAD]", "<p_start>", "<p_end>" };

    private readonly PointLLMOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private PointLlmNetwork<T>? _network;
    private (ITokenizer From, GlammTokenizer Prompts)? _prompts;

    // The rows of the token table the feature-alignment stage leaves as they are, while a step runs.
    private T[]? _kept;

    /// <summary>Builds the model from its options, with the published parts they name.</summary>
    /// <param name="architecture">The network's input and output sizes; custom layers are not supported.</param>
    /// <param name="options">The options; the paper's 7B model when null.</param>
    /// <param name="optimizer">The optimizer; the paper's for the chosen training stage when null.</param>
    public PointLLM(NeuralNetworkArchitecture<T> architecture, PointLLMOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, maxGradNorm: 0)
    {
        _options = options ?? new PointLLMOptions();
        Options = _options;
        Validate(_options);
        base.EmbeddingDim = _options.LlmHidden;
        _optimizer = optimizer ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            phase: Aligns ? TrainingPhase.PreTraining : TrainingPhase.FineTuning);
        // The paper names no limit on the gradients.
        if (optimizer is null && _optimizer?.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> own) own.EnableGradientClipping = false;
        InitializeLayers();
        if (_options.Tokenizer is not null) _ = PromptTokenizer;   // a tokenizer that does not fit fails here, not at the first question
    }

    private bool Aligns => _options.TrainingStage == PointLLMTrainingStage.FeatureAlignment;

    internal PointLlmNetwork<T> Network => _network ?? throw new InvalidOperationException("The network is not built yet.");

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder => Network.Llm;
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.Pretrained;
    private protected override int ContextLength => _options.MaxSequenceLength;
    private protected override IReadOnlyList<string> OwnTokens => AddedTokens;
    private protected override bool RepetitionCountsPrompt => false;   // the prompt reaches the decoder as embeddings

    /// <inheritdoc/>
    public override string ModelId => "PointLLM";

    // The paper's equation 2: the likeliest token each time, until </s>.
    private protected override TextGenerationOptions PublishedGeneration => new()
    {
        MaxNewTokens = _options.MaxGenerationLength, Sample = false, BeamCount = 1,
    };

    /// <summary>The parts the chosen stage trains: the projector with the token table, or the projector with the whole language
    /// model. The point encoder never trains.</summary>
    private protected override IReadOnlyList<LayerBase<T>> TrainableLayers =>
        Network.Projector.Cast<LayerBase<T>>().Concat(Aligns ? new LayerBase<T>[] { TokenTable() } : Network.LanguageLayers).ToList();

    private BiasFreeLinearLayer<T> TokenTable() => Network.Llm.Embeddings ?? throw new InvalidOperationException("PointLLM's LLaMA has a token table.");

    // ---- Point clouds ----

    private protected override int InputRank => 2;

    private protected override string InputDescription =>
        $"A point cloud must be [points, {_options.PointChannels}] with at least {Math.Max(_options.PointGroups, _options.PointGroupSize)} points";

    private protected override bool AcceptsInput(Tensor<T> input) =>
        input.Shape[1] == _options.PointChannels && input.Shape[0] >= Math.Max(_options.PointGroups, _options.PointGroupSize);

    /// <summary>
    /// The tokens the language model reads for a point cloud: <c>[PointGroups + 1, LlmHidden]</c>. The cloud
    /// <c>[points, PointChannels]</c> is reduced to MaxPoints spread-out points, centred and scaled to the unit sphere.
    /// </summary>
    public Tensor<T> EncodePoints(Tensor<T> pointCloud)
    {
        ThrowIfDisposed();
        RequireInput(pointCloud, nameof(pointCloud));
        SetTrainingMode(false);
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        return Tokens(pointCloud);
    }

    private Tensor<T> Tokens(Tensor<T> pointCloud)
    {
        var tokens = Network.EncodePoints(PointBertEncoder<T>.Prepare(pointCloud, _options.MaxPoints));
        return Engine.Reshape(tokens, new[] { tokens.Shape[1], tokens.Shape[2] });
    }

    // ---- Conversations ----

    /// <summary>Vicuna's tokenizer with PointLLM's tokens; its text splitting follows the LLaMA tokenizer Vicuna was trained with.</summary>
    internal GlammTokenizer PromptTokenizer
    {
        get
        {
            var tokenizer = Tokenizer;
            if (_prompts is { } known && ReferenceEquals(known.From, tokenizer)) return known.Prompts;
            var given = tokenizer is ExtendedTokenizer extended ? extended.Inner : tokenizer;
            if (given is not SentencePieceModelTokenizer { Model: { IsBpe: true } model })
                throw new InvalidOperationException("PointLLM reads Vicuna's SentencePiece BPE tokenizer: set PointLLMOptions.Tokenizer to a "
                    + $"SentencePieceModelTokenizer over its tokenizer.model, not a {given.GetType().Name}.");
            var prompts = new GlammTokenizer(model, AddedTokens);
            if (prompts.VocabularySize != _options.VocabSize)
                throw new InvalidOperationException($"The tokenizer has {model.Count} tokens and PointLLM adds {AddedTokens.Length}, but the network "
                    + $"embeds PointLLMOptions.VocabSize = {_options.VocabSize}.");
            _prompts = (tokenizer, prompts);
            return prompts;
        }
    }

    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns) => Write(prompt, turns, scored: false);

    private protected override void WriteTrainingPrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns) => Write(prompt, turns, scored: true);

    // The paper's table 1: Vicuna's conversation, where the point tokens open the first question.
    private void Write(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns, bool scored)
    {
        if (turns.Sum(turn => turn.Images.Count) != 1 || turns.FirstOrDefault(turn => turn.Role != ChatRole.System)?.Images.Count != 1)
            throw new ArgumentException("A conversation with PointLLM is about one point cloud, given with the first question.", nameof(turns));
        var tokens = Tokens(turns.SelectMany(turn => turn.Images).Single());
        if (!HasTokenizer)
        {
            prompt.Features(tokens);
            return;
        }
        var system = turns.Where(turn => turn.Role == ChatRole.System).Select(turn => turn.Text).ToList();
        var rounds = new List<(string User, string? Assistant)>();
        foreach (var turn in turns)
        {
            if (turn.Role == ChatRole.System) continue;
            if (turn.Text.Contains("<image>")) throw new ArgumentException("A message holds '<image>', which marks the place of the point cloud.", nameof(turns));
            if (turn.Role == ChatRole.User && (rounds.Count == 0 || rounds[rounds.Count - 1].Assistant is not null))
                rounds.Add(((rounds.Count == 0 ? PointPrefix : string.Empty) + turn.Text, null));
            else if (turn.Role == ChatRole.Assistant && rounds.Count > 0 && rounds[rounds.Count - 1] is { Assistant: null } open)
                rounds[rounds.Count - 1] = (open.User, turn.Text);
            else throw new ArgumentException("A conversation with PointLLM alternates between questions and answers.", nameof(turns));
        }
        string conversation = GlammTokenizer.Conversation(rounds, system.Count > 0 ? string.Join("\n", system) : SystemPrompt);
        var ids = PromptTokenizer.EncodeWithImage(conversation);
        var labels = scored ? PromptTokenizer.MaskInstructions(conversation, ids) : null;
        for (int start = 0, end; start < ids.Count; start = end)
        {
            end = start + 1;
            if (ids[start] == GlammTokenizer.ImageTokenIndex)
            {
                prompt.Features(tokens);
                continue;
            }
            bool answer = IsAnswer(start);
            while (end < ids.Count && ids[end] != GlammTokenizer.ImageTokenIndex && IsAnswer(end) == answer) end++;
            var run = ids.GetRange(start, end - start);
            if (answer) prompt.AnswerIds(run);
            else prompt.Ids(run);
        }

        bool IsAnswer(int i) => labels is not null && labels[i] != GlammTokenizer.IgnoreIndex;
    }

    // ---- Training ----

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _network?.Encoder.Freeze();
    }

    /// <inheritdoc/>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        KeepRows();
        try
        {
            base.Train(input, expectedOutput);
        }
        finally
        {
            RestoreRows();
        }
    }

    private protected override VisualConversation<T> DrawTrainingSample(VisualConversation<T> sample)
    {
        KeepRows();
        return sample;
    }

    private protected override void EndTrainingSample() => RestoreRows();

    // Feature alignment adjusts only <p_start> and <p_end>, which end the token table; the optimizer sees the whole table.
    private void KeepRows()
    {
        if (!Aligns) return;
        int kept = (_options.VocabSize - (AddedTokens.Length - Array.IndexOf(AddedTokens, "<p_start>"))) * _options.LlmHidden;
        _kept = LlamaNetwork<T>.Paged(TokenTable().Weights).AsWritableSpan().Slice(0, kept).ToArray();
    }

    // Also when the step throws after its update: the next step would take the changed rows for the kept ones.
    private void RestoreRows()
    {
        if (_kept is not { } kept) return;
        _kept = null;
        var table = LlamaNetwork<T>.Paged(TokenTable().Weights);
        kept.AsSpan().CopyTo(table.AsWritableSpan());
        table.IncrementVersion();
        Engine.InvalidatePersistentTensor(table);
    }

    // ---- Building ----

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("PointLLM builds the paper's network; custom layers are not supported.");
        var o = _options;
        var layers = new List<LayerBase<T>>();
        var network = new PointLlmNetwork<T>(Engine, layers,
            new PointBertConfiguration
            {
                Channels = o.PointChannels, Groups = o.PointGroups, GroupSize = o.PointGroupSize, GroupDim = o.PointGroupDim,
                Hidden = o.PointEncoderDim, Layers = o.PointEncoderLayers, Heads = o.PointEncoderHeads,
            },
            o.ProjectorHiddenDims,
            new LlamaConfiguration
            {
                VocabSize = o.VocabSize, Hidden = o.LlmHidden, Layers = o.LlmLayers, RmsEpsilon = o.RmsNormEpsilon,
                Heads = o.LlmHeads, KeyValueHeads = o.LlmKeyValueHeads, Intermediate = o.LlmIntermediate,
            });
        Load(network, Tensors.Helpers.RandomHelper.CreateSeededRandom(o.Seed ?? 42));
        _network = network;
        Layers.AddRange(layers);
    }

    /// <summary>Loads a state dict: Point-BERT's official names, the projector's, and Hugging Face's LLaMA names.</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Network.Load(source.WithPrefix("point_encoder."), source, source);

    // The names published Point-BERT files have.
    private static readonly string[] EncoderFiles = { "point_encoder_pointbert_wcolor.pth", "model.safetensors", "pytorch_model.bin" };

    private void Load(PointLlmNetwork<T> network, Random random)
    {
        var points = PointBertEncoder<T>.InitialWeights(random);
        var language = LlamaNetwork<T>.InitialWeights(random);
        PretrainedWeights? encoder = null, vicuna = null;
        try
        {
            if (_options.PointEncoder is { } trained) encoder = new PretrainedFiles(trained).OpenWeights(EncoderFiles, _ => true);
            if (_options.Pretrained is { } source)
            {
                var files = new PretrainedFiles(source);
                var config = files.ReadConfig();
                if ((string?)config["model_type"] is { } type && type != "llama")
                    throw new NotSupportedException($"{source} is a '{type}' model; PointLLM reads a Llama one.");
                RequireConfig(config, source,
                    ("vocab_size", PublishedVocabulary, $"{nameof(PointLLMOptions.VocabSize)} without PointLLM's {AddedTokens.Length} tokens"),
                    ("num_hidden_layers", _options.LlmLayers, nameof(PointLLMOptions.LlmLayers)),
                    ("num_attention_heads", _options.LlmHeads, nameof(PointLLMOptions.LlmHeads)),
                    ("num_key_value_heads", _options.LlmKeyValueHeads, nameof(PointLLMOptions.LlmKeyValueHeads)),
                    ("rope_theta", 10000, "the model's rotary base"),
                    ("rms_norm_eps", _options.RmsNormEpsilon, nameof(PointLLMOptions.RmsNormEpsilon)));
                vicuna = files.OpenWeights(PretrainedFiles.TransformersWeights, _ => true);
                language = new ResizedTokenSource(vicuna.Weights, language, PublishedVocabulary, "model.embed_tokens.weight", "lm_head.weight");
            }
            network.Load(encoder?.Weights ?? points, points, language);
            encoder?.RequireAllUsed(name => name.EndsWith("num_batches_tracked", StringComparison.Ordinal));
            vicuna?.RequireAllUsed(name => name.EndsWith("rotary_emb.inv_freq", StringComparison.Ordinal));
        }
        finally
        {
            encoder?.Dispose();
            vicuna?.Dispose();
        }
    }

    private int PublishedVocabulary => _options.VocabSize - AddedTokens.Length;

    private static void Validate(PointLLMOptions options)
    {
        foreach (var (value, name) in new[]
        {
            (options.PointChannels, nameof(options.PointChannels)), (options.PointGroups, nameof(options.PointGroups)),
            (options.PointGroupSize, nameof(options.PointGroupSize)), (options.MaxSequenceLength, nameof(options.MaxSequenceLength)),
            (options.MaxGenerationLength, nameof(options.MaxGenerationLength)), (options.RmsNormEpsilon, nameof(options.RmsNormEpsilon)),
        })
            if (!(value > 0)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        if (options.MaxPoints < Math.Max(options.PointGroups, options.PointGroupSize))
            throw new ArgumentException($"MaxPoints ({options.MaxPoints}) must cover PointGroups ({options.PointGroups}) and PointGroupSize ({options.PointGroupSize}).", nameof(options));
        if (options.VocabSize <= AddedTokens.Length)
            throw new ArgumentException($"VocabSize ({options.VocabSize}) must exceed PointLLM's {AddedTokens.Length} added tokens.", nameof(options));
    }

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => true;

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessImage(Tensor<T> image) => image;

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc/>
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
        m.AdditionalInfo["TrainingStage"] = _options.TrainingStage.ToString();
        return m;
    }
}
