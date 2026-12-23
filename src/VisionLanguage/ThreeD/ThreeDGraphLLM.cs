using System.Text.RegularExpressions;
using AiDotNet.Agentic.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// 3DGraphLLM (Zemskova and Yudin 2024): a language model that answers questions about a 3D scene, which it reads as a graph:
/// every object with its features, and how it relates to its nearest neighbors.
/// </summary>
/// <remarks>
/// <para>
/// The model reads features, as the published one does: the objects come from an instance segmentation such as Mask3D, their
/// point features from Uni3D, their image features from DINOv2, and the relation features from VL-SAT. Those networks are not
/// part of 3DGraphLLM. <see cref="Scene"/> puts the features of a scene into the one tensor the model reads.
/// </para>
/// <para>
/// Every object has a name, <c>&lt;OBJ000&gt;</c> for the first, that questions and answers can use. Differences from the
/// published code: an answer ends in each beam by itself, where that code stops all beams with the first; and training pairs
/// every relation with its own neighbor, where that code mixes up the second neighbor's relations when it renumbers the objects.
/// </para>
/// <para><b>For Beginners:</b> Describe a scanned room as a list of objects, then ask "Which chair is closest to the
/// window?".</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var model = new ThreeDGraphLLM&lt;float&gt;(architecture, new ThreeDGraphLLMOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("meta-llama/Meta-Llama-3-8B-Instruct"),
///     Checkpoint = PretrainedSource.HuggingFace("wingrune/3DGraphLLM"),
/// });
/// var scene = model.Scene(pointFeatures, imageFeatures, boxes, relationFeatures);
/// string answer = model.Answer(new[] { scene }, "What is &lt;OBJ004&gt;?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "3DGraphLLM: Combining Semantic Graphs and Large Language Models for 3D Scene Understanding",
    "https://arxiv.org/abs/2412.18450",
    Year = 2024,
    Authors = "Tatiana Zemskova, Dmitry Yudin"
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-6, WeightDecay = 0.02, ReferenceBatchSize = 8,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Zemskova and Yudin 2024, Sec. 4: a batch size of 8 trained for 3 epochs at an "
                        + "initial learning rate of 5e-6 following a cosine annealing schedule. AdamW and its "
                        + "weight decay of 0.02 are the released configuration's.")]
public partial class ThreeDGraphLLM<T> : VisualChatModelBase<T>
{
    private const string EndOfAnswer = "</s>";

    private readonly ThreeDGraphLLMOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly Random _random;
    private ThreeDGraphLlmNetwork<T>? _network;

    // How the current training step numbers the objects: the object each number stands for; null for their own order.
    private int[]? _order;

    /// <summary>Builds the model from its options, with the published weights when they name them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published model's sizes.</param>
    /// <param name="optimizer">The optimizer; null for the paper's AdamW with the options' learning rate and weight decay.</param>
    public ThreeDGraphLLM(NeuralNetworkArchitecture<T> architecture, ThreeDGraphLLMOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, maxGradNorm: (options ??= new ThreeDGraphLLMOptions()).MaxGradNorm)
    {
        _options = options;
        Options = _options;
        Validate(_options);
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);
        DrawOrder = Shuffled;
        base.EmbeddingDim = _options.DecoderDim;
        _optimizer = optimizer ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay);
        // The released recipe decays no vectors: the biases of the projections and their normalization.
        if (optimizer is null && _optimizer?.GetOptions() is AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> adamW)
        {
            adamW.ExcludeBiasFromWeightDecay = true;
            adamW.MaxGradientNorm = _options.MaxGradNorm;
        }
        InitializeLayers();
    }

    internal ThreeDGraphLlmNetwork<T> Network => _network ?? throw new InvalidOperationException("The network is not built yet.");

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder => Network.Llm;
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.Pretrained;
    private protected override int ContextLength => _options.MaxSequenceLength;
    private protected override IReadOnlyList<LayerBase<T>> TrainableLayers => Network.Trained;
    private protected override IReadOnlyList<string> OwnTokens =>
        Enumerable.Range(0, _options.MaxObjects).Select(ObjectName).ToArray();

    /// <inheritdoc/>
    public override string ModelId => _options.Checkpoint?.ToString() ?? "3DGraphLLM";

    // Its prompt reaches the decoder as embeddings, so the repetition rule sees only the answer.
    private protected override bool RepetitionCountsPrompt => false;

    private protected override TextGenerationOptions PublishedGeneration => new()
    {
        MaxNewTokens = _options.MaxGenerationLength, MinNewTokens = 1, Sample = false, BeamCount = _options.BeamCount,
        LengthPenalty = 1.0, RepetitionPenalty = _options.RepetitionPenalty, StopSequences = new[] { "###" },
    };

    // An answer ends with "</s>", which is not a token of Llama 3 but the text it was trained to write; its first token ends the
    // answer, as in the published code. Llama 3's own end tokens do too.
    private protected override IReadOnlyCollection<int> EndTokenIds
    {
        get
        {
            var ends = new HashSet<int> { Encode(EndOfAnswer)[0] };
            foreach (var token in new[] { "<|end_of_text|>", "<|eot_id|>" })
                if (Tokenizer.Vocabulary.ContainsToken(token)) ends.Add(Tokenizer.Vocabulary.GetTokenId(token));
            return ends;
        }
    }

    private List<int> Encode(string text) => Tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds;

    private protected override int InputRank => 2;

    private protected override string InputDescription =>
        $"A scene must be [objects, {SceneWidth}] with at most {_options.MaxObjects} objects, as {nameof(Scene)} returns it";

    private protected override bool AcceptsInput(Tensor<T> input) => input.Shape[1] == SceneWidth && input.Shape[0] <= _options.MaxObjects;

    private int SceneWidth => _options.PointFeatureDim + _options.ImageFeatureDim + 6 + _options.NumNeighbors * _options.RelationFeatureDim;

    /// <summary>The name of an object in questions and answers, such as <c>&lt;OBJ004&gt;</c> for index 4.</summary>
    /// <param name="index">The object's row in the scene.</param>
    public static string ObjectName(int index) => index is >= 0 and < 1000
        ? $"<OBJ{index:000}>"
        : throw new ArgumentOutOfRangeException(nameof(index), index, "Objects have three-digit names.");

    /// <summary>
    /// Puts a scene's features into the one tensor <c>[objects, width]</c> the model reads.
    /// </summary>
    /// <param name="pointFeatures">Each object's point-cloud feature <c>[objects, PointFeatureDim]</c>, a zero row where there is
    /// none.</param>
    /// <param name="imageFeatures">Each object's image feature <c>[objects, ImageFeatureDim]</c>, a zero row where there is
    /// none.</param>
    /// <param name="boxes">Each object's box <c>[objects, 6]</c>: center x, y, z and size x, y, z.</param>
    /// <param name="relationFeatures">How each object relates to its neighbors, <c>[objects, NumNeighbors, RelationFeatureDim]</c>
    /// in the order of <see cref="Neighbors"/>; null for zero features. Entries of neighbors a small scene does not have are not
    /// read.</param>
    public Tensor<T> Scene(Tensor<T> pointFeatures, Tensor<T> imageFeatures, Tensor<T> boxes, Tensor<T>? relationFeatures = null)
    {
        int objects = Rows(boxes, nameof(boxes), 6);
        if (objects > _options.MaxObjects)
            throw new ArgumentException($"The scene has {objects} objects; the model names {_options.MaxObjects}.", nameof(boxes));
        void Require(Tensor<T> rows, string name, int width)
        {
            if (Rows(rows, name, width) != objects) throw new ArgumentException($"{name} needs one row for each of the {objects} boxes.", name);
        }
        Require(pointFeatures, nameof(pointFeatures), _options.PointFeatureDim);
        Require(imageFeatures, nameof(imageFeatures), _options.ImageFeatureDim);
        int neighbors = _options.NumNeighbors, width = _options.RelationFeatureDim;
        if (neighbors == 0) return Engine.TensorConcatenate(new[] { pointFeatures, imageFeatures, boxes }, 1);
        relationFeatures ??= new Tensor<T>(new[] { objects, neighbors, width });
        if (!relationFeatures.Shape.ToArray().SequenceEqual(new[] { objects, neighbors, width }))
            throw new ArgumentException($"relationFeatures must be [{objects}, {neighbors}, {width}]; got "
                + $"[{string.Join(", ", relationFeatures.Shape.ToArray())}].", nameof(relationFeatures));
        return Engine.TensorConcatenate(new[] { pointFeatures, imageFeatures, boxes, Engine.Reshape(relationFeatures, new[] { objects, neighbors * width }) }, 1);
    }

    private static int Rows(Tensor<T> rows, string name, int width)
    {
        if (rows is null) throw new ArgumentNullException(name);
        if (rows.Rank != 2 || rows.Shape[1] != width || rows.Shape[0] == 0)
            throw new ArgumentException($"{name} must be [objects, {width}]; got [{string.Join(", ", rows.Shape.ToArray())}].", name);
        return rows.Shape[0];
    }

    /// <summary>
    /// The neighbors each object is described with: the nearest others by the distance of the box centers, without duplicates.
    /// Relation features are computed for these pairs.
    /// </summary>
    /// <param name="boxes">Each object's box <c>[objects, 6]</c>: center x, y, z and size x, y, z.</param>
    /// <returns>For each object the rows of its neighbors, nearest first; fewer than
    /// <see cref="ThreeDGraphLLMOptions.NumNeighbors"/> where the scene has no more.</returns>
    public IReadOnlyList<IReadOnlyList<int>> Neighbors(Tensor<T> boxes)
    {
        Rows(boxes, nameof(boxes), 6);
        return NeighborRows(boxes);
    }

    private int[][] NeighborRows(Tensor<T> boxes) => ThreeDGraphLlmNetwork<T>.Neighbors(
        boxes.Cast<double>().ToArray(), _options.NumNeighbors, _options.DuplicateIoU, _options.MinNeighborDistance);

    // The scene's tokens; the object a number stands for is order's.
    private Tensor<T> Encode(Tensor<T> scene)
    {
        int n = scene.Shape[0], at = 0;
        Tensor<T> Columns(int width)
        {
            var part = Engine.TensorNarrow(scene, 1, at, width);
            at += width;
            return part;
        }
        var points = Columns(_options.PointFeatureDim);
        var images = Columns(_options.ImageFeatureDim);
        var neighbors = NeighborRows(Columns(6));
        var relations = _options.NumNeighbors == 0 ? null : Columns(_options.NumNeighbors * _options.RelationFeatureDim);
        if (_order is { } order)
        {
            var rows = new Tensor<int>(order, new[] { n });
            var number = new int[n];
            for (int i = 0; i < n; i++) number[order[i]] = i;
            points = Engine.TensorIndexSelect(points, rows, 0);
            images = Engine.TensorIndexSelect(images, rows, 0);
            if (relations is not null) relations = Engine.TensorIndexSelect(relations, rows, 0);
            neighbors = order.Select(i => neighbors[i].Select(j => number[j]).ToArray()).ToArray();
        }
        return Network.Tokens(points, images,
            relations is null ? null : Engine.Reshape(relations, new[] { n, _options.NumNeighbors, _options.RelationFeatureDim }), neighbors);
    }

    // The published prompt, each piece tokenized by itself. Vicuna's layout continues it for later turns.
    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns) => Write(prompt, turns, " ");

    // The published training code writes the question without the space its evaluation code puts before it.
    private protected override void WriteTrainingPrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns) => Write(prompt, turns, string.Empty);

    private void Write(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns, string beforeQuestion)
    {
        var scenes = turns.SelectMany(turn => turn.Images).ToList();
        if (scenes.Count != 1 || turns.FirstOrDefault(turn => turn.Role != ChatRole.System)?.Images.Count != 1)
            throw new ArgumentException("A conversation with 3DGraphLLM is about one scene, given with the first question.", nameof(turns));
        var system = turns.Where(turn => turn.Role == ChatRole.System).Select(turn => turn.Text).ToList();
        if (HasToken("<|begin_of_text|>")) prompt.Token("<|begin_of_text|>");
        else if (HasToken(Vicuna)) prompt.Token(Vicuna);
        prompt.Text((system.Count > 0 ? string.Join("\n", system) : _options.SystemPrompt)
            + " The conversation centers around an indoor scene. Object information: [").Break();
        prompt.Features(Encode(scenes[0]));
        bool first = true;
        foreach (var turn in turns)
            switch (turn.Role)
            {
                case ChatRole.System:
                    break;
                case ChatRole.User:
                    prompt.Text(first ? "]. USER: " : "USER: ").Break().Text($"{beforeQuestion}{turn.Text} ASSISTANT: ").Break();
                    first = false;
                    break;
                case ChatRole.Assistant:
                    prompt.Answer(turn.Text + EndOfAnswer).Break();
                    break;
                default:
                    throw new NotSupportedException($"3DGraphLLM has no messages of role {turn.Role}.");
            }
    }

    // The sentence-start token of Vicuna, the paper's other language model.
    private const string Vicuna = "<s>";

    private bool HasToken(string token) => HasTokenizer && Tokenizer.Vocabulary.ContainsToken(token);

    /// <summary>Draws which object each number stands for in a training step.</summary>
    internal Func<int, int[]> DrawOrder { get; set; }

    private int[] Shuffled(int n)
    {
        var order = Enumerable.Range(0, n).ToArray();
        for (int i = n - 1; i > 0; i--)
        {
            int j = _random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }
        return order;
    }

    // Numbers the objects anew: "<OBJ004>" becomes the number object 4 has in this step.
    private protected override VisualConversation<T> DrawTrainingSample(VisualConversation<T> sample)
    {
        _order = null;
        if (!_options.ShuffleObjects || sample.Turns?.SelectMany(turn => turn.Inputs ?? Array.Empty<Tensor<T>>()).FirstOrDefault() is not { Rank: 2 } scene)
            return sample;
        int n = scene.Shape[0];
        var order = DrawOrder(n);
        string Renumber(string text) => Regex.Replace(text, "<OBJ(\\d{3})>", match =>
        {
            int number = Array.IndexOf(order, int.Parse(match.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture));
            return number >= 0 ? ObjectName(number)
                : throw new ArgumentException($"The sample names {match.Value}, but its scene has {n} objects.", nameof(sample));
        });
        var drawn = new VisualConversation<T>(sample.Turns.Select(turn => turn with { Question = Renumber(turn.Question), Answer = Renumber(turn.Answer) }).ToList());
        _order = order;
        return drawn;
    }

    private protected override void EndTrainingSample() => _order = null;

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("3DGraphLLM builds the published network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var network = new ThreeDGraphLlmNetwork<T>(Engine, layers, _options);
        Load(network);
        _network = network;
        Layers.AddRange(layers);
    }

    // The published file, or the same tensors converted to safetensors.
    private static readonly string[] PublishedWeights = { "3dgraphllm.pth", "3dgraphllm.safetensors" };

    private void Load(ThreeDGraphLlmNetwork<T> network)
    {
        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        PretrainedWeights? language = null, checkpoint = null;
        try
        {
            if (_options.Pretrained is { } source)
            {
                var files = new PretrainedFiles(source);
                var config = files.ReadConfig();
                if ((string?)config["model_type"] is { } type && type != "llama")
                    throw new NotSupportedException($"{source} is a '{type}' model; 3DGraphLLM reads a Llama one.");
                RequireConfig(config, source,
                    ("vocab_size", _options.VocabSize, nameof(ThreeDGraphLLMOptions.VocabSize)),
                    ("num_hidden_layers", _options.NumDecoderLayers, nameof(ThreeDGraphLLMOptions.NumDecoderLayers)),
                    ("num_attention_heads", _options.NumHeads, nameof(ThreeDGraphLLMOptions.NumHeads)),
                    ("num_key_value_heads", _options.NumKeyValueHeads, nameof(ThreeDGraphLLMOptions.NumKeyValueHeads)),
                    ("rope_theta", _options.RoPETheta, nameof(ThreeDGraphLLMOptions.RoPETheta)),
                    ("rms_norm_eps", 1e-5, "the model's epsilon"));
                language = files.OpenWeights(PretrainedFiles.TransformersWeights, _ => true);
            }
            if (_options.Checkpoint is { } trained)
                checkpoint = new PretrainedFiles(trained).OpenWeights(PublishedWeights, name => name.StartsWith("model.", StringComparison.Ordinal));
            network.Load(language?.Weights, checkpoint?.Weights, random);
            // The checkpoint keeps two modules the published model does not use.
            checkpoint?.RequireAllUsed(name => name.StartsWith("model.pos_", StringComparison.Ordinal));
            language?.RequireAllUsed(name => name.EndsWith("rotary_emb.inv_freq", StringComparison.Ordinal)
                || (checkpoint is not null && name is "model.embed_tokens.weight" or "lm_head.weight"));
        }
        finally
        {
            language?.Dispose();
            checkpoint?.Dispose();
        }
    }

    private static void Validate(ThreeDGraphLLMOptions options)
    {
        void Positive(double value, string name)
        {
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        }
        void Between(double value, string name, bool includesOne)
        {
            if (!(value >= 0 && (includesOne ? value <= 1 : value < 1)))
                throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least 0 and {(includesOne ? "at most" : "below")} 1.");
        }
        Positive(options.PointFeatureDim, nameof(options.PointFeatureDim));
        Positive(options.ImageFeatureDim, nameof(options.ImageFeatureDim));
        Positive(options.RelationFeatureDim, nameof(options.RelationFeatureDim));
        Positive(options.VocabSize, nameof(options.VocabSize));
        Positive(options.MaxSequenceLength, nameof(options.MaxSequenceLength));
        Positive(options.MaxGenerationLength, nameof(options.MaxGenerationLength));
        Positive(options.BeamCount, nameof(options.BeamCount));
        Positive(options.RepetitionPenalty, nameof(options.RepetitionPenalty));
        Positive(options.LearningRate, nameof(options.LearningRate));
        Positive(options.RoPETheta, nameof(options.RoPETheta));
        if (options.MaxObjects is < 1 or > 1000)
            throw new ArgumentOutOfRangeException(nameof(options.MaxObjects), options.MaxObjects, "MaxObjects must be between 1 and 1000: names have three digits.");
        if (options.NumNeighbors < 0 || options.LoraRank < 0 || !(options.WeightDecay >= 0) || !(options.MinNeighborDistance >= 0))
            throw new ArgumentException("NumNeighbors, LoraRank, WeightDecay and MinNeighborDistance must not be negative.", nameof(options));
        Between(options.DuplicateIoU, nameof(options.DuplicateIoU), includesOne: true);
        Between(options.LoraDropoutRate, nameof(options.LoraDropoutRate), includesOne: false);
        Between(options.RelationDropoutRate, nameof(options.RelationDropoutRate), includesOne: false);
        if (options.Checkpoint is not null && options.Pretrained is null)
            throw new ArgumentException("Checkpoint holds only what 3DGraphLLM trained: name the language model it was trained on as Pretrained.", nameof(options));
        if (options.SystemPrompt is null) throw new ArgumentException("SystemPrompt must not be null; it can be empty.", nameof(options));
    }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        if (_network is { } network) network.Training = isTraining;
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
        var metadata = new ModelMetadata<T>
        {
            Name = "3DGraphLLM",
            Description = "3DGraphLLM: Combining Semantic Graphs and Large Language Models for 3D Scene Understanding (Zemskova and Yudin, 2024)",
            FeatureCount = SceneWidth,
            Complexity = _options.NumDecoderLayers,
        };
        metadata.AdditionalInfo["Architecture"] = "3DGraphLLM";
        metadata.AdditionalInfo["NumNeighbors"] = _options.NumNeighbors.ToString();
        metadata.AdditionalInfo["MaxObjects"] = _options.MaxObjects.ToString();
        return metadata;
    }
}
