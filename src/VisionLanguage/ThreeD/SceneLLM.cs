using AiDotNet.Agentic.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// Scene-LLM (Fu et al. 2024): a language model that reads a 3D scene as voxels of visual features, answers questions about it,
/// and plans the next step of a task while the scene changes.
/// </summary>
/// <remarks>
/// <para>
/// Built from the paper alone: the authors published neither code nor weights, so nothing here is checked against their
/// implementation. It reads points of <see cref="SceneLLMOptions.SemanticFeatureDim"/> CLIP values, three of color and three of
/// position. <see cref="Frame"/> lifts a camera image into such points; the pixel-wise CLIP features it needs come from
/// elsewhere, as the paper does not say how it extracts them. Points of several frames, joined, are a scene.
/// </para>
/// <para>
/// Where the paper leaves a choice: clusters within a voxel are the connected parts of the nearest-neighbor graph of the
/// positions; the projection's second layer ends at the language model's width, because the 768 the paper gives does not fit
/// Llama 2 7B; and the words of a question follow the scene directly.
/// </para>
/// <para><b>For Beginners:</b> Give it a scanned room and ask "How many chairs are there?".</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var model = new SceneLLM&lt;float&gt;(architecture, new SceneLLMOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("meta-llama/Llama-2-7b-hf"),
/// });
/// var frame = model.ToWorld(model.Frame(clipFeatures, image, depth, intrinsics), cameraToWorld);
/// string answer = model.Answer(new[] { frame }, "Describe the scene in detail.");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.ThreeD)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Scene-LLM: Extending Language Model for 3D Visual Understanding and Reasoning",
    "https://arxiv.org/abs/2403.11401",
    Year = 2024,
    Authors = "Rao Fu, Jingyu Liu, Xilun Chen, Yixin Nie, Wenhan Xiong"
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-5, ReferenceBatchSize = 64,
                WarmupSteps = 1000, Phase = TrainingPhase.PreTraining,
                Source = "Fu et al. 2024, supplement 15.2: AdamW at a total batch size of 64, with a learning "
                        + "rate of 1e-5 to train the projection layer, starting with 1000 warmup steps "
                        + "at a warmup learning rate of 1e-6.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-5, ReferenceBatchSize = 64,
                WarmupSteps = 2000, Phase = TrainingPhase.FineTuning,
                Source = "Fu et al. 2024, supplement 15.3: the stage that finetunes the projection layer "
                        + "together with the LLM uses a learning rate of 2e-5 and 2000 warmup steps, at "
                        + "the same total batch size of 64.")]
public partial class SceneLLM<T> : VisualChatModelBase<T>
{
    private const string SceneStart = "[3D]", SceneEnd = "[/3D]", Bos = "<s>", Eos = "</s>";

    // The paper's identifier for what the camera sees now.
    private const string Saw = "I saw";

    private readonly SceneLLMOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private DenseLayer<T>[] _projection = Array.Empty<DenseLayer<T>>();
    private LlamaNetwork<T>? _decoder;
    private List<LayerBase<T>> _trained = new();

    /// <summary>Builds the model from its options, with the published language model when they name it.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the paper's.</param>
    /// <param name="optimizer">The optimizer; null for the paper's AdamW of the training stage.</param>
    public SceneLLM(NeuralNetworkArchitecture<T> architecture, SceneLLMOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, maxGradNorm: (options ??= new SceneLLMOptions()).MaxGradNorm)
    {
        _options = options;
        Options = _options;
        Validate(_options);
        base.EmbeddingDim = _options.DecoderDim;
        _optimizer = optimizer ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            phase: _options.TrainingStage == SceneLLMTrainingStage.FeatureAlignment ? TrainingPhase.PreTraining : TrainingPhase.FineTuning,
            learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay);
        InitializeLayers();
    }

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder => _decoder ?? throw new InvalidOperationException("The network is not built yet.");
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.Pretrained;
    private protected override int ContextLength => _options.MaxSequenceLength;
    private protected override IReadOnlyList<LayerBase<T>> TrainableLayers => _trained;
    private protected override IReadOnlyList<string> OwnTokens { get; } = new[] { SceneStart, SceneEnd };
    private protected override string EndToken => Eos;

    /// <inheritdoc/>
    public override string ModelId => "Scene-LLM";

    private protected override TextGenerationOptions PublishedGeneration => new() { MaxNewTokens = _options.MaxGenerationLength, Sample = false };

    // ---- Points and voxels ----

    private int PointWidth => _options.SemanticFeatureDim + 6;

    private protected override int InputRank => 2;

    private protected override string InputDescription =>
        $"A scene must be [points, {PointWidth}]: {_options.SemanticFeatureDim} semantic values, three of color and three of position";

    private protected override bool AcceptsInput(Tensor<T> input) => input.Shape[1] == PointWidth;

    /// <summary>
    /// Lifts a camera image into 3D: one point for every pixel with a depth, in the camera's coordinates (x right, y down, z
    /// forward).
    /// </summary>
    /// <param name="features">The pixel-wise semantic features <c>[SemanticFeatureDim, height, width]</c>.</param>
    /// <param name="image">The image <c>[3, height, width]</c>, 0 to 1.</param>
    /// <param name="depth">Each pixel's distance along the camera's axis <c>[height, width]</c>; 0 where it is unknown.</param>
    /// <param name="intrinsics">The camera matrix <c>[3, 3]</c>.</param>
    /// <returns>The points <c>[points, SemanticFeatureDim + 6]</c>.</returns>
    public Tensor<T> Frame(Tensor<T> features, Tensor<T> image, Tensor<T> depth, Tensor<T> intrinsics)
    {
        Require(depth, nameof(depth), -1, -1);
        int height = depth.Shape[0], width = depth.Shape[1], count = height * width;
        Require(features, nameof(features), _options.SemanticFeatureDim, height, width);
        Require(image, nameof(image), 3, height, width);
        Require(intrinsics, nameof(intrinsics), 3, 3);
        double[] z = depth.Cast<double>().ToArray(), k = intrinsics.Cast<double>().ToArray();
        if (k[0] == 0 || k[4] == 0) throw new ArgumentException("The camera matrix needs its focal lengths.", nameof(intrinsics));
        var seen = Enumerable.Range(0, count).Where(i => z[i] > 0 && !double.IsInfinity(z[i])).ToArray();
        if (seen.Length == 0) throw new ArgumentException("No pixel has a depth.", nameof(depth));
        var positions = new double[seen.Length * 3];
        for (int i = 0; i < seen.Length; i++)
        {
            double d = z[seen[i]], v = seen[i] / width;
            double y = (v - k[5]) / k[4];
            positions[3 * i] = (seen[i] % width - k[2] - k[1] * y) / k[0] * d;
            positions[3 * i + 1] = y * d;
            positions[3 * i + 2] = d;
        }
        var rows = new Tensor<int>(seen, new[] { seen.Length });
        Tensor<T> Pixels(Tensor<T> planes) =>
            Engine.TensorIndexSelect(Engine.TensorPermute(Engine.Reshape(planes, new[] { planes.Shape[0], count }), new[] { 1, 0 }), rows, 0);
        return Engine.TensorConcatenate(new[] { Pixels(features), Pixels(image), new Tensor<double>(positions, new[] { seen.Length, 3 }).Cast<T>() }, 1);
    }

    /// <summary>Moves points from the camera's coordinates to the world's.</summary>
    /// <param name="points">Points <c>[points, SemanticFeatureDim + 6]</c>.</param>
    /// <param name="cameraToWorld">The camera's pose <c>[4, 4]</c>.</param>
    public Tensor<T> ToWorld(Tensor<T> points, Tensor<T> cameraToWorld)
    {
        RequireInput(points, nameof(points));
        Require(cameraToWorld, nameof(cameraToWorld), 4, 4);
        int n = points.Shape[0];
        var turn = Engine.TensorPermute(Engine.TensorNarrow(Engine.TensorNarrow(cameraToWorld, 0, 0, 3), 1, 0, 3), new[] { 1, 0 });
        var shift = Engine.TensorPermute(Engine.TensorNarrow(Engine.TensorNarrow(cameraToWorld, 0, 0, 3), 1, 3, 1), new[] { 1, 0 });
        var moved = Engine.TensorMatMul(Engine.TensorNarrow(points, 1, PointWidth - 3, 3), turn);
        return Engine.TensorConcatenate(new[]
        {
            Engine.TensorNarrow(points, 1, 0, PointWidth - 3), Engine.TensorAdd(moved, Engine.TensorBroadcastTo(shift, new[] { n, 3 })),
        }, 1);
    }

    /// <summary>
    /// The voxels the language model reads: one row for every voxel with points, the mean of the voxel's largest cluster. The
    /// result is a scene itself, much smaller than the points; the model makes it from points by itself.
    /// </summary>
    /// <param name="points">Points <c>[points, SemanticFeatureDim + 6]</c>.</param>
    /// <returns>The voxels <c>[voxels, SemanticFeatureDim + 6]</c>.</returns>
    public Tensor<T> Voxelize(Tensor<T> points)
    {
        RequireInput(points, nameof(points));
        return Rows(SceneVoxels.Average(points.Cast<double>().ToArray(), PointWidth, _options.VoxelSize, _options.ClusterNeighbors));
    }

    /// <summary>
    /// The scene after a new look at a part of it (the paper's equation 1): the voxels the frame sees are replaced by the
    /// frame's, the others stay.
    /// </summary>
    /// <param name="scene">The scene so far, points or voxels.</param>
    /// <param name="frame">The points of the new frame in the scene's coordinates.</param>
    /// <returns>The voxels of the updated scene.</returns>
    public Tensor<T> UpdateScene(Tensor<T> scene, Tensor<T> frame) =>
        Rows(SceneVoxels.Update(Voxelize(scene).Cast<double>().ToArray(), Voxelize(frame).Cast<double>().ToArray(), PointWidth, _options.VoxelSize));

    private Tensor<T> Rows(double[] values) => new Tensor<double>(values, new[] { values.Length / PointWidth, PointWidth }).Cast<T>();

    private static void Require(Tensor<T> tensor, string name, params int[] shape)
    {
        if (tensor is null) throw new ArgumentNullException(name);
        if (tensor.Rank != shape.Length || tensor.Length == 0 || shape.Where((size, axis) => size >= 0 && tensor.Shape[axis] != size).Any())
            throw new ArgumentException($"{name} must be [{string.Join(", ", shape.Select(s => s < 0 ? "any" : s.ToString()))}]; got "
                + $"[{string.Join(", ", tensor.Shape.ToArray())}].", name);
    }

    // ---- Planning ----

    /// <summary>
    /// Plans the next step of a task (section 4.3): describes what the camera sees now, updates the scene with it, and asks for
    /// the next step.
    /// </summary>
    /// <param name="scene">The scene so far, in world coordinates.</param>
    /// <param name="frame">The points the camera sees now, in its own coordinates, as <see cref="Frame"/> returns them.</param>
    /// <param name="cameraToWorld">The camera's pose <c>[4, 4]</c>.</param>
    /// <param name="task">The task, such as "Put a knife in a blue container.".</param>
    /// <param name="completedSteps">The steps already taken, oldest first.</param>
    /// <param name="options">How to write; null for the model's settings.</param>
    /// <returns>The step, what the camera sees, and the updated scene for the next call.</returns>
    public SceneLLMPlan<T> PlanNextStep(Tensor<T> scene, Tensor<T> frame, Tensor<T> cameraToWorld, string task,
        IReadOnlyList<string>? completedSteps = null, TextGenerationOptions? options = null)
    {
        if (string.IsNullOrWhiteSpace(task)) throw new ArgumentException("A task is needed.", nameof(task));
        string seen = $"{Saw} {DescribeFrame(frame, options)}";
        var updated = UpdateScene(scene, ToWorld(frame, cameraToWorld));
        string request = string.Join(" ", new[] { seen, task }.Concat(completedSteps ?? Array.Empty<string>()).Append("Next-step:"));
        return new SceneLLMPlan<T>(Answer(new[] { updated }, request, options), seen, updated);
    }

    /// <summary>Describes what a camera sees, after the paper's identifier "I saw".</summary>
    /// <param name="frame">The points of a frame, in the camera's or the world's coordinates.</param>
    /// <param name="options">How to write; null for the model's settings.</param>
    public string DescribeFrame(Tensor<T> frame, TextGenerationOptions? options = null) => Answer(new[] { frame }, Saw, options);

    // ---- The language model ----

    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        if (HasTokenizer) prompt.Token(Bos);
        foreach (var turn in turns)
            switch (turn.Role)
            {
                case ChatRole.System or ChatRole.User:
                    if (turn.Role == ChatRole.System && turn.Images.Count > 0) throw new NotSupportedException("Scene-LLM reads scenes only in the user's messages.");
                    foreach (var scene in turn.Images) prompt.Token(SceneStart).Features(Project(scene)).Token(SceneEnd);
                    prompt.Text(turn.Text).Break();
                    break;
                case ChatRole.Assistant:
                    prompt.Answer(turn.Text + Eos).Break();
                    break;
                default:
                    throw new NotSupportedException($"Scene-LLM has no messages of role {turn.Role}.");
            }
    }

    private Tensor<T> Project(Tensor<T> scene) =>
        _projection[1].Forward(ActivationHelper.ExactGelu(_projection[0].Forward(Voxelize(scene)), Engine));

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _decoder is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("Scene-LLM builds the paper's network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _projection = new[] { _options.ProjectorHiddenDim, _options.DecoderDim }
            .Select(width => new DenseLayer<T>(width, (IActivationFunction<T>)new IdentityActivation<T>())).ToArray();
        layers.AddRange(_projection);
        var decoder = new LlamaNetwork<T>(Engine, layers, new LlamaConfiguration
        {
            VocabSize = _options.VocabSize + OwnTokens.Count, Hidden = _options.DecoderDim, Layers = _options.NumDecoderLayers, Heads = _options.NumHeads,
            KeyValueHeads = _options.NumKeyValueHeads, Intermediate = _options.FeedForwardDim, RopeTheta = 10000, RmsEpsilon = 1e-5,
        });
        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        LoadProjection(PyTorchLinear(random));
        LoadLanguageModel(decoder, random);
        _trained = _options.TrainingStage == SceneLLMTrainingStage.FeatureAlignment ? new List<LayerBase<T>>(_projection) : layers;
        _decoder = decoder;
        Layers.AddRange(layers);
    }

    /// <summary>Loads the projection's two linear layers, <c>projection.0</c> and <c>projection.2</c>.</summary>
    internal void LoadProjection(TorchTensorSource source)
    {
        TorchParameters.Linear(Engine, _projection[0], PointWidth, _options.ProjectorHiddenDim, source, "projection.0.weight", "projection.0.bias");
        TorchParameters.Linear(Engine, _projection[1], _options.ProjectorHiddenDim, _options.DecoderDim, source, "projection.2.weight", "projection.2.bias");
    }

    /// <summary>Loads the language model by Hugging Face's names.</summary>
    internal void LoadLanguageModel(TorchTensorSource source) => Decoder.LoadTorchWeights(source);

    // PyTorch's initialization of a linear layer: weights and biases uniform in ±1/√inputs.
    private static TorchTensorSource PyTorchLinear(Random random)
    {
        double bound = 0;
        return TorchTensorSource.From((name, shape) =>
        {
            if (name.EndsWith(".weight", StringComparison.Ordinal)) bound = 1 / Math.Sqrt(shape[1]);   // a layer's bias follows its weight
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = bound * (2 * random.NextDouble() - 1);
            return values;
        });
    }

    private void LoadLanguageModel(LlamaNetwork<T> decoder, Random random)
    {
        var initial = LlamaNetwork<T>.InitialWeights(random);
        if (_options.Pretrained is not { } source)
        {
            decoder.LoadTorchWeights(initial);
            return;
        }
        var files = new PretrainedFiles(source);
        var config = files.ReadConfig();
        if ((string?)config["model_type"] is { } type && type != "llama")
            throw new NotSupportedException($"{source} is a '{type}' model; Scene-LLM reads a Llama one.");
        RequireConfig(config, source,
            ("vocab_size", _options.VocabSize, nameof(SceneLLMOptions.VocabSize)),
            ("num_hidden_layers", _options.NumDecoderLayers, nameof(SceneLLMOptions.NumDecoderLayers)),
            ("num_attention_heads", _options.NumHeads, nameof(SceneLLMOptions.NumHeads)),
            ("num_key_value_heads", _options.NumKeyValueHeads, nameof(SceneLLMOptions.NumKeyValueHeads)),
            ("rope_theta", 10000, "the model's rotary base"),
            ("rms_norm_eps", 1e-5, "the model's epsilon"));
        using var weights = files.OpenWeights(PretrainedFiles.TransformersWeights, _ => true);
        decoder.LoadTorchWeights(new ResizedTokenSource(weights.Weights, initial, _options.VocabSize, "model.embed_tokens.weight", "lm_head.weight"));
        weights.RequireAllUsed(name => name.EndsWith("rotary_emb.inv_freq", StringComparison.Ordinal));
    }

    private static void Validate(SceneLLMOptions options)
    {
        void Positive(double value, string name)
        {
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        }
        Positive(options.SemanticFeatureDim, nameof(options.SemanticFeatureDim));
        Positive(options.VoxelSize, nameof(options.VoxelSize));
        Positive(options.ClusterNeighbors, nameof(options.ClusterNeighbors));
        Positive(options.ProjectorHiddenDim, nameof(options.ProjectorHiddenDim));
        Positive(options.VocabSize, nameof(options.VocabSize));
        Positive(options.MaxSequenceLength, nameof(options.MaxSequenceLength));
        Positive(options.MaxGenerationLength, nameof(options.MaxGenerationLength));
        if (options.LearningRate is { } rate) Positive(rate, nameof(options.LearningRate));
        if (!(options.WeightDecay >= 0)) throw new ArgumentOutOfRangeException(nameof(options.WeightDecay), options.WeightDecay, "WeightDecay must not be negative.");
        if (!Enum.IsDefined(typeof(SceneLLMTrainingStage), options.TrainingStage))
            throw new ArgumentOutOfRangeException(nameof(options.TrainingStage), options.TrainingStage, "Unknown training stage.");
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
            Name = "Scene-LLM",
            Description = "Scene-LLM: Extending Language Model for 3D Visual Understanding and Reasoning (Fu et al., 2024)",
            FeatureCount = PointWidth,
            Complexity = _options.NumDecoderLayers,
        };
        metadata.AdditionalInfo["Architecture"] = "Scene-LLM";
        metadata.AdditionalInfo["VoxelSize"] = _options.VoxelSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
