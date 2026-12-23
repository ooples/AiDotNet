using System.Runtime.CompilerServices;
using AiDotNet.Agentic.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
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
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// LEO-VL (Huang et al. 2025): a language model that reads a 3D scene as a condensed feature grid, one token for every vertical
/// pillar of the room, and describes it, answers questions, plans and holds conversations about it.
/// </summary>
/// <remarks>
/// <para>
/// Built from the paper alone: the authors published neither code nor weights, so nothing here is checked against their
/// implementation. It reads points with the features of Qwen2.5-VL's visual encoder; <see cref="Points"/> makes them from a
/// camera image's features and depth. The visual encoder itself is not part of this class. The points of several views, joined,
/// are a scene.
/// </para>
/// <para>
/// Where the paper leaves a choice: heights and horizontal positions are those of the voxels' centers in meters; the projection
/// before the Fourier features is trained; the two layers after them keep the model's width with GELU between them, which gives
/// the 66 million trained parameters the paper counts; and scene tokens have ordinary, consecutive positions.
/// </para>
/// <para><b>For Beginners:</b> Give it a scanned room and ask "What is next to the sofa?".</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var model = new LEOVL&lt;float&gt;(architecture, new LEOVLOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("Qwen/Qwen2.5-VL-7B-Instruct"),
/// });
/// var view = model.Points(visualFeatures, depth, intrinsics, cameraToWorld);
/// string answer = model.Answer(new[] { view }, "What is next to the sofa?");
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
    "LEO-VL: Efficient Scene Representation for Scalable 3D Vision-Language Learning",
    "https://arxiv.org/abs/2506.09935",
    Year = 2025,
    Authors = "Jiangyong Huang et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 3e-5, Beta1 = 0.9, Beta2 = 0.999, WeightDecay = 0.05,
                ReferenceBatchSize = 16, WarmupSteps = 400, MaxGradientNorm = 5.0, GradientAccumulationSteps = 5,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Huang et al. 2025, arXiv v1, table 7 and section 4: AdamW with a weight decay of 0.05, betas 0.9 and "
                        + "0.999, a base learning rate of 3e-5 with 400 linear warmup steps and cosine decay, a total batch "
                        + "size of 16, 5 gradient accumulation steps and a gradient norm of 5.0.")]
public partial class LEOVL<T> : VisualChatModelBase<T>, ISampleObjectiveModel<T, LEOVLPreference<T>>
{
    private readonly LEOVLOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private LlamaNetwork<T>? _decoder;
    private BiasFreeLinearLayer<T>? _frequencies, _anchor;
    private DenseLayer<T>[] _position = Array.Empty<DenseLayer<T>>();
    private List<LayerBase<T>> _trained = new();

    // SceneDPO's reference model: the trained weights when post-training began, and its log-probabilities of the samples so far.
    private List<(Tensor<T> Weights, Tensor<T> Reference)>? _reference;
    private ConditionalWeakTable<LEOVLPreference<T>, double[]> _referenceScores = new();

    /// <summary>Builds the model from its options, with the published language model when they name it.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the paper's.</param>
    /// <param name="optimizer">The optimizer; null for the paper's AdamW.</param>
    public LEOVL(NeuralNetworkArchitecture<T> architecture, LEOVLOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, maxGradNorm: (options ??= new LEOVLOptions()).MaxGradNorm)
    {
        _options = options;
        Options = _options;
        Validate(_options);
        base.EmbeddingDim = _options.DecoderDim;
        _optimizer = optimizer ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, warmupStepsOverride: _options.WarmupSteps == 0 ? -1 : _options.WarmupSteps,
            learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay);
        if (optimizer is null && _optimizer?.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> clipped)
            clipped.MaxGradientNorm = _options.MaxGradNorm;
        InitializeLayers();
    }

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder => _decoder ?? throw new InvalidOperationException("The network is not built yet.");
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.Pretrained;
    private protected override int ContextLength => _options.MaxSequenceLength;
    private protected override IReadOnlyList<LayerBase<T>> TrainableLayers => _trained;
    private protected override string EndToken => "<|im_end|>";
    private protected override bool RepetitionCountsPrompt => false;

    private protected override IReadOnlyCollection<int> EndTokenIds => Tokenizer.Vocabulary.ContainsToken("<|endoftext|>")
        ? new[] { TokenId(EndToken), TokenId("<|endoftext|>") }
        : new[] { TokenId(EndToken) };

    /// <inheritdoc/>
    public override string ModelId => "LEO-VL";

    private protected override TextGenerationOptions PublishedGeneration => new()
    {
        MaxNewTokens = _options.MaxGenerationLength, Sample = false, BeamCount = _options.BeamCount, LengthPenalty = 1.0,
        RepetitionPenalty = _options.RepetitionPenalty,
    };

    // ---- Scenes ----

    private int PointWidth => _options.DecoderDim + 4;

    private protected override int InputRank => 2;

    private protected override string InputDescription =>
        $"A scene must be [points, {PointWidth}]: {_options.DecoderDim} visual features, a mark for the referred region and three values of position";

    private protected override bool AcceptsInput(Tensor<T> input) => input.Shape[1] == PointWidth;

    /// <summary>Lifts a view's visual features into 3D: one point for every patch with a depth.</summary>
    /// <param name="features">The visual features <c>[DecoderDim, rows, columns]</c>, a patch each.</param>
    /// <param name="depth">Each pixel's distance along the camera's axis <c>[height, width]</c>, 0 where it is unknown. A patch
    /// takes the depth at its center.</param>
    /// <param name="intrinsics">The camera matrix <c>[3, 3]</c> for the depth image's pixels.</param>
    /// <param name="cameraToWorld">The camera's pose <c>[4, 4]</c> in a world whose z axis points up.</param>
    /// <returns>The points <c>[points, DecoderDim + 4]</c>: features, a zero mark, and the position.</returns>
    public Tensor<T> Points(Tensor<T> features, Tensor<T> depth, Tensor<T> intrinsics, Tensor<T> cameraToWorld)
    {
        PinholeCamera.Require(features, nameof(features), _options.DecoderDim, -1, -1);
        PinholeCamera.Require(depth, nameof(depth), -1, -1);
        PinholeCamera.Require(intrinsics, nameof(intrinsics), 3, 3);
        PinholeCamera.Require(cameraToWorld, nameof(cameraToWorld), 4, 4);
        var (cells, positions) = PinholeCamera.Lift(depth, intrinsics, features.Shape[1], features.Shape[2]);
        return PinholeCamera.Move(Engine, Engine.TensorConcatenate(new[]
        {
            PinholeCamera.Rows(Engine, features, cells), new Tensor<T>(new[] { cells.Length, 1 }), new Tensor<double>(positions, new[] { cells.Length, 3 }).Cast<T>(),
        }, 1), cameraToWorld);
    }

    /// <summary>Marks the object a question refers to: the points in a box get the model's trained mark.</summary>
    /// <param name="scene">The scene <c>[points, DecoderDim + 4]</c>.</param>
    /// <param name="center">The box's center x, y, z.</param>
    /// <param name="size">The box's size along x, y and z.</param>
    /// <returns>The scene with these points marked, and only these.</returns>
    public Tensor<T> Refer(Tensor<T> scene, Vector<T> center, Vector<T> size)
    {
        RequireInput(scene, nameof(scene));
        if (center is null) throw new ArgumentNullException(nameof(center));
        if (size is null) throw new ArgumentNullException(nameof(size));
        if (center.Length != 3 || size.Length != 3) throw new ArgumentException("A box has a center and a size of three values.");
        double[] positions = Engine.TensorNarrow(scene, 1, PointWidth - 3, 3).Cast<double>().ToArray();
        double[] middle = ConversionsHelper.ToDoubles<T>(center.ToArray()), extent = ConversionsHelper.ToDoubles<T>(size.ToArray());
        int n = scene.Shape[0];
        var marks = Enumerable.Range(0, n)
            .Select(i => Enumerable.Range(0, 3).All(axis => Math.Abs(positions[3 * i + axis] - middle[axis]) <= extent[axis] / 2) ? 1.0 : 0.0).ToArray();
        if (marks.All(mark => mark == 0)) throw new ArgumentException("No point of the scene is in the box.", nameof(center));
        return Engine.TensorConcatenate(new[]
        {
            Engine.TensorNarrow(scene, 1, 0, PointWidth - 4), new Tensor<double>(marks, new[] { n, 1 }).Cast<T>(), Engine.TensorNarrow(scene, 1, PointWidth - 3, 3),
        }, 1);
    }

    /// <summary>The tokens <c>[tokens, DecoderDim]</c> the language model reads for a scene: its condensed feature grid.</summary>
    /// <param name="scene">The scene <c>[points, DecoderDim + 4]</c>.</param>
    public Tensor<T> EncodeScene(Tensor<T> scene)
    {
        RequireInput(scene, nameof(scene));
        var (frequencies, anchor) = (_frequencies ?? throw NotBuilt(), _anchor ?? throw NotBuilt());
        int d = _options.DecoderDim;
        var grid = CondensedFeatureGrid.Build(scene.Cast<double>().ToArray(), d, _options.VoxelSize, _options.MaxSceneTokens);
        Tensor<T> Constant(double[] values, int width) => new Tensor<double>(values, new[] { values.Length / width, width }).Cast<T>();
        var tokens = Constant(grid.Features, d);
        if (grid.AnchorCosine is { } cosine && grid.AnchorSine is { } sine)
        {
            var added = anchor.Forward(new Tensor<double>(new[] { 1.0 }, new[] { 1, 1 }).Cast<T>());
            var partners = Engine.TensorIndexSelect(added, new Tensor<int>(Enumerable.Range(0, d).Select(i => i ^ 1).ToArray(), new[] { d }), 1);
            Tensor<T> Spread(Tensor<T> row, double[] scale) => Engine.TensorMultiply(Engine.TensorBroadcastTo(row, new[] { grid.Count, d }), Constant(scale, d));
            tokens = Engine.TensorAdd(tokens, Engine.TensorAdd(Spread(added, cosine), Spread(partners, sine)));
        }
        // Fourier features of the horizontal position, through two layers.
        var angles = Engine.TensorMultiplyScalar(frequencies.Forward(Constant(grid.Positions, 2)), NumOps.FromDouble(2 * Math.PI));
        var fourier = Engine.TensorMultiplyScalar(
            Engine.TensorConcatenate(new[] { Engine.TensorCos(angles), Engine.TensorSin(angles) }, 1), NumOps.FromDouble(1 / Math.Sqrt(d)));
        return Engine.TensorAdd(tokens, _position[1].Forward(ActivationHelper.ExactGelu(_position[0].Forward(fourier), Engine)));
    }

    private static InvalidOperationException NotBuilt() => new("The network is not built yet.");

    // ---- Post-training ----

    /// <summary>
    /// Begins post-training: the model as it is now becomes the reference SceneDPO keeps the trained one near. The first training
    /// step on a <see cref="LEOVLPreference{T}"/> does it by itself; call it to start another round. A saved model does not hold
    /// the reference.
    /// </summary>
    public void StartPostTraining()
    {
        ThrowIfDisposed();
        _reference = AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(_trained).Select(weights => (weights, weights.Clone())).ToList();
        _referenceScores = new ConditionalWeakTable<LEOVLPreference<T>, double[]>();
    }

    /// <summary>One SceneDPO step: the model learns to prefer the sample's answer to the bad one, and the answer with its scene to
    /// the answer with another scene.</summary>
    /// <param name="sample">The sample.</param>
    /// <returns>The loss of the step.</returns>
    public T Train(LEOVLPreference<T> sample)
    {
        ThrowIfDisposed();
        var conversations = Conversations(sample);
        double[] reference = ReferenceScores(sample, conversations);
        return TrainWithCustomObjective(sample.Scene, sample.Scene, (_, _) => PreferenceLoss(conversations, reference), TrainingOptimizer);
    }

    /// <summary>SceneDPO's loss of a sample, without training.</summary>
    /// <param name="sample">The sample.</param>
    public T EvaluateTrainingObjective(LEOVLPreference<T> sample)
    {
        ThrowIfDisposed();
        var conversations = Conversations(sample);
        double[] reference = ReferenceScores(sample, conversations);
        SetTrainingMode(false);
        using var _ = new NoGradScope<T>();
        return PreferenceLoss(conversations, reference)[0];
    }

    // The good answer, the bad answer, and the good answer about the other scene.
    private List<VisualChatTurn<T>>[] Conversations(LEOVLPreference<T> sample)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        List<VisualChatTurn<T>> Turns(Tensor<T> scene, string answer) =>
            TrainingTurns(new VisualConversation<T>(new[] { new VisualConversationTurn<T>(sample.Question, answer, new[] { scene }) }));
        return new[] { Turns(sample.Scene, sample.Answer), Turns(sample.Scene, sample.NegativeAnswer), Turns(sample.NegativeScene, sample.Answer) };
    }

    private double[] ReferenceScores(LEOVLPreference<T> sample, List<VisualChatTurn<T>>[] conversations)
    {
        if (_reference is null) StartPostTraining();
        if (_referenceScores.TryGetValue(sample, out var known)) return known;
        var reference = _reference ?? throw new InvalidOperationException("Post-training has not begun.");
        var current = reference.Select(pair => pair.Weights.Clone()).ToList();
        void Write(Func<int, Tensor<T>> values)
        {
            for (int i = 0; i < reference.Count; i++)
            {
                Engine.TensorCopy(values(i), reference[i].Weights);
                Engine.InvalidatePersistentTensor(reference[i].Weights);
            }
        }
        SetTrainingMode(false);
        using var _ = new NoGradScope<T>();
        Write(i => reference[i].Reference);
        try
        {
            var values = conversations.Select(conversation => Engine.Reshape(LogProbability(conversation).Value, new[] { 1 })).ToArray();
            var scores = ConversionsHelper.ToDoubles<T>(Engine.TensorConcatenate(values, 0).ToArray());
            _referenceScores.Add(sample, scores);
            return scores;
        }
        finally
        {
            Write(i => current[i]);
        }
    }

    // log p(answer | scene, question), and the answer's mean cross-entropy.
    private (Tensor<T> Value, Tensor<T> Loss) LogProbability(List<VisualChatTurn<T>> conversation)
    {
        var (loss, tokens) = AnswerLoss(conversation);
        return (Engine.TensorMultiplyScalar(loss, NumOps.FromDouble(-tokens)), loss);
    }

    // Section III-D: -log σ(β (r(good) - r(bad))) for the answers and for the scenes, r the log-ratio to the reference model, with
    // the good answer's cross-entropy.
    private Tensor<T> PreferenceLoss(List<VisualChatTurn<T>>[] conversations, double[] reference)
    {
        var (good, loss) = LogProbability(conversations[0]);
        Tensor<T> Contrast(int other, double beta)
        {
            var margin = Engine.TensorAddScalar(Engine.TensorSubtract(good, LogProbability(conversations[other]).Value), NumOps.FromDouble(reference[other] - reference[0]));
            return Engine.Softplus(Engine.TensorMultiplyScalar(margin, NumOps.FromDouble(-beta)));
        }
        if (_options.AnswerPreferenceWeight > 0)
            loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(Contrast(1, _options.AnswerPreferenceBeta), NumOps.FromDouble(_options.AnswerPreferenceWeight)));
        if (_options.ScenePreferenceWeight > 0)
            loss = Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(Contrast(2, _options.ScenePreferenceBeta), NumOps.FromDouble(_options.ScenePreferenceWeight)));
        return loss;
    }

    // ---- The language model ----

    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        if (_options.SystemPrompt.Length > 0 && turns[0].Role != ChatRole.System)
            prompt.Text("<|im_start|>system\n" + _options.SystemPrompt + "<|im_end|>\n");
        foreach (var turn in turns)
            switch (turn.Role)
            {
                case ChatRole.System when turn.Images.Count == 0:
                    prompt.Text("<|im_start|>system\n" + turn.Text + "<|im_end|>\n");
                    break;
                case ChatRole.User:
                    prompt.Text("<|im_start|>user\n");
                    foreach (var scene in turn.Images) prompt.Text("<|vision_start|>").Features(EncodeScene(scene)).Text("<|vision_end|>");
                    prompt.Text(turn.Text + "<|im_end|>\n");
                    break;
                case ChatRole.Assistant when turn.Images.Count == 0:
                    prompt.Text("<|im_start|>assistant\n").Answer(turn.Text + "<|im_end|>").Text("\n");
                    break;
                default:
                    throw new NotSupportedException($"LEO-VL has no messages of role {turn.Role}" + (turn.Images.Count > 0 ? " with scenes." : "."));
            }
        prompt.Text("<|im_start|>assistant\n");
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || _decoder is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("LEO-VL builds the paper's network from its options; custom layers are not supported.");
        _frequencies = new BiasFreeLinearLayer<T>(2, _options.DecoderDim / 2);
        _anchor = new BiasFreeLinearLayer<T>(1, _options.DecoderDim);
        _position = Enumerable.Range(0, 2).Select(_ => new DenseLayer<T>(_options.DecoderDim, (IActivationFunction<T>)new IdentityActivation<T>())).ToArray();
        var layers = new List<LayerBase<T>> { _frequencies, _anchor, _position[0], _position[1] };
        _trained = new List<LayerBase<T>>(layers);
        var decoder = new LlamaNetwork<T>(Engine, layers, new LlamaConfiguration
        {
            VocabSize = _options.VocabSize, Hidden = _options.DecoderDim, Layers = _options.NumDecoderLayers, Heads = _options.NumHeads,
            KeyValueHeads = _options.NumKeyValueHeads, Intermediate = _options.FeedForwardDim, RopeTheta = 1000000, RmsEpsilon = 1e-6, AttentionBias = true,
            LoraRank = _options.LoraRank, LoraAlpha = _options.LoraAlpha, LoraDropout = _options.LoraDropoutRate,
            LoraTargets = LlamaLoraTargets.Query | LlamaLoraTargets.Key | LlamaLoraTargets.Value | LlamaLoraTargets.Output
                | LlamaLoraTargets.Gate | LlamaLoraTargets.Up | LlamaLoraTargets.Down,
        });
        _trained.AddRange(decoder.LoraLayers);
        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        LoadPositions(InitialPositions(random));
        LoadLanguageModel(decoder, random);
        _decoder = decoder;
        Layers.AddRange(layers);
    }

    /// <summary>Loads the scene encoder's trained parts: <c>frequencies</c>, <c>anchor</c>, <c>position.0</c> and
    /// <c>position.2</c>.</summary>
    internal void LoadPositions(TorchTensorSource source)
    {
        int d = _options.DecoderDim;
        TorchParameters.Linear(_frequencies ?? throw NotBuilt(), 2, d / 2, source, "frequencies.weight");
        TorchParameters.Linear(_anchor ?? throw NotBuilt(), 1, d, source, "anchor.weight");
        for (int i = 0; i < 2; i++)
            TorchParameters.Linear(Engine, _position[i], d, d, source, $"position.{2 * i}.weight", $"position.{2 * i}.bias");
    }

    /// <summary>Loads the language model by Hugging Face's names.</summary>
    internal void LoadLanguageModel(TorchTensorSource source) => Decoder.LoadTorchWeights(source);

    // The paper draws the frequencies from a standard normal; the layers are PyTorch's, and the anchor's start is not stated.
    private static TorchTensorSource InitialPositions(Random random) => TorchTensorSource.From((name, shape) =>
    {
        var values = new double[shape.Aggregate(1, (a, b) => a * b)];
        double bound = 1 / Math.Sqrt(shape[shape.Length - 1]);   // layers as wide as their input: a bias has its weight's bound
        for (int i = 0; i < values.Length; i++)
        {
            double normal = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            values[i] = name switch
            {
                "frequencies.weight" => normal,
                "anchor.weight" => 0.02 * normal,
                _ => bound * (2 * random.NextDouble() - 1),
            };
        }
        return values;
    });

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
        if ((string?)config["model_type"] is { } type && type != "qwen2_5_vl")
            throw new NotSupportedException($"{source} is a '{type}' model; LEO-VL reads the language model of a Qwen2.5-VL one (qwen2_5_vl).");
        // The published files keep the language model's settings at the top; current classes write them under text_config.
        string text = config["text_config"] is Newtonsoft.Json.Linq.JObject ? "text_config." : string.Empty;
        RequireConfig(config, source,
            (text + "vocab_size", _options.VocabSize, nameof(LEOVLOptions.VocabSize)),
            (text + "num_hidden_layers", _options.NumDecoderLayers, nameof(LEOVLOptions.NumDecoderLayers)),
            (text + "num_attention_heads", _options.NumHeads, nameof(LEOVLOptions.NumHeads)),
            (text + "num_key_value_heads", _options.NumKeyValueHeads, nameof(LEOVLOptions.NumKeyValueHeads)),
            (text + "rope_theta", 1000000, "the model's rotary base"),
            (text + "rope_parameters.rope_theta", 1000000, "the model's rotary base"),
            (text + "rms_norm_eps", 1e-6, "the model's epsilon"));
        if ((bool?)(config["tie_word_embeddings"] ?? config.SelectToken(text + "tie_word_embeddings")) == true)
            throw new NotSupportedException($"{source} shares its token table with its head; the 7B model LEO-VL uses does not.");
        using var opened = files.OpenWeights(PretrainedFiles.TransformersWeights, name => !name.StartsWith("visual.", StringComparison.Ordinal)
            && !name.StartsWith("model.visual.", StringComparison.Ordinal));
        decoder.LoadTorchWeights(opened.Weights.Or(initial), opened.Weights.Contains("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.");
        opened.RequireAllUsed();
    }

    private static void Validate(LEOVLOptions options)
    {
        void Positive(double value, string name)
        {
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        }
        void NotNegative(double value, string name)
        {
            if (!(value >= 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must not be negative.");
        }
        Positive(options.VoxelSize, nameof(options.VoxelSize));
        Positive(options.MaxSceneTokens, nameof(options.MaxSceneTokens));
        Positive(options.VocabSize, nameof(options.VocabSize));
        Positive(options.MaxSequenceLength, nameof(options.MaxSequenceLength));
        Positive(options.MaxGenerationLength, nameof(options.MaxGenerationLength));
        Positive(options.BeamCount, nameof(options.BeamCount));
        Positive(options.RepetitionPenalty, nameof(options.RepetitionPenalty));
        Positive(options.LearningRate, nameof(options.LearningRate));
        Positive(options.AnswerPreferenceBeta, nameof(options.AnswerPreferenceBeta));
        Positive(options.ScenePreferenceBeta, nameof(options.ScenePreferenceBeta));
        NotNegative(options.AnswerPreferenceWeight, nameof(options.AnswerPreferenceWeight));
        NotNegative(options.ScenePreferenceWeight, nameof(options.ScenePreferenceWeight));
        NotNegative(options.LoraRank, nameof(options.LoraRank));
        NotNegative(options.WeightDecay, nameof(options.WeightDecay));
        NotNegative(options.WarmupSteps, nameof(options.WarmupSteps));
        if (!(options.LoraDropoutRate is >= 0 and < 1))
            throw new ArgumentOutOfRangeException(nameof(options.LoraDropoutRate), options.LoraDropoutRate, "LoraDropoutRate must be at least 0 and below 1.");
        if (options.DecoderDim <= 0 || options.DecoderDim % 2 != 0)
            throw new ArgumentOutOfRangeException(nameof(options.DecoderDim), options.DecoderDim, "DecoderDim must be positive and even.");
        if (options.SystemPrompt is null) throw new ArgumentException("SystemPrompt must not be null; it can be empty.", nameof(options));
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
            Name = "LEO-VL",
            Description = "LEO-VL: Efficient Scene Representation for Scalable 3D Vision-Language Learning (Huang et al., 2025)",
            FeatureCount = PointWidth,
            Complexity = _options.NumDecoderLayers,
        };
        metadata.AdditionalInfo["Architecture"] = "LEO-VL";
        metadata.AdditionalInfo["VoxelSize"] = _options.VoxelSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
