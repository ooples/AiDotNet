using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// MoCo v3 (Chen, Xie and He 2021): contrastive learning for vision transformers without a queue, with a second small network, the
/// predictor, after the projector.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The other images of the batch are the wrong answers, so it wants large batches.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("An Empirical Study of Training Self-Supervised Vision Transformers", "https://arxiv.org/abs/2104.02057", Year = 2021, Authors = "Xinlei Chen, Saining Xie, Kaiming He")]
public partial class MoCoV3<T> : TeacherStudentSSL<T>
{
    [TrainableParameter]
    private readonly IProjectorHead<T> _predictor;

    /// <summary>Creates MoCo v3 with its published heads.</summary>
    /// <param name="encoder">The network that learns; its output is <c>[samples, width]</c>.</param>
    /// <param name="encoderOutputDimension">The width of the encoder's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public MoCoV3(INeuralNetwork<T> encoder, int encoderOutputDimension, SelfSupervisedLearningConfig<T>? config = null)
        : this(encoder, Head(encoderOutputDimension, config?.ProjectorLayers ?? 3, config, 0),
            Head(config?.ProjectorOutputDimension ?? 256, 2, config, 1), config)
    {
    }

    /// <summary>Creates MoCo v3 with heads of your own.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="projector">The projector.</param>
    /// <param name="predictor">The predictor, as wide at its input and output as the projector's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public MoCoV3(INeuralNetwork<T> encoder, IProjectorHead<T> projector, IProjectorHead<T> predictor, SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, projector, config, config?.MoCo?.Momentum ?? 0.99, 1)
    {
        Guard.NotNull(predictor);
        _predictor = predictor;
    }

    private static IProjectorHead<T> Head(int width, int layers, SelfSupervisedLearningConfig<T>? config, int part)
        => new MLPProjector<T>(width, new ProjectionHeadOptions
        {
            Layers = layers,
            HiddenDimension = config?.ProjectorHiddenDimension ?? 4096,
            OutputDimension = config?.ProjectorOutputDimension ?? 256,
            HiddenBias = false,
            OutputBias = false,
            HiddenNormalization = ProjectionHeadNormalization.BatchNorm,
            OutputNormalization = ProjectionHeadNormalization.BatchNormWithoutParameters,
            Seed = config?.Seed is { } seed ? Mix(seed, part) : null,
        });

    /// <inheritdoc />
    public override string Name => "MoCo v3";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.Contrastive;

    /// <inheritdoc />
    protected override bool ObjectiveSpansWorkers => true;

    /// <inheritdoc />
    protected override double DefaultTemperature => 0.2;

    /// <inheritdoc />
    protected override ViewAugmentation FirstView => SelfSupervisedLearningAugmentationPolicies<T>.BYOLFirst;

    /// <inheritdoc />
    protected override ViewAugmentation SecondView => SelfSupervisedLearningAugmentationPolicies<T>.BYOLSecond;

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe => new()
    {
        Optimizer = SelfSupervisedLearningOptimizerType.AdamW,
        Epochs = 300,
        BatchSize = 4096,
        LearningRate = 1.5e-4,
        WeightDecay = 0.1,
        WarmupEpochs = 40,
        ExcludeBiasAndNormalization = false,
    };

    /// <summary>The teacher follows before it encodes, as in the published code.</summary>
    protected override void BeforeForward() => UpdateTeacher();

    /// <inheritdoc />
    protected override void AfterOptimizerStep()
    {
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var query1 = _predictor.Project(Projector.Project(EncodeForTraining(view1)));
        var query2 = _predictor.Project(Projector.Project(EncodeForTraining(view2)));
        return Engine.TensorAdd(Contrast(query1, ForwardTeacher(view2)), Contrast(query2, ForwardTeacher(view1)));
    }

    private Tensor<T> Contrast(Tensor<T> queries, Tensor<T> keys)
    {
        double temperature = GetEffectiveTemperature();
        var logits = ObjectiveOps.SimilarityMatrix(GatherRows(queries), GatherRows(keys), temperature, normalize: true);
        return Engine.TensorMultiplyScalar(
            ObjectiveOps.MeanDiagonal(ObjectiveOps.LogSoftmax(logits, axis: 1)), NumOps.FromDouble(-2 * temperature));
    }

    /// <inheritdoc />
    protected override IReadOnlyList<Tensor<T>> GetOnlineTrainableTensors()
        => base.GetOnlineTrainableTensors().Concat(_predictor.GetTrainableTensors()).ToList();

    private protected override IEnumerable<Tensor<T>> GetStateTensors() => base.GetStateTensors().Concat(_predictor.GetBuffers());

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _predictor.SetTrainingMode(isTraining);
    }
}
