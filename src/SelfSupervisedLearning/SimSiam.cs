using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// SimSiam (Chen and He 2021): both views pass the same network, and a small predictor on one side learns to match the other side, which
/// gets no gradient.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The simplest of these methods: no wrong answers, no queue, no teacher, ordinary batch sizes.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Exploring Simple Siamese Representation Learning", "https://arxiv.org/abs/2011.10566", Year = 2021, Authors = "Xinlei Chen, Kaiming He")]
public partial class SimSiam<T> : SelfSupervisedLearningMethodBase<T>
{
    [TrainableParameter]
    private readonly IProjectorHead<T> _predictor;

    /// <summary>Creates SimSiam with its published heads.</summary>
    /// <param name="encoder">The network that learns; its output is <c>[samples, width]</c>.</param>
    /// <param name="encoderOutputDimension">The width of the encoder's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public SimSiam(INeuralNetwork<T> encoder, int encoderOutputDimension, SelfSupervisedLearningConfig<T>? config = null)
        : this(encoder, new MLPProjector<T>(encoderOutputDimension, new ProjectionHeadOptions
        {
            Layers = config?.ProjectorLayers ?? 3,
            HiddenDimension = config?.ProjectorHiddenDimension ?? encoderOutputDimension,
            OutputDimension = config?.ProjectorOutputDimension ?? 2048,
            HiddenBias = false,
            OutputBias = false,
            HiddenNormalization = ProjectionHeadNormalization.BatchNorm,
            OutputNormalization = ProjectionHeadNormalization.BatchNormWithoutParameters,
            Seed = config?.Seed,
        }), new MLPProjector<T>(config?.ProjectorOutputDimension ?? 2048, new ProjectionHeadOptions
        {
            Layers = 2,
            HiddenDimension = config?.SimSiam?.PredictorHiddenDimension ?? 512,
            OutputDimension = config?.ProjectorOutputDimension ?? 2048,
            HiddenBias = false,
            OutputBias = true,
            HiddenNormalization = ProjectionHeadNormalization.BatchNorm,
            OutputNormalization = ProjectionHeadNormalization.None,
            Seed = config?.Seed is { } seed ? Mix(seed, 1) : null,
        }), config)
    {
    }

    /// <summary>Creates SimSiam with heads of your own.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="projector">The projector.</param>
    /// <param name="predictor">The predictor, as wide at its input and output as the projector's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public SimSiam(INeuralNetwork<T> encoder, IProjectorHead<T> projector, IProjectorHead<T> predictor, SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, projector, config)
    {
        Guard.NotNull(projector);
        Guard.NotNull(predictor);
        _predictor = predictor;
    }

    /// <inheritdoc />
    public override string Name => "SimSiam";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.NonContrastive;

    /// <inheritdoc />
    public override bool RequiresMemoryBank => false;

    /// <inheritdoc />
    public override bool UsesMomentumEncoder => false;

    /// <inheritdoc />
    protected override ViewAugmentation FirstView => SelfSupervisedLearningAugmentationPolicies<T>.MoCoV2;

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe => new()
    {
        Optimizer = SelfSupervisedLearningOptimizerType.SGD,
        Epochs = 100,
        BatchSize = 512,
        LearningRate = 0.05,
        LearningRatePerEpoch = true,
        WeightDecay = 1e-4,
        ExcludeBiasAndNormalization = false,
    };

    /// <inheritdoc />
    protected override double? LearningRateFor(Tensor<T> parameter, double scheduled)
        => _config.SimSiam?.ConstantPredictorLearningRate == true
            && _predictor.GetTrainableTensors().Any(tensor => ReferenceEquals(tensor, parameter))
            ? PeakLearningRate
            : base.LearningRateFor(parameter, scheduled);

    /// <inheritdoc />
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var projection1 = Projector.Project(EncodeForTraining(view1));
        var projection2 = Projector.Project(EncodeForTraining(view2));
        return Engine.TensorMultiplyScalar(Engine.TensorAdd(
            Similarity(_predictor.Project(projection1), projection2),
            Similarity(_predictor.Project(projection2), projection1)), NumOps.FromDouble(-0.5));
    }

    private static Tensor<T> Similarity(Tensor<T> prediction, Tensor<T> target)
    {
        var products = Engine.TensorMultiply(
            ObjectiveOps.L2NormalizeRows(prediction), Engine.StopGradient(ObjectiveOps.L2NormalizeRows(target)));
        return Engine.TensorDivideScalar(Engine.ReduceSum(products, null, keepDims: false), NumOps.FromDouble(prediction.Shape[0]));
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
