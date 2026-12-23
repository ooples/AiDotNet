using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Barlow Twins (Zbontar et al. 2021): the correlations between the outputs for two views should form the identity, so that every output
/// agrees between the views and no two outputs say the same.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> It needs neither wrong answers nor a teacher, and profits from a very wide projector.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Barlow Twins: Self-Supervised Learning via Redundancy Reduction", "https://arxiv.org/abs/2103.03230", Year = 2021, Authors = "Jure Zbontar, Li Jing, Ishan Misra, Yann LeCun, Stéphane Deny")]
public class BarlowTwins<T> : SelfSupervisedLearningMethodBase<T>
{
    /// <summary>Creates Barlow Twins with its published projector.</summary>
    /// <param name="encoder">The network that learns; its output is <c>[samples, width]</c>.</param>
    /// <param name="encoderOutputDimension">The width of the encoder's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public BarlowTwins(INeuralNetwork<T> encoder, int encoderOutputDimension, SelfSupervisedLearningConfig<T>? config = null)
        : this(encoder, new MLPProjector<T>(encoderOutputDimension, new ProjectionHeadOptions
        {
            Layers = config?.ProjectorLayers ?? 3,
            HiddenDimension = config?.ProjectorHiddenDimension ?? 8192,
            OutputDimension = config?.ProjectorOutputDimension ?? 8192,
            HiddenBias = false,
            OutputBias = false,
            HiddenNormalization = ProjectionHeadNormalization.BatchNorm,
            OutputNormalization = ProjectionHeadNormalization.None,
            Seed = config?.Seed,
        }), config)
    {
    }

    /// <summary>Creates Barlow Twins with a projector of your own.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="projector">The projector.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public BarlowTwins(INeuralNetwork<T> encoder, IProjectorHead<T> projector, SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, projector, config)
    {
        Guard.NotNull(projector);
    }

    /// <inheritdoc />
    public override string Name => "Barlow Twins";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.NonContrastive;

    /// <inheritdoc />
    public override bool RequiresMemoryBank => false;

    /// <inheritdoc />
    public override bool UsesMomentumEncoder => false;

    /// <inheritdoc />
    protected override bool ObjectiveSpansWorkers => true;

    /// <inheritdoc />
    protected override ViewAugmentation FirstView => SelfSupervisedLearningAugmentationPolicies<T>.BYOLFirst;

    /// <inheritdoc />
    protected override ViewAugmentation SecondView => SelfSupervisedLearningAugmentationPolicies<T>.BYOLSecond;

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe => new()
    {
        Optimizer = SelfSupervisedLearningOptimizerType.LARS,
        Epochs = 1000,
        BatchSize = 2048,
        LearningRate = 0.2,
        BiasLearningRateFactor = 0.0048 / 0.2,
        FinalLearningRateShare = 0.001,
        WeightDecay = 1e-6,
        WarmupEpochs = 10,
    };

    /// <inheritdoc />
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var first = Standardize(Projector.Project(EncodeForTraining(view1)));
        var second = Standardize(Projector.Project(EncodeForTraining(view2)));
        return new BarlowTwinsLoss<T>(_config.BarlowTwins?.Lambda ?? 0.0051, normalize: false)
            .ComputeLoss(GatherRows(first), GatherRows(second));
    }

    // Batch normalization without weights, as in the published loss.
    private static Tensor<T> Standardize(Tensor<T> output)
    {
        int width = output.Shape[1];
        return Engine.BatchNorm(output, Tensor<T>.CreateDefault(new[] { width }, NumOps.One), new Tensor<T>(new[] { width }), 1e-5, out _, out _);
    }
}
