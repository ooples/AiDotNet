using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// SimCLR (Chen et al. 2020): two views of one image must be more similar to each other than to every other view of the batch.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>Follows the authors' code: both views pass the networks as one batch, the loss adds both directions, and the projector has three
/// layers (two in the first paper: <see cref="SelfSupervisedLearningConfig{T}.ProjectorLayers"/>).</para>
/// <para><b>For Beginners:</b> The other images of the batch are the wrong answers, so large batches work best.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Simple Framework for Contrastive Learning of Visual Representations", "https://arxiv.org/abs/2002.05709", Year = 2020, Authors = "Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton")]
public class SimCLR<T> : SelfSupervisedLearningMethodBase<T>
{
    /// <summary>Creates SimCLR with its published projector.</summary>
    /// <param name="encoder">The network that learns; its output is <c>[samples, width]</c>.</param>
    /// <param name="encoderOutputDimension">The width of the encoder's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public SimCLR(INeuralNetwork<T> encoder, int encoderOutputDimension, SelfSupervisedLearningConfig<T>? config = null)
        : this(encoder, new MLPProjector<T>(encoderOutputDimension, new ProjectionHeadOptions
        {
            Layers = config?.ProjectorLayers ?? 3,
            HiddenDimension = config?.ProjectorHiddenDimension ?? encoderOutputDimension,
            OutputDimension = config?.ProjectorOutputDimension ?? 128,
            HiddenBias = false,
            OutputBias = false,
            HiddenNormalization = ProjectionHeadNormalization.BatchNorm,
            OutputNormalization = ProjectionHeadNormalization.BatchNormWithoutOffset,
            Initialization = ProjectionHeadInitialization.SmallNormal,
            Seed = config?.Seed,
        }), config)
    {
    }

    /// <summary>Creates SimCLR with a projector of your own.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="projector">The projector.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public SimCLR(INeuralNetwork<T> encoder, IProjectorHead<T> projector, SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, projector, config)
    {
        Guard.NotNull(projector);
    }

    /// <inheritdoc />
    public override string Name => "SimCLR";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.Contrastive;

    /// <inheritdoc />
    public override bool RequiresMemoryBank => false;

    /// <inheritdoc />
    public override bool UsesMomentumEncoder => false;

    /// <inheritdoc />
    protected override bool ObjectiveSpansWorkers => true;

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe => new()
    {
        Optimizer = SelfSupervisedLearningOptimizerType.LARS,
        Epochs = 100,
        BatchSize = 512,
        LearningRate = 0.3,
        WeightDecay = 1e-4,
        WarmupEpochs = 10,
        RateInsideMomentum = true,
    };

    /// <inheritdoc />
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var projected = Projector.Project(EncodeForTraining(Engine.TensorConcatenate(new[] { view1, view2 }, 0)));
        int count = view1.Shape[0], width = projected.Shape[1];
        var first = GatherRows(Engine.TensorSlice(projected, new[] { 0, 0 }, new[] { count, width }));
        var second = GatherRows(Engine.TensorSlice(projected, new[] { count, 0 }, new[] { count, width }));

        // NTXentLoss averages over the 2N views; the published loss adds the averages of both directions.
        return Engine.TensorMultiplyScalar(
            new NTXentLoss<T>(GetEffectiveTemperature()).ComputeLoss(first, second), NumOps.FromDouble(2));
    }
}
