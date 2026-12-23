using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// BYOL (Grill et al. 2020): the student predicts what its slowly moving teacher says about the other view, without any wrong answers.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>The published learning rate, weight decay and momentum depend on the number of epochs; the defaults follow the paper's
/// settings for 40, 100, 300 and 1000 epochs.</para>
/// <para><b>For Beginners:</b> It works with smaller batches than contrastive methods, because no image serves as a wrong answer.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Bootstrap Your Own Latent - A New Approach to Self-Supervised Learning", "https://arxiv.org/abs/2006.07733", Year = 2020, Authors = "Jean-Bastien Grill, Florian Strub, Florent Altché, Corentin Tallec, Pierre Richemond, Elena Buchatskaya, Carl Doersch, Bernardo Avila Pires, Zhaohan Guo, Mohammad Gheshlaghi Azar, Bilal Piot, Koray Kavukcuoglu, Rémi Munos, Michal Valko")]
public partial class BYOL<T> : TeacherStudentSSL<T>
{
    [TrainableParameter]
    private readonly IProjectorHead<T> _predictor;

    /// <summary>Creates BYOL with its published heads.</summary>
    /// <param name="encoder">The network that learns; its output is <c>[samples, width]</c>.</param>
    /// <param name="encoderOutputDimension">The width of the encoder's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public BYOL(INeuralNetwork<T> encoder, int encoderOutputDimension, SelfSupervisedLearningConfig<T>? config = null)
        : this(encoder,
            Head(encoderOutputDimension, config?.ProjectorLayers ?? 2, config?.ProjectorHiddenDimension, config, 0),
            Head(config?.ProjectorOutputDimension ?? 256, 2, config?.BYOL?.PredictorHiddenDimension, config, 1), config)
    {
    }

    /// <summary>Creates BYOL with heads of your own.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="projector">The projector.</param>
    /// <param name="predictor">The predictor, as wide at its input and output as the projector's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public BYOL(INeuralNetwork<T> encoder, IProjectorHead<T> projector, IProjectorHead<T> predictor, SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, projector, config, config?.BYOL?.BaseMomentum ?? PublishedMomentum(config?.PretrainingEpochs ?? 1000),
            config?.BYOL?.FinalMomentum ?? 1)
    {
        Guard.NotNull(predictor);
        _predictor = predictor;
    }

    private static double PublishedMomentum(int epochs) => epochs <= 40 ? 0.97 : epochs <= 300 ? 0.99 : 0.996;

    private static IProjectorHead<T> Head(int width, int layers, int? hidden, SelfSupervisedLearningConfig<T>? config, int part)
        => new MLPProjector<T>(width, new ProjectionHeadOptions
        {
            Layers = layers,
            HiddenDimension = hidden ?? 4096,
            OutputDimension = config?.ProjectorOutputDimension ?? 256,
            HiddenBias = true,
            OutputBias = false,
            HiddenNormalization = ProjectionHeadNormalization.BatchNorm,
            OutputNormalization = ProjectionHeadNormalization.None,
            Initialization = ProjectionHeadInitialization.TruncatedNormalByInputs,
            Seed = config?.Seed is { } seed ? Mix(seed, part) : null,
        });

    /// <inheritdoc />
    public override string Name => "BYOL";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.NonContrastive;

    /// <inheritdoc />
    protected override ViewAugmentation FirstView => SelfSupervisedLearningAugmentationPolicies<T>.BYOLFirst;

    /// <inheritdoc />
    protected override ViewAugmentation SecondView => SelfSupervisedLearningAugmentationPolicies<T>.BYOLSecond;

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe
    {
        get
        {
            int epochs = _config.PretrainingEpochs ?? 1000;
            return new SelfSupervisedLearningRecipe
            {
                Optimizer = SelfSupervisedLearningOptimizerType.LARS,
                Epochs = 1000,
                BatchSize = 4096,
                LearningRate = epochs <= 100 ? 0.45 : epochs <= 300 ? 0.3 : 0.2,
                WeightDecay = epochs <= 300 ? 1e-6 : 1.5e-6,
                WarmupEpochs = 10,
            };
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var prediction1 = _predictor.Project(Projector.Project(EncodeForTraining(view1)));
        var prediction2 = _predictor.Project(Projector.Project(EncodeForTraining(view2)));
        var loss = new BYOLLoss<T>();
        return Engine.TensorAdd(
            loss.ComputeLoss(prediction1, ForwardTeacher(view2)), loss.ComputeLoss(prediction2, ForwardTeacher(view1)));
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
