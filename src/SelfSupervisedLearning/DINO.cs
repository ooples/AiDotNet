using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// DINO (Caron et al. 2021): the student sees large and small crops of an image and learns to give the answer its teacher gives for the
/// other large crop.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>A moving centre is taken off the teacher's answers and a low temperature sharpens them; together they keep all images from
/// getting one answer. Encoders that return all tokens, <c>[samples, tokens, width]</c>, are used with their first token.</para>
/// <para><b>For Beginners:</b> With a vision transformer the features it learns separate objects from the background, though no label
/// says where an object is. Small crops need an encoder that accepts their size.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Emerging Properties in Self-Supervised Vision Transformers", "https://arxiv.org/abs/2104.14294", Year = 2021, Authors = "Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, Armand Joulin")]
public partial class DINO<T> : TeacherStudentSSL<T>
{
    /// <summary>The moving average of the teacher's answers.</summary>
    [Buffer]
    private readonly CenteringMechanism<T> _center;

    [Scratch]
    private IReadOnlyList<Tensor<T>> _localViews = [];

    [Scratch]
    private Tensor<T>? _pendingTeacherOutput;

    /// <summary>Creates DINO with its published head.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="encoderOutputDimension">The width of the encoder's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public DINO(INeuralNetwork<T> encoder, int encoderOutputDimension, SelfSupervisedLearningConfig<T>? config = null)
        : this(encoder, Head(encoderOutputDimension, 65536, null, config), config)
    {
    }

    /// <summary>Creates DINO with a head of your own.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="projector">The head.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public DINO(INeuralNetwork<T> encoder, IProjectorHead<T> projector, SelfSupervisedLearningConfig<T>? config = null)
        : this(encoder, projector, null, config)
    {
    }

    private protected DINO(INeuralNetwork<T> encoder, IProjectorHead<T> projector, IProjectorHead<T>? teacherProjector, SelfSupervisedLearningConfig<T>? config)
        : base(encoder, projector, config, config?.DINO?.BaseMomentum ?? 0.996, config?.DINO?.FinalMomentum ?? 1, teacherProjector)
    {
        _center = new CenteringMechanism<T>(projector.OutputDimension, Settings.CenterMomentum ?? 0.9);
    }

    private protected static PrototypeHead<T> Head(int width, int outputs, int? patchOutputs, SelfSupervisedLearningConfig<T>? config)
        => new(width, config?.ProjectorOutputDimension ?? outputs, config?.ProjectorHiddenDimension ?? 2048,
            config?.DINO?.BottleneckDimension ?? 256, config?.ProjectorLayers ?? 3, config?.DINO?.UseBatchNormInHead ?? false,
            config?.DINO?.LearnPrototypeLength ?? false, patchOutputs, config?.Seed);

    private protected DINOConfig Settings => _config.DINO ?? new DINOConfig();

    /// <inheritdoc />
    public override string Name => "DINO";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.SelfDistillation;

    /// <summary>Gets the number of small crops the method uses when the settings name none.</summary>
    private protected virtual int DefaultLocalCrops => 8;

    /// <summary>Gets the epochs over which the teacher's temperature rises when the settings name none.</summary>
    private protected virtual int DefaultTemperatureWarmupEpochs => 0;

    private protected IReadOnlyList<Tensor<T>> LocalViews => _localViews;

    /// <inheritdoc />
    protected override ViewAugmentation FirstView => SelfSupervisedLearningAugmentationPolicies<T>.DINOFirst;

    /// <inheritdoc />
    protected override ViewAugmentation SecondView => SelfSupervisedLearningAugmentationPolicies<T>.DINOSecond;

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe => new()
    {
        Optimizer = SelfSupervisedLearningOptimizerType.AdamW,
        Epochs = 100,
        BatchSize = 64,
        LearningRate = 5e-4,
        FinalLearningRate = 1e-6,
        WarmupEpochs = 10,
        WarmupEndsAtFullRate = true,
        WeightDecay = 0.04,
        FinalWeightDecay = 0.4,
        GradientClipNorm = 3,
        ClipPerParameter = true,
    };

    /// <summary>Gets the student's temperature.</summary>
    protected override double DefaultTemperature => Settings.StudentTemperature ?? 0.1;

    /// <summary>Gets the teacher's temperature in the current epoch.</summary>
    public double TeacherTemperature => Warmup(Settings.TeacherTemperatureStart ?? 0.04,
        Settings.TeacherTemperatureEnd ?? Settings.TeacherTemperatureStart ?? 0.04);

    private protected double Warmup(double start, double end)
    {
        int epochs = Settings.TeacherTemperatureWarmupEpochs ?? DefaultTemperatureWarmupEpochs;
        return _currentEpoch >= epochs ? end : epochs == 1 ? start : start + (end - start) * _currentEpoch / (epochs - 1);
    }

    /// <summary>The last layer stays as it is during the first epochs, which steadies the start.</summary>
    /// <param name="parameter">The parameter.</param>
    /// <param name="scheduled">The rate of the schedule.</param>
    protected override double? LearningRateFor(Tensor<T> parameter, double scheduled)
        => _currentEpoch < (Settings.FreezeLastLayerEpochs ?? 1) && _projector is PrototypeHead<T> head
            && head.LastLayer.Any(tensor => ReferenceEquals(tensor, parameter))
            ? null
            : base.LearningRateFor(parameter, scheduled);

    /// <inheritdoc />
    protected override (Tensor<T> View1, Tensor<T> View2) CreateViews(
        Tensor<T> batch, SelfSupervisedLearningAugmentationContext<T>? augmentationContext)
    {
        var views = base.CreateViews(batch, augmentationContext);
        if (augmentationContext?.LocalViews is { } given)
        {
            if (given.Any(view => view is null || view.Shape[0] != batch.Shape[0]))
                throw new ArgumentException("Every small crop needs one crop of each sample.", nameof(augmentationContext));
            _localViews = given;
            return views;
        }

        int count = augmentationContext?.PrecomputedView is null ? Settings.NumLocalCrops ?? DefaultLocalCrops : 0;
        var local = _config.LocalViewAugmentation ?? SelfSupervisedLearningAugmentationPolicies<T>.DINOLocal;
        if (_config.LocalViewAugmentation is null) local.OutputSize = Settings.LocalCropSize;
        var policies = new SelfSupervisedLearningAugmentationPolicies<T>(StepRandom);
        _localViews = Enumerable.Range(0, count).Select(_ => policies.Apply(batch, local)).ToArray();
        return views;
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var large = Engine.TensorConcatenate(new[] { view1, view2 }, 0);
        var teacher = TeacherClasses(large);
        var features = ClassToken(EncodeForTraining(large));
        if (_localViews.Count > 0)
            features = Engine.TensorConcatenate(new[]
            {
                features, ClassToken(EncodeForTraining(Engine.TensorConcatenate(_localViews.ToArray(), 0))),
            }, 0);
        return ClassLoss(Projector.Project(features), teacher, view1.Shape[0]);
    }

    private Tensor<T> TeacherClasses(Tensor<T> large)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return TeacherProjector.Project(ClassToken(TeacherEncoder.Encode(large)));
    }

    /// <summary>
    /// The mean cross-entropy between the teacher's answer for each large crop and the student's for every other crop. It remembers
    /// the teacher's answers for the centre.
    /// </summary>
    /// <param name="student">The student's outputs for all crops, one crop after the other.</param>
    /// <param name="teacher">The teacher's outputs for the two large crops.</param>
    /// <param name="samples">Images in the batch.</param>
    private protected Tensor<T> ClassLoss(Tensor<T> student, Tensor<T> teacher, int samples)
    {
        _pendingTeacherOutput = teacher;
        var targets = Sharpen(teacher, _center, TeacherTemperature);
        var logs = LogProbabilities(student);
        int crops = student.Shape[0] / samples, width = student.Shape[1];
        Tensor<T>? total = null;
        for (int large = 0; large < 2; large++)
        {
            var target = Engine.TensorSlice(targets, new[] { large * samples, 0 }, new[] { samples, width });
            for (int crop = 0; crop < crops; crop++)
            {
                if (crop == large) continue;
                var term = Engine.ReduceSum(Engine.TensorMultiply(
                    target, Engine.TensorSlice(logs, new[] { crop * samples, 0 }, new[] { samples, width })), null, keepDims: false);
                total = total is null ? term : Engine.TensorAdd(total, term);
            }
        }

        if (total is null) throw new InvalidOperationException("DINO needs two large crops.");
        return Engine.TensorMultiplyScalar(total, NumOps.FromDouble(-1.0 / (2 * (crops - 1) * samples)));
    }

    private protected Tensor<T> LogProbabilities(Tensor<T> student)
        => ObjectiveOps.LogSoftmax(Engine.TensorDivideScalar(student, NumOps.FromDouble(GetEffectiveTemperature())), axis: 1);

    private protected static Tensor<T> Sharpen(Tensor<T> teacher, CenteringMechanism<T> center, double temperature)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Engine.TensorExp(ObjectiveOps.LogSoftmax(
            Engine.TensorDivideScalar(center.ApplyCenter(teacher), NumOps.FromDouble(temperature)), axis: 1));
    }

    private protected static Tensor<T> ClassToken(Tensor<T> output)
        => output.Rank == 3
            ? Engine.Reshape(Engine.TensorSlice(output, new[] { 0, 0, 0 }, new[] { output.Shape[0], 1, output.Shape[2] }),
                new[] { output.Shape[0], output.Shape[2] })
            : output;

    /// <inheritdoc />
    protected override void AfterOptimizerStep()
    {
        base.AfterOptimizerStep();
        if (_pendingTeacherOutput is { } output) UpdateCenter(_center, output);
        _pendingTeacherOutput = null;
        _localViews = [];
    }

    /// <summary>Moves a centre towards the mean of the teacher's outputs on all workers.</summary>
    private protected void UpdateCenter(CenteringMechanism<T> center, Tensor<T> output)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        center.Update(GatherRows(Engine.ReduceMean(output, new[] { 0 }, keepDims: true)));
    }

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        _center.Reset();
    }
}
