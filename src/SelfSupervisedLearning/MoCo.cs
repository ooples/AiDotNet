using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// MoCo (He et al. 2020): a view must find the other view of its image among the many keys of earlier batches, kept in a queue.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>Follows the paper: a linear projector, a queue that starts with random directions, and keys from a slowly moving copy of the
/// encoder. <see cref="MoCoV2{T}"/> and <see cref="MoCoV3{T}"/> are the later versions.</para>
/// <para><b>For Beginners:</b> The queue replaces the huge batches other contrastive methods need.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Momentum Contrast for Unsupervised Visual Representation Learning", "https://arxiv.org/abs/1911.05722", Year = 2020, Authors = "Kaiming He, Haoqi Fan, Yuxin Wu, Saining Xie, Ross Girshick")]
public partial class MoCo<T> : TeacherStudentSSL<T>
{
    private readonly MemoryBank<T> _memoryBank;

    [Scratch]
    private Tensor<T>? _pendingKeys;

    /// <summary>Creates MoCo with its published projector.</summary>
    /// <param name="encoder">The network that learns; its output is <c>[samples, width]</c>.</param>
    /// <param name="encoderOutputDimension">The width of the encoder's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public MoCo(INeuralNetwork<T> encoder, int encoderOutputDimension, SelfSupervisedLearningConfig<T>? config = null)
        : this(encoder, Head(encoderOutputDimension, config, config?.MoCo?.UseMLPProjector ?? false), config)
    {
    }

    /// <summary>Creates MoCo with a projector of your own.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="projector">The projector.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public MoCo(INeuralNetwork<T> encoder, IProjectorHead<T> projector, SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, projector, config, config?.MoCo?.Momentum ?? 0.999, config?.MoCo?.Momentum ?? 0.999)
    {
        _memoryBank = new MemoryBank<T>(_config.MoCo?.QueueSize ?? 65536, projector.OutputDimension, _config.Seed);
        FillQueue();
    }

    private protected static IProjectorHead<T> Head(int width, SelfSupervisedLearningConfig<T>? config, bool twoLayers)
        => new MLPProjector<T>(width, new ProjectionHeadOptions
        {
            Layers = config?.ProjectorLayers ?? (twoLayers ? 2 : 1),
            HiddenDimension = config?.ProjectorHiddenDimension ?? width,
            OutputDimension = config?.ProjectorOutputDimension ?? 128,
            HiddenBias = true,
            OutputBias = true,
            HiddenNormalization = ProjectionHeadNormalization.None,
            OutputNormalization = ProjectionHeadNormalization.None,
            Seed = config?.Seed,
        });

    // The workers must start with the same queue, which a seed gives them.
    private void FillQueue() => _memoryBank.FillWithRandomDirections(
        _config.Seed is { } seed ? RandomHelper.CreateSeededRandom(Mix(seed, -1)) : RandomHelper.Shared);

    /// <inheritdoc />
    public override string Name => "MoCo";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.Contrastive;

    /// <inheritdoc />
    public override bool RequiresMemoryBank => true;

    /// <summary>Gets the queue of keys.</summary>
    public IMemoryBank<T> MemoryBank => _memoryBank;

    /// <inheritdoc />
    protected override double DefaultTemperature => 0.07;

    /// <inheritdoc />
    protected override ViewAugmentation FirstView => SelfSupervisedLearningAugmentationPolicies<T>.MoCo;

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe => new()
    {
        Optimizer = SelfSupervisedLearningOptimizerType.SGD,
        Epochs = 200,
        BatchSize = 256,
        LearningRate = 0.03,
        LearningRatePerEpoch = true,
        CosineDecay = false,
        DecaySteps = [0.6, 0.8],
        WeightDecay = 1e-4,
        ExcludeBiasAndNormalization = false,
    };

    /// <summary>The key encoder follows before it encodes, as in the published code.</summary>
    protected override void BeforeForward() => UpdateTeacher();

    /// <inheritdoc />
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var queries = ObjectiveOps.L2NormalizeRows(Projector.Project(EncodeForTraining(view1)));
        var keys = Keys(view2);
        _pendingKeys = keys;
        int count = queries.Shape[0];
        var positive = Engine.ReduceSum(Engine.TensorMultiply(queries, keys), new[] { 1 }, keepDims: true);
        var negative = Engine.TensorMatMul(queries, Engine.TensorTranspose(_memoryBank.GetAll()));
        var logits = Engine.TensorDivideScalar(
            Engine.TensorConcatenate(new[] { positive, negative }, 1), NumOps.FromDouble(GetEffectiveTemperature()));
        var correct = Engine.TensorSlice(ObjectiveOps.LogSoftmax(logits, axis: 1), new[] { 0, 0 }, new[] { count, 1 });
        return Engine.TensorMultiplyScalar(Engine.ReduceSum(correct, null, keepDims: false), NumOps.FromDouble(-1.0 / count));
    }

    internal override bool PublishedSyncBatchNorm => false;

    private Tensor<T> Keys(Tensor<T> view)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        bool shuffle = Workers is { WorldSize: > 1 } && (_config.Distributed?.ShuffleBatchNormalization ?? true);
        if (!shuffle || Workers is not { } workers) return ObjectiveOps.L2NormalizeRows(ForwardTeacher(view));

        // Every worker encodes a random part of all keys and gets its own back.
        int count = view.Shape[0], total = count * workers.WorldSize;
        var seed = new Vector<T>(new[] { NumOps.FromDouble(StepRandom.Next(1 << 10)) });
        var random = RandomHelper.CreateSeededRandom(Mix((int)NumOps.ToDouble(workers.Broadcast(seed, 0)[0]), _currentStep));
        var order = Enumerable.Range(0, total).OrderBy(_ => random.Next()).ToArray();
        var all = GatherRows(Engine.Reshape(view.Contiguous(), new[] { count, view.Length / count }));
        var part = Engine.TensorIndexSelect(all, Indices(order.Skip(workers.Rank * count).Take(count)), 0);
        var keys = GatherRows(ObjectiveOps.L2NormalizeRows(ForwardTeacher(Engine.Reshape(part, view.Shape.ToArray()))));
        var places = new int[total];
        for (int i = 0; i < total; i++) places[order[i]] = i;
        return Engine.TensorIndexSelect(keys, Indices(places.Skip(workers.Rank * count).Take(count)), 0);
    }

    private static Tensor<int> Indices(IEnumerable<int> values)
    {
        var array = values.ToArray();
        return new Tensor<int>(array, new[] { array.Length });
    }

    /// <inheritdoc />
    protected override void AfterOptimizerStep()
    {
        if (_pendingKeys is not { } keys) return;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        _memoryBank.Enqueue(_config.Distributed?.SharedMemoryQueue ?? true ? GatherRows(keys) : keys);
        _pendingKeys = null;
    }

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        FillQueue();
    }

    private protected override void WriteMethodState(BinaryWriter writer) => _memoryBank.Write(writer);

    private protected override void ReadMethodState(BinaryReader reader) => _memoryBank.Read(reader);
}
