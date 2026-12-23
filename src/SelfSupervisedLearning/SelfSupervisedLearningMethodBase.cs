using AiDotNet.Attributes;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Base class of the self-supervised methods: it makes the views, runs the training step with the method's published optimizer and
/// schedules, and copies and saves everything a run needs to go on.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A method of your own needs little more than <see cref="ComputeObjective"/>, which turns two changed
/// copies of a batch into one number to make small, and <see cref="Recipe"/>, which says how it trains.</para>
/// </remarks>
public abstract partial class SelfSupervisedLearningMethodBase<T> : ModelBase<T, Tensor<T>, Tensor<T>>, ISelfSupervisedLearningMethod<T>
{
    /// <summary>The network that learns; it is what remains after pretraining.</summary>
    [TrainableParameter]
    protected readonly INeuralNetwork<T> _encoder;

    /// <summary>The small network between the encoder and the loss.</summary>
    [TrainableParameter(Optional = true)]
    protected readonly IProjectorHead<T>? _projector;

    /// <summary>Gets the projector; throws when the method has none.</summary>
    [ParameterAlias(nameof(_projector))]
    protected IProjectorHead<T> Projector => _projector ?? throw new InvalidOperationException($"{Name} has no projector.");

    /// <summary>The settings, a copy of those given to the constructor.</summary>
    protected readonly SelfSupervisedLearningConfig<T> _config;

    /// <summary>Whether the method is in training mode.</summary>
    protected bool _isTraining = true;

    /// <summary>The number of finished training steps.</summary>
    protected int _currentStep;

    /// <summary>The current epoch, from 0.</summary>
    protected int _currentEpoch;

    private int _stepInEpoch;
    private int? _stepsPerEpoch;
    private int? _sessionEpochs;
    private int? _sessionBatchSize;

    [Scratch]
    private SelfSupervisedLearningUpdater<T> _updater = new();

    [Scratch]
    private SelfSupervisedLearningRecipe? _recipe;

    [Scratch]
    private Random? _stepRandom;

    /// <inheritdoc />
    public abstract string Name { get; }

    /// <inheritdoc />
    public abstract SelfSupervisedLearningMethodCategory Category { get; }

    /// <inheritdoc />
    public abstract bool RequiresMemoryBank { get; }

    /// <inheritdoc />
    public abstract bool UsesMomentumEncoder { get; }

    /// <summary>Creates the method.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="projector">The network between encoder and loss, or null.</param>
    /// <param name="config">The settings; the method keeps a copy. Null takes the published ones.</param>
    protected SelfSupervisedLearningMethodBase(
        INeuralNetwork<T> encoder, IProjectorHead<T>? projector, SelfSupervisedLearningConfig<T>? config)
    {
        Guard.NotNull(encoder);
        _encoder = encoder;
        _projector = projector;
        _config = config?.Clone() ?? new SelfSupervisedLearningConfig<T>();
        _config.Validate();
    }

    /// <summary>Gets how the method was published to train. The settings override it.</summary>
    protected virtual SelfSupervisedLearningRecipe Recipe => new();

    private SelfSupervisedLearningRecipe Published => _recipe ??= Recipe;

    /// <inheritdoc />
    public INeuralNetwork<T> GetEncoder() => _encoder;

    /// <summary>Gets the number of epochs the schedules are planned for.</summary>
    public int PlannedEpochs => _sessionEpochs ?? _config.PretrainingEpochs ?? Published.Epochs;

    /// <summary>Gets the number of samples per step of one worker.</summary>
    public int BatchSize => _sessionBatchSize ?? _config.BatchSize ?? Published.BatchSize;

    /// <summary>Gets the share of training that is done, from 0 to 1.</summary>
    protected double Progress
        => Math.Min(1, (_currentEpoch + (_stepsPerEpoch is { } steps ? (double)_stepInEpoch / steps : 0)) / PlannedEpochs);

    /// <summary>Gets the random numbers of the current step. With a seed they depend only on the seed and the number of the step.</summary>
    protected Random StepRandom => _stepRandom ??= RandomOf(_config.Seed);

    private Random RandomOf(int? seed)
        => seed is { } given ? RandomHelper.CreateSeededRandom(Mix(given, _currentStep)) : RandomHelper.CreateSecureRandom();

    /// <summary>One seed from a seed and a counter.</summary>
    internal static int Mix(int seed, int counter)
    {
        unchecked
        {
            uint value = (uint)seed * 2654435761u ^ ((uint)counter + 0x9E3779B9u) * 2246822519u;
            value ^= value >> 15;
            value *= 3266489917u;
            return (int)((value ^ (value >> 13)) & 0x7FFFFFFF);
        }
    }

    /// <summary>Tells the schedules how the session divides the training.</summary>
    internal void PlanTraining(int epochs, int batchSize, int stepsPerEpoch)
    {
        _sessionEpochs = epochs;
        _sessionBatchSize = batchSize;
        _stepsPerEpoch = Math.Max(1, stepsPerEpoch);
    }

    /// <summary>The patches the caller of the current step hides; null lets the method draw them.</summary>
    [Scratch]
    private protected IReadOnlyList<int[]>? GivenHiddenPatches { get; private set; }

    /// <summary>Checks the hidden patches the caller gave.</summary>
    private protected static void CheckHiddenPatches(IReadOnlyList<int[]> hidden, int images, int patches)
    {
        if (hidden.Count != images)
            throw new ArgumentException($"The step has {images} images, and patches are hidden for {hidden.Count}.", nameof(hidden));
        foreach (int[] of in hidden)
            if (of is null || of.Distinct().Count() != of.Length || of.Any(patch => patch < 0 || patch >= patches))
                throw new ArgumentException($"Hidden patches must be different numbers from 0 to {patches - 1}.", nameof(hidden));
    }

    /// <summary>The tensors a step changes, in the order of the optimizer.</summary>
    internal IReadOnlyList<Tensor<T>> TrainedTensors => GetOnlineTrainableTensors();

    internal double CurrentTemperature => GetEffectiveTemperature();

    /// <summary>The other workers of a distributed run.</summary>
    [Scratch]
    internal ICommunicationBackend<T>? Workers { get; set; }

    /// <summary>What batch normalization needs to use the samples of all workers; null when each worker uses its own.</summary>
    [Scratch]
    internal DistributedTapeCoordinator<T>? BatchNormWorkers { get; set; }

    /// <summary>Gets whether the published code of this method normalizes with the samples of all workers.</summary>
    internal virtual bool PublishedSyncBatchNorm => true;

    /// <summary>
    /// Gets whether <see cref="ComputeObjective"/> returns the loss over the samples of all workers (see <see cref="GatherRows"/>)
    /// instead of its own. The gradients of the workers are then added, otherwise averaged.
    /// </summary>
    protected virtual bool ObjectiveSpansWorkers => false;

    /// <inheritdoc />
    public SelfSupervisedLearningStepResult<T> TrainStep(Tensor<T> batch, SelfSupervisedLearningAugmentationContext<T>? augmentationContext = null)
    {
        Guard.NotNull(batch);
        if (batch.Rank < 2 || batch.Length == 0)
            throw new ArgumentException("A batch needs at least one sample and the shape [samples, ...].", nameof(batch));
        SetTrainingMode(true);
        _stepRandom = RandomOf(augmentationContext?.Seed ?? _config.Seed);
        GivenHiddenPatches = augmentationContext?.HiddenPatches;
        var result = TrainStepCore(batch, augmentationContext);
        _currentStep++;
        _stepInEpoch++;
        return result;
    }

    /// <summary>Makes the views, computes the objective and its gradients, and updates the weights.</summary>
    /// <param name="batch">The samples.</param>
    /// <param name="augmentationContext">Views and seed for this step, or null.</param>
    protected virtual SelfSupervisedLearningStepResult<T> TrainStepCore(
        Tensor<T> batch, SelfSupervisedLearningAugmentationContext<T>? augmentationContext)
    {
        var (view1, view2) = CreateViews(batch, augmentationContext);
        InitializeLazyLayers(view1);
        BeforeForward();
        using var synchronized = SyncBatchNormStep<T>.Begin(BatchNormWorkers, passes: 1);
        var loss = TapeTrainingStepper<T>.EagerTapeStep(
            () => ComputeObjective(view1, view2), GetOnlineTrainableTensors, Update, view1, view2,
            (_, _) => throw new NotSupportedException("The optimizers of self-supervised learning evaluate a step once."),
            (_, _) => throw new NotSupportedException("The optimizers of self-supervised learning evaluate a step once."));
        var result = CreateStepResult(loss);
        AfterOptimizerStep();
        return result;
    }

    // A layer that takes its size from the first input has no weights before. The teacher must start from the same ones.
    private void InitializeLazyLayers(Tensor<T> view)
    {
        if (_encoder is not NeuralNetworkBase<T> network || !network.HasLazyUninitializedLayers()) return;
        using (new NoGradScope<T>()) _encoder.Predict(view);
        OnEncoderInitialized(view);
        SetTrainingMode(true);
    }

    /// <summary>Called when the encoder got its first weights from the shape of the first batch.</summary>
    /// <param name="view">The first view.</param>
    private protected virtual void OnEncoderInitialized(Tensor<T> view)
    {
    }

    /// <summary>Called before the objective of a step is computed.</summary>
    protected virtual void BeforeForward()
    {
    }

    /// <summary>Called after the weights of a step were updated.</summary>
    protected virtual void AfterOptimizerStep()
    {
    }

    private void Update(TapeStepContext<T> context)
    {
        var recipe = Published;
        double scheduled = GetEffectiveLearningRate();
        var reached = GetOnlineTrainableTensors().Where(tensor => context.Gradients.ContainsKey(tensor)).ToList();
        var gradients = AcrossWorkers(reached.Select(tensor => context.Gradients[tensor]).ToList());
        var updates = new List<(Tensor<T>, Tensor<T>, double)>();
        for (int i = 0; i < reached.Count; i++)
        {
            if (LearningRateFor(reached[i], scheduled) is { } rate)
                updates.Add((reached[i], gradients[i], rate));
        }

        _updater.Step(updates, new SelfSupervisedLearningUpdater<T>.Settings(
            _config.OptimizerType ?? recipe.Optimizer,
            GetEffectiveWeightDecay(),
            _config.ExcludeBiasAndNormalization ?? recipe.ExcludeBiasAndNormalization,
            _config.Momentum ?? recipe.Momentum,
            recipe.RateInsideMomentum,
            _config.Beta1 ?? recipe.Beta1,
            _config.Beta2 ?? recipe.Beta2,
            _config.GradientClipNorm ?? recipe.GradientClipNorm,
            _config.ClipPerParameter ?? recipe.ClipPerParameter), ClippedTogether());
        if (_encoder is NeuralNetworkBase<T> network) network.InvalidateLayerWeightCaches();
    }

    /// <summary>The tensors that count as one when each tensor is clipped on its own.</summary>
    private protected virtual IEnumerable<IReadOnlyList<Tensor<T>>> ClippedTogether()
        => _encoder is SelfSupervisedVisionTransformer<T> transformer ? VisionTransformerInitialization.JointProjections(transformer.Tower) : [];

    private List<Tensor<T>> AcrossWorkers(List<Tensor<T>> gradients)
    {
        if (Workers is null || gradients.Count == 0) return gradients;
        var all = ProjectorParameterTransfer<T>.Flatten(gradients);
        Workers.AllReduce(all, ObjectiveSpansWorkers ? ReductionOperation.Sum : ReductionOperation.Average);
        var result = gradients.Select(gradient => new Tensor<T>(gradient.Shape.ToArray())).ToList();
        ProjectorParameterTransfer<T>.Unflatten(all, result);
        return result;
    }

    /// <summary>
    /// Joins the rows of all workers in the order of the workers. Only the own rows carry gradients; with
    /// <see cref="ObjectiveSpansWorkers"/> the added gradients of all workers are those of the joined loss.
    /// </summary>
    /// <param name="rows">The own rows, <c>[samples, width]</c>, as many on every worker.</param>
    protected Tensor<T> GatherRows(Tensor<T> rows)
    {
        if (Workers is not { WorldSize: > 1 } workers) return rows;
        int count = rows.Shape[0], width = rows.Shape[1];
        Tensor<T> all;
        using (new NoGradScope<T>())
            all = workers.AllGather(ProjectorParameterTransfer<T>.Flatten(new[] { rows })).AsTensor().Reshape(count * workers.WorldSize, width);
        var parts = new List<Tensor<T>>();
        if (workers.Rank > 0) parts.Add(Engine.TensorSlice(all, new[] { 0, 0 }, new[] { workers.Rank * count, width }));
        parts.Add(rows);
        int behind = workers.WorldSize - 1 - workers.Rank;
        if (behind > 0) parts.Add(Engine.TensorSlice(all, new[] { (workers.Rank + 1) * count, 0 }, new[] { behind * count, width }));
        return Engine.TensorConcatenate(parts.ToArray(), 0);
    }

    /// <summary>
    /// Gets the learning rate of one parameter in this step; null leaves the parameter unchanged.
    /// </summary>
    /// <param name="parameter">One of <see cref="GetOnlineTrainableTensors"/>.</param>
    /// <param name="scheduled">The rate of the schedule.</param>
    protected virtual double? LearningRateFor(Tensor<T> parameter, double scheduled)
        => parameter.Rank <= 1 ? scheduled * Published.BiasLearningRateFactor : scheduled;

    /// <summary>Gets the augmentation of the first view when the settings name none.</summary>
    protected virtual ViewAugmentation FirstView => SelfSupervisedLearningAugmentationPolicies<T>.SimCLR;

    /// <summary>Gets the augmentation of the second view when the settings name none.</summary>
    protected virtual ViewAugmentation SecondView => FirstView;

    /// <summary>Makes the two views of a batch.</summary>
    /// <param name="batch">The samples.</param>
    /// <param name="augmentationContext">A second view made by the caller, or null. The batch itself is the first view then.</param>
    protected virtual (Tensor<T> View1, Tensor<T> View2) CreateViews(
        Tensor<T> batch, SelfSupervisedLearningAugmentationContext<T>? augmentationContext)
    {
        if (augmentationContext?.PrecomputedView is { } precomputed) return (batch, precomputed);
        var policies = new SelfSupervisedLearningAugmentationPolicies<T>(StepRandom);
        return (policies.Apply(batch, _config.FirstViewAugmentation ?? FirstView), policies.Apply(batch, _config.SecondViewAugmentation ?? SecondView));
    }

    /// <summary>Computes the loss of the two views, recorded for the gradients.</summary>
    /// <param name="view1">The first view.</param>
    /// <param name="view2">The second view.</param>
    protected virtual Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
        => throw new NotSupportedException($"{Name} defines no training objective.");

    /// <summary>Gets the tensors a step updates.</summary>
    protected virtual IReadOnlyList<Tensor<T>> GetOnlineTrainableTensors()
    {
        var tensors = new List<Tensor<T>>(EncoderTrainableTensors(_encoder));
        if (_projector is not null) tensors.AddRange(_projector.GetTrainableTensors());
        return tensors;
    }

    /// <summary>Encodes samples with gradients.</summary>
    /// <param name="input">The samples.</param>
    protected Tensor<T> EncodeForTraining(Tensor<T> input) => EncodeForTraining(_encoder, input);

    /// <summary>Runs a network with gradients.</summary>
    /// <param name="network">The network.</param>
    /// <param name="input">The samples.</param>
    protected static Tensor<T> EncodeForTraining(INeuralNetwork<T> network, Tensor<T> input)
        => network is NeuralNetworkBase<T> trainable ? trainable.ForwardForTraining(input) : network.ForwardWithMemory(input);

    /// <summary>Gets the tensors of a network a step can update.</summary>
    /// <param name="encoder">The network, derived from <see cref="NeuralNetworkBase{T}"/>.</param>
    protected static IReadOnlyList<Tensor<T>> EncoderTrainableTensors(INeuralNetwork<T> encoder)
        => encoder is NeuralNetworkBase<T> network
            ? network.CollectModelTrainableTensors()
            : throw new NotSupportedException(
                $"A {encoder.GetType().Name} encoder exposes no trainable tensors; self-supervised training needs a NeuralNetworkBase encoder.");

    /// <inheritdoc />
    public override Tensor<T> Predict(Tensor<T> input) => Encode(input);

    /// <inheritdoc />
    public virtual Tensor<T> Encode(Tensor<T> input)
    {
        Guard.NotNull(input);
        _encoder.SetTrainingMode(false);
        return _encoder.Predict(input);
    }

    /// <summary>Forgets the progress of training: the schedules, the state of the optimizer and the state of the method. The weights stay.</summary>
    public virtual void Reset()
    {
        _currentStep = 0;
        _currentEpoch = 0;
        _stepInEpoch = 0;
        _updater = new SelfSupervisedLearningUpdater<T>();
    }

    /// <summary>Switches between training and evaluation mode.</summary>
    /// <param name="isTraining">Whether to train.</param>
    public virtual void SetTrainingMode(bool isTraining)
    {
        _isTraining = isTraining;
        _encoder.SetTrainingMode(isTraining);
        _projector?.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public virtual void OnEpochStart(int epochNumber)
    {
        _currentEpoch = epochNumber;
        _stepInEpoch = 0;
    }

    /// <inheritdoc />
    public virtual void OnEpochEnd(int epochNumber)
    {
    }

    /// <summary>Gets the temperature the method was published with.</summary>
    protected virtual double DefaultTemperature => 0.1;

    /// <summary>Gets the temperature of the current step.</summary>
    protected virtual double GetEffectiveTemperature()
    {
        double start = _config.Temperature ?? DefaultTemperature;
        if (_config.FinalTemperature is not { } end) return start;

        // The scheduler counts whole steps; a fine division keeps the schedule continuous.
        const int Division = 1_000_000;
        return new TemperatureScheduler(_config.TemperatureSchedule, start, end,
            (int)((double)WarmupEpochs / PlannedEpochs * Division), Division).GetTemperature((int)(Progress * Division));
    }

    private int WarmupEpochs => _config.WarmupEpochs ?? Published.WarmupEpochs;

    /// <summary>Gets the learning rate of the schedule after its warmup.</summary>
    protected double PeakLearningRate
        => (_config.LearningRate ?? Published.LearningRate) * BatchSize * (Workers?.WorldSize ?? 1) / 256.0;

    /// <summary>Gets the learning rate of the current step.</summary>
    public virtual double GetEffectiveLearningRate()
    {
        var recipe = Published;
        double peak = PeakLearningRate;
        double end = _config.FinalLearningRate ?? (recipe.FinalLearningRateShare * peak ?? recipe.FinalLearningRate);
        return recipe.RateAt(peak, _currentEpoch, _stepInEpoch, _stepsPerEpoch, PlannedEpochs, WarmupEpochs, end,
            _config.UseCosineDecay ?? recipe.CosineDecay);
    }

    /// <summary>Gets the weight decay of the current step.</summary>
    public double GetEffectiveWeightDecay()
    {
        double start = _config.WeightDecay ?? Published.WeightDecay;
        double? end = _config.FinalWeightDecay ?? (_config.WeightDecay is null ? Published.FinalWeightDecay : null);
        return end is { } final ? SelfSupervisedLearningRecipe.Cosine(start, final, Progress) : start;
    }

    /// <summary>Creates the report of a step.</summary>
    /// <param name="loss">The loss.</param>
    protected SelfSupervisedLearningStepResult<T> CreateStepResult(T loss) => new()
    {
        Loss = loss,
        CurrentLearningRate = GetEffectiveLearningRate(),
        CurrentTemperature = GetEffectiveTemperature(),
    };

    /// <summary>Runs one training step; the targets are not used, because the method makes its own.</summary>
    /// <param name="input">The samples.</param>
    /// <param name="expectedOutput">Not used.</param>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput) => TrainStep(input);

    /// <inheritdoc />
    public override ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();

    /// <summary>Gets the tensors that training changes outside the optimizer: running statistics, centres and queues.</summary>
    private protected virtual IEnumerable<Tensor<T>> GetStateTensors() => _projector?.GetBuffers() ?? [];

    /// <summary>Writes state that is not made of tensors.</summary>
    private protected virtual void WriteMethodState(BinaryWriter writer)
    {
    }

    /// <summary>Reads what <see cref="WriteMethodState"/> wrote.</summary>
    private protected virtual void ReadMethodState(BinaryReader reader)
    {
    }

    /// <inheritdoc />
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareByteVector("SelfSupervisedTraining", () => new Vector<byte>(WriteTrainingState()), saved =>
        {
            if (saved is not null) ReadTrainingState(saved.ToArray());
        });
    }

    private byte[] WriteTrainingState()
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        writer.Write(_currentStep);
        writer.Write(_currentEpoch);
        writer.Write(_stepInEpoch);
        foreach (int? value in new[] { _stepsPerEpoch, _sessionEpochs, _sessionBatchSize }) writer.Write(value ?? -1);
        var tensors = GetStateTensors().ToList();
        writer.Write(tensors.Count);
        foreach (var tensor in tensors) MethodState.Write(writer, tensor);
        WriteMethodState(writer);
        _updater.Write(writer, GetOnlineTrainableTensors());
        writer.Flush();
        return stream.ToArray();
    }

    private void ReadTrainingState(byte[] saved)
    {
        using var reader = new BinaryReader(new MemoryStream(saved));
        _currentStep = reader.ReadInt32();
        _currentEpoch = reader.ReadInt32();
        _stepInEpoch = reader.ReadInt32();
        int? Optional() => reader.ReadInt32() is var value && value >= 0 ? value : null;
        _stepsPerEpoch = Optional();
        _sessionEpochs = Optional();
        _sessionBatchSize = Optional();
        var tensors = GetStateTensors().ToList();
        int count = reader.ReadInt32();
        if (count != tensors.Count)
            throw new InvalidDataException($"The state holds {count} buffers; {Name} has {tensors.Count} with these settings.");
        foreach (var tensor in tensors) MethodState.Read(reader, tensor);
        ReadMethodState(reader);
        _updater.Read(reader, GetOnlineTrainableTensors());
    }

    /// <summary>Copies the method with its networks and the whole state of training; the two share nothing.</summary>
    public override IFullModel<T, Tensor<T>, Tensor<T>> DeepCopy()
    {
        var copy = (SelfSupervisedLearningMethodBase<T>)MemberwiseClone();
        copy.ResetBookkeepingAfterMemberwiseClone();
        CloneEngine.CopyFittedFields(this, copy);
        copy._recipe = null;
        copy._stepRandom = null;
        copy._updater = _encoder is NeuralNetworkBase<T>
            ? _updater.CopyFor(GetOnlineTrainableTensors(), copy.GetOnlineTrainableTensors())
            : new SelfSupervisedLearningUpdater<T>();
        return copy;
    }

    /// <summary>Copies the method and gives the copy other weights; this method keeps its own.</summary>
    /// <param name="parameters">The weights, in the order of <c>GetParameters</c>.</param>
    public override IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters)
    {
        var copy = DeepCopy();
        ((IParameterizable<T, Tensor<T>, Tensor<T>>)copy).SetParameters(parameters);
        return copy;
    }
}
