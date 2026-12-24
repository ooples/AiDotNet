using AiDotNet.Attributes;
using AiDotNet.Configuration;
using AiDotNet.Initialization;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.ReinforcementLearning.ReplayBuffers;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// The base of the deep agents that learn from a replay buffer. It stores transitions, decides when an update is due,
/// draws the batch and moves the target networks; a derived agent supplies the update itself.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class OffPolicyAgentBase<T> : DeepReinforcementLearningAgentBase<T>, ITrainingNoticeSource
{
    private readonly OffPolicyAgentOptions<T> _offPolicyOptions;

    [ExternalState]
    private IReplayBuffer<T, Vector<T>, Vector<T>> _replay;

    // The settings in force: the agent's options, unless the training run overrides them.
    // What a training run set instead of the option of the same name; -1 leaves the option in force, whose value may still
    // change between two updates.
    private int _batchSizeOverride = -1;
    private int _warmupStepsOverride = -1;
    private int _trainFrequencyOverride = -1;
    private int _gradientStepsOverride = -1;
    private double _targetTau;
    private double _priorityBeta;
    private double _priorityBetaFinal;
    private int _priorityBetaSteps;
    private double _priorityEpsilon;

    // Networks whose optimizer is saved with the agent.
    [ExternalState]
    private readonly List<IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>> _optimizers = new();

    private readonly Dictionary<INeuralNetwork<T>, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>> _optimizerOf = new();

    private long _environmentSteps;
    private long _updates;

    // About the current training run, so it is not saved.
    [ExternalState]
    private string? _replayNotice;

    private protected OffPolicyAgentBase(OffPolicyAgentOptions<T> options, T learningRate, ILossFunction<T> loss)
        : base(new ReinforcementLearningOptions<T>
        {
            LearningRate = learningRate,
            DiscountFactor = Checked(options).DiscountFactor,
            LossFunction = loss,
            Seed = options.Seed,
        })
    {
        _offPolicyOptions = options;
        _targetTau = NumOps.ToDouble(options.TargetUpdateTau);
        _priorityBeta = options.PriorityBeta;
        _priorityBetaFinal = options.PriorityBetaFinal;
        _priorityBetaSteps = options.PriorityBetaSteps;
        _priorityEpsilon = options.PriorityEpsilon;
        _replay = options.UsePrioritizedReplay
            ? new PrioritizedReplayBuffer<T>(options.ReplayBufferSize, options.Seed, options.PriorityAlpha)
            : new UniformReplayBuffer<T, Vector<T>, Vector<T>>(options.ReplayBufferSize, options.Seed, options.SampleWithReplacement);
    }

    /// <inheritdoc/>
    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices => _replayNotice is { } notice ? [notice] : [];

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _offPolicyOptions;

    /// <inheritdoc/>
    public override int FeatureCount => _offPolicyOptions.StateSize;

    /// <summary>The stored experience.</summary>
    private protected IReplayBuffer<T, Vector<T>, Vector<T>> Replay => _replay;

    /// <summary>The number of transitions stored so far.</summary>
    private protected long EnvironmentSteps => _environmentSteps;

    /// <summary>The number of updates completed so far.</summary>
    private protected long CompletedUpdates => _updates;

    /// <summary>The number of environment steps before the first update.</summary>
    private protected int WarmupSteps => InForce(_warmupStepsOverride, _offPolicyOptions.WarmupSteps);

    private static int InForce(int runSetting, int option) => runSetting >= 0 ? runSetting : option;

    /// <summary>How far a target network moves to its online network; 1 copies it.</summary>
    private protected double TargetTau { get => _targetTau; set => _targetTau = value; }

    /// <inheritdoc/>
    internal override long? WeightUpdates => _updates;

    // Version 1 had other networks and no replay buffer, optimizer state or step counts.
    private protected override int SavedLayoutVersion => 2;

    /// <summary>Whether the action is still drawn uniformly at random, because the warm-up lasts.</summary>
    private protected bool DrawsWarmupAction(bool training)
        => training && _offPolicyOptions.RandomWarmupActions && _environmentSteps < WarmupSteps;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        ReplayBufferPersistence.Declare(state, "OffPolicyAgentBase.replay", () => _replay,
            restored => _replay = restored, _offPolicyOptions.Seed, _offPolicyOptions.SaveReplayBuffer);
        for (int i = 0; i < _optimizers.Count; i++)
        {
            var optimizer = _optimizers[i];
            state.DeclareChild($"OffPolicyAgentBase.optimizer{i}", () => optimizer);
        }
    }

    /// <summary>Saves the running averages of the optimizer that trains <paramref name="network"/> with the agent.</summary>
    private protected void SaveOptimizerOf(INeuralNetwork<T> network)
    {
        if (_optimizerOf.TryGetValue(network, out var optimizer)) _optimizers.Add(optimizer);
    }

    /// <summary>Stores a transition; <paramref name="done"/> means a terminal state was reached.</summary>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
        => StoreExperience(state, action, reward, nextState, done, truncated: false);

    /// <summary>
    /// Stores a transition. After a <paramref name="truncated"/> one, cut by a time limit, the value of
    /// <paramref name="nextState"/> still counts.
    /// </summary>
    public override void StoreExperience(
        Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        CheckWidth(state, _offPolicyOptions.StateSize, nameof(state));
        CheckWidth(action, _offPolicyOptions.ActionSize, nameof(action));
        CheckWidth(nextState, _offPolicyOptions.StateSize, nameof(nextState));
        // Environments can reuse their vectors on the very next step. The replay buffer
        // and Rainbow's unfinished n-step returns must both see the values at this step.
        Store(new Experience<T, Vector<T>, Vector<T>>(state.Clone(), action.Clone(), reward, nextState.Clone(), terminated)
        {
            Truncated = truncated && !terminated,
        });

        static void CheckWidth(Vector<T> vector, int width, string name)
        {
            if (vector is null) throw new ArgumentNullException(name);
            if (vector.Length != width)
                throw new ArgumentException($"Expected {width} elements, received {vector.Length}.", name);
        }
    }

    /// <summary>Stores one step of the environment, whose vectors the caller no longer changes.</summary>
    private protected void Store(Experience<T, Vector<T>, Vector<T>> experience)
    {
        // Updates need stored experience, so an empty buffer after some means that it was not saved or was replaced.
        if (_updates > 0 && _replay.Count == 0)
            _replayNotice ??= $"{GetType().Name} was trained before, but its replay buffer was empty when this training started: " +
                "OffPolicyAgentOptions.SaveReplayBuffer was off, or the buffer was replaced. It learned from new experience only.";
        AddToReplay(experience);
        _environmentSteps++;
    }

    /// <summary>Puts a new one-step transition into the buffer.</summary>
    private protected virtual void AddToReplay(Experience<T, Vector<T>, Vector<T>> experience) => _replay.Add(experience);

    /// <summary>
    /// Updates the weights when an update is due and returns the mean loss; returns zero during the warm-up, between
    /// updates and while the buffer holds less than a batch.
    /// </summary>
    public override T Train()
        => TrainFromReplay(updateTargetsPerGradient: true);

    /// <summary>Continuous agents update targets per gradient. Deep Q applies its schedule once per environment step.</summary>
    private protected T TrainFromReplay(bool updateTargetsPerGradient)
    {
        int batchSize = InForce(_batchSizeOverride, _offPolicyOptions.BatchSize);
        int gradientSteps = InForce(_gradientStepsOverride, _offPolicyOptions.GradientSteps);
        if (SupervisedUpdateRequested) batchSize = Math.Min(batchSize, _replay.Count);
        if (batchSize <= 0 || _replay.Count < batchSize) return NumOps.Zero;
        if (!SupervisedUpdateRequested
            && (_environmentSteps < WarmupSteps
                || _environmentSteps % InForce(_trainFrequencyOverride, _offPolicyOptions.TrainFrequency) != 0))
            return NumOps.Zero;

        T total = NumOps.Zero;
        for (int step = 0; step < gradientSteps; step++)
        {
            for (int batch = 0; batch < BatchesPerUpdate; batch++) total = NumOps.Add(total, UpdateOnBatch(batchSize, batch));
            _updates++;
            TrainingSteps++;
            if (updateTargetsPerGradient) AfterUpdate(_updates);
        }

        T loss = NumOps.Divide(total, NumOps.FromDouble(gradientSteps));
        LossHistory.Add(loss);
        return loss;
    }

    private T UpdateOnBatch(int batchSize, int batch)
    {
        if (_replay is UniformReplayBuffer<T, Vector<T>, Vector<T>> uniform)
        {
            var (drawn, indices) = uniform.SampleWithIndices(batchSize);
            return Update(Lay(drawn, null, indices, batch));
        }

        if (_replay is not PrioritizedReplayBuffer<T> prioritized)
            return Update(Lay(_replay.Sample(batchSize), null, null, batch));

        double progress = Math.Min(1.0, _environmentSteps / (double)_priorityBetaSteps);
        double beta = _priorityBeta + (_priorityBetaFinal - _priorityBeta) * progress;
        var (entries, slots, weights) = prioritized.Sample(batchSize, prioritized.Alpha, beta);
        var sample = Lay(entries, new Vector<double>(weights).AsTensor().Cast<T>().ToVector(), slots, batch);
        T loss = Update(sample);
        prioritized.UpdatePriorities(
            slots,
            sample.Priorities ?? throw new InvalidOperationException($"{GetType().Name} did not report its errors to prioritized replay."),
            _priorityEpsilon);
        return loss;
    }

    private ReplaySample<T> Lay(
        IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries, Vector<T>? weights, IReadOnlyList<int>? slots, int batch)
        => new(entries, weights, ReplayStateSize, ReplayActionSize, DiscountFactor) { Slots = slots, Batch = batch };

    /// <summary>How many batches one update draws and learns from in turn.</summary>
    private protected virtual int BatchesPerUpdate => 1;

    /// <summary>The length of the states stored in the replay buffer.</summary>
    private protected virtual int ReplayStateSize => _offPolicyOptions.StateSize;

    /// <summary>The number of values in a stored action.</summary>
    private protected virtual int ReplayActionSize => _offPolicyOptions.ActionSize;

    /// <summary>
    /// The experience in <paramref name="slot"/> and those that followed it in its episode, at most
    /// <paramref name="length"/>.
    /// </summary>
    private protected List<Experience<T, Vector<T>, Vector<T>>> StoredSequence(int slot, int length)
        => ReplayBufferSequences.From(SequentialReplay, slot, length);

    /// <summary>The stored experience in slot order.</summary>
    internal IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> StoredExperience => SequentialReplay.Entries;

    /// <summary>The buffer slots of <paramref name="sample"/>'s experiences.</summary>
    private protected IReadOnlyList<int> SlotsOf(ReplaySample<T> sample)
        => sample.Slots ?? throw new NotSupportedException(SequenceNeeded);

    private string SequenceNeeded
        => $"{GetType().Name} learns from sequences of experiences, which {_replay.GetType().Name} does not give in order. " +
           "Use UniformReplayBuffer or PrioritizedReplayBuffer.";

    /// <summary>The buffer, which has to keep the order its experiences came in.</summary>
    private protected IReplayBufferState<T, Vector<T>, Vector<T>> SequentialReplay
        => _replay as IReplayBufferState<T, Vector<T>, Vector<T>> ?? throw new NotSupportedException(SequenceNeeded);

    /// <summary>Makes one update on <paramref name="sample"/> and returns its loss.</summary>
    private protected abstract T Update(ReplaySample<T> sample);

    /// <summary>Applies the target policy at the given gradient count, or environment step for deep Q.</summary>
    private protected abstract void AfterUpdate(long updates);

    /// <summary>Moves <paramref name="target"/> to <paramref name="online"/> by the target rate.</summary>
    private protected void FollowOnline(INeuralNetwork<T> online, INeuralNetwork<T> target)
    {
        if (_targetTau >= 1.0)
        {
            CopyNetworkWeights(online, target);
            return;
        }

        target.UpdateParameters(RLTensorOps.SoftUpdate(online.GetParameters(), target.GetParameters(), NumOps.FromDouble(_targetTau)));
    }

    /// <summary>
    /// The loss of every row between <paramref name="predicted"/> and <paramref name="target"/> on the gradient tape,
    /// weighted by <paramref name="weights"/> and averaged (or summed). Weights and sums need a loss known per row, so
    /// only the Huber and the squared loss support weights.
    /// </summary>
    private protected Tensor<T> WeightedLoss(
        ILossFunction<T> loss, Tensor<T> predicted, Tensor<T> target, Tensor<T>? weights, bool sum)
    {
        int count = predicted.Length;
        if (weights is null)
        {
            var mean = loss.ComputeTapeLoss(predicted, target);
            return sum ? Engine.TensorMultiplyScalar(mean, NumOps.FromDouble(count)) : mean;
        }

        var error = Engine.TensorSubtract(predicted, target);
        Tensor<T> rows;
        switch (loss)
        {
            case HuberLoss<T> huber:
                // With c = clamp(e, -delta, delta): c * e - c^2 / 2 is e^2 / 2 inside and delta * (|e| - delta / 2) outside.
                var clipped = Engine.TensorClamp(error, NumOps.Negate(huber.Delta), huber.Delta);
                rows = Engine.TensorSubtract(
                    Engine.TensorMultiply(clipped, error),
                    Engine.TensorMultiplyScalar(Engine.TensorMultiply(clipped, clipped), NumOps.FromDouble(0.5)));
                break;
            case MeanSquaredErrorLoss<T>:
                rows = Engine.TensorMultiply(error, error);
                break;
            default:
                throw new NotSupportedException(
                    $"Prioritized replay weighs the loss of every experience, which {loss.GetType().Name} does not expose. " +
                    "Use HuberLoss or MeanSquaredErrorLoss.");
        }

        var total = Engine.ReduceSum(Engine.TensorMultiply(rows, weights), new[] { 0 }, keepDims: false);
        return sum ? total : Engine.TensorMultiplyScalar(total, NumOps.FromDouble(1.0 / count));
    }

    /// <summary>The absolute errors of a batch, as priorities.</summary>
    private protected List<double> AbsoluteErrors(Vector<T> predicted, Vector<T> target)
        => Engine.Abs(Engine.Subtract(target, predicted)).AsTensor().Cast<double>().ToVector().ToList();

    /// <inheritdoc/>
    internal override void ApplyTrainingOptions(RLTrainingOptions<T> options)
    {
        Guard.NotNull(options);
        _replayNotice = null;
        _batchSizeOverride = Setting(options.BatchSize, _batchSizeOverride, nameof(options.BatchSize));
        _trainFrequencyOverride = Setting(options.TrainFrequency, _trainFrequencyOverride, nameof(options.TrainFrequency));
        _gradientStepsOverride = Setting(options.GradientSteps, _gradientStepsOverride, nameof(options.GradientSteps));
        _warmupStepsOverride = options.WarmupSteps ?? _warmupStepsOverride;
        if (options.WarmupSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.WarmupSteps, "WarmupSteps cannot be negative.");

        if (options.ReplayBuffer is not null && options.UsePrioritizedReplay)
            throw new InvalidOperationException("Set RLTrainingOptions.ReplayBuffer or UsePrioritizedReplay, not both.");
        if (options.PrioritizedReplayConfig is not null && !options.UsePrioritizedReplay)
            throw new InvalidOperationException("RLTrainingOptions.PrioritizedReplayConfig needs UsePrioritizedReplay = true.");
        if (options.ReplayBuffer is not null)
        {
            _replay = options.ReplayBuffer;
        }
        else if (options.UsePrioritizedReplay)
        {
            var priority = options.PrioritizedReplayConfig ?? new PrioritizedReplayConfig<T>();
            _priorityBeta = NumOps.ToDouble(priority.InitialBeta);
            _priorityBetaFinal = NumOps.ToDouble(priority.FinalBeta);
            _priorityBetaSteps = Positive(priority.BetaAnnealingSteps, nameof(priority.BetaAnnealingSteps));
            _priorityEpsilon = NumOps.ToDouble(priority.PriorityEpsilon);
            double alpha = NumOps.ToDouble(priority.Alpha);
            if (_replay is PrioritizedReplayBuffer<T> current)
            {
                current.SetAlpha(alpha);
            }
            else
            {
                var replacement = new PrioritizedReplayBuffer<T>(_replay.Capacity, _offPolicyOptions.Seed, alpha);
                if (_replay is IReplayBufferState<T, Vector<T>, Vector<T>> previous)
                    replacement.Restore(previous.Entries, previous.Cursor, maximum: null);
                else if (_replay.Count != 0)
                    throw new InvalidOperationException("Cannot switch a nonempty custom replay buffer to prioritized replay without access to its entries.");
                _replay = replacement;
            }
        }

        if (options.TargetNetworkConfig is { } target)
        {
            double tau = target.UseSoftUpdate ? NumOps.ToDouble(target.Tau) : 1.0;
            if (!(tau > 0.0 && tau <= 1.0))
                throw new ArgumentOutOfRangeException(nameof(options), tau, "TargetNetworkConfig.Tau must be above 0 and at most 1.");
            _targetTau = tau;
            ApplyTargetUpdateFrequency(target.UseSoftUpdate ? 1 : Positive(target.UpdateFrequency, nameof(target.UpdateFrequency)));
        }

        ApplyExplorationSchedule(options.ExplorationSchedule);
    }

    /// <summary>Sets how often the target networks follow.</summary>
    private protected abstract void ApplyTargetUpdateFrequency(int frequency);

    /// <summary>Takes over an exploration schedule; an agent without epsilon-greedy exploration rejects it.</summary>
    private protected virtual void ApplyExplorationSchedule(ExplorationScheduleConfig<T>? schedule)
        => RejectTrainingOption(schedule is not null, nameof(RLTrainingOptions<T>.ExplorationSchedule));

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["Steps"] = NumOps.FromDouble(_environmentSteps);
        metrics["Updates"] = NumOps.FromDouble(_updates);
        metrics["ReplayBufferSize"] = NumOps.FromDouble(_replay.Count);
        return metrics;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new() { FeatureCount = _offPolicyOptions.StateSize };

    /// <summary>A multilayer perceptron with ReLU hidden layers.</summary>
    private protected NeuralNetwork<T> CreateMlp(
        int inputSize, IEnumerable<int> hiddenSizes, int outputSize, IActivationFunction<T> outputActivation,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
        => CreateNetwork(inputSize, outputSize, MlpLayers(hiddenSizes, outputSize, outputActivation), optimizer);

    /// <summary>The layers of a multilayer perceptron with ReLU hidden layers and PyTorch's default initial weights.</summary>
    private protected List<ILayer<T>> MlpLayers(IEnumerable<int> hiddenSizes, int outputSize, IActivationFunction<T> outputActivation)
        => hiddenSizes
            .Select(width => (ILayer<T>)new DenseLayer<T>(
                width, (IActivationFunction<T>)new ReLUActivation<T>(), new TorchDefaultInitializationStrategy<T>(Random)))
            .Append(new DenseLayer<T>(outputSize, outputActivation, new TorchDefaultInitializationStrategy<T>(Random)))
            .ToList();

    /// <summary>
    /// Several chains of layers that one optimizer trains together on one loss, seeded from the agent's seed.
    /// </summary>
    private protected NetworkGroup<T> CreateGroup(
        IReadOnlyList<(int InputSize, IReadOnlyList<ILayer<T>> Layers)> parts, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        double maxTensorGradientNorm = 0.0)
    {
        var group = new NetworkGroup<T>(parts, NextNetworkInitializationSeed(), optimizer, maxTensorGradientNorm);
        _optimizerOf[group] = optimizer;
        return group;
    }

    /// <summary>A network of <paramref name="layers"/>, seeded from the agent's seed.</summary>
    private protected NeuralNetwork<T> CreateNetwork(
        int inputSize, int outputSize, List<ILayer<T>> layers, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        return CreateNetwork(
            new NeuralNetworkArchitecture<T>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Medium,
                inputSize: inputSize,
                outputSize: outputSize,
                layers: layers)
            {
                RandomSeed = NextNetworkInitializationSeed(),
            },
            optimizer);
    }

    /// <summary>A network of <paramref name="architecture"/> that <paramref name="optimizer"/> trains.</summary>
    private protected NeuralNetwork<T> CreateNetwork(
        NeuralNetworkArchitecture<T> architecture, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        // A network clips gradients to a norm of 1 unless told otherwise; here only the optimizer's own bound applies.
        var network = new NeuralNetwork<T>(
            architecture, optimizer: optimizer, lossFunction: LossFunction,
            options: new NeuralNetworks.Options.NeuralNetworkDefaultOptions { MaxGradNorm = 0.0 });
        _optimizerOf[network] = optimizer;
        return network;
    }

    private static OffPolicyAgentOptions<T> Checked(OffPolicyAgentOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        Positive(options.StateSize, nameof(options.StateSize));
        Positive(options.ActionSize, nameof(options.ActionSize));
        Positive(options.BatchSize, nameof(options.BatchSize));
        Positive(options.ReplayBufferSize, nameof(options.ReplayBufferSize));
        Positive(options.TrainFrequency, nameof(options.TrainFrequency));
        Positive(options.GradientSteps, nameof(options.GradientSteps));
        Positive(options.PriorityBetaSteps, nameof(options.PriorityBetaSteps));
        if (options.WarmupSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.WarmupSteps, "WarmupSteps cannot be negative.");
        double tau = MathHelper.GetNumericOperations<T>().ToDouble(options.TargetUpdateTau);
        if (!(tau > 0.0 && tau <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(options), tau, "TargetUpdateTau must be above 0 and at most 1.");
        return options;
    }

    private static int Setting(int? value, int current, string name) => value is { } set ? Positive(set, name) : current;

    private protected static void Expect(Vector<T> vector, int length, string name)
    {
        if (vector is null) throw new ArgumentNullException(name);
        if (vector.Length != length) throw new ArgumentException($"{length} values are needed, not {vector.Length}.", name);
    }

    private protected static int Positive(int value, string name)
        => value > 0 ? value : throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
}

/// <summary>A batch drawn from a replay buffer, laid out for the networks.</summary>
internal sealed class ReplaySample<T>
{
    internal ReplaySample(
        IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries, Vector<T>? weights, int stateSize, int actionSize, T gamma)
    {
        Entries = entries;
        Weights = weights;
        foreach (var entry in entries)
            if (entry.State.Length != stateSize || entry.NextState.Length != stateSize || entry.Action.Length != actionSize)
                throw new InvalidOperationException(
                    $"A stored experience has a state of {entry.State.Length}, a next state of {entry.NextState.Length} and an " +
                    $"action of {entry.Action.Length} values; {stateSize}, {stateSize} and {actionSize} were expected.");

        States = RLTensorOps.Batch(entries.Select(entry => entry.State), stateSize);
        Actions = RLTensorOps.Batch(entries.Select(entry => entry.Action), actionSize);
        NextStates = RLTensorOps.Batch(entries.Select(entry => entry.NextState), stateSize);
        Rewards = Vector<T>.FromEnumerable(entries.Select(entry => entry.Reward));
        var powers = RLTensorOps.DiscountPowers(gamma, entries.Max(entry => entry.Steps) + 1).ToArray();
        T zero = MathHelper.GetNumericOperations<T>().Zero;
        Discounts = Vector<T>.FromEnumerable(entries.Select(entry => entry.Done ? zero : powers[entry.Steps]));
    }

    internal IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> Entries { get; }

    /// <summary>The buffer slot of every experience, when the buffer tells.</summary>
    internal IReadOnlyList<int>? Slots { get; init; }

    /// <summary>Which of the update's batches this is, from 0.</summary>
    internal int Batch { get; init; }

    internal int Count => Entries.Count;

    internal Tensor<T> States { get; }

    internal Tensor<T> Actions { get; }

    internal Tensor<T> NextStates { get; }

    internal Vector<T> Rewards { get; }

    /// <summary>What the value of the next state is multiplied by: gamma^n, or 0 after a terminal transition.</summary>
    internal Vector<T> Discounts { get; }

    /// <summary>The importance weights of a prioritized batch, or null.</summary>
    internal Vector<T>? Weights { get; }

    /// <summary>The new priority of every entry before the constant is added; set by the agent when it can.</summary>
    internal List<double>? Priorities { get; set; }

    /// <summary>The index of the taken action, for one-hot actions.</summary>
    internal IReadOnlyList<int> TakenActions => Entries.Select(entry => RLTensorOps.ArgMax(entry.Action)).ToList();

    /// <summary>The bootstrapped targets r + discount * <paramref name="nextValues"/>.</summary>
    internal Vector<T> Targets(Vector<T> nextValues)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Add(Rewards, engine.Multiply(Discounts, nextValues));
    }
}
