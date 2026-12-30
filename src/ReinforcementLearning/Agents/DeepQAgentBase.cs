using AiDotNet.Attributes;
using AiDotNet.Configuration;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// The base of the deep Q-learning agents: an online and a target network, epsilon-greedy actions, and the temporal
/// difference update of Mnih et al. (2015). A derived agent supplies its network and may change the target or the loss.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class DeepQAgentBase<T> : OffPolicyAgentBase<T>, IActionValueProvider<T>, IGradientComputable<T, Vector<T>, Vector<T>>
{
    private const string OnlineNetworkId = "deep-q/online-network";
    // Preserve the ID and position previously assigned by the generated buffer registration.
    private const string TargetNetworkId = "AiDotNet.ReinforcementLearning.Agents.DeepQAgentBase<T>::_targetNetwork";

    private readonly DeepQOptions<T> _qOptions;

    [ParameterAlias(OnlineNetworkId)]
    private readonly NeuralNetwork<T> _onlineNetwork;
    [ParameterAlias(TargetNetworkId)]
    private readonly NeuralNetwork<T> _targetNetwork;

    private int _targetUpdateFrequency;
    private double _epsilonStart;
    private double _epsilonEnd;
    private int _epsilonDecaySteps;
    private double _epsilonDecay; // The factor per step, or 0 for a schedule.
    private int _epsilonDecayType;

    private protected DeepQAgentBase(DeepQOptions<T> options, Func<DeepQAgentBase<T>, NeuralNetwork<T>> createNetwork)
        : base(options, Checked(options).LearningRate, options.LossFunction)
    {
        _qOptions = options;
        _targetUpdateFrequency = Positive(options.TargetUpdateFrequency, nameof(options.TargetUpdateFrequency));
        SetExploration(options.EpsilonStart, options.EpsilonEnd, options.EpsilonDecaySteps, options.EpsilonDecayType);
        _epsilonDecay = options.EpsilonDecay ?? 0.0;
        if (options.EpsilonDecay is double factor && !(factor > 0.0 && factor <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(options), factor, "EpsilonDecay must be above 0 and at most 1.");

        _onlineNetwork = createNetwork(this);
        _targetNetwork = createNetwork(this);
        CopyNetworkWeights(_onlineNetwork, _targetNetwork);
        Networks.Add(_onlineNetwork);
        Networks.Add(_targetNetwork);
        SaveOptimizerOf(_onlineNetwork);
    }

    private protected NeuralNetwork<T> OnlineNetwork => _onlineNetwork;

    private protected NeuralNetwork<T> TargetNetwork => _targetNetwork;

    private protected override int? SupervisedActionCount => _qOptions.ActionSize;

    /// <summary>Whether the online network picks the next action the target network values (van Hasselt et al., 2016).</summary>
    private protected virtual bool UsesDoubleQ => false;

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        // The agent saves both networks in its parameter vector. A target is a buffer, so the
        // optimizer sees only the online network and declared state never saves a second copy.
        RegisterParameterComponent(TargetNetworkId, _targetNetwork, AiDotNet.Models.Parameters.ParameterSlotRole.Buffer);
        RegisterParameterComponent(OnlineNetworkId, _onlineNetwork);
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        if (!RestoringSavedState && !ApplyingGradients) CopyNetworkWeights(_onlineNetwork, _targetNetwork);
    }

    /// <summary>
    /// The optimizer of the DQN authors' code: centered RMSProp with decay 0.95 for both running averages, and the
    /// constant 0.01 under the square root.
    /// </summary>
    private protected virtual IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        var options = new RootMeanSquarePropagationOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = NumOps.ToDouble(LearningRate),
            UseAdaptiveLearningRate = false,
            InitialMomentum = 0.0,
            UseAdaptiveMomentum = false,
            Decay = 0.95,
            Epsilon = 0.01,
            Centered = true,
            EpsilonInsideRoot = true,
            EnableGradientClipping = _qOptions.MaxGradientNorm > 0.0,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
        };
        if (_qOptions.MaxGradientNorm > 0.0) options.MaxGradientNorm = _qOptions.MaxGradientNorm;
        return new RootMeanSquarePropagationOptimizer<T, Tensor<T>, Tensor<T>>(null, options);
    }

    /// <summary>The optimizer the options ask for, or this agent's paper default.</summary>
    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer(DeepQOptions<T> options)
        => options.OptimizerFactory?.Invoke() ?? CreateDefaultOptimizer();

    /// <summary>The probability of a random action at the moment.</summary>
    internal double Epsilon
    {
        get
        {
            long steps = Math.Max(0, EnvironmentSteps - WarmupSteps);
            if (_epsilonDecay > 0.0) return Math.Max(_epsilonEnd, _epsilonStart * Math.Pow(_epsilonDecay, steps));

            double progress = Math.Min(1.0, steps / (double)_epsilonDecaySteps);
            return (ExplorationDecayType)_epsilonDecayType switch
            {
                ExplorationDecayType.Exponential => _epsilonStart * Math.Pow(_epsilonEnd / _epsilonStart, progress),
                ExplorationDecayType.Cosine => _epsilonEnd + 0.5 * (_epsilonStart - _epsilonEnd) * (1.0 + Math.Cos(Math.PI * progress)),
                _ => _epsilonStart + (_epsilonEnd - _epsilonStart) * progress,
            };
        }
    }

    /// <summary>The probability of a random action during training; an agent that explores otherwise returns 0.</summary>
    private protected virtual double RandomActionProbability => Epsilon;

    /// <inheritdoc/>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        RequireStateLength(state);
        int actions = _qOptions.ActionSize;
        if (DrawsWarmupAction(training) || (training && Random.NextDouble() < RandomActionProbability))
            return RLTensorOps.OneHot<T>(actions, Random.Next(actions));

        var values = training ? TrainingActionValues(state) : ActionValues(state);
        return RLTensorOps.OneHot<T>(actions, RLTensorOps.ArgMax(values));
    }

    /// <summary>The value of every action in <paramref name="state"/>.</summary>
    private protected Vector<T> ActionValues(Vector<T> state)
        => QValues(_onlineNetwork.Predict(StateRow(state))).ToVector();

    /// <summary><paramref name="state"/> as a batch of one.</summary>
    /// <remarks>The network's layers size themselves on their first input, so a state of another length would fix them at
    /// that length instead of failing.</remarks>
    private protected Tensor<T> StateRow(Vector<T> state)
    {
        RequireStateLength(state);
        return Tensor<T>.FromVector(state, [1, state.Length]);
    }

    private void RequireStateLength(Vector<T> state)
    {
        Guard.NotNull(state);
        if (state.Length != _qOptions.StateSize)
            throw new ArgumentException($"The state has {state.Length} values but the agent was built for {_qOptions.StateSize}.", nameof(state));
    }

    /// <summary>The action values used to act during training.</summary>
    private protected virtual Vector<T> TrainingActionValues(Vector<T> state) => ActionValues(state);

    /// <summary>Turns a batch of network outputs into one value per action.</summary>
    private protected virtual Tensor<T> QValues(Tensor<T> output) => output;

    Vector<T> IActionValueProvider<T>.GetActionValues(Vector<T> state) => ActionValues(state);

    /// <summary>The action after every transition of the batch: the target network's best, or with double Q the online one's.</summary>
    [AiDotNet.Attributes.ScalarKernel("Per-row argmax scan over action Q-values with strict NaN-safe greater-than semantics.")]
    private protected List<int> NextActions(Tensor<T> onlineValues, int count)
    {
        int actions = _qOptions.ActionSize;
        var span = onlineValues.AsSpan();
        var result = new List<int>(count);
        for (int row = 0; row < count; row++)
        {
            int offset = row * actions;
            int best = 0;
            T bestVal = span[offset];
            for (int a = 1; a < actions; a++)
            {
                T val = span[offset + a];
                if (NumOps.GreaterThan(val, bestVal))
                {
                    bestVal = val;
                    best = a;
                }
            }
            result.Add(best);
        }
        return result;
    }

    /// <inheritdoc/>
    private protected override T Update(ReplaySample<T> sample)
    {
        int count = sample.Count, actions = _qOptions.ActionSize;
        var nextValues = QValues(Evaluate(TargetNetwork, sample.NextStates));
        var chosen = NextActions(UsesDoubleQ ? QValues(Evaluate(_onlineNetwork, sample.NextStates)) : nextValues, count);
        var targets = sample.Targets(RLTensorOps.PickPerRow(nextValues, count, actions, chosen));
        var taken = sample.TakenActions;
        if (sample.Weights is not null)
            sample.Priorities = AbsoluteErrors(
                RLTensorOps.PickPerRow(_onlineNetwork.Predict(sample.States), count, actions, taken), targets);

        // One tensor of per-step data, so that a compiled step can bind it: taken-action mask, target, weight.
        bool weighted = sample.Weights is not null;
        int packedCols = actions + (weighted ? 2 : 1);
        var packed = new Tensor<T>([count, packedCols]);
        var packedSpan = packed.AsWritableSpan();
        var targetSpan = targets.AsSpan();
        var weightSpan = weighted ? sample.Weights!.AsSpan() : default;
        for (int row = 0; row < count; row++)
        {
            int baseIdx = row * packedCols;
            packedSpan[baseIdx + taken[row]] = NumOps.One;
            packedSpan[baseIdx + actions] = targetSpan[row];
            if (weighted)
                packedSpan[baseIdx + actions + 1] = weightSpan[row];
        }
        var loss = _qOptions.LossFunction;
        bool sum = _qOptions.SumLossOverBatch;
        return _onlineNetwork.TrainCustomTapeStep(sample.States, packed, _onlineNetwork.ForwardForTraining, (output, data) =>
        {
            var predicted = TakenActionValues(output, Engine.TensorSlice(data, [0, 0], [count, actions]));
            var target = Engine.Reshape(Engine.TensorSlice(data, [0, actions], [count, 1]), [count]);
            var weight = weighted ? Engine.Reshape(Engine.TensorSlice(data, [0, actions + 1], [count, 1]), [count]) : null;
            return WeightedLoss(loss, predicted, target, weight, sum);
        });
    }

    /// <summary>A forward pass whose result is used as data, not trained through.</summary>
    private protected virtual Tensor<T> Evaluate(NeuralNetwork<T> network, Tensor<T> states) => network.Predict(states);

    /// <summary>Evaluates a network in training mode, with its noise on, outside the gradient tape.</summary>
    private protected static Tensor<T> EvaluateWithNoise(NeuralNetwork<T> network, Tensor<T> states)
    {
        bool wasTraining = network.IsTrainingMode;
        network.SetTrainingMode(true);
        try
        {
            using (new NoGradScope<T>())
                return network.ForwardForTraining(states).Clone();
        }
        finally
        {
            network.SetTrainingMode(wasTraining);
        }
    }

    /// <inheritdoc/>
    public override T Train()
    {
        T loss = TrainFromReplay(updateTargetsPerGradient: false);
        // One target check even when this environment step ran zero or several gradients.
        AfterUpdate(EnvironmentSteps);
        return loss;
    }

    private protected override void AfterUpdate(long updates)
    {
        if (SupervisedUpdateRequested || (updates >= WarmupSteps && updates % _targetUpdateFrequency == 0))
            FollowOnline(_onlineNetwork, _targetNetwork);
    }

    private protected override void ApplyTargetUpdateFrequency(int frequency) => _targetUpdateFrequency = frequency;

    private protected override void ApplyExplorationSchedule(ExplorationScheduleConfig<T>? schedule)
    {
        if (schedule is null) return;
        _epsilonDecay = 0.0;
        SetExploration(
            NumOps.ToDouble(schedule.InitialEpsilon), NumOps.ToDouble(schedule.FinalEpsilon),
            schedule.DecaySteps, schedule.DecayType);
    }

    private void SetExploration(double start, double end, int decaySteps, ExplorationDecayType type)
    {
        if (!(start >= 0.0 && start <= 1.0) || !(end >= 0.0 && end <= start))
            throw new ArgumentOutOfRangeException(nameof(start), $"Epsilon must fall within [0, 1]; got {start} to {end}.");
        Positive(decaySteps, nameof(decaySteps));
        if (type == ExplorationDecayType.Exponential && end <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(end), end, "Exponential decay needs a final epsilon above 0.");
        (_epsilonStart, _epsilonEnd, _epsilonDecaySteps, _epsilonDecayType) = (start, end, decaySteps, (int)type);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["Epsilon"] = NumOps.FromDouble(RandomActionProbability);
        return metrics;
    }

    /// <summary>
    /// The gradients of a loss between the network's output for <paramref name="input"/> and <paramref name="target"/>, in
    /// the layout of <c>GetParameters()</c>; those of the target network are zero.
    /// </summary>
    public virtual Vector<T> ComputeGradients(Vector<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
        => ComputeAgentGradients(_onlineNetwork, input, target, lossFunction);

    private static DeepQOptions<T> Checked(DeepQOptions<T> options)
        => options ?? throw new ArgumentNullException(nameof(options));
}
