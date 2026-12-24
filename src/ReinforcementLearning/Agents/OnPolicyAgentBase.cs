using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using AiDotNet.ReinforcementLearning.Training;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// The base of the agents that learn from the actions of their current policy. It collects experience, computes
/// advantages and returns when an update is due, and trains a policy and a value network on them; a derived agent
/// supplies the policy's objective.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class OnPolicyAgentBase<T> : DeepReinforcementLearningAgentBase<T>
{
    private const string PolicyId = "on-policy/policy";
    private const string ValueId = "on-policy/value";

    private readonly OnPolicyAgentOptions<T> _options;

    [ParameterAlias(PolicyId)]
    private readonly NeuralNetwork<T> _policyNetwork;
    [ParameterAlias(ValueId)]
    private readonly NeuralNetwork<T>? _valueNetwork;

    [ExternalState]
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    [ExternalState]
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _valueOptimizer;

    [ExternalState]
    private readonly UniformReplayBuffer<T, Vector<T>, Vector<T>> _rollout = new(int.MaxValue);
    private long _updates;

    private protected OnPolicyAgentBase(OnPolicyAgentOptions<T> options, bool hasValueNetwork = true)
        : base(new ReinforcementLearningOptions<T>
        {
            LearningRate = Checked(options).PolicyLearningRate,
            DiscountFactor = options.DiscountFactor,
            LossFunction = options.ValueLossFunction,
            Seed = options.Seed,
        })
    {
        _options = options;
        _policyNetwork = CreateNetwork(options.PolicyHiddenLayers, PolicyHead(), PolicyWidth);
        Networks.Add(_policyNetwork);
        if (hasValueNetwork)
        {
            _valueNetwork = CreateNetwork(options.ValueHiddenLayers, [Dense(1, new IdentityActivation<T>(), 1.0)], 1);
            Networks.Add(_valueNetwork);
        }

        double policyRate = NumOps.ToDouble(options.PolicyLearningRate);
        _optimizer = NewOptimizer(policyRate);
        if (hasValueNetwork && options.ValueLearningRate is double valueRate) _valueOptimizer = NewOptimizer(valueRate);
    }

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <inheritdoc/>
    public override int FeatureCount => _options.StateSize;

    /// <summary>The network that turns a state into action preferences, or into means and log standard deviations.</summary>
    private protected NeuralNetwork<T> PolicyNetwork => _policyNetwork;

    /// <summary>The network that estimates a state's value; null for an agent without one.</summary>
    private protected NeuralNetwork<T>? ValueNetwork => _valueNetwork;

    /// <summary>The optimizer of the common step, or of the policy alone.</summary>
    internal IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> Optimizer => _optimizer;

    /// <summary>The value network's own optimizer, when it has a learning rate of its own.</summary>
    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? ValueOptimizer => _valueOptimizer;

    /// <inheritdoc/>
    internal override long? WeightUpdates => _updates;

    /// <inheritdoc/>
    internal override LearningSchedule Learning => new(LearningUnit.Rollout, _options.StepsPerUpdate);

    /// <inheritdoc/>
    internal override int CollectedSteps => _rollout.Count;

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(PolicyId, _policyNetwork);
        if (_valueNetwork is not null) RegisterParameterComponent(ValueId, _valueNetwork);
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        ReplayBufferPersistence.Declare(state, "OnPolicyAgentBase.rollout", () => _rollout);
        state.DeclareChild("OnPolicyAgentBase.optimizer", () => _optimizer);
        if (_valueOptimizer is not null) state.DeclareChild("OnPolicyAgentBase.valueOptimizer", () => _valueOptimizer);
    }

    // Version 1 had other networks and saved no optimizer state.
    private protected override int SavedLayoutVersion => 2;

    /// <summary>Adam's epsilon; 1e-5 in OpenAI Baselines and Stable-Baselines3.</summary>
    private protected virtual double AdamEpsilon => 1e-5;

    /// <summary>
    /// The optimizer an agent uses when the options name none. <paramref name="schedule"/> is null for a constant rate.
    /// </summary>
    private protected virtual IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer(
        double learningRate, ILearningRateScheduler? schedule)
        => new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = learningRate,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = AdamEpsilon,
            UseAdaptiveLearningRate = false,
            LearningRateScheduler = schedule,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            EnableGradientClipping = _options.MaxGradNorm > 0.0,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
            MaxGradientNorm = _options.MaxGradNorm > 0.0 ? _options.MaxGradNorm : 1.0,
        });

    /// <summary>The RMSProp of the A3C paper: a decay of 0.99, not centered.</summary>
    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> RmsProp(double learningRate, ILearningRateScheduler? schedule)
        => new RootMeanSquarePropagationOptimizer<T, Tensor<T>, Tensor<T>>(null, new RootMeanSquarePropagationOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = learningRate,
            Decay = 0.99,
            Epsilon = 1e-5,
            UseAdaptiveLearningRate = false,
            LearningRateScheduler = schedule,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            EnableGradientClipping = _options.MaxGradNorm > 0.0,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
            MaxGradientNorm = _options.MaxGradNorm > 0.0 ? _options.MaxGradNorm : 1.0,
        });

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> NewOptimizer(double learningRate)
        => _options.OptimizerFactory is { } factory
            ? factory() ?? throw new InvalidOperationException("OptimizerFactory returned null.")
            : CreateOptimizer(
                learningRate,
                _options.LearningRateDecaySteps > 0
                    ? new PolynomialLRScheduler(learningRate, _options.LearningRateDecaySteps)
                    : null);

    private List<ILayer<T>> PolicyHead()
    {
        bool stateDependent = _options.IsContinuous && _options.StateDependentStandardDeviation;
        var head = new List<ILayer<T>>
        {
            Dense(stateDependent ? 2 * _options.ActionSize : _options.ActionSize, new IdentityActivation<T>(), 0.01),
        };
        if (_options.IsContinuous && !stateDependent) head.Add(new LogStdHeadLayer<T>(_options.ActionSize));
        return head;
    }

    private DenseLayer<T> Dense(int width, IActivationFunction<T> activation, double gain)
        => new(width, activation, _options.OrthogonalInitialization
            ? new OrthogonalInitializationStrategy<T>(gain, Random)
            : new TorchDefaultInitializationStrategy<T>(Random));

    private NeuralNetwork<T> CreateNetwork(IEnumerable<int> hidden, List<ILayer<T>> head, int outputs)
    {
        var layers = hidden.Select(width => (ILayer<T>)Dense(width, _options.HiddenActivation, Math.Sqrt(2.0))).Concat(head).ToList();
        var architecture = new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Medium,
            inputSize: _options.StateSize,
            outputSize: outputs,
            layers: layers)
        {
            RandomSeed = NextNetworkInitializationSeed(),
        };

        // The network's own gradient clip is off: the optimizer's bound covers both networks together.
        var network = new NeuralNetwork<T>(
            architecture, lossFunction: _options.ValueLossFunction,
            options: new NeuralNetworks.Options.NeuralNetworkDefaultOptions { MaxGradNorm = 0.0 });

        // Draws the weights now, so that they depend on the seed alone and are there before the first update.
        network.Predict(new Tensor<T>([1, _options.StateSize]));
        return network;
    }

    /// <summary>
    /// A random action of the policy during training and its most likely one otherwise: one-hot for discrete actions, a
    /// vector for continuous ones.
    /// </summary>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        var output = _policyNetwork.Predict(Tensor<T>.FromVector(state, [1, state.Length])).ToVector();
        if (_options.IsContinuous) return RLTensorOps.GaussianHeadAction(output, _options.ActionSize, training, Random);

        int chosen = training
            ? RLTensorOps.SampleFromCdf(RLTensorOps.StableSoftmax(output), Random.NextDouble(), output.Length - 1, strict: true)
            : RLTensorOps.ArgMax(output);
        return RLTensorOps.OneHot<T>(_options.ActionSize, chosen);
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
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (action is null) throw new ArgumentNullException(nameof(action));
        if (nextState is null) throw new ArgumentNullException(nameof(nextState));
        if (state.Length != _options.StateSize || nextState.Length != _options.StateSize || action.Length != _options.ActionSize)
            throw new ArgumentException(
                $"Expected states of {_options.StateSize} and an action of {_options.ActionSize} values, got {state.Length}, " +
                $"{nextState.Length} and {action.Length}.", nameof(state));

        // Copies: an environment may overwrite the vectors it hands out.
        _rollout.Add(new Experience<T, Vector<T>, Vector<T>>(state.Clone(), action.Clone(), reward, nextState.Clone(), terminated)
        {
            Truncated = truncated && !terminated,
        });
    }

    /// <summary>
    /// Updates the networks once enough steps are collected and returns the mean loss; returns zero until then. The
    /// collected steps are used once and then dropped.
    /// </summary>
    public override T Train()
    {
        var steps = _rollout.Entries;
        if (steps.Count == 0) return NumOps.Zero;
        var last = steps[steps.Count - 1];
        if (!SupervisedUpdateRequested && !Learning.IsDue(steps.Count, last.Done || last.Truncated)) return NumOps.Zero;
        return LearnFromCollected();
    }

    /// <summary>Makes an update from the collected steps and starts a new rollout.</summary>
    private protected T LearnFromCollected()
    {
        T loss = Learn(Prepare());
        _rollout.Clear();
        TrainingSteps++;
        LossHistory.Add(loss);
        return loss;
    }

    /// <summary>
    /// Lays out the collected steps with their advantages and returns. The weights have not changed since the steps were
    /// taken, so values and log-probabilities computed now are those of that moment.
    /// </summary>
    internal PolicyRollout<T> Prepare()
    {
        var steps = _rollout.Entries;
        int count = steps.Count;
        var states = RLTensorOps.Batch(steps.Select(step => step.State), _options.StateSize);
        var actions = RLTensorOps.Batch(
            steps.Select(step => _options.IsContinuous
                ? step.Action
                : RLTensorOps.OneHot<T>(_options.ActionSize, RLTensorOps.ArgMax(step.Action))),
            _options.ActionSize);
        var rewards = Vector<T>.FromEnumerable(steps.Select(step => step.Reward));

        // The advantage chain ends with every episode and with the rollout; only a terminal state is worth nothing.
        var cuts = steps.Select((step, i) => step.Done || step.Truncated || i == count - 1).ToArray();
        var values = new Vector<T>(count);
        var nextValues = new Vector<T>(count);
        if (_valueNetwork is not null)
        {
            var nextStates = RLTensorOps.Batch(steps.Select(step => step.NextState), _options.StateSize);
            values = RLTensorOps.FirstColumn(_valueNetwork.Predict(states), count);
            nextValues = Engine.Multiply(
                RLTensorOps.FirstColumn(_valueNetwork.Predict(nextStates), count),
                Vector<T>.FromEnumerable(steps.Select(step => step.Done ? NumOps.Zero : NumOps.One)));
        }

        var (advantages, returns) = RLTensorOps.Gae(rewards, values, nextValues, cuts, DiscountFactor, _options.GaeLambda);
        var logProbabilities = LogProbabilityAndEntropy(_policyNetwork.Predict(states), actions, count).LogProbability.ToVector();
        return new PolicyRollout<T>(states, actions, advantages, returns, logProbabilities, values, cuts.Count(cut => cut));
    }

    /// <summary>Makes every update the rollout is worth; the default is one on all of it.</summary>
    private protected virtual T Learn(PolicyRollout<T> rollout) => Step(rollout, Enumerable.Range(0, rollout.Count).ToList());

    /// <summary>One optimizer step on the given rows of a rollout; returns policy, entropy and value loss together.</summary>
    private protected T Step(PolicyRollout<T> rollout, IReadOnlyList<int> rows)
    {
        int count = rows.Count;
        var advantages = Pick(rollout.Advantages, rows);
        if (_options.NormalizeAdvantages && count > 1)
            advantages = Vector<T>.FromEnumerable(RLTensorOps.NormalizeAdvantages(advantages.ToList()));
        advantages = WeightAdvantages(advantages, rollout);

        // Everything that changes per step travels with the targets, so a compiled step reads it anew every time.
        var data = Engine.Concat(
            new List<Tensor<T>>
            {
                RLTensorOps.StackRows(rows.Select(row => rollout.ActionRows[row]).ToList()),
                Column(advantages), Column(Pick(rollout.Returns, rows)),
                Column(Pick(rollout.LogProbabilities, rows)), Column(Pick(rollout.Values, rows)),
            },
            1);
        var states = RLTensorOps.StackRows(rows.Select(row => rollout.StateRows[row]).ToList());
        T loss = Apply(states, data, count);
        _updates++;
        return loss;
    }

    /// <summary>The advantages as the policy's objective sees them; unchanged unless an agent weights its episodes.</summary>
    private protected virtual Vector<T> WeightAdvantages(Vector<T> advantages, PolicyRollout<T> rollout) => advantages;

    /// <summary>Changes the weights by one step on the prepared batch.</summary>
    private protected virtual T Apply(Tensor<T> states, Tensor<T> data, int count)
    {
        if (_valueNetwork is null)
            return _policyNetwork.TrainCustomTapeStep(
                states, data, _policyNetwork.ForwardForTraining, (output, batch) => PolicyLoss(output, batch, count), _optimizer);

        if (_valueOptimizer is null)
            return _policyNetwork.TrainCustomTapeStep(
                states, data, ForwardBoth, (outputs, batch) => JointLoss(outputs, batch, count), _optimizer, JointParameters);

        T policyLoss = _policyNetwork.TrainCustomTapeStep(
            states, data, _policyNetwork.ForwardForTraining, (output, batch) => PolicyLoss(output, batch, count), _optimizer);
        T valueLoss = _valueNetwork.TrainCustomTapeStep(
            states, data, _valueNetwork.ForwardForTraining, (output, batch) => ValueLoss(output, batch, count), _valueOptimizer);
        return NumOps.Add(policyLoss, valueLoss);
    }

    /// <summary>One optimizer step on gradients that were computed elsewhere.</summary>
    private protected void StepShared(IReadOnlyList<Tensor<T>> parameters, Dictionary<Tensor<T>, Tensor<T>> gradients, T loss)
    {
        if (_valueOptimizer is null)
        {
            _optimizer.Step(new TapeStepContext<T>(parameters, gradients, loss));
        }
        else
        {
            int policy = _policyNetwork.CollectModelTrainableTensors().Count;
            _optimizer.Step(new TapeStepContext<T>(parameters.Take(policy).ToList(), gradients, loss));
            _valueOptimizer.Step(new TapeStepContext<T>(parameters.Skip(policy).ToList(), gradients, loss));
        }

        _updates++;
    }

    /// <summary>The policy's output with the value beside it.</summary>
    private protected Tensor<T> ForwardBoth(Tensor<T> states)
        => _valueNetwork is null
            ? _policyNetwork.ForwardForTraining(states)
            : Engine.TensorConcatenate([_policyNetwork.ForwardForTraining(states), _valueNetwork.ForwardForTraining(states)], 1);

    /// <summary>The loss of both networks on the output of <see cref="ForwardBoth"/>.</summary>
    private protected Tensor<T> JointLoss(Tensor<T> outputs, Tensor<T> batch, int count)
    {
        int policyWidth = PolicyWidth;
        var policyLoss = PolicyLoss(Engine.TensorSlice(outputs, [0, 0], [count, policyWidth]), batch, count);
        return _valueNetwork is null
            ? policyLoss
            : Engine.TensorAdd(policyLoss, ValueLoss(Engine.TensorSlice(outputs, [0, policyWidth], [count, 1]), batch, count));
    }

    /// <summary>The trained tensors of both networks, the policy's first.</summary>
    private protected IReadOnlyList<Tensor<T>> JointParameters()
        => _valueNetwork is null
            ? _policyNetwork.CollectModelTrainableTensors()
            : _policyNetwork.CollectModelTrainableTensors().Concat(_valueNetwork.CollectModelTrainableTensors()).ToList();

    private int PolicyWidth => _options.IsContinuous ? 2 * _options.ActionSize : _options.ActionSize;

    /// <summary>The policy's objective as a loss, from the new log-probabilities and the batch's columns.</summary>
    private protected virtual Tensor<T> PolicyObjective(
        Tensor<T> logProbabilities, Tensor<T> advantages, Tensor<T> oldLogProbabilities)
        => Engine.TensorNegate(Engine.ReduceMean(Engine.TensorMultiply(logProbabilities, advantages), [0], keepDims: false));

    /// <summary>The loss of the value network, before its coefficient.</summary>
    private protected virtual Tensor<T> ValueObjective(Tensor<T> values, Tensor<T> returns, Tensor<T> oldValues)
        => _options.ValueLossFunction.ComputeTapeLoss(values, returns);

    private Tensor<T> PolicyLoss(Tensor<T> output, Tensor<T> batch, int count)
    {
        int size = _options.ActionSize;
        var (logProbabilities, entropy) = LogProbabilityAndEntropy(
            output, Engine.TensorSlice(batch, [0, 0], [count, size]), count);
        var loss = PolicyObjective(logProbabilities, BatchColumn(batch, size, count), BatchColumn(batch, size + 2, count));
        return NumOps.Equals(_options.EntropyCoefficient, NumOps.Zero)
            ? loss
            : Engine.TensorSubtract(loss, Engine.TensorMultiplyScalar(
                Engine.ReduceMean(entropy, [0], keepDims: false), _options.EntropyCoefficient));
    }

    private Tensor<T> ValueLoss(Tensor<T> output, Tensor<T> batch, int count)
    {
        int size = _options.ActionSize;
        return Engine.TensorMultiplyScalar(
            ValueObjective(
                Engine.Reshape(output, [count]), BatchColumn(batch, size + 1, count), BatchColumn(batch, size + 3, count)),
            NumOps.FromDouble(_options.ValueLossCoefficient));
    }

    /// <summary>The log-probability of every action and the entropy of every row's distribution.</summary>
    private protected (Tensor<T> LogProbability, Tensor<T> Entropy) LogProbabilityAndEntropy(
        Tensor<T> output, Tensor<T> actions, int count)
    {
        int size = _options.ActionSize;
        if (_options.IsContinuous)
        {
            var means = Engine.TensorSlice(output, [0, 0], [count, size]);
            var logStds = Engine.TensorSlice(output, [0, size], [count, size]);
            var scaled = Engine.TensorMultiply(
                Engine.TensorSubtract(actions, means), Engine.TensorExp(Engine.TensorNegate(logStds)));
            var perDimension = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(Engine.TensorMultiply(scaled, scaled), NumOps.FromDouble(0.5)), logStds);
            double logRoot = 0.5 * size * Math.Log(2.0 * Math.PI);
            return (
                Engine.TensorNegate(Engine.TensorAddScalar(
                    Engine.ReduceSum(perDimension, [1], keepDims: false), NumOps.FromDouble(logRoot))),
                Engine.TensorAddScalar(
                    Engine.ReduceSum(logStds, [1], keepDims: false), NumOps.FromDouble(logRoot + 0.5 * size)));
        }

        var logs = Engine.TensorLogSoftmax(Engine.Reshape(output, [count, size]), axis: 1);
        return (
            Engine.ReduceSum(Engine.TensorMultiply(logs, actions), [1], keepDims: false),
            Engine.TensorNegate(Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorExp(logs), logs), [1], keepDims: false)));
    }

    private Tensor<T> BatchColumn(Tensor<T> batch, int column, int count)
        => Engine.Reshape(Engine.TensorSlice(batch, [0, column], [count, 1]), [count]);

    private Tensor<T> Column(Vector<T> values) => Engine.Reshape(values.AsTensor(), [values.Length, 1]);

    private static Vector<T> Pick(Vector<T> values, IReadOnlyList<int> rows)
        => Vector<T>.FromEnumerable(rows.Select(row => values[row]));

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["CollectedSteps"] = NumOps.FromDouble(_rollout.Count);
        metrics["Updates"] = NumOps.FromDouble(_updates);
        return metrics;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new() { FeatureCount = _options.StateSize };

    /// <summary>These agents train on the losses of their own policy, so one gradient does not describe an update.</summary>
    public override void ApplyGradients(Vector<T> gradients, T learningRate)
        => throw new NotSupportedException($"{GetType().Name} trains on its own collected steps. Use Train().");

    private static OnPolicyAgentOptions<T> Checked(OnPolicyAgentOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        Positive(options.StateSize, nameof(options.StateSize));
        Positive(options.ActionSize, nameof(options.ActionSize));
        Positive(options.StepsPerUpdate, nameof(options.StepsPerUpdate));
        if (options.LearningRateDecaySteps < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.LearningRateDecaySteps, "LearningRateDecaySteps cannot be negative.");
        if (!(options.MaxGradNorm >= 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.MaxGradNorm, "MaxGradNorm cannot be negative.");
        double lambda = MathHelper.GetNumericOperations<T>().ToDouble(options.GaeLambda);
        if (!(lambda >= 0.0 && lambda <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(options), lambda, "GaeLambda must lie between 0 and 1.");
        return options;
    }

    private protected static int Positive(int value, string name)
        => value > 0 ? value : throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
}
