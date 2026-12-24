using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Initialization;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.ReinforcementLearning.Agents.IQL;

/// <summary>
/// Implicit Q-Learning (IQL) agent for offline reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// IQL uses expectile regression to learn a value function that focuses on
/// high-return trajectories, enabling effective offline policy learning without
/// explicit conservative penalties like CQL.
/// </para>
/// <para><b>For Beginners:</b>
/// IQL is an offline RL algorithm that learns from fixed datasets.
/// It uses a clever statistical technique (expectile regression) to avoid
/// overestimating values of unseen actions.
///
/// Key features:
/// - **Expectile Regression**: Asymmetric loss that focuses on upper quantiles
/// - **Three Networks**: V(s), Q(s,a), and π(a|s)
/// - **Simpler than CQL**: No conservative penalties or Lagrangian multipliers
/// - **Advantage-Weighted Regression**: Extracts policy from Q and V functions
///
/// Think of expectiles like percentiles - focusing on "typically good" outcomes
/// rather than "best possible" outcomes helps avoid overoptimism.
///
/// Advantages:
/// - Simpler hyperparameter tuning than CQL
/// - Often more stable
/// - Good for offline datasets with diverse quality
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an Implicit Q-Learning agent for offline RL
/// var options = new IQLOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, Expectile = 0.7 };
/// var agent = new IQLAgent&lt;double&gt;(options);
///
/// // Select an action using advantage-weighted regression
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Offline Reinforcement Learning with Implicit Q-Learning",
    "https://arxiv.org/abs/2110.06169",
    Year = 2022,
    Authors = "Kostrikov, I., Nair, A., & Levine, S.")]
public partial class IQLAgent<T> : ContinuousOffPolicyAgentBase<T>
{
    private const string ActorId = "iql/actor";
    private const string ValueId = "iql/value";
    private const string Critic1Id = "iql/critic1";
    private const string Critic2Id = "iql/critic2";
    private const double LogStdMin = -5.0;
    private const double LogStdMax = 2.0;

    private readonly IQLOptions<T> _options;

    [ParameterAlias(ActorId)]
    private readonly NeuralNetwork<T> _actor;
    [ParameterAlias(ValueId)]
    private readonly NeuralNetwork<T> _value;
    [ParameterAlias(Critic1Id)]
    private readonly NeuralNetwork<T> _critic1;
    [ParameterAlias(Critic2Id)]
    private readonly NeuralNetwork<T> _critic2;
    [Buffer]
    private readonly NeuralNetwork<T> _targetCritic1;
    [Buffer]
    private readonly NeuralNetwork<T> _targetCritic2;

    /// <summary>Initializes an agent for four state values and two action dimensions.</summary>
    public IQLAgent() : this(new IQLOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are the paper's.</param>
    public IQLAgent(IQLOptions<T> options)
        : base(options, Checked(options).PolicyLearningRate, options.QLossFunction)
    {
        _options = options;
        _actor = CreateActor();
        _value = CreateMlp(
            options.StateSize, options.ValueHiddenLayers, 1, new IdentityActivation<T>(),
            CreateNetworkOptimizer(options.ValueLearningRate));
        _critic1 = CreateCritic();
        _critic2 = CreateCritic();
        _targetCritic1 = CreateCritic();
        _targetCritic2 = CreateCritic();
        CopyToTargets();
        Networks.AddRange([_actor, _value, _critic1, _critic2, _targetCritic1, _targetCritic2]);
        foreach (var network in new[] { _actor, _value, _critic1, _critic2 }) SaveOptimizerOf(network);
    }

    private static IQLOptions<T> Checked(IQLOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        if (!(options.Expectile > 0.0 && options.Expectile < 1.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.Expectile, "Expectile must lie between 0 and 1.");
        if (!(options.MaxAdvantageWeight > 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.MaxAdvantageWeight, "MaxAdvantageWeight must be positive.");
        if (options.PolicyDecaySteps < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.PolicyDecaySteps, "PolicyDecaySteps cannot be negative.");
        return options;
    }

    // tanh bounds the mean, and the standard deviation is learned but the same for every state.
    private NeuralNetwork<T> CreateActor()
    {
        var layers = _options.PolicyHiddenLayers
            .Select(width => (ILayer<T>)new DenseLayer<T>(
                width, (IActivationFunction<T>)new ReLUActivation<T>(), new TorchDefaultInitializationStrategy<T>(Random)))
            .ToList();
        layers.Add(new DenseLayer<T>(
            _options.ActionSize, (IActivationFunction<T>)new TanhActivation<T>(), new TorchDefaultInitializationStrategy<T>(Random)));
        layers.Add(new LogStdHeadLayer<T>(_options.ActionSize));

        double rate = NumOps.ToDouble(_options.PolicyLearningRate);
        var optimizer = new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = rate,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
            LearningRateScheduler = _options.PolicyDecaySteps > 0
                ? new CosineAnnealingLRScheduler(rate, _options.PolicyDecaySteps)
                : null,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        });
        return CreateNetwork(_options.StateSize, 2 * _options.ActionSize, layers, optimizer);
    }

    private NeuralNetwork<T> CreateCritic() => CreateMlp(
        _options.StateSize + _options.ActionSize, _options.QHiddenLayers, 1, new IdentityActivation<T>(),
        CreateNetworkOptimizer(_options.QLearningRate));

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(ActorId, _actor);
        RegisterParameterComponent(ValueId, _value);
        RegisterParameterComponent(Critic1Id, _critic1);
        RegisterParameterComponent(Critic2Id, _critic2);
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        if (!RestoringSavedState) CopyToTargets();
    }

    private void CopyToTargets()
    {
        CopyNetworkWeights(_critic1, _targetCritic1);
        CopyNetworkWeights(_critic2, _targetCritic2);
    }

    /// <summary>Stores a dataset of transitions; the agent then learns through <see cref="OffPolicyAgentBase{T}.Train()"/>.</summary>
    public void LoadOfflineData(List<(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)> dataset)
    {
        if (dataset is null) throw new ArgumentNullException(nameof(dataset));
        foreach (var (state, action, reward, nextState, done) in dataset)
            StoreExperience(state, action, reward, nextState, done);
    }

    /// <summary>A sample of the Gaussian policy during training and its mean otherwise, clipped to [-1, 1].</summary>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (DrawsWarmupAction(training)) return UniformAction();
        var output = Tensor<T>.FromVector(OutputFor(_actor, state), [1, 2 * _options.ActionSize]);
        var (mean, logStd) = GaussianParameters(output, 1, LogStdMin, LogStdMax);
        var action = training
            ? Engine.TensorAdd(mean, Engine.TensorMultiply(Engine.TensorExp(logStd), StandardNormal(1, _options.ActionSize)))
            : mean;
        return ClipAction(action.ToVector());
    }

    /// <summary>
    /// One update in the order of the authors' code: the value network, the policy weighted by the new values, the
    /// critics, and the target critics.
    /// </summary>
    private protected override T Update(ReplaySample<T> sample)
    {
        int count = sample.Count, size = _options.ActionSize;
        var stateActions = StateActions(sample.States, sample.Actions);
        var actionValues = SmallerValue(_targetCritic1, _targetCritic2, stateActions);

        T above = NumOps.FromDouble(_options.Expectile), below = NumOps.FromDouble(1.0 - _options.Expectile);
        T valueLoss = _value.TrainCustomTapeStep(
            sample.States, Engine.Reshape(actionValues.AsTensor(), [count, 1]), _value.ForwardForTraining, (values, targets) =>
            {
                var gap = Engine.TensorSubtract(targets, values);
                var over = Engine.ReLU(gap);
                var under = Engine.ReLU(Engine.TensorNegate(gap));
                return Engine.ReduceMean(
                    Engine.TensorAdd(
                        Engine.TensorMultiplyScalar(Engine.TensorMultiply(over, over), above),
                        Engine.TensorMultiplyScalar(Engine.TensorMultiply(under, under), below)),
                    [0, 1], keepDims: false);
            });

        // Clamping the exponent rather than the exponential gives the same weight and cannot overflow.
        var advantages = Engine.Subtract(actionValues, RLTensorOps.FirstColumn(_value.Predict(sample.States), count));
        var exponents = Engine.Clamp(
            Engine.Multiply(advantages, _options.Temperature),
            NumOps.FromDouble(-50.0), NumOps.FromDouble(Math.Log(_options.MaxAdvantageWeight)));
        var packed = Engine.Concat(
            new List<Tensor<T>> { sample.Actions, Engine.Reshape(Engine.Exp(exponents).AsTensor(), [count, 1]) }, 1);
        double logNormalizer = 0.5 * size * Math.Log(2.0 * Math.PI);
        T policyLoss = _actor.TrainCustomTapeStep(sample.States, packed, _actor.ForwardForTraining, (output, data) =>
        {
            var (means, logStds) = GaussianParameters(output, count, LogStdMin, LogStdMax);
            var scaled = Engine.TensorMultiply(
                Engine.TensorSubtract(Engine.TensorSlice(data, [0, 0], [count, size]), means),
                Engine.TensorExp(Engine.TensorNegate(logStds)));
            var perDimension = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(Engine.TensorMultiply(scaled, scaled), NumOps.FromDouble(0.5)), logStds);
            var negativeLogProbability = Engine.TensorAddScalar(
                Engine.ReduceSum(perDimension, [1], keepDims: false), NumOps.FromDouble(logNormalizer));
            var weights = Engine.Reshape(Engine.TensorSlice(data, [0, size], [count, 1]), [count]);
            return Engine.ReduceMean(Engine.TensorMultiply(weights, negativeLogProbability), [0], keepDims: false);
        });

        var criticTargets = sample.Targets(RLTensorOps.FirstColumn(_value.Predict(sample.NextStates), count));
        if (sample.Weights is not null)
            sample.Priorities = AbsoluteErrors(RLTensorOps.FirstColumn(_critic1.Predict(stateActions), count), criticTargets);
        T criticLoss = NumOps.Add(
            TrainCritic(_critic1, stateActions, criticTargets, sample.Weights, _options.QLossFunction),
            TrainCritic(_critic2, stateActions, criticTargets, sample.Weights, _options.QLossFunction));
        return NumOps.Add(NumOps.Add(valueLoss, policyLoss), criticLoss);
    }

    private protected override void AfterUpdate(long updates)
    {
        if (TargetsFollow(updates))
        {
            FollowOnline(_critic1, _targetCritic1);
            FollowOnline(_critic2, _targetCritic2);
        }
    }
}
