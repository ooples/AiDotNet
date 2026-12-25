using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.ReinforcementLearning.Agents.SAC;

/// <summary>
/// Soft Actor-Critic (SAC) agent for continuous control reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SAC is a state-of-the-art off-policy actor-critic algorithm that achieves high sample
/// efficiency and robustness by incorporating maximum entropy reinforcement learning.
/// It's particularly effective for continuous control tasks.
/// </para>
/// <para><b>For Beginners:</b>
/// SAC is one of the best algorithms for continuous control (robot movement, etc.).
///
/// Key innovations:
/// - **Maximum Entropy**: Learns to be both effective AND diverse
/// - **Twin Q-Networks**: Two critics prevent overestimation
/// - **Automatic Tuning**: Adjusts exploration automatically
/// - **Off-Policy**: Very sample efficient
///
/// Think of it like learning to drive: you want to reach your destination (high reward)
/// but also maintain flexibility in how you drive (high entropy). This makes the policy
/// more robust and adaptable.
///
/// Used by: Boston Dynamics robots, autonomous vehicles, dexterous manipulation
/// </para>
/// <para><b>Reference:</b>
/// Haarnoja et al., "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor", 2018.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Soft Actor-Critic agent for continuous control
/// var options = new SACOptions&lt;double&gt; { StateSize = 4, ActionSize = 2, AutoTuneTemperature = true };
/// var agent = new SACAgent&lt;double&gt;(options);
///
/// // Select a continuous action with entropy-driven exploration
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor",
    "https://arxiv.org/abs/1801.01290",
    Year = 2018,
    Authors = "Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S.")]
public partial class SACAgent<T> : ContinuousOffPolicyAgentBase<T>
{
    private const string ActorId = "sac/actor";
    private const string Critic1Id = "sac/critic1";
    private const string Critic2Id = "sac/critic2";
    private const double LogStdMin = -20.0;
    private const double LogStdMax = 2.0;

    private readonly SACOptions<T> _options;

    [ParameterAlias(ActorId)]
    private readonly NeuralNetwork<T> _actor;
    [ParameterAlias(Critic1Id)]
    private readonly NeuralNetwork<T> _critic1;
    [ParameterAlias(Critic2Id)]
    private readonly NeuralNetwork<T> _critic2;
    [Buffer]
    private readonly NeuralNetwork<T> _targetCritic1;
    [Buffer]
    private readonly NeuralNetwork<T> _targetCritic2;

    private double _logAlpha;
    private readonly ScalarAdam? _alphaOptimizer;

    /// <summary>Initializes an agent for four state values and two action dimensions.</summary>
    public SACAgent() : this(new SACOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are those of the authors' code.</param>
    public SACAgent(SACOptions<T> options)
        : base(options, options is null ? throw new ArgumentNullException(nameof(options)) : options.PolicyLearningRate, options.QLossFunction)
    {
        _options = options;
        double alpha = NumOps.ToDouble(options.InitialTemperature);
        if (!(alpha > 0.0) || double.IsInfinity(alpha))
            throw new ArgumentOutOfRangeException(nameof(options), alpha, "InitialTemperature must be positive and finite.");
        _logAlpha = Math.Log(alpha);
        if (options.AutoTuneTemperature) _alphaOptimizer = new ScalarAdam(NumOps.ToDouble(options.AlphaLearningRate));

        _actor = CreateMlp(
            options.StateSize, options.PolicyHiddenLayers, 2 * options.ActionSize, new IdentityActivation<T>(),
            CreateNetworkOptimizer(options.PolicyLearningRate));
        _critic1 = CreateCritic();
        _critic2 = CreateCritic();
        _targetCritic1 = CreateCritic();
        _targetCritic2 = CreateCritic();
        CopyToTargets();
        Networks.AddRange([_actor, _critic1, _critic2, _targetCritic1, _targetCritic2]);
        SaveOptimizerOf(_actor);
        SaveOptimizerOf(_critic1);
        SaveOptimizerOf(_critic2);
    }

    private NeuralNetwork<T> CreateCritic() => CreateMlp(
        _options.StateSize + _options.ActionSize, _options.QHiddenLayers, 1, new IdentityActivation<T>(),
        CreateNetworkOptimizer(_options.QLearningRate));

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        _alphaOptimizer?.RegisterState(state, "SACAgent.alphaOptimizer");
    }

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(ActorId, _actor);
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

    /// <summary>The entropy the temperature is tuned towards; minus the number of action dimensions by default.</summary>
    internal double ResolvedTargetEntropy => _options.TargetEntropy ?? -_options.ActionSize;

    /// <summary>The current temperature.</summary>
    internal double Temperature => Math.Exp(_logAlpha);

    /// <summary>A sample of the squashed Gaussian policy during training, and tanh of its mean otherwise.</summary>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (DrawsWarmupAction(training)) return UniformAction();
        var output = Tensor<T>.FromVector(OutputFor(_actor, state), [1, 2 * _options.ActionSize]);
        var noise = training ? StandardNormal(1, _options.ActionSize) : new Tensor<T>([1, _options.ActionSize]);
        return Sample(output, noise, 1).Actions.ToVector();
    }

    private (Tensor<T> Actions, Tensor<T> LogProbabilities) Sample(Tensor<T> output, Tensor<T> noise, int count)
        => SampleSquashedGaussian(output, noise, count, LogStdMin, LogStdMax);

    /// <inheritdoc/>
    private protected override T Update(ReplaySample<T> sample)
    {
        int count = sample.Count, states = _options.StateSize, size = _options.ActionSize;
        T alpha = NumOps.FromDouble(Temperature);

        var (nextActions, nextLogProbabilities) = Sample(_actor.Predict(sample.NextStates), StandardNormal(count, size), count);
        var nextValues = Engine.Subtract(
            SmallerValue(_targetCritic1, _targetCritic2, StateActions(sample.NextStates, nextActions)),
            Engine.Multiply(nextLogProbabilities.ToVector(), alpha));
        var targets = sample.Targets(nextValues);

        var stateActions = StateActions(sample.States, sample.Actions);
        if (sample.Weights is not null)
            sample.Priorities = AbsoluteErrors(RLTensorOps.FirstColumn(_critic1.Predict(stateActions), count), targets);
        T criticLoss = NumOps.Divide(
            NumOps.Add(
                TrainCritic(_critic1, stateActions, targets, sample.Weights, _options.QLossFunction),
                TrainCritic(_critic2, stateActions, targets, sample.Weights, _options.QLossFunction)),
            NumOps.FromDouble(2.0));

        // The temperature step uses the log-probabilities of the actions the actor step samples.
        var noise = StandardNormal(count, size);
        double meanLogProbability = _alphaOptimizer is null
            ? 0.0
            : NumOps.ToDouble(Engine.Sum(Sample(_actor.Predict(sample.States), noise, count).LogProbabilities.ToVector())) / count;

        // States, noise and temperature in one tensor, so that a compiled step can bind them.
        var temperatures = Engine.Reshape(Vector<T>.CreateDefault(count, alpha).AsTensor(), [count, 1]);
        var packed = Engine.Concat(new List<Tensor<T>> { sample.States, noise, temperatures }, 1);
        T actorLoss = _actor.TrainCustomTapeStep(sample.States, packed, _actor.ForwardForTraining, (output, data) =>
        {
            var (actions, logProbabilities) = Sample(output, Engine.TensorSlice(data, [0, states], [count, size]), count);
            var pairs = StateActions(Engine.TensorSlice(data, [0, 0], [count, states]), actions);
            var value = Engine.TensorMin(_critic1.ForwardForTraining(pairs), _critic2.ForwardForTraining(pairs));
            var cost = Engine.TensorMultiply(
                Engine.Reshape(logProbabilities, [count]),
                Engine.Reshape(Engine.TensorSlice(data, [0, states + size], [count, 1]), [count]));
            return Engine.ReduceMean(Engine.TensorSubtract(cost, Engine.Reshape(value, [count])), [0], keepDims: false);
        });

        // d/d(log alpha) of -log alpha * (log pi + target entropy), the objective of the authors' code.
        if (_alphaOptimizer is not null)
            _logAlpha = _alphaOptimizer.Step(_logAlpha, -(meanLogProbability + ResolvedTargetEntropy));

        return NumOps.Add(criticLoss, actorLoss);
    }

    private protected override void AfterUpdate(long updates)
    {
        if (TargetsFollow(updates))
        {
            FollowOnline(_critic1, _targetCritic1);
            FollowOnline(_critic2, _targetCritic2);
        }
    }

    /// <summary>Moves the mean action for <paramref name="state"/> towards <paramref name="target"/> by one step.</summary>
    public override void Train(Vector<T> state, Vector<T> target)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (target is null) throw new ArgumentNullException(nameof(target));
        int size = _options.ActionSize;
        if (target.Length != size)
            throw new ArgumentException($"The target must be an action of {size} values; got {target.Length}.", nameof(target));

        _actor.TrainCustomTapeStep(
            Tensor<T>.FromVector(state, [1, state.Length]), Tensor<T>.FromVector(target, [1, size]), _actor.ForwardForTraining,
            (output, action) => Engine.TensorMSELoss(Engine.TensorSlice(output, [0, 0], [1, size]), action));
        TrainingSteps++;
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["Alpha"] = NumOps.FromDouble(Temperature);
        return metrics;
    }
}
