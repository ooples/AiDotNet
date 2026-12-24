using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.ReinforcementLearning.Agents.CQL;

/// <summary>
/// Conservative Q-Learning (CQL) agent for offline reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CQL is designed for offline RL, learning from fixed datasets without environment interaction.
/// It prevents overestimation by adding a conservative penalty that pushes down Q-values
/// for out-of-distribution actions while maintaining accuracy on in-distribution actions.
/// </para>
/// <para><b>For Beginners:</b>
/// Unlike online RL (which tries actions and learns), CQL learns only from recorded data.
/// This is crucial for domains where exploration is dangerous or expensive.
///
/// Key features:
/// - **Conservative Penalty**: Lowers Q-values for unseen state-action pairs
/// - **Offline Learning**: No environment interaction needed
/// - **Safe Policy Improvement**: Guarantees improvement over behavior policy
///
/// Example use cases:
/// - Learning from medical records (can't experiment on patients)
/// - Autonomous driving from dashcam data
/// - Robotics from demonstration datasets
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Conservative Q-Learning agent for offline RL from recorded data
/// var options = new CQLOptions&lt;double&gt; { StateSize = 4, ActionSize = 2};
/// var agent = new CQLAgent&lt;double&gt;(options);
///
/// // Select an action given the current state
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
[ResearchPaper("Conservative Q-Learning for Offline Reinforcement Learning",
    "https://arxiv.org/abs/2006.04779",
    Year = 2020,
    Authors = "Kumar, A., Zhou, A., Tucker, G., & Levine, S.")]
public partial class CQLAgent<T> : ContinuousOffPolicyAgentBase<T>
{
    private const string ActorId = "cql/actor";
    private const string Critic1Id = "cql/critic1";
    private const string Critic2Id = "cql/critic2";
    private const double LogStdMin = -5.0;
    private const double LogStdMax = 2.0;
    private const double MaxMultiplier = 1e6;

    private readonly CQLOptions<T> _options;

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
    private double _logMultiplier;
    private readonly ScalarAdam? _alphaOptimizer;
    private readonly ScalarAdam? _multiplierOptimizer;

    /// <summary>Initializes an agent for four state values and two action dimensions.</summary>
    public CQLAgent() : this(new CQLOptions<T>())
    {
    }

    /// <summary>Initializes an agent.</summary>
    /// <param name="options">The network sizes and training settings; the defaults are those of the authors' code.</param>
    public CQLAgent(CQLOptions<T> options)
        : base(options, Checked(options).PolicyLearningRate, options.QLossFunction)
    {
        _options = options;
        _logAlpha = Math.Log(NumOps.ToDouble(options.InitialTemperature));
        if (options.AutoTuneTemperature) _alphaOptimizer = new ScalarAdam(NumOps.ToDouble(options.AlphaLearningRate));
        if (options.CQLLagrange) _multiplierOptimizer = new ScalarAdam(NumOps.ToDouble(options.QLearningRate));

        _actor = CreateMlp(
            options.StateSize, options.PolicyHiddenLayers, 2 * options.ActionSize, new IdentityActivation<T>(),
            CreateNetworkOptimizer(options.PolicyLearningRate));
        _critic1 = CreateCritic();
        _critic2 = CreateCritic();
        _targetCritic1 = CreateCritic();
        _targetCritic2 = CreateCritic();
        CopyToTargets();
        Networks.AddRange([_actor, _critic1, _critic2, _targetCritic1, _targetCritic2]);
        foreach (var network in new[] { _actor, _critic1, _critic2 }) SaveOptimizerOf(network);
    }

    private static CQLOptions<T> Checked(CQLOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        Positive(options.CQLNumActions, nameof(options.CQLNumActions));
        double alpha = MathHelper.GetNumericOperations<T>().ToDouble(options.InitialTemperature);
        if (!(alpha > 0.0) || double.IsInfinity(alpha))
            throw new ArgumentOutOfRangeException(nameof(options), alpha, "InitialTemperature must be positive and finite.");
        if (options.BehaviorCloningSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.BehaviorCloningSteps, "BehaviorCloningSteps cannot be negative.");
        return options;
    }

    private NeuralNetwork<T> CreateCritic() => CreateMlp(
        _options.StateSize + _options.ActionSize, _options.QHiddenLayers, 1, new IdentityActivation<T>(),
        CreateNetworkOptimizer(_options.QLearningRate));

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        _alphaOptimizer?.RegisterState(state, "CQLAgent.alphaOptimizer");
        _multiplierOptimizer?.RegisterState(state, "CQLAgent.multiplierOptimizer");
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

    /// <summary>The learned multiplier of the conservative penalty; 1 without the Lagrange form.</summary>
    internal double ConservativeMultiplier => _options.CQLLagrange ? Math.Min(Math.Exp(_logMultiplier), MaxMultiplier) : 1.0;

    /// <summary>The current entropy temperature.</summary>
    internal double EntropyTemperature => Math.Exp(_logAlpha);

    /// <summary>Stores a dataset of transitions; the agent then learns through <see cref="OffPolicyAgentBase{T}.Train()"/>.</summary>
    public void LoadOfflineData(List<(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)> dataset)
    {
        if (dataset is null) throw new ArgumentNullException(nameof(dataset));
        foreach (var (state, action, reward, nextState, done) in dataset)
            StoreExperience(state, action, reward, nextState, done);
    }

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

    /// <summary>
    /// One update in the order of the authors' code: the temperature, then the policy against the critics as they were,
    /// then the critics on targets and proposals drawn from the policy as it was.
    /// </summary>
    private protected override T Update(ReplaySample<T> sample)
    {
        int count = sample.Count, size = _options.ActionSize;
        var policyOutput = _actor.Predict(sample.States);
        var nextPolicyOutput = _actor.Predict(sample.NextStates);
        var noise = StandardNormal(count, size);
        if (_alphaOptimizer is not null)
        {
            double meanLogProbability = NumOps.ToDouble(
                Engine.Sum(Sample(policyOutput, noise, count).LogProbabilities.ToVector())) / count;
            _logAlpha = _alphaOptimizer.Step(_logAlpha, -(meanLogProbability + ResolvedTargetEntropy));
        }

        var nextActions = Sample(nextPolicyOutput, StandardNormal(count, size), count).Actions;
        var targets = sample.Targets(
            SmallerValue(_targetCritic1, _targetCritic2, StateActions(sample.NextStates, nextActions)));
        var (rows, densities) = Proposals(sample, policyOutput, nextPolicyOutput);

        T policyLoss = TrainPolicy(sample, noise);

        double scale = ConservativeMultiplier * NumOps.ToDouble(_options.CQLAlpha);
        if (_multiplierOptimizer is not null)
        {
            double excess = 0.5 * (ConservativeGap(_critic1, rows, densities, count) + ConservativeGap(_critic2, rows, densities, count))
                * NumOps.ToDouble(_options.CQLAlpha) - NumOps.ToDouble(_options.CQLTargetActionGap);
            _logMultiplier = _multiplierOptimizer.Step(_logMultiplier, -ConservativeMultiplier * excess);
        }

        if (sample.Weights is not null)
            sample.Priorities = AbsoluteErrors(
                RLTensorOps.FirstColumn(_critic1.Predict(StateActions(sample.States, sample.Actions)), count), targets);
        T criticLoss = NumOps.Add(
            TrainConservativeCritic(_critic1, rows, densities, targets, sample.Weights, scale),
            TrainConservativeCritic(_critic2, rows, densities, targets, sample.Weights, scale));
        return NumOps.Add(criticLoss, policyLoss);
    }

    private protected override void AfterUpdate(long updates)
    {
        if (TargetsFollow(updates))
        {
            FollowOnline(_critic1, _targetCritic1);
            FollowOnline(_critic2, _targetCritic2);
        }
    }

    private int ProposalsPerState => 3 * _options.CQLNumActions;

    /// <summary>
    /// The critics' input: the dataset pairs, then for every state the actions proposed by the uniform distribution, by
    /// the policy there and by the policy at the next state; and minus the log density of every proposal.
    /// </summary>
    private (Tensor<T> Rows, Tensor<T> Densities) Proposals(ReplaySample<T> sample, Tensor<T> policyOutput, Tensor<T> nextPolicyOutput)
    {
        int count = sample.Count, size = _options.ActionSize, each = _options.CQLNumActions, all = ProposalsPerState;
        var uniform = new Vector<double>(Enumerable.Range(0, count * each * size).Select(_ => Random.NextDouble() * 2.0 - 1.0))
            .AsTensor().Cast<T>();
        var uniformDensity = Vector<T>.CreateDefault(count * each, NumOps.FromDouble(size * Math.Log(2.0))).AsTensor();
        var (here, hereLog) = SampleRepeated(policyOutput, count, each);
        var (next, nextLog) = SampleRepeated(nextPolicyOutput, count, each);

        var actions = Engine.Reshape(
            Engine.TensorConcatenate(
                [Engine.Reshape(uniform, [count, each, size]), Engine.Reshape(here, [count, each, size]), Engine.Reshape(next, [count, each, size])],
                1),
            [count * all, size]);
        var densities = Engine.TensorConcatenate(
            [
                Engine.Reshape(uniformDensity, [count, each]),
                Engine.TensorNegate(Engine.Reshape(hereLog, [count, each])),
                Engine.TensorNegate(Engine.Reshape(nextLog, [count, each])),
            ], 1);
        var states = Repeat(sample.States, count, all);
        return (Engine.TensorConcatenate([StateActions(sample.States, sample.Actions), StateActions(states, actions)], 0), densities);
    }

    private (Tensor<T> Actions, Tensor<T> LogProbabilities) SampleRepeated(Tensor<T> output, int count, int times)
        => Sample(Repeat(output, count, times), StandardNormal(count * times, _options.ActionSize), count * times);

    /// <summary>Every row <paramref name="times"/> times in succession.</summary>
    private Tensor<T> Repeat(Tensor<T> rows, int count, int times)
    {
        int width = rows.Length / count;
        return Engine.Reshape(Engine.TensorTile(Engine.Reshape(rows, [count, 1, width]), [1, times, 1]), [count * times, width]);
    }

    /// <summary>log sum exp of the weighted proposals' values minus the dataset action's value, for every state.</summary>
    private Tensor<T> ConservativeGaps(Tensor<T> values, Tensor<T> densities, int count)
    {
        int all = ProposalsPerState;
        var scores = Engine.TensorAdd(Engine.Reshape(Engine.TensorSlice(values, [count, 0], [count * all, 1]), [count, all]), densities);
        var largest = Engine.StopGradient(Engine.ReduceMax(scores, [1], keepDims: true));
        var shifted = Engine.TensorSubtract(scores, Engine.TensorTile(largest, [1, all]));
        var logSumExp = Engine.TensorAdd(
            Engine.TensorLog(Engine.ReduceSum(Engine.TensorExp(shifted), [1], keepDims: false)), Engine.Reshape(largest, [count]));
        return Engine.TensorSubtract(logSumExp, Engine.Reshape(Engine.TensorSlice(values, [0, 0], [count, 1]), [count]));
    }

    private double ConservativeGap(NeuralNetwork<T> critic, Tensor<T> rows, Tensor<T> densities, int count)
        => NumOps.ToDouble(Engine.Sum(ConservativeGaps(critic.Predict(rows), densities, count).ToVector())) / count;

    private T TrainConservativeCritic(
        NeuralNetwork<T> critic, Tensor<T> rows, Tensor<T> densities, Vector<T> targets, Vector<T>? weights, double scale)
    {
        int count = targets.Length, all = ProposalsPerState;
        bool weighted = weights is not null;
        // Per state: target, weight, penalty scale and the proposals' densities, in one tensor for the compiled step.
        var packed = Engine.TensorConcatenate(
            [
                Engine.Reshape(targets.AsTensor(), [count, 1]),
                Engine.Reshape((weights ?? Vector<T>.CreateDefault(count, NumOps.One)).AsTensor(), [count, 1]),
                Engine.Reshape(Vector<T>.CreateDefault(count, NumOps.FromDouble(scale)).AsTensor(), [count, 1]),
                densities,
            ], 1);
        return critic.TrainCustomTapeStep(rows, packed, critic.ForwardForTraining, (values, data) =>
        {
            Tensor<T> Column(int index) => Engine.Reshape(Engine.TensorSlice(data, [0, index], [count, 1]), [count]);
            var bellman = WeightedLoss(
                _options.QLossFunction, Engine.Reshape(Engine.TensorSlice(values, [0, 0], [count, 1]), [count]),
                Column(0), weighted ? Column(1) : null, sum: false);
            var gaps = ConservativeGaps(values, Engine.TensorSlice(data, [0, 3], [count, all]), count);
            var penalty = Engine.ReduceMean(Engine.TensorMultiply(gaps, Column(2)), [0], keepDims: false);
            return Engine.TensorAdd(Engine.Reshape(bellman, [1]), Engine.Reshape(penalty, [1]));
        });
    }

    /// <summary>
    /// The soft actor-critic step, or in the first updates imitation of the data: both subtract the policy's entropy.
    /// </summary>
    private T TrainPolicy(ReplaySample<T> sample, Tensor<T> noise)
    {
        int count = sample.Count, states = _options.StateSize, size = _options.ActionSize;
        bool imitates = CompletedUpdates < _options.BehaviorCloningSteps;

        // atanh of the dataset actions, kept just inside the open interval.
        T edge = NumOps.FromDouble(1.0 - 1e-6);
        var inside = Engine.TensorClamp(sample.Actions, NumOps.Negate(edge), edge);
        var raw = Engine.TensorMultiplyScalar(
            Engine.TensorSubtract(
                Engine.TensorLog(Engine.TensorAddScalar(inside, NumOps.One)),
                Engine.TensorLog(Engine.TensorAddScalar(Engine.TensorNegate(inside), NumOps.One))),
            NumOps.FromDouble(0.5));
        var temperatures = Engine.Reshape(
            Vector<T>.CreateDefault(count, NumOps.FromDouble(EntropyTemperature)).AsTensor(), [count, 1]);
        // A compiled step reuses the graph traced on its first batch. Supply the phase
        // with every batch so the same graph can move past behavior cloning.
        var phase = Engine.Reshape(Vector<T>.CreateDefault(count, imitates ? NumOps.One : NumOps.Zero).AsTensor(), [count, 1]);
        var packed = Engine.TensorConcatenate([sample.States, noise, temperatures, raw, phase], 1);
        return _actor.TrainCustomTapeStep(sample.States, packed, _actor.ForwardForTraining, (output, data) =>
        {
            var (actions, logProbabilities) = Sample(output, Engine.TensorSlice(data, [0, states], [count, size]), count);
            var (means, logStds) = GaussianParameters(output, count, LogStdMin, LogStdMax);
            var observed = Engine.TensorSlice(data, [0, states + size + 1], [count, size]);
            var imitation = SquashedLogProbability(logStds, observed,
                Engine.TensorDivide(Engine.TensorSubtract(observed, means), Engine.TensorExp(logStds)));
            var pairs = StateActions(Engine.TensorSlice(data, [0, 0], [count, states]), actions);
            var improvement = Engine.TensorMin(_critic1.ForwardForTraining(pairs), _critic2.ForwardForTraining(pairs));
            var mask = Engine.TensorSlice(data, [0, states + 2 * size + 1], [count, 1]);
            var value = Engine.TensorWhere(mask, Engine.Reshape(imitation, [count, 1]), Engine.Reshape(improvement, [count, 1]));

            var cost = Engine.TensorMultiply(
                Engine.Reshape(logProbabilities, [count]),
                Engine.Reshape(Engine.TensorSlice(data, [0, states + size], [count, 1]), [count]));
            return Engine.ReduceMean(Engine.TensorSubtract(cost, Engine.Reshape(value, [count])), [0], keepDims: false);
        });
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["Alpha"] = NumOps.FromDouble(EntropyTemperature);
        metrics["ConservativeMultiplier"] = NumOps.FromDouble(ConservativeMultiplier);
        return metrics;
    }
}
