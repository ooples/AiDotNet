using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.ReplayBuffers;

namespace AiDotNet.ReinforcementLearning.Agents.MADDPG;

/// <summary>
/// Multi-agent deep deterministic policy gradient (MADDPG, Lowe et al., 2017): every agent has a policy that sees only its
/// own observation and a critic that sees the observations and actions of all of them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Each update takes the agents in turn. For agent i it draws a batch of joint steps, trains the critic towards
/// r_i + gamma * Q'_i(x', mu'_1(o'_1), ..., mu'_N(o'_N)), then changes the policy so that the critic's value of the agent's
/// own action rises, with the other agents' actions as they were stored. The gradient runs through the critic into the
/// policy.
/// </para>
/// <para>
/// A joint state is all observations in the order of the agents, a joint action all their actions.
/// <see cref="SelectAction"/> takes a joint state and returns the joint action, so an environment for the whole team works
/// with <c>AiModelBuilder</c>; its one reward then counts for every agent. When agents have rewards of their own, store the
/// steps with <see cref="StoreMultiAgentExperience"/>.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of a team that trains together: the coach (the critic) sees what everybody does, but in the
/// match every player decides from what they see themselves. Rewards may be shared, opposed or anything in between.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Two agents with four observations and two actions each
/// var agent = new MADDPGAgent&lt;double&gt;(new MADDPGOptions&lt;double&gt; { NumAgents = 2, StateSize = 4, ActionSize = 2 });
///
/// // Each agent acts from its own observation
/// var first = agent.SelectActionForAgent(0, new Vector&lt;double&gt;(new[] { 0.5, -0.3, 1.0, 0.2 }));
/// var second = agent.SelectActionForAgent(1, new Vector&lt;double&gt;(new[] { 0.8, -0.1, 0.4, 0.6 }));
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments",
    "https://arxiv.org/abs/1706.02275",
    Year = 2017,
    Authors = "Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.01,
                Source = "Lowe et al. 2017, Experimental Results: the Adam optimizer with a learning "
                        + "rate of 0.01. The 0.01 tau in the same sentence is the target-network soft "
                        + "update rate, not an optimizer setting.")]
public partial class MADDPGAgent<T> : ContinuousOffPolicyAgentBase<T>
{
    private readonly MADDPGOptions<T> _options;

    // The parameter registry owns the trained networks, and RegisterState saves the targets.
    [ExternalState]
    private readonly List<NetworkGroup<T>> _actors;
    [ExternalState]
    private readonly List<NetworkGroup<T>> _critics;
    [ExternalState]
    private readonly List<NetworkGroup<T>> _targetActors;
    [ExternalState]
    private readonly List<NetworkGroup<T>> _targetCritics;

    /// <summary>Initializes a new instance with default settings.</summary>
    public MADDPGAgent() : this(new MADDPGOptions<T>())
    {
    }

    /// <summary>Initializes a new instance with the given settings.</summary>
    /// <param name="options">The agent's settings.</param>
    public MADDPGAgent(MADDPGOptions<T> options)
        : base(options, options is null ? throw new ArgumentNullException(nameof(options)) : options.ActorLearningRate, options.CriticLossFunction)
    {
        _options = options;
        Positive(options.NumAgents, nameof(options.NumAgents));
        foreach (double value in new[] { options.ExplorationNoise, options.MaxGradientNorm, options.PolicyRegularization })
            if (!(value >= 0.0) || double.IsInfinity(value))
                throw new ArgumentOutOfRangeException(
                    nameof(options), value, "The noise, gradient norm and regularization settings must be finite and not negative.");
        if (!(options.GumbelTemperature > 0.0) || double.IsInfinity(options.GumbelTemperature))
            throw new ArgumentOutOfRangeException(nameof(options), options.GumbelTemperature, "GumbelTemperature must be positive and finite.");
        _actors = CreateAll(CreateActor);
        _critics = CreateAll(CreateCritic);
        _targetActors = CreateAll(CreateActor);
        _targetCritics = CreateAll(CreateCritic);
        CopyToTargets();
        foreach (var trained in _actors.Concat(_critics)) SaveOptimizerOf(trained);

        List<NetworkGroup<T>> CreateAll(Func<NetworkGroup<T>> create)
        {
            var created = Enumerable.Range(0, options.NumAgents).Select(_ => create()).ToList();
            Networks.AddRange(created);
            return created;
        }
    }

    // The output is the policy's own number per action; Act bounds it or turns the row into a choice.
    private NetworkGroup<T> CreateActor()
        => CreateChain(_options.StateSize, _options.ActorHiddenLayers, _options.ActionSize, _options.ActorLearningRate);

    private NetworkGroup<T> CreateCritic()
        => CreateChain(ReplayStateSize + ReplayActionSize, _options.CriticHiddenLayers, 1, _options.CriticLearningRate);

    // The authors' networks start from TensorFlow's default: uniform weights after Glorot and Bengio, biases of zero.
    private NetworkGroup<T> CreateChain(int inputSize, IEnumerable<int> hiddenSizes, int outputSize, T learningRate)
    {
        var layers = hiddenSizes
            .Select(width => (ILayer<T>)new DenseLayer<T>(
                width, (IActivationFunction<T>)new ReLUActivation<T>(), new GlorotUniformInitializationStrategy<T>(Random)))
            .Append(new DenseLayer<T>(
                outputSize, (IActivationFunction<T>)new IdentityActivation<T>(), new GlorotUniformInitializationStrategy<T>(Random)))
            .ToList();
        return CreateGroup(
            [(inputSize, layers)], _options.OptimizerFactory?.Invoke() ?? CreateNetworkOptimizer(learningRate), _options.MaxGradientNorm);
    }

    private protected override int ReplayStateSize => _options.StateSize * _options.NumAgents;

    private protected override int ReplayActionSize => _options.ActionSize * _options.NumAgents;

    /// <summary>Every agent learns from a batch of its own.</summary>
    private protected override int BatchesPerUpdate => _options.NumAgents;

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        for (int agent = 0; agent < _actors.Count; agent++) RegisterParameterComponent($"maddpg/actor{agent}", _actors[agent]);
        for (int agent = 0; agent < _critics.Count; agent++) RegisterParameterComponent($"maddpg/critic{agent}", _critics[agent]);
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        foreach (var (name, networks) in new[] { ("actor", _targetActors), ("critic", _targetCritics) })
            for (int agent = 0; agent < networks.Count; agent++)
            {
                var network = networks[agent];
                state.Declare($"MADDPGAgent.target-{name}{agent}", () => network.GetParameters(), saved =>
                {
                    if (saved is not null) network.UpdateParameters(saved);
                });
            }
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        if (!RestoringSavedState) CopyToTargets();
    }

    private void CopyToTargets()
    {
        for (int agent = 0; agent < _actors.Count; agent++)
        {
            CopyNetworkWeights(_actors[agent], _targetActors[agent]);
            CopyNetworkWeights(_critics[agent], _targetCritics[agent]);
        }
    }

    /// <summary>The action of one agent for its own observation.</summary>
    /// <param name="agentId">The agent, from 0.</param>
    /// <param name="state">What this agent observes.</param>
    /// <param name="training">Whether to explore: noise on continuous actions, a random draw of discrete ones.</param>
    /// <returns>
    /// Continuous values between -1 and 1. With <see cref="MADDPGOptions{T}.DiscreteActions"/>, one weight per action that add
    /// up to 1 while training, and 1 for the best action and 0 for the others otherwise.
    /// </returns>
    public Vector<T> SelectActionForAgent(int agentId, Vector<T> state, bool training = true)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (agentId < 0 || agentId >= _options.NumAgents)
            throw new ArgumentOutOfRangeException(nameof(agentId), agentId, $"There are {_options.NumAgents} agents.");
        if (state.Length != _options.StateSize)
            throw new ArgumentException($"An agent observes {_options.StateSize} values, not {state.Length}.", nameof(state));

        if (DrawsWarmupAction(training))
            return _options.DiscreteActions ? RLTensorOps.OneHot<T>(_options.ActionSize, Random.Next(_options.ActionSize)) : UniformAction();
        var output = _actors[agentId].Predict(Tensor<T>.FromVector(state, [1, state.Length]));
        if (_options.DiscreteActions && !training)
            return RLTensorOps.OneHot<T>(_options.ActionSize, RLTensorOps.ArgMax(output.ToVector()));

        var action = Act(output, _options.DiscreteActions ? GumbelNoise(1) : null).ToVector();
        return training && !_options.DiscreteActions && _options.ExplorationNoise > 0.0
            ? ClipAction(Engine.Add(action, RLTensorOps.NormalRandom(
                Random, action.Length, NumOps.Zero, NumOps.FromDouble(_options.ExplorationNoise))))
            : action;
    }

    /// <summary>The actions of all agents for a joint state, or the first agent's for a single observation.</summary>
    /// <param name="state">All agents' observations one after another, or one observation.</param>
    /// <param name="training">Whether to explore.</param>
    /// <returns>All agents' actions one after another, or one action.</returns>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (state.Length == _options.StateSize) return SelectActionForAgent(0, state, training);
        CheckLength(state, ReplayStateSize, nameof(state));
        return RLTensorOps.Concat(Enumerable.Range(0, _options.NumAgents)
            .Select(agent => SelectActionForAgent(agent, state.GetSubVector(agent * _options.StateSize, _options.StateSize), training))
            .ToArray());
    }

    /// <summary>Stores one step of all agents.</summary>
    /// <param name="states">What every agent observed.</param>
    /// <param name="actions">What every agent did.</param>
    /// <param name="rewards">The reward of every agent.</param>
    /// <param name="nextStates">What every agent observed next.</param>
    /// <param name="done">
    /// Whether the episode ended here for good. Pass <c>false</c> when only a time limit stopped it: what follows then still
    /// counts.
    /// </param>
    public void StoreMultiAgentExperience(
        List<Vector<T>> states, List<Vector<T>> actions, List<T> rewards, List<Vector<T>> nextStates, bool done)
    {
        var values = Vector<T>.FromEnumerable(rewards ?? throw new ArgumentNullException(nameof(rewards)));
        CheckLength(values, _options.NumAgents, nameof(rewards));
        T mean = NumOps.Divide(Engine.Sum(values), NumOps.FromDouble(values.Length));
        Store(new Experience<T, Vector<T>, Vector<T>>(
            Join(states, _options.StateSize, nameof(states)), Join(actions, _options.ActionSize, nameof(actions)), mean,
            Join(nextStates, _options.StateSize, nameof(nextStates)), done)
        {
            Annotation = values.AsTensor().Cast<double>().ToVector().ToArray(),
        });
    }

    /// <summary>Stores one joint step whose reward counts for every agent.</summary>
    /// <param name="state">All agents' observations one after another.</param>
    /// <param name="action">All agents' actions one after another.</param>
    /// <param name="reward">The reward of every agent.</param>
    /// <param name="nextState">All agents' next observations.</param>
    /// <param name="terminated">Whether the episode ended here for good.</param>
    /// <param name="truncated">Whether only a time limit stopped it.</param>
    public override void StoreExperience(
        Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        CheckLength(state, ReplayStateSize, nameof(state));
        CheckLength(action, ReplayActionSize, nameof(action));
        CheckLength(nextState, ReplayStateSize, nameof(nextState));
        base.StoreExperience(state, action, reward, nextState, terminated, truncated);
    }

    private Vector<T> Join(List<Vector<T>> parts, int size, string name)
    {
        if (parts is null) throw new ArgumentNullException(name);
        if (parts.Count != _options.NumAgents || parts.Any(part => part is null || part.Length != size))
            throw new ArgumentException($"{_options.NumAgents} vectors of {size} values are needed, one per agent.", name);
        return RLTensorOps.Concat(parts.ToArray());
    }

    private void CheckLength(Vector<T> vector, int length, string name)
    {
        if (vector is null) throw new ArgumentNullException(name);
        if (vector.Length != length)
            throw new ArgumentException(
                $"{length} values are needed for {_options.NumAgents} agents, not {vector.Length}. " +
                $"Pass the values of all agents one after another, or use {nameof(StoreMultiAgentExperience)}.", name);
    }

    /// <inheritdoc/>
    /// <remarks>A single observation is taken as what every agent sees.</remarks>
    public override void Train(Vector<T> state, Vector<T> target)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        base.Train(
            state.Length == _options.StateSize ? RLTensorOps.Concat(Enumerable.Repeat(state, _options.NumAgents).ToArray()) : state, target);
    }

    /// <inheritdoc/>
    private protected override T Update(ReplaySample<T> sample)
    {
        int agent = sample.Batch, count = sample.Count;
        var critic = _critics[agent];
        var rewards = Vector<T>.FromEnumerable(sample.Entries.Select(entry =>
            entry.Annotation is { } own ? NumOps.FromDouble(own[agent]) : entry.Reward));
        var nextActions = _targetActors.Select((actor, i) => Act(
            actor.Evaluate(0, Columns(sample.NextStates, i * _options.StateSize, _options.StateSize)),
            _options.DiscreteActions ? GumbelNoise(count) : null));
        var nextPairs = Engine.TensorConcatenate(nextActions.Prepend(sample.NextStates).ToArray(), axis: 1);
        var targets = Engine.Add(rewards, Engine.Multiply(
            sample.Discounts, RLTensorOps.FirstColumn(_targetCritics[agent].Evaluate(0, nextPairs), count)));
        var pairs = StateActions(sample.States, sample.Actions);
        if (sample.Weights is not null)
            sample.Priorities = AbsoluteErrors(RLTensorOps.FirstColumn(critic.Evaluate(0, pairs), count), targets);

        T loss = NumOps.Add(
            TrainCritic(critic, pairs, targets, sample.Weights, _options.CriticLossFunction),
            TrainActor(agent, _options.DiscreteActions ? StateActions(pairs, GumbelNoise(count)) : pairs));
        if (TargetsFollow(CompletedUpdates + 1))
        {
            FollowOnline(_actors[agent], _targetActors[agent]);
            FollowOnline(critic, _targetCritics[agent]);
        }

        return NumOps.Divide(loss, NumOps.FromDouble(_options.NumAgents));
    }

    /// <summary>One step on -mean Q_i(x, a_1, ..., mu_i(o_i), ..., a_N) + c * mean(output^2).</summary>
    /// <param name="agent">The agent whose policy learns.</param>
    /// <param name="data">Joint states, joint actions and, for discrete actions, the policy's noise.</param>
    private T TrainActor(int agent, Tensor<T> data)
    {
        int size = _options.ActionSize, actionsEnd = ReplayStateSize + ReplayActionSize;
        int start = ReplayStateSize + agent * size, end = start + size;
        return _actors[agent].TrainOn(data, batch =>
        {
            var output = _actors[agent].Run(0, Columns(batch, agent * _options.StateSize, _options.StateSize));
            var own = Act(output, _options.DiscreteActions ? Columns(batch, actionsEnd, size) : null);
            var parts = new List<Tensor<T>> { Columns(batch, 0, start), own };
            if (end < actionsEnd) parts.Add(Columns(batch, end, actionsEnd - end));
            var value = Engine.ReduceMean(_critics[agent].Run(0, Engine.TensorConcatenate(parts.ToArray(), axis: 1)), [0, 1], keepDims: false);
            var size2 = Engine.ReduceMean(Engine.TensorMultiply(output, output), [0, 1], keepDims: false);
            return Engine.TensorSubtract(Engine.TensorMultiplyScalar(size2, NumOps.FromDouble(_options.PolicyRegularization)), value);
        });
    }

    /// <summary>The actions for a policy's output: tanh, or a relaxed draw from its categorical distribution.</summary>
    private Tensor<T> Act(Tensor<T> output, Tensor<T>? gumbelNoise)
        => gumbelNoise is null
            ? PolicyDistributionHelper<T>.SquashAction(Engine, output, 1.0)
            : Engine.Softmax(
                Engine.TensorMultiplyScalar(Engine.TensorAdd(output, gumbelNoise), NumOps.FromDouble(1.0 / _options.GumbelTemperature)), 1);

    /// <summary>Draws of -log(-log(u)) for one action of <paramref name="rows"/> states.</summary>
    private Tensor<T> GumbelNoise(int rows)
        => new Tensor<double>([rows, _options.ActionSize], new Vector<double>(Enumerable.Range(0, rows * _options.ActionSize)
            .Select(_ => -Math.Log(-Math.Log(Math.Max(Random.NextDouble(), double.Epsilon)))))).Cast<T>();

    private Tensor<T> Columns(Tensor<T> rows, int start, int width) => Engine.TensorSlice(rows, [0, start], [rows.Shape[0], width]);
}
