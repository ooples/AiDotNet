using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Training;

namespace AiDotNet.ReinforcementLearning.Agents.QMIX;

/// <summary>
/// QMIX (Rashid et al. 2018): cooperative multi-agent Q-learning whose joint action-value is a monotonic mix of the
/// agents' own values.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Every agent runs one shared recurrent network (a ReLU layer, a GRU cell and a linear layer, fed its observation,
/// its last action and its id) and acts ε-greedily on its own values. In training, the values of the actions taken are
/// mixed into Q_tot by a network whose weights hypernetworks generate from the global state and keep non-negative, so
/// Q_tot rises with every agent's value; the agent and mixing networks train together on the TD error of Q_tot against
/// target networks, over batches of whole episodes unrolled from the episode start.
/// </para>
/// <para>
/// It follows the paper, with the authors' code (pymarl) where the paper is silent; pymarl's own configuration is
/// available through <see cref="QMIXOptions{T}.HypernetLayers"/>, <see cref="QMIXOptions{T}.DoubleQ"/> and
/// <see cref="QMIXOptions{T}.MeanLoss"/>. <c>QmixReferenceTests</c> matches one training step of pymarl's QMixer and
/// RNNAgent to 1e-9 in both configurations.
/// </para>
/// <para>
/// Usage: each step, call <see cref="SelectActionForAgent"/> for every agent, step the environment, and store the
/// joint transition with <see cref="StoreMultiAgentExperience"/>; call <see cref="Train()"/> after each step. A transition
/// that ends the episode (<c>done</c>, or <c>truncated</c> at a time limit) completes it, adds it to the buffer and
/// resets the agents' recurrent states; <see cref="Train()"/> runs one update per completed episode once the buffer holds
/// a batch.
/// </para>
/// <para>
/// <see cref="SelectAction"/> also takes all agents' observations one after another and returns their actions the same way,
/// so an environment for the whole team works with <c>AiModelBuilder</c>. The observations then double as the global state,
/// which needs <c>GlobalStateSize = NumAgents * StateSize</c>, the default.
/// </para>
/// <para><b>For Beginners:</b>
/// Each player estimates how good each of its moves is from what it can see; a coach combines the estimates of the
/// moves actually played into a team score, in a way where a better move for any player can only raise the team's
/// score. So each player picking its own best move also picks the team's best plan.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var observation = new Vector&lt;double&gt;(new double[] { 0.2, 0.0, 1.0, 0.5, 0.0, 0.3, 1.0, 0.0 });   // agent 0's own observation: StateSize (8) values
/// var agent = new QMIXAgent&lt;double&gt;(new QMIXOptions&lt;double&gt; { NumAgents = 3, StateSize = 8, ActionSize = 4, GlobalStateSize = 12 });
/// var action = agent.SelectActionForAgent(0, observation);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning",
    "https://arxiv.org/abs/1803.11485",
    Year = 2018,
    Authors = "Rashid, T., Samvelyan, M., de Witt, C. S., Farquhar, G., Foerster, J., & Whiteson, S.")]
[PaperOptimizer(OptimizerKind.RmsProp, LearningRate = 5e-4,
                Source = "Rashid et al. 2018, Sec. 5: the learning rate for RMSprop is set to 5e-4.")]
public partial class QMIXAgent<T> : DeepReinforcementLearningAgentBase<T>
{
    // Added to the value of an action that is not available, so that it is never the largest.
    private const double Unavailable = -1e9;

    private readonly QMIXOptions<T> _options;

    // Created with the first update when a factory makes it, so that an agent that never trains asks for none.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _jointOptimizer;

    // The agent network every agent shares, and the mixing network.
    private readonly INeuralNetwork<T> _agentNetwork;
    [Buffer]
    private readonly INeuralNetwork<T> _targetAgentNetwork;
    private readonly INeuralNetwork<T> _mixingNetwork;
    [Buffer]
    private readonly INeuralNetwork<T> _targetMixingNetwork;

    // The latest episodes as a ring, and the one being collected; RegisterState saves them.
    [ExternalState]
    private readonly Episode?[] _episodes;
    [ExternalState]
    private Episode _collecting = new();
    private int _episodesInBuffer;
    private int _episodeSlot;

    // Acting: each agent's recurrent state and last action (-1 = none yet this episode); saved by RegisterState.
    [ExternalState]
    private readonly Vector<T>[] _hidden;
    [ExternalState]
    private readonly int[] _lastAction;

    private int _stepCount;
    private int _episodeStartStep;
    private int _completedEpisodes;
    private int _trainedAtEpisode;
    private int _lastTargetUpdateEpisode;
    [Scratch]
    private TapeTrainingStepper<T>? _stepper;

    /// <summary>One episode of L steps: L + 1 observations of all agents (L while it is collected), states and masks.</summary>
    private sealed class Episode
    {
        public List<Vector<T>> Observations { get; } = new();

        public List<Vector<T>> States { get; } = new();

        /// <summary>For each observation which actions every agent has, or null when they have all.</summary>
        public List<bool[]?> Available { get; } = new();

        public List<int[]> Actions { get; } = new();

        public List<T> Rewards { get; } = new();

        public bool Terminated { get; set; }

        public int Length => Rewards.Count;
    }

    /// <summary>Initializes a new instance with default settings.</summary>
    public QMIXAgent() : this(new QMIXOptions<T>())
    {
    }

    /// <summary>Initializes a new instance with the given settings.</summary>
    /// <param name="options">The agent's settings.</param>
    /// <param name="optimizer">Trains the agent and mixing networks together, in place of the options' optimizer.</param>
    public QMIXAgent(QMIXOptions<T> options, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(new ReinforcementLearningOptions<T>
        {
            LearningRate = Checked(options).LearningRate,
            DiscountFactor = options.DiscountFactor,
            Seed = options.Seed,
        })
    {
        _options = options;
        _jointOptimizer = optimizer ?? options.Optimizer ?? (options.OptimizerFactory is null ? CreatePaperOptimizer() : null);
        _episodes = new Episode?[options.ReplayBufferSize];
        _hidden = new Vector<T>[options.NumAgents];
        _lastAction = new int[options.NumAgents];
        ResetActingState();

        _agentNetwork = CreateAgentNetwork();
        _targetAgentNetwork = CreateAgentNetwork();
        _mixingNetwork = CreateMixingNetwork();
        _targetMixingNetwork = CreateMixingNetwork();
        AgentLayer(_agentNetwork).InitializeLikeTorch(Random);
        MixingLayer(_mixingNetwork).InitializeLikeTorch(Random);
        foreach (var network in new[] { _targetAgentNetwork, _targetMixingNetwork })
            Evaluate(network, new Tensor<T>([1, network.Architecture.InputSize]));
        CopyToTargets();
        Networks.AddRange([_agentNetwork, _targetAgentNetwork, _mixingNetwork, _targetMixingNetwork]);
    }

    private static QMIXOptions<T> Checked(QMIXOptions<T> options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        foreach (var (name, value) in new[]
        {
            (nameof(options.NumAgents), options.NumAgents), (nameof(options.StateSize), options.StateSize),
            (nameof(options.ActionSize), options.ActionSize), (nameof(options.GlobalStateSize), options.GlobalStateSize),
            (nameof(options.RnnHiddenDim), options.RnnHiddenDim), (nameof(options.BatchSize), options.BatchSize),
            (nameof(options.TargetUpdateFrequency), options.TargetUpdateFrequency),
        })
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(options), value, $"{name} must be positive.");
        if (options.ReplayBufferSize < options.BatchSize)
            throw new ArgumentOutOfRangeException(nameof(options), options.ReplayBufferSize, "The buffer must hold at least a batch of episodes.");
        if (options.EpsilonAnnealSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.EpsilonAnnealSteps, "EpsilonAnnealSteps cannot be negative.");
        if (!(options.MaxGradientNorm >= 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.MaxGradientNorm, "MaxGradientNorm cannot be negative (0 = no clipping).");
        if (!(MathHelper.GetNumericOperations<T>().ToDouble(options.LearningRate) > 0.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.LearningRate, "LearningRate must be positive.");
        return options;
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer() =>
        new RootMeanSquarePropagationOptimizer<T, Tensor<T>, Tensor<T>>(null,
            new RootMeanSquarePropagationOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = NumOps.ToDouble(_options.LearningRate),
                Decay = _options.RmsPropAlpha,
                Epsilon = _options.RmsPropEpsilon,
                EnableGradientClipping = false,
            });

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <inheritdoc/>
    public override int FeatureCount => _options.StateSize;

    /// <inheritdoc/>
    internal override long? WeightUpdates => TrainingSteps;

    // Version 1 had no action masks and did not save the agents' recurrent states.
    private protected override int SavedLayoutVersion => 2;

    /// <inheritdoc/>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_agentNetwork);
        RegisterParameterComponent(_mixingNetwork);
    }

    /// <inheritdoc/>
    protected override void OnParametersRestored()
    {
        if (!RestoringSavedState) CopyToTargets();
    }

    private void CopyToTargets()
    {
        CopyNetworkWeights(_agentNetwork, _targetAgentNetwork);
        CopyNetworkWeights(_mixingNetwork, _targetMixingNetwork);
    }

    private int AgentInputSize =>
        _options.StateSize + (_options.IncludeLastAction ? _options.ActionSize : 0) + (_options.IncludeAgentId ? _options.NumAgents : 0);

    private INeuralNetwork<T> CreateAgentNetwork()
        => CreateNetwork(
            AgentInputSize + _options.RnnHiddenDim, _options.ActionSize + _options.RnnHiddenDim,
            new QmixAgentLayer<T>(AgentInputSize, _options.RnnHiddenDim, _options.ActionSize));

    private INeuralNetwork<T> CreateMixingNetwork()
        => CreateNetwork(
            _options.NumAgents + _options.GlobalStateSize, 1,
            new QmixMixingLayer<T>(
                _options.NumAgents, _options.GlobalStateSize, _options.MixingEmbedDim, _options.HypernetLayers, _options.HypernetEmbed));

    // Only the joint step trains the networks, and it clips their gradients together.
    private NeuralNetwork<T> CreateNetwork(int inputSize, int outputSize, ILayer<T> layer)
        => new(
            new NeuralNetworkArchitecture<T>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Medium,
                inputSize: inputSize,
                outputSize: outputSize,
                layers: new List<ILayer<T>> { layer }),
            lossFunction: LossFunction,
            options: new AiDotNet.NeuralNetworks.Options.NeuralNetworkDefaultOptions { MaxGradNorm = 0.0 });

    private static QmixAgentLayer<T> AgentLayer(INeuralNetwork<T> network)
        => (QmixAgentLayer<T>)((NeuralNetworkBase<T>)network).Layers[0];

    private static QmixMixingLayer<T> MixingLayer(INeuralNetwork<T> network)
        => (QmixMixingLayer<T>)((NeuralNetworkBase<T>)network).Layers[0];

    private static Tensor<T> Evaluate(INeuralNetwork<T> network, Tensor<T> input)
    {
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            return network.Predict(input);
    }

    /// <summary>Loads pymarl's RNNAgent and QMixer weights into the live and target networks.</summary>
    internal void LoadTorchWeights(IReadOnlyDictionary<string, double[]> agent, IReadOnlyDictionary<string, double[]> mixer)
    {
        AgentLayer(_agentNetwork).LoadTorch(agent);
        MixingLayer(_mixingNetwork).LoadTorch(mixer);
        CopyToTargets();
    }

    /// <summary>The parameters of the live agent and mixing networks.</summary>
    internal (Vector<T> Agent, Vector<T> Mixer) LiveNetworkParameters()
        => (_agentNetwork.GetParameters(), _mixingNetwork.GetParameters());

    /// <summary>
    /// The probability of a random action: it falls evenly from <c>EpsilonStart</c> to <c>EpsilonEnd</c> over
    /// <c>EpsilonAnnealSteps</c> steps and is fixed within an episode.
    /// </summary>
    public double Epsilon
    {
        get
        {
            if (_options.EpsilonAnnealSteps == 0) return _options.EpsilonEnd;
            double delta = (_options.EpsilonStart - _options.EpsilonEnd) / _options.EpsilonAnnealSteps;
            return Math.Max(_options.EpsilonEnd, _options.EpsilonStart - delta * _episodeStartStep);
        }
    }

    #region Acting

    private void ResetActingState()
    {
        for (int i = 0; i < _options.NumAgents; i++)
        {
            _hidden[i] = new Vector<T>(_options.RnnHiddenDim);
            _lastAction[i] = -1;
        }
    }

    /// <summary>The agent network's rows: an observation, the last action one-hot (-1 = zeros) and the agent's id one-hot.</summary>
    private Tensor<T> AgentInputs(Tensor<T> observations, IEnumerable<int> lastActions, IEnumerable<int> agents)
    {
        var parts = new List<Tensor<T>> { observations };
        if (_options.IncludeLastAction) parts.Add(OneHotRows(lastActions, _options.ActionSize));
        if (_options.IncludeAgentId) parts.Add(OneHotRows(agents, _options.NumAgents));
        return parts.Count == 1 ? observations : Engine.TensorConcatenate(parts.ToArray(), 1);
    }

    private static Tensor<T> OneHotRows(IEnumerable<int> indices, int width)
        => RLTensorOps.Batch(indices.Select(index => index < 0 ? new Vector<T>(width) : RLTensorOps.OneHot<T>(width, index)), width);

    // One step of the agent network from a recurrent state; returns the action values and the next state.
    private (Vector<T> Values, Vector<T> Next) AgentStep(int agentId, Vector<T> observation, int lastAction, Vector<T> hidden)
    {
        var inputs = AgentInputs(Tensor<T>.FromVector(observation, [1, observation.Length]), [lastAction], [agentId]);
        var output = Evaluate(_agentNetwork, Engine.TensorConcatenate([inputs, Tensor<T>.FromVector(hidden, [1, hidden.Length])], 1)).ToVector();
        return (output.GetSubVector(0, _options.ActionSize), output.GetSubVector(_options.ActionSize, _options.RnnHiddenDim));
    }

    /// <summary>One agent's action for its observation; its recurrent state moves on.</summary>
    /// <param name="agentId">The agent, from 0.</param>
    /// <param name="state">What this agent observes.</param>
    /// <param name="training">Whether to take a random action with probability <see cref="Epsilon"/>.</param>
    /// <param name="availableActions">Which actions the agent has now; <c>null</c> means all.</param>
    /// <returns>1 for the action taken, 0 for the others.</returns>
    public Vector<T> SelectActionForAgent(int agentId, Vector<T> state, bool training = true, bool[]? availableActions = null)
    {
        if (agentId < 0 || agentId >= _options.NumAgents)
            throw new ArgumentOutOfRangeException(nameof(agentId), agentId, $"Agent ids run from 0 to {_options.NumAgents - 1}.");
        CheckLength(state, _options.StateSize, nameof(state));
        if (availableActions is not null) CheckMask(availableActions, nameof(availableActions));
        var (values, next) = AgentStep(agentId, state, _lastAction[agentId], _hidden[agentId]);
        _hidden[agentId] = next;
        int action;
        if (training && Random.NextDouble() < Epsilon)
        {
            action = availableActions is null
                ? Random.Next(_options.ActionSize)
                : Enumerable.Range(0, _options.ActionSize).Where(a => availableActions[a]).ElementAt(Random.Next(availableActions.Count(a => a)));
        }
        else
        {
            action = RLTensorOps.ArgMax(availableActions is null ? values : Engine.Add(values, Penalties(availableActions)));
        }

        _lastAction[agentId] = action;
        return RLTensorOps.OneHot<T>(_options.ActionSize, action);
    }

    private Vector<T> Penalties(IEnumerable<bool> available)
        => new Vector<double>(available.Select(has => has ? 0.0 : Unavailable)).AsTensor().Cast<T>().ToVector();

    private void CheckMask(bool[] mask, string name)
    {
        if (mask is null || mask.Length != _options.ActionSize || !mask.Contains(true))
            throw new ArgumentException($"A mask needs {_options.ActionSize} entries, at least one of them true.", name);
    }

    /// <summary>The actions of all agents for a joint observation, or the first agent's for a single one.</summary>
    /// <param name="state">All agents' observations one after another, or one observation.</param>
    /// <param name="training">Whether to explore.</param>
    /// <returns>All agents' one-hot actions one after another, or one.</returns>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
        => ForEveryAgent(state, (agent, observation) => SelectActionForAgent(agent, observation, training));

    /// <summary>The best action for an observation at the start of an episode; no recurrent state is read or changed.</summary>
    /// <param name="input">All agents' observations one after another, or the first agent's.</param>
    /// <returns>All agents' one-hot actions one after another, or one.</returns>
    public override Vector<T> Predict(Vector<T> input)
        => ForEveryAgent(input, (agent, observation) => RLTensorOps.OneHot<T>(
            _options.ActionSize, RLTensorOps.ArgMax(AgentStep(agent, observation, -1, new Vector<T>(_options.RnnHiddenDim)).Values)));

    private Vector<T> ForEveryAgent(Vector<T> state, Func<int, Vector<T>, Vector<T>> act)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (state.Length == _options.StateSize) return act(0, state);
        CheckLength(state, _options.NumAgents * _options.StateSize, nameof(state));
        return RLTensorOps.Concat(Enumerable.Range(0, _options.NumAgents)
            .Select(agent => act(agent, state.GetSubVector(agent * _options.StateSize, _options.StateSize))).ToArray());
    }

    /// <summary>Starts a new episode: the recurrent states are cleared and an unfinished episode is dropped.</summary>
    public override void ResetEpisode()
    {
        ResetActingState();
        _collecting = new Episode();
        _episodeStartStep = _stepCount;
    }

    #endregion

    #region Experience

    /// <summary>Stores one step of the team; the step that ends the episode makes it available to training.</summary>
    /// <param name="agentStates">What every agent observed.</param>
    /// <param name="agentActions">The one-hot action of every agent.</param>
    /// <param name="teamReward">The team's reward.</param>
    /// <param name="nextAgentStates">What every agent observed next.</param>
    /// <param name="globalState">The global state the mixing network sees.</param>
    /// <param name="nextGlobalState">The next global state.</param>
    /// <param name="done">Whether the episode ended here for good.</param>
    /// <param name="truncated">Whether only a time limit stopped it; its last state then still counts.</param>
    /// <param name="availableActions">
    /// Which actions every agent had, or <c>null</c> when they had all. The targets never count on an action that is missing.
    /// </param>
    /// <param name="nextAvailableActions">Which actions every agent has next, or <c>null</c> for all.</param>
    public void StoreMultiAgentExperience(
        List<Vector<T>> agentStates,
        List<Vector<T>> agentActions,
        T teamReward,
        List<Vector<T>> nextAgentStates,
        Vector<T> globalState,
        Vector<T> nextGlobalState,
        bool done,
        bool truncated = false,
        List<bool[]>? availableActions = null,
        List<bool[]>? nextAvailableActions = null)
    {
        var observations = Join(agentStates, _options.StateSize, nameof(agentStates));
        var next = Join(nextAgentStates, _options.StateSize, nameof(nextAgentStates));
        Join(agentActions, _options.ActionSize, nameof(agentActions));
        CheckLength(globalState, _options.GlobalStateSize, nameof(globalState));
        CheckLength(nextGlobalState, _options.GlobalStateSize, nameof(nextGlobalState));
        var mask = Join(availableActions, nameof(availableActions));
        var nextMask = Join(nextAvailableActions, nameof(nextAvailableActions));
        var actions = agentActions.Select(RLTensorOps.ArgMax).ToArray();
        if (mask is not null && actions.Where((action, agent) => !mask[agent * _options.ActionSize + action]).Any())
            throw new ArgumentException("An agent took an action it did not have.", nameof(agentActions));

        _collecting.Observations.Add(observations);
        _collecting.States.Add(globalState.Clone());
        _collecting.Available.Add(mask);
        _collecting.Actions.Add(actions);
        _collecting.Rewards.Add(teamReward);
        _stepCount++;
        // The agents' next inputs carry the actions actually taken.
        actions.CopyTo(_lastAction, 0);
        if (!done && !truncated) return;

        _collecting.Observations.Add(next);
        _collecting.States.Add(nextGlobalState.Clone());
        _collecting.Available.Add(nextMask);
        _collecting.Terminated = done;
        _episodes[_episodeSlot] = _collecting;
        _episodeSlot = (_episodeSlot + 1) % _episodes.Length;
        _episodesInBuffer = Math.Min(_episodesInBuffer + 1, _episodes.Length);
        _completedEpisodes++;
        ResetEpisode();
    }

    /// <summary>Stores a joint step whose observations also are the global state.</summary>
    /// <param name="state">All agents' observations one after another.</param>
    /// <param name="action">All agents' one-hot actions one after another.</param>
    /// <param name="reward">The team's reward.</param>
    /// <param name="nextState">All agents' next observations.</param>
    /// <param name="terminated">Whether the episode ended here for good.</param>
    /// <param name="truncated">Whether only a time limit stopped it.</param>
    public override void StoreExperience(
        Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool terminated, bool truncated)
    {
        int joint = _options.NumAgents * _options.StateSize;
        CheckLength(state, joint, nameof(state));
        CheckLength(action, _options.NumAgents * _options.ActionSize, nameof(action));
        CheckLength(nextState, joint, nameof(nextState));
        if (_options.GlobalStateSize != joint)
            throw new InvalidOperationException(
                $"The joint observation has {joint} values and GlobalStateSize is {_options.GlobalStateSize}. Make them equal, or pass " +
                $"the global state to {nameof(StoreMultiAgentExperience)}.");
        StoreMultiAgentExperience(
            Split(state, _options.StateSize), Split(action, _options.ActionSize), reward, Split(nextState, _options.StateSize),
            state, nextState, terminated, truncated && !terminated);
    }

    /// <inheritdoc/>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
        => StoreExperience(state, action, reward, nextState, done, truncated: false);

    private List<Vector<T>> Split(Vector<T> joint, int size)
        => Enumerable.Range(0, _options.NumAgents).Select(agent => joint.GetSubVector(agent * size, size)).ToList();

    private Vector<T> Join(List<Vector<T>> parts, int size, string name)
    {
        if (parts is null) throw new ArgumentNullException(name);
        if (parts.Count != _options.NumAgents || parts.Any(part => part is null || part.Length != size))
            throw new ArgumentException($"{_options.NumAgents} vectors of {size} values are needed, one per agent.", name);
        return RLTensorOps.Concat(parts.ToArray());
    }

    private bool[]? Join(List<bool[]>? masks, string name)
    {
        if (masks is null) return null;
        if (masks.Count != _options.NumAgents) throw new ArgumentException($"{_options.NumAgents} masks are needed, one per agent.", name);
        foreach (var mask in masks) CheckMask(mask, name);
        return masks.SelectMany(mask => mask).ToArray();
    }

    private void CheckLength(Vector<T> vector, int length, string name)
    {
        if (vector is null) throw new ArgumentNullException(name);
        if (vector.Length != length)
            throw new ArgumentException(
                $"{length} values are needed for {_options.NumAgents} agents, not {vector.Length}. Steps of the team are stored " +
                $"with {nameof(StoreMultiAgentExperience)}.", name);
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        int[] layout = [];
        state.Declare("QMIXAgent.episodeLayout", () => SavedEpisodes().SelectMany(Layout).ToArray(), value => layout = value ?? []);
        state.Declare("QMIXAgent.episodeRows", EpisodeRows, value => RestoreEpisodes(layout, value));
        state.Declare("QMIXAgent.recurrentStates", () => (Tensor<T>?)RLTensorOps.StackRows(_hidden), value =>
        {
            if (value is not null) RLTensorOps.Rows(value, _options.NumAgents).CopyTo(_hidden);
        });
        state.Declare("QMIXAgent.lastActions", () => (int[]?)_lastAction, value => value?.CopyTo(_lastAction, 0));
    }

    // The finished episodes in slot order, then the one being collected.
    private IEnumerable<Episode> SavedEpisodes() => _episodes.OfType<Episode>().Append(_collecting);

    // Its length, whether it terminated, how many observations it has, the actions step by step, then for each observation
    // a 1 and the masks or a 0.
    private static IEnumerable<int> Layout(Episode episode)
        => new[] { episode.Length, episode.Terminated ? 1 : 0, episode.Observations.Count }
            .Concat(episode.Actions.SelectMany(actions => actions))
            .Concat(episode.Available.SelectMany(mask =>
                mask is null ? [0] : mask.Select(has => has ? 1 : 0).Prepend(1)));

    // A row for each observation: every agent's observation, the state and the reward (0 in an episode's last).
    private Tensor<T>? EpisodeRows()
    {
        var rows = SavedEpisodes().SelectMany(episode => episode.Observations.Select((observation, t) => RLTensorOps.Concat(
            observation, episode.States[t], Vector<T>.CreateDefault(1, t < episode.Length ? episode.Rewards[t] : NumOps.Zero)))).ToList();
        return rows.Count == 0 ? null : RLTensorOps.StackRows(rows);
    }

    private void RestoreEpisodes(int[] layout, Tensor<T>? rows)
    {
        int agents = _options.NumAgents, joint = agents * _options.StateSize, states = _options.GlobalStateSize;
        if (rows is not null && (rows.Rank != 2 || rows.Shape[1] != joint + states + 1))
            throw new InvalidDataException("The saved QMIX episodes do not fit the agent's options.");
        var stored = rows is null ? [] : RLTensorOps.Rows(rows, rows.Shape[0]);
        int read = 0, row = 0;
        T[] rewards = rows is null ? [] : Engine.TensorSlice(rows, [0, joint + states], [stored.Count, 1]).ToVector().ToArray();

        var decoded = new Episode?[_episodes.Length];
        var collecting = new Episode();
        for (int slot = 0; read < layout.Length; slot++)
        {
            var header = Next(3);
            int length = header[0], observations = header[2];
            bool finished = observations == length + 1;
            Expect(length >= 0 && (finished ? slot < _episodes.Length && length > 0 : observations == length)
                && observations <= stored.Count - row);
            var episode = new Episode { Terminated = header[1] != 0 };
            for (int t = 0; t < length; t++)
            {
                var actions = Next(agents);
                Expect(actions.All(action => action >= 0 && action < _options.ActionSize));
                episode.Actions.Add(actions);
                episode.Rewards.Add(rewards[row + t]);
            }

            for (int t = 0; t < observations; t++, row++)
            {
                episode.Observations.Add(stored[row].GetSubVector(0, joint));
                episode.States.Add(stored[row].GetSubVector(joint, states));
                episode.Available.Add(Next(1)[0] == 0 ? null : Next(agents * _options.ActionSize).Select(has => has != 0).ToArray());
            }

            if (finished) decoded[slot] = episode;
            else collecting = episode;
        }

        Expect(row == stored.Count);
        decoded.CopyTo(_episodes, 0);
        _collecting = collecting;

        int[] Next(int count)
        {
            Expect(count <= layout.Length - read);
            read += count;
            return layout.Skip(read - count).Take(count).ToArray();
        }

        static void Expect(bool valid)
        {
            if (!valid) throw new InvalidDataException("The saved QMIX episodes are damaged.");
        }
    }

    // pymarl's ReplayBuffer.sample: the buffer in slot order when it holds exactly a batch, else a batch drawn without
    // replacement.
    private List<Episode> SampleEpisodes()
    {
        int batch = _options.BatchSize;
        var stored = _episodes.OfType<Episode>().ToList();
        if (stored.Count > batch)
        {
            for (int i = 0; i < batch; i++)
            {
                int j = i + Random.Next(stored.Count - i);
                (stored[i], stored[j]) = (stored[j], stored[i]);
            }
        }

        return stored.GetRange(0, batch);
    }

    #endregion

    #region Training

    /// <summary>
    /// One update on a batch of episodes, once for every episode completed since the last call and only when the buffer holds
    /// a batch; otherwise nothing.
    /// </summary>
    /// <returns>The loss, or zero when there was no update.</returns>
    public override T Train()
    {
        if (_completedEpisodes == _trainedAtEpisode || _episodesInBuffer < _options.BatchSize) return NumOps.Zero;
        _trainedAtEpisode = _completedEpisodes;

        var batch = SampleEpisodes();
        int b = batch.Count, n = _options.NumAgents, actions = _options.ActionSize, s = _options.GlobalStateSize;
        int h = _options.RnnHiddenDim, d = AgentInputSize, steps = batch.Max(episode => episode.Length), rows = b * n;

        // Agent inputs [B n, D] and states [B, S] for t = 0..T; past an episode's end they are zero, as pymarl pads them.
        var noObservation = new Vector<T>(n * _options.StateSize);
        var noState = new Vector<T>(s);
        var noActions = Enumerable.Repeat(-1, n).ToArray();
        var inputs = Enumerable.Range(0, steps + 1).Select(t => AgentInputs(
            Engine.Reshape(RLTensorOps.Batch(
                batch.Select(episode => t <= episode.Length ? episode.Observations[t] : noObservation), noObservation.Length), [rows, _options.StateSize]),
            batch.SelectMany(episode => t >= 1 && t <= episode.Length ? episode.Actions[t - 1] : noActions),
            Enumerable.Range(0, rows).Select(row => row % n))).ToArray();
        var states = Enumerable.Range(0, steps + 1)
            .Select(t => RLTensorOps.Batch(batch.Select(episode => t <= episode.Length ? episode.States[t] : noState), s)).ToArray();

        var targets = Targets(batch, steps, inputs, states);
        var mask = PerStep(batch, steps, (episode, t) => NumOps.One);
        double scale = _options.MeanLoss ? 1.0 / batch.Sum(episode => episode.Length) : 1.0;

        // The step's data, in the order the loss reads it: per step its agent inputs, chosen actions and state; then
        // the targets, the mask and the loss scale.
        var data = new List<Tensor<T>>(3 * steps + 3);
        for (int t = 0; t < steps; t++)
        {
            data.Add(inputs[t]);
            data.Add(OneHotRows(batch.SelectMany(episode => t < episode.Length ? episode.Actions[t] : noActions), actions));
            data.Add(states[t]);
        }

        data.Add(Tensor<T>.FromVector(targets, [steps * b, 1]));
        data.Add(Tensor<T>.FromVector(mask, [steps * b, 1]));
        data.Add(Tensor<T>.FromVector(Vector<T>.CreateDefault(1, NumOps.FromDouble(scale)), [1, 1]));
        var packed = StepInputPacking<T>.Pack(data.ToArray());

        var agentBase = (NeuralNetworkBase<T>)_agentNetwork;
        var mixBase = (NeuralNetworkBase<T>)_mixingNetwork;
        Tensor<T> Loss(Tensor<T> step)
        {
            int offset = 0;
            Tensor<T> Next(int r, int c)
            {
                var slice = StepInputPacking<T>.Slice(step, offset, new[] { r, c });
                offset += r * c;
                return slice;
            }
            var state = new Tensor<T>(new[] { rows, h });
            var mixInputs = new Tensor<T>[steps];
            for (int t = 0; t < steps; t++)
            {
                var x = Next(rows, d);
                var output = agentBase.ForwardForTraining(Engine.TensorConcatenate(new[] { x, state }, 1));
                var values = Engine.TensorSlice(output, new[] { 0, 0 }, new[] { rows, actions });
                state = Engine.TensorSlice(output, new[] { 0, actions }, new[] { rows, h });
                var picked = Engine.ReduceSum(Engine.TensorMultiply(values, Next(rows, actions)), new[] { 1 }, keepDims: true);
                mixInputs[t] = Engine.TensorConcatenate(new[] { Engine.Reshape(picked, new[] { b, n }), Next(b, s) }, 1);
            }
            var qTotal = Engine.Reshape(mixBase.ForwardForTraining(Engine.TensorConcatenate(mixInputs, 0)), new[] { steps * b, 1 });
            var goals = Next(steps * b, 1);
            var weights = Next(steps * b, 1);
            var td = Engine.TensorMultiply(Engine.TensorSubtract(qTotal, goals), weights);
            var sum = Engine.ReduceSum(Engine.TensorMultiply(td, td), new[] { 0, 1 }, keepDims: true);
            return Engine.ReduceSum(Engine.TensorMultiply(sum, Next(1, 1)), new[] { 0, 1 }, keepDims: false);
        }

        var layers = agentBase.Layers.Concat(mixBase.Layers).ToList();
        var stepper = _stepper ??= new TapeTrainingStepper<T>(this);
        T loss = stepper.Step(new FusedTrainingStepRequest<T>
        {
            Layers = layers.OfType<ITrainableLayer<T>>().ToList(),
            Input = packed,
            Target = packed,
            Forward = Loss,
            ComputeLoss = (value, _) => value,
            Optimizer = _jointOptimizer ??= _options.OptimizerFactory?.Invoke() ?? CreatePaperOptimizer(),
            ExtraParameters = TapeTrainingStep<T>.CollectParameters(layers),
            ModelGradientClip = _options.MaxGradientNorm,
        });
        TrainingSteps++;
        LossHistory.Add(loss);

        // pymarl's QLearner: the targets follow every TargetUpdateFrequency episodes, after the step.
        int episodeIndex = _completedEpisodes - 1;
        if (episodeIndex - _lastTargetUpdateEpisode >= _options.TargetUpdateFrequency)
        {
            CopyToTargets();
            _lastTargetUpdateEpisode = episodeIndex;
        }
        return loss;
    }

    // One value per step and episode, step by step; 0 past an episode's end.
    private Vector<T> PerStep(List<Episode> batch, int steps, Func<Episode, int, T> value)
        => Vector<T>.FromEnumerable(Enumerable.Range(0, steps).SelectMany(t =>
            batch.Select(episode => t < episode.Length ? value(episode, t) : NumOps.Zero)));

    // r + gamma * the target networks' mix of every agent's best next value; with double Q the live network picks the actions.
    private Vector<T> Targets(List<Episode> batch, int steps, Tensor<T>[] inputs, Tensor<T>[] states)
    {
        int b = batch.Count, n = _options.NumAgents, rows = b * n;
        var values = Unroll(_targetAgentNetwork, batch, inputs);
        var pickers = _options.DoubleQ ? Unroll(_agentNetwork, batch, inputs) : values;
        var mixInputs = Enumerable.Range(1, steps).Select(t =>
        {
            var best = RLTensorOps.Rows(pickers[t], rows).Select(RLTensorOps.ArgMax).ToList();
            var picked = RLTensorOps.PickPerRow(values[t], rows, _options.ActionSize, best);
            return Engine.TensorConcatenate([Tensor<T>.FromVector(picked, [b, n]), states[t]], 1);
        }).ToArray();
        var totals = Evaluate(_targetMixingNetwork, Engine.TensorConcatenate(mixInputs, 0)).ToVector();
        var rewards = PerStep(batch, steps, (episode, t) => episode.Rewards[t]);
        var discounts = PerStep(batch, steps, (episode, t) =>
            episode.Terminated && t == episode.Length - 1 ? NumOps.Zero : DiscountFactor);
        return Engine.Add(rewards, Engine.Multiply(discounts, totals));
    }

    // The network's action values [B n, A] at every step, unrolled from a zero state; an action that is missing gets -1e9.
    private Tensor<T>[] Unroll(INeuralNetwork<T> network, List<Episode> batch, Tensor<T>[] inputs)
    {
        int rows = inputs[0].Shape[0], h = _options.RnnHiddenDim, actions = _options.ActionSize;
        var values = new Tensor<T>[inputs.Length];
        var state = new Tensor<T>([rows, h]);
        for (int t = 0; t < inputs.Length; t++)
        {
            var output = Evaluate(network, Engine.TensorConcatenate([inputs[t], state], 1));
            state = Engine.TensorSlice(output, [0, actions], [rows, h]);
            values[t] = Engine.TensorSlice(output, [0, 0], [rows, actions]);
            var masks = batch.Select(episode => t <= episode.Length ? episode.Available[t] : null).ToList();
            if (masks.All(mask => mask is null)) continue;
            var penalties = Penalties(masks.SelectMany(mask => mask ?? Enumerable.Repeat(true, _options.NumAgents * actions)));
            values[t] = Engine.TensorAdd(values[t], Tensor<T>.FromVector(penalties, [rows, actions]));
        }

        return values;
    }

    /// <inheritdoc/>
    public override void ApplyGradients(Vector<T> gradients, T learningRate)
        => throw new NotSupportedException($"{GetType().Name} trains its networks on whole episodes. Use Train().");

    #endregion

    /// <inheritdoc/>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["Steps"] = NumOps.FromDouble(_stepCount);
        metrics["Episodes"] = NumOps.FromDouble(_completedEpisodes);
        metrics["ReplayBufferSize"] = NumOps.FromDouble(_episodesInBuffer);
        metrics["Epsilon"] = NumOps.FromDouble(Epsilon);
        return metrics;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["ModelName"] = "QMIX",
                ["NumAgents"] = _options.NumAgents,
                ["StateSize"] = _options.StateSize,
                ["ActionSize"] = _options.ActionSize,
                ["GlobalStateSize"] = _options.GlobalStateSize,
                ["RnnHiddenDim"] = _options.RnnHiddenDim,
                ["MixingEmbedDim"] = _options.MixingEmbedDim,
                ["HypernetLayers"] = _options.HypernetLayers,
            },
        };
    }
}
