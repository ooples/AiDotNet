using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using AiDotNet.Validation;

namespace AiDotNet.ReinforcementLearning.Agents.MADDPG;

/// <summary>
/// Multi-Agent Deep Deterministic Policy Gradient (MADDPG) agent for cooperative
/// and competitive multi-agent reinforcement learning with continuous action spaces.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MADDPG extends DDPG to multi-agent settings with centralized training
/// and decentralized execution.
/// </para>
/// <para><b>For Beginners:</b>
/// MADDPG enables multiple agents to learn together in shared environments.
/// During training, critics can "see" all agents' actions (centralized),
/// but during execution, each agent acts independently (decentralized).
///
/// Key features:
/// - **Centralized Critics**: Observe all agents during training
/// - **Decentralized Actors**: Independent policies per agent
/// - **Continuous Actions**: Based on DDPG
/// - **Cooperative or Competitive**: Handles both settings
///
/// Think of it like: Team sports where players practice together seeing
/// everyone's moves, but during games each makes independent decisions.
///
/// Examples: Robot swarms, traffic control, multi-player games
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a multi-agent DDPG system with 3 cooperative agents
/// var options = new MADDPGOptions&lt;double&gt; { NumAgents = 3, ActorLearningRate = 0.001 };
/// var agent = new MADDPGAgent&lt;double&gt;(options);
///
/// // Each agent selects a continuous action from its observation
/// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2, 0.8, -0.1, 0.4, 0.6 });
/// var action = agent.SelectAction(state);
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
public partial class MADDPGAgent<T> : DeepReinforcementLearningAgentBase<T>
{

    /// <inheritdoc />
    /// <remarks>Actors, then critics, then TARGET actors, in the order the hand-written concatenation walked them. Including the target actors is unusual -- most agents treat a target as a derived copy and leave it out -- but it is what this agent serialized, and changing membership would change the vector length and invalidate its checkpoints.</remarks>
    protected override void RegisterComponents()
    {
        foreach (var network in _actorNetworks) RegisterParameterComponent(network);
        foreach (var network in _criticNetworks) RegisterParameterComponent(network);
        foreach (var network in _targetActorNetworks) RegisterParameterComponent(network);
        foreach (var network in _targetCriticNetworks) RegisterParameterComponent(network);
    }
    private MADDPGOptions<T> _options;

    // Networks for each agent
    private List<INeuralNetwork<T>> _actorNetworks;
    [Buffer]
    private List<INeuralNetwork<T>> _targetActorNetworks;
    private List<INeuralNetwork<T>> _criticNetworks;
    [Buffer]
    private List<INeuralNetwork<T>> _targetCriticNetworks;

    [ExternalState]
    private readonly UniformReplayBuffer<T, Vector<T>, Vector<T>> _replayBuffer;
    private int _stepCount;
    private long _updates;

    // Actor-update hyperparameters (named rather than magic literals). ActorGradientStepSize is the
    // deterministic-policy-gradient ascent step; ActorFiniteDifferenceEpsilon is the central
    // finite-difference interval used to estimate ∇_{a_i} Q_i (Lowe et al. 2017).
    private const double ActorGradientStepSize = 0.05;
    private const double ActorFiniteDifferenceEpsilon = 1e-3;

    // Track per-agent rewards for competitive/mixed-motive scenarios
    // Maps experience index to array of per-agent rewards
    private Dictionary<int, Vector<T>> _perAgentRewards;

    public MADDPGAgent() : this(new MADDPGOptions<T>()) { }

    /// <summary>Initializes a new instance with the given options.</summary>
    /// <param name="options">The agent's configuration. Its <see cref="MADDPGOptions{T}.OptimizerFactory"/>, when set,
    /// supplies every actor's and critic's optimizer.</param>
    public MADDPGAgent(MADDPGOptions<T> options)
        : base(options)
    {
        Guard.NotNull(options);
        _options = options;
        Options = _options;
        _options.Validate();
        _stepCount = 0;
        _replayBuffer = new UniformReplayBuffer<T, Vector<T>, Vector<T>>(_options.ReplayBufferSize, Random.Next());
        _perAgentRewards = new Dictionary<int, Vector<T>>();

        // Initialize networks directly in constructor
        _actorNetworks = new List<INeuralNetwork<T>>();
        _targetActorNetworks = new List<INeuralNetwork<T>>();
        _criticNetworks = new List<INeuralNetwork<T>>();
        _targetCriticNetworks = new List<INeuralNetwork<T>>();

        for (int i = 0; i < _options.NumAgents; i++)
        {
            // Actor: state -> action (per agent)
            var actor = CreateActorNetwork();
            var targetActor = CreateActorNetwork();
            CopyNetworkWeights(actor, targetActor);

            _actorNetworks.Add(actor);
            _targetActorNetworks.Add(targetActor);

            // Critic: (all states, all actions) -> Q-value (centralized)
            var critic = CreateCriticNetwork();
            var targetCritic = CreateCriticNetwork();
            CopyNetworkWeights(critic, targetCritic);

            _criticNetworks.Add(critic);
            _targetCriticNetworks.Add(targetCritic);

            // Register networks with base class
            Networks.Add(actor);
            Networks.Add(targetActor);
            Networks.Add(critic);
            Networks.Add(targetCritic);
        }
    }

    // openai/maddpg 3ceefa0, common/tf_util.py, minimize_and_clip: tf.clip_by_norm on the gradient of each variable.
    // An optimizer from the caller's factory decides about clipping itself.
    private NeuralNetwork<T> CreateNetwork(NeuralNetworkArchitecture<T> architecture, T learningRate) => new(
        architecture,
        optimizer: _options.OptimizerFactory?.Invoke() ?? CreateNetworkOptimizer(learningRate, GradientClip(_options.MaxGradientNorm)),
        lossFunction: _options.LossFunction)
    {
        ClipsEachParameterSeparately = _options.OptimizerFactory is null,
    };

    private INeuralNetwork<T> CreateActorNetwork()
    {
        // Create layers
        var layers = new List<ILayer<T>>();

        // Input layer
        layers.Add(new DenseLayer<T>(_options.ActorHiddenLayers[0], (IActivationFunction<T>)new ReLUActivation<T>()));

        // Hidden layers
        for (int i = 1; i < _options.ActorHiddenLayers.Count; i++)
        {
            layers.Add(new DenseLayer<T>(_options.ActorHiddenLayers[i], (IActivationFunction<T>)new ReLUActivation<T>()));
        }

        // Output layer with Tanh for continuous actions
        // Issue #1 fix: DenseLayer constructor automatically applies Xavier/Glorot weight initialization
        layers.Add(new DenseLayer<T>(_options.ActionSize, (IActivationFunction<T>)new TanhActivation<T>()));

        var architecture = new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Medium,
            inputSize: _options.StateSize,
            outputSize: _options.ActionSize,
            layers: layers)
        {
            RandomSeed = NextNetworkInitializationSeed(),
        };

        return CreateNetwork(architecture, _options.ActorLearningRate);
    }

    private INeuralNetwork<T> CreateCriticNetwork()
    {
        // Centralized critic: observes all agents' states and actions
        int inputSize = (_options.StateSize + _options.ActionSize) * _options.NumAgents;

        // Create layers
        var layers = new List<ILayer<T>>();

        // Input layer
        layers.Add(new DenseLayer<T>(_options.CriticHiddenLayers[0], (IActivationFunction<T>)new ReLUActivation<T>()));

        // Hidden layers
        for (int i = 1; i < _options.CriticHiddenLayers.Count; i++)
        {
            layers.Add(new DenseLayer<T>(_options.CriticHiddenLayers[i], (IActivationFunction<T>)new ReLUActivation<T>()));
        }

        // Output layer (Q-value)
        layers.Add(new DenseLayer<T>(1, (IActivationFunction<T>)new IdentityActivation<T>()));

        var architecture = new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Medium,
            inputSize: inputSize,
            outputSize: 1,
            layers: layers)
        {
            RandomSeed = NextNetworkInitializationSeed(),
        };

        return CreateNetwork(architecture, _options.CriticLearningRate);
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        ReplayBufferPersistence.Declare(state, "MADDPGAgent.replay", () => _replayBuffer);
    }

    /// <summary>
    /// Selects an action for a specific agent from its own actor network.
    /// </summary>
    /// <param name="agentId">The agent's index, in [0, NumAgents).</param>
    /// <param name="state">The agent's local observation.</param>
    /// <param name="training">Whether to add exploration noise.</param>
    /// <returns>The agent's action.</returns>
    public Vector<T> SelectActionForAgent(int agentId, Vector<T> state, bool training = true)
    {
        if (agentId < 0 || agentId >= _options.NumAgents)
        {
            throw new ArgumentException($"Invalid agent ID: {agentId}");
        }

        var inputTensor = Tensor<T>.FromVector(state);
        var actionTensor = _actorNetworks[agentId].Predict(inputTensor);
        var action = actionTensor.ToVector();

        if (training)
        {
            // Add exploration noise: clip(a + N(0, sigma), -1, 1), one draw per dimension in order
            var engine = AiDotNetEngine.Current;
            var noise = RLTensorOps.NormalRandom(Random, action.Length, NumOps.Zero, NumOps.FromDouble(_options.ExplorationNoise));
            action = engine.Clamp(engine.Add(action, noise), NumOps.FromDouble(-1), NumOps.FromDouble(1));
        }

        return action;
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
    {
        // Default to agent 0
        return SelectActionForAgent(0, state, training);
    }

    /// <summary>
    /// Store multi-agent experience with per-agent reward tracking.
    /// </summary>
    /// <remarks>
    /// Stores individual rewards for each agent to support both cooperative and
    /// competitive/mixed-motive scenarios. For backward compatibility, also stores
    /// an averaged reward in the experience.
    ///
    /// The per-agent rewards are stored keyed by the buffer index where the experience
    /// will be placed. This accounts for the circular buffer behavior when capacity is reached.
    /// </remarks>
    public void StoreMultiAgentExperience(
        List<Vector<T>> states,
        List<Vector<T>> actions,
        List<T> rewards,
        List<Vector<T>> nextStates,
        bool done)
    {
        // Concatenate all agents' observations for centralized storage
        var jointState = ConcatenateVectors(states);
        var jointAction = ConcatenateVectors(actions);
        var jointNextState = ConcatenateVectors(nextStates);

        // Compute the buffer index where this experience will be stored
        // This accounts for circular buffer behavior: if buffer is not full, index = Count
        // If buffer is full, the circular position is used (which we approximate here)
        int bufferIndex;
        if (_replayBuffer.Count < _replayBuffer.Capacity)
        {
            // Buffer not full yet, experience goes at the end
            bufferIndex = _replayBuffer.Count;
        }
        else
        {
            // Buffer is full, circular overwrite - use modulo to find position
            // Note: We approximate the position since we don't have access to internal _position field
            // This works because experiences are added sequentially
            bufferIndex = _stepCount % _replayBuffer.Capacity;
        }

        // Store per-agent rewards at the buffer index for competitive/mixed-motive scenarios
        _perAgentRewards[bufferIndex] = Vector<T>.FromEnumerable(rewards);

        // Also compute average reward for cooperative scenarios (backward compatibility)
        T rewardSum = rewards.Count == 0 ? NumOps.Zero : AiDotNetEngine.Current.Sum(Vector<T>.FromEnumerable(rewards));
        T avgReward = NumOps.Divide(rewardSum, NumOps.FromDouble(rewards.Count));

        _replayBuffer.Add(new Experience<T, Vector<T>, Vector<T>>(jointState, jointAction, avgReward, jointNextState, done));
        _stepCount++;
    }

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
        => StoreExperience(state, action, reward, nextState, done, truncated: false);

    /// <inheritdoc />
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        // Clear any per-agent reward override left at this buffer position by an earlier joint
        // transition. _perAgentRewards is keyed only by replay index, so without this a scalar
        // transition that reuses a circular-buffer slot would inherit the previous occupant's STALE
        // per-agent rewards in Train(). Index computed exactly as StoreMultiAgentExperience does.
        int bufferIndex = _replayBuffer.Count < _replayBuffer.Capacity
            ? _replayBuffer.Count
            : _stepCount % _replayBuffer.Capacity;
        _perAgentRewards.Remove(bufferIndex);

        _replayBuffer.Add(new Experience<T, Vector<T>, Vector<T>>(state, action, reward, nextState, terminated)
        {
            Truncated = truncated && !terminated,
        });
        _stepCount++;
    }

    /// <summary>
    /// Performs a one-shot supervised update for the training/test harness.
    /// </summary>
    /// <remarks>
    /// MADDPG trains on JOINT transitions across all agents (centralized critic over the concatenated
    /// per-agent states and actions), so the shared single-transition adapter — which supplies one
    /// agent's state and a one-hot action — cannot drive it. We synthesize a valid joint transition:
    /// use this state for every agent, take each agent's own continuous action, derive a bounded scalar
    /// reward from the supervised target, store it via <see cref="StoreMultiAgentExperience"/>, and run
    /// a MADDPG update.
    /// </remarks>
    public override void Train(Vector<T> state, Vector<T> target)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (target.Length == 0)
            throw new ArgumentException("target must contain at least one element.", nameof(target));

        // mean of the supervised target
        T reward = NumOps.Divide(AiDotNetEngine.Current.Sum(target), NumOps.FromDouble(target.Length));

        int numAgents = _options.NumAgents;
        var states = new List<Vector<T>>(numAgents);
        var actions = new List<Vector<T>>(numAgents);
        var rewards = new List<T>(numAgents);
        var nextStates = new List<Vector<T>>(numAgents);
        for (int a = 0; a < numAgents; a++)
        {
            states.Add(state);
            actions.Add(SelectActionForAgent(a, state, training: true));
            rewards.Add(reward);
            nextStates.Add(state);
        }

        StoreMultiAgentExperience(states, actions, rewards, nextStates, done: false);

        SupervisedUpdateRequested = true;
        try
        {
            Train();
        }
        finally
        {
            SupervisedUpdateRequested = false;
        }
    }

    /// <inheritdoc />
    public override T Train()
    {
        // A supervised one-shot Train(state, target) call bypasses the autonomous-exploration warmup
        // and trains on the samples gathered so far (clamped to the buffer); autonomous stepping still
        // respects warmup.
        int effectiveBatchSize = SupervisedUpdateRequested
            ? System.Math.Min(_options.BatchSize, _replayBuffer.Count)
            : _options.BatchSize;
        if ((!SupervisedUpdateRequested && _replayBuffer.Count < _options.WarmupSteps)
            || effectiveBatchSize <= 0
            || _replayBuffer.Count < effectiveBatchSize)
        {
            return NumOps.Zero;
        }

        // Sample batch with indices to retrieve per-agent rewards
        var (batch, indices) = _replayBuffer.SampleWithIndices(effectiveBatchSize);
        int n = batch.Count;
        int numAgents = _options.NumAgents;
        int sd = _options.StateSize;
        int ad = _options.ActionSize;
        int criticIn = (sd + ad) * numAgents;
        T gamma = DiscountFactor;

        // MADDPG trains on JOINT transitions stored by StoreMultiAgentExperience: the state is the
        // concatenation of every agent's observation and the action of every agent's action. Validate
        // EVERY sampled item (not just batch[0]) and fail loudly on a non-joint transition (e.g. a
        // single-agent vector passed through the generic StoreExperience) rather than silently
        // no-op'ing or indexing out of bounds deep in the per-agent loops below.
        int expectedJointState = numAgents * sd;
        int expectedJointAction = numAgents * ad;
        if (n == 0)
        {
            return NumOps.Zero;
        }
        for (int i = 0; i < n; i++)
        {
            var item = batch[i];
            if (item.State.Length != expectedJointState ||
                item.NextState.Length != expectedJointState ||
                item.Action.Length != expectedJointAction)
            {
                throw new InvalidOperationException(
                    $"{nameof(MADDPGAgent<T>)}.{nameof(Train)} requires joint transitions stored via " +
                    $"{nameof(StoreMultiAgentExperience)}. Batch item {i} has state/action/next-state " +
                    $"lengths {item.State.Length}/{item.Action.Length}/{item.NextState.Length}; expected " +
                    $"{expectedJointState}/{expectedJointAction}/{expectedJointState}.");
            }
        }

        var agentLosses = new List<T>(numAgents);
        _updates++;
        bool targetsFollow = _updates % Math.Max(1, _options.TargetUpdateFrequency) == 0;

        // Per-agent centralized-critic + decentralized-actor update (Lowe et al. 2017).
        for (int agentId = 0; agentId < numAgents; agentId++)
        {
            agentLosses.Add(TrainAgent(agentId, batch, indices, gamma));

            if (!targetsFollow) continue;

            // Soft update target networks
            SoftUpdateTargetNetwork(_actorNetworks[agentId], _targetActorNetworks[agentId]);
            SoftUpdateTargetNetwork(_criticNetworks[agentId], _targetCriticNetworks[agentId]);
        }

        T totalLoss = AiDotNetEngine.Current.Sum(Vector<T>.FromEnumerable(agentLosses));
        return NumOps.Divide(totalLoss, NumOps.FromDouble(_options.NumAgents * 2));
    }

    /// <summary>
    /// One agent's centralized-critic and decentralized-actor update on the sampled joint batch; returns the
    /// critic loss plus the actor loss.
    /// </summary>
    private T TrainAgent(int agentId, List<Experience<T, Vector<T>, Vector<T>>> batch, IReadOnlyList<int> indices, T gamma)
    {
        var engine = AiDotNetEngine.Current;
        int n = batch.Count;
        int numAgents = _options.NumAgents;
        int sd = _options.StateSize;
        int ad = _options.ActionSize;
        int criticIn = (sd + ad) * numAgents;

        // --- Centralized critic update: y = r_i + gamma*(1-done)*Q'_i(x', a'_1..a'_N),
        // a'_j = mu'_j(o'_j). Regress critic_i toward y on the stored (x, a_1..a_N). ---
        // Each target actor runs once on its agents' next observations for the whole batch.
        var nextActionsPerAgent = Enumerable.Range(0, numAgents)
            .Select(j => RLTensorOps.Rows(
                _targetActorNetworks[j].Predict(RLTensorOps.Batch(batch.Select(exp => exp.NextState.GetSubVector(j * sd, sd)), sd)), n))
            .ToList();
        var targetCriticInputs = RLTensorOps.Batch(
            batch.Select((exp, row) => RLTensorOps.Concat(
                new[] { exp.NextState }.Concat(nextActionsPerAgent.Select(actions => RLTensorOps.Head(actions[row], ad))).ToArray())),
            criticIn);
        var qNext = RLTensorOps.FirstColumn(_targetCriticNetworks[agentId].Predict(targetCriticInputs), n);
        var agentRewards = Vector<T>.FromEnumerable(batch.Select((exp, row) => AgentReward(exp, indices[row], agentId)));
        var done = batch.Select(exp => exp.Done).ToArray();
        var yTargets = new Tensor<T>([n, 1], RLTensorOps.TdTargets(agentRewards, qNext, done, gamma));

        var criticInputs = RLTensorOps.Batch(batch.Select(exp => ConcatTwo(exp.State, exp.Action)), criticIn);
        _criticNetworks[agentId].Train(criticInputs, yTargets);
        T criticLoss = _criticNetworks[agentId].GetLastLoss();

        // --- Decentralized actor update via the deterministic policy gradient: improve a_i in
        // the direction ∇_{a_i} Q_i (estimated by central finite differences, holding the other
        // agents' actions fixed), then train actor_i toward the improved action. ---
        T step = NumOps.FromDouble(ActorGradientStepSize);
        T lowerBound = NumOps.FromDouble(-1.0);
        T upperBound = NumOps.FromDouble(1.0);
        var actorInputs = RLTensorOps.Batch(batch.Select(exp => SliceVector(exp.State, agentId * sd, sd)), sd);
        var currentActions = RLTensorOps.Rows(_actorNetworks[agentId].Predict(actorInputs), n);
        var actorTargets = RLTensorOps.Batch(
            batch.Select((exp, row) => engine.Clamp(
                engine.Add(currentActions[row], engine.Multiply(OwnActionGradient(agentId, exp, currentActions[row]), step)),
                lowerBound, upperBound)),
            ad);
        _actorNetworks[agentId].Train(actorInputs, actorTargets);
        T actorLoss = _actorNetworks[agentId].GetLastLoss();

        return NumOps.Add(criticLoss, actorLoss);
    }

    /// <summary>
    /// Agent <paramref name="agentId"/>'s reward for a sampled transition: its per-agent override when the joint
    /// transition stored one, else the averaged scalar reward.
    /// </summary>
    private T AgentReward(Experience<T, Vector<T>, Vector<T>> exp, int replayIndex, int agentId)
    {
        if (!_perAgentRewards.TryGetValue(replayIndex, out var pr))
        {
            return exp.Reward;
        }

        // A per-agent reward override must cover EVERY agent; a partial list would
        // silently fall back to the averaged scalar reward for the later agents and
        // train their critics on inconsistent targets. Reject it loudly instead.
        if (pr.Length != _options.NumAgents)
        {
            throw new InvalidOperationException(
                $"Per-agent reward override for replay index {replayIndex} contains {pr.Length} " +
                $"rewards; expected {_options.NumAgents}.");
        }

        return pr[agentId];
    }

    /// <summary>
    /// ∇_{a_i} Q_i(x, a) by central finite differences on agent i's action slot, with that slot holding the current
    /// actor output and the other agents' actions fixed; all 2 * ActionSize probes in one batched critic forward.
    /// </summary>
    private Vector<T> OwnActionGradient(int agentId, Experience<T, Vector<T>, Vector<T>> exp, Vector<T> ownAction)
    {
        var engine = AiDotNetEngine.Current;
        int ad = _options.ActionSize;
        int jointWidth = exp.Action.Length;
        int slot = agentId * ad;
        T eps = NumOps.FromDouble(ActorFiniteDifferenceEpsilon);
        T twoEps = NumOps.FromDouble(2.0 * ActorFiniteDifferenceEpsilon);

        // Joint action with agent i's slot replaced by the current actor output.
        var jointAction = RLTensorOps.Concat(
            exp.Action.GetSubVector(0, slot), RLTensorOps.Head(ownAction, ad), exp.Action.GetSubVector(slot + ad, jointWidth - slot - ad));
        var perturbations = Enumerable.Range(0, ad).Select(k => engine.Multiply(RLTensorOps.OneHot<T>(jointWidth, slot + k), eps)).ToList();
        var probes = perturbations.Select(delta => ConcatTwo(exp.State, engine.Add(jointAction, delta)))
            .Concat(perturbations.Select(delta => ConcatTwo(exp.State, engine.Subtract(jointAction, delta))))
            .ToList();
        var q = RLTensorOps.FirstColumn(_criticNetworks[agentId].Predict(RLTensorOps.StackRows(probes)), 2 * ad);
        return engine.Divide(engine.Subtract(q.GetSubVector(0, ad), q.GetSubVector(ad, ad)), twoEps);
    }

    private static Vector<T> SliceVector(Vector<T> v, int start, int length)
    {
        return v.GetSubVector(start, length);
    }

    private static Vector<T> ConcatTwo(Vector<T> a, Vector<T> b)
    {
        return RLTensorOps.Concat(a, b);
    }

    private void SoftUpdateTargetNetwork(INeuralNetwork<T> source, INeuralNetwork<T> target)
    {
        var sourceParams = source.GetParameters();
        var targetParams = target.GetParameters();

        // theta_target <- tau * theta + (1 - tau) * theta_target
        target.UpdateParameters(RLTensorOps.SoftUpdate(sourceParams, targetParams, _options.TargetUpdateTau));
    }

    private Vector<T> ConcatenateVectors(List<Vector<T>> vectors)
    {
        return RLTensorOps.Concat(vectors.ToArray());
    }

    private Vector<T> ConcatenateStateAction(Vector<T> state, Vector<T> action)
    {
        return RLTensorOps.Concat(state, action);
    }

    private Vector<T> ComputeJointTargetActions(Vector<T> jointNextState)
    {
        // Each agent's target actor acts on its own slice of the joint next state; the actions are concatenated.
        int stateSize = _options.StateSize;
        var individualActions = Enumerable.Range(0, _options.NumAgents)
            .Select(agent => _targetActorNetworks[agent].Predict(Tensor<T>.FromVector(jointNextState.GetSubVector(agent * stateSize, stateSize))).ToVector())
            .ToList();
        return ConcatenateVectors(individualActions);
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics()
    {
        return new Dictionary<string, T>
        {
            ["steps"] = NumOps.FromDouble(_stepCount),
            ["buffer_size"] = NumOps.FromDouble(_replayBuffer.Count)
        };
    }

    /// <inheritdoc />
    public override void ResetEpisode()
    {
        // No episode-specific state
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Vector<T> input)
    {
        return SelectAction(input, training: false);
    }

    public Task<Vector<T>> PredictAsync(Vector<T> input)
    {
        return Task.FromResult(Predict(input));
    }

    public Task TrainAsync()
    {
        Train();
        return Task.CompletedTask;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
        };
    }

    /// <inheritdoc />
    public override int FeatureCount => _options.StateSize;

    /// <summary>
    /// Saves the trained model to a file.
    /// </summary>
    /// <param name="filepath">Path to save the model.</param>
    /// <remarks>
    /// Uses <see cref="Serialize"/> to persist network weights.
    /// </remarks>
    public override void SaveModel(string filepath)
    {
        var data = Serialize();
        File.WriteAllBytes(filepath, data);
    }

    /// <summary>
    /// Loads a trained model from a file.
    /// </summary>
    /// <param name="filepath">Path to load the model from.</param>
    /// <remarks>
    /// Uses <see cref="Deserialize"/> to restore network weights.
    /// </remarks>
    public override void LoadModel(string filepath)
    {
        var data = File.ReadAllBytes(filepath);
        Deserialize(data);
    }
}
