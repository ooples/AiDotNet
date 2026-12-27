using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using System;

namespace AiDotNet.ReinforcementLearning.Agents.MuZero;

/// <summary>
/// MuZero agent combining tree search with learned models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MuZero combines tree search (like AlphaZero) with learned dynamics.
/// It masters games without knowing the rules, learning its own internal model.
/// </para>
/// <para><b>For Beginners:</b>
/// MuZero is DeepMind's breakthrough that achieved superhuman performance in
/// Atari, Go, Chess, and Shogi without being told the rules. It learns its own
/// "internal model" of the game and uses tree search to plan ahead.
///
/// Three key networks:
/// - **Representation**: Observation -> hidden state
/// - **Dynamics**: (hidden state, action) -> (next hidden state, reward)
/// - **Prediction**: hidden state -> (policy, value)
///
/// Plus tree search (MCTS) for planning using the learned model.
///
/// Think of it as: Learning chess by watching games, figuring out the rules
/// yourself, then planning moves by mentally simulating the game.
///
/// Famous for: Superhuman Atari/board games without knowing rules
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MuZero agent that learns its own world model
/// var options = new MuZeroOptions&lt;double&gt; { LatentStateSize = 64, ActionSize = 4, NumSimulations = 50 };
/// var agent = new MuZeroAgent&lt;double&gt;(options);
///
/// // Select an action using Monte Carlo Tree Search with learned dynamics
/// var state = new Vector&lt;double&gt;(new double[64]);
/// var action = agent.SelectAction(state);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model",
    "https://arxiv.org/abs/1911.08265",
    Year = 2020,
    Authors = "Schrittwieser, J., Antonoglou, I., Hubert, T., Simonyan, K., Sifre, L., Schmitt, S., et al.")]
public partial class MuZeroAgent<T> : DeepReinforcementLearningAgentBase<T>
{

    /// <inheritdoc />
    /// <remarks>Every network this agent owns, in the order Networks yields them, which is the
    /// order the hand-written concatenation used.</remarks>
    protected override void RegisterComponents()
    {
        foreach (var network in Networks) RegisterParameterComponent(network);
    }
    private MuZeroOptions<T> _options;

    // Three core networks
    private INeuralNetwork<T> _representationNetwork;  // h = f(observation)
    private INeuralNetwork<T> _dynamicsNetwork;  // (h', r) = g(h, action)
    private INeuralNetwork<T> _predictionNetwork;  // (p, v) = f(h)

    private UniformReplayBuffer<T, Vector<T>, Vector<T>> _replayBuffer;
    private int _updateCount;

    // Prioritized replay (Schrittwieser et al. 2020, Appendix G): one priority per buffer slot, the window
    // starting there drawn with probability p^PriorityAlpha / sum p^PriorityAlpha. A new transition gets the
    // largest priority seen so far, so it is replayed at least once before its own error is known.
    private double[] _priorities = Array.Empty<double>();

    // The policy target of every buffer slot: the root visit distribution of the search that chose the stored
    // action (Schrittwieser et al. 2020, Appendix G: "the policy target is the MCTS visit distribution").
    private double[]?[] _policyTargets = Array.Empty<double[]?>();

    // The observation and visit distribution of the most recent training-time search, matched against the next
    // stored transition.
    private Vector<T>? _lastSearchObservation;
    private double[]? _lastSearchVisits;
    private double _maxPriority = 1.0;

    // #1756: Adam optimizer moment state for the K-step unrolled joint training. The representation,
    // dynamics and prediction networks are unrolled on ONE gradient tape and share a single step
    // counter, but each network's flat Adam moments (m, v over its GetParameters() layout) are kept
    // separately keyed by the network instance. Transient optimizer state, not serialized — the same
    // role as PyTorch's optimizer.state.


    /// <summary>
    /// Initializes a new instance with default settings. All hyperparameters
    /// come from <see cref="MuZeroOptions{T}"/>'s field defaults
    /// (ObservationSize=4, ActionSize=2, LatentStateSize=256, etc.) so
    /// callers can override any of them by constructing a populated
    /// <see cref="MuZeroOptions{T}"/> and passing it to the other ctor.
    /// </summary>
    public MuZeroAgent()
        : this(new MuZeroOptions<T>())
    {
    }

    public MuZeroAgent(MuZeroOptions<T> options) : base(new ReinforcementLearningOptions<T>
    {
        LearningRate = (options ?? throw new ArgumentNullException(nameof(options))).LearningRate,
        DiscountFactor = options.DiscountFactor,
        LossFunction = new MeanSquaredErrorLoss<T>(),
        Seed = options.Seed
    })
    {
        _options = options;
        Options = _options;
        _updateCount = 0;
        if (double.IsNaN(_options.VisitTemperature) || _options.VisitTemperature < 0.0 || double.IsInfinity(_options.VisitTemperature))
        {
            throw new ArgumentOutOfRangeException(nameof(options), _options.VisitTemperature,
                "VisitTemperature must be a finite, non-negative number.");
        }

        // Initialize networks directly in constructor
        // Representation function: observation -> hidden state
        _representationNetwork = CreateNetwork(_options.ObservationSize, _options.LatentStateSize, _options.RepresentationLayers, networkIndex: 0);

        // Dynamics function: (hidden state, action) -> (next hidden state, reward)
        _dynamicsNetwork = CreateNetwork(_options.LatentStateSize + _options.ActionSize, _options.LatentStateSize + 1, _options.DynamicsLayers, networkIndex: 1);

        // Prediction function: hidden state -> (policy, value)
        _predictionNetwork = CreateNetwork(_options.LatentStateSize, _options.ActionSize + 1, _options.PredictionLayers, networkIndex: 2);

        // Initialize replay buffer
        _replayBuffer = new UniformReplayBuffer<T, Vector<T>, Vector<T>>(_options.ReplayBufferSize, _options.Seed);

        // Initialize Networks list for base class (used by GetParameters/SetParameters)
        Networks = new List<INeuralNetwork<T>>
        {
            _representationNetwork,
            _dynamicsNetwork,
            _predictionNetwork
        };
    }

    private NeuralNetwork<T> CreateNetwork(int inputSize, int outputSize, List<int> hiddenLayers, int networkIndex)
    {
        var layers = new List<ILayer<T>>();
        int previousSize = inputSize;

        foreach (var layerSize in hiddenLayers)
        {
            layers.Add(new DenseLayer<T>(layerSize, (IActivationFunction<T>)new ReLUActivation<T>()));
            previousSize = layerSize;
        }

        layers.Add(new DenseLayer<T>(outputSize, (IActivationFunction<T>)new IdentityActivation<T>()));

        // A seeded agent gives every layer a seed of its own (a distinct base per network), so two agents built
        // from the same options start from the same weights; unseeded layers drew from the shared generator.
        if (_options.Seed is int seed)
        {
            for (int i = 0; i < layers.Count; i++)
            {
                if (layers[i] is LayerBase<T> layer)
                    layer.RandomSeed = unchecked(seed * 31 + networkIndex * 1009 + i);
            }
        }

        var architecture = new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Medium,
            inputSize: inputSize,
            outputSize: outputSize,
            layers: layers);

        return new NeuralNetwork<T>(architecture);
    }

    private void InitializeReplayBuffer()
    {
        _replayBuffer = new UniformReplayBuffer<T, Vector<T>, Vector<T>>(_options.ReplayBufferSize, Random.Next());
    }

    /// <inheritdoc />
    public override Vector<T> SelectAction(Vector<T> observation, bool training = true)
    {
        // Encode observation to hidden state
        var obsTensor = Tensor<T>.FromVector(observation);
        var hiddenStateTensorOutput = _representationNetwork.Predict(obsTensor);
        var hiddenState = hiddenStateTensorOutput.ToVector();

        if (!training)
        {
            // Inference path: return the most visited action as one-hot. The
            // IRLAgent<T> public contract on discrete envs is "give me
            // the action to take" — callers feed the result directly into
            // env.Step(action). Returning a raw policy distribution would
            // change the API from action-selector to policy-diagnostic
            // and break evaluation loops expecting a deterministic action.
            // The full π(·|s) from the prediction network is still
            // observable to callers that need it for diagnostics — they
            // can invoke _predictionNetwork.Predict directly or wire a
            // separate GetPolicy(...) method if needed.
            // Evaluation still plans with the learned reward and dynamics. The policy
            // head supplies priors; it is not an action-value estimate (in particular,
            // balanced demonstration targets need not favor the rewarding action).
            var evaluationVisits = RunMCTS(hiddenState, addRootNoise: false);
            int bestIdx = Array.IndexOf(evaluationVisits, evaluationVisits.Max());
            var oneHot = new Vector<T>(_options.ActionSize);
            oneHot[bestIdx] = NumOps.One;
            return oneHot;
        }

        // Run MCTS; act by sampling the root's visit distribution at VisitTemperature.
        var visits = RunMCTS(hiddenState);
        _lastSearchObservation = observation.Clone();
        _lastSearchVisits = VisitDistribution(visits, 1.0);
        int selectedAction = SampleAction(VisitDistribution(visits, _options.VisitTemperature));

        var result = new Vector<T>(_options.ActionSize);
        result[selectedAction] = NumOps.One;
        return result;
    }

    /// <summary>Runs the search from a root and returns the root's visit count per action.</summary>
    private int[] RunMCTS(Vector<T> rootHiddenState, bool addRootNoise = true)
    {
        var root = new MCTSNode<T> { HiddenState = rootHiddenState, Value = NumOps.Zero };

        // Initialize root
        var rootPredictionTensor = Tensor<T>.FromVector(rootHiddenState);
        var rootPredictionTensorOutput = _predictionNetwork.Predict(rootPredictionTensor);
        var rootPrediction = rootPredictionTensorOutput.ToVector();
        root.Value = ExtractValue(rootPrediction);

        // Root exploration noise (Schrittwieser et al. 2020, Appendix C, after AlphaZero): while acting, the
        // root's priors are P(s,a) = (1 - RootExplorationFraction) p_a + RootExplorationFraction eta_a with
            // eta ~ Dir(RootDirichletAlpha). Evaluation uses the network priors without exploration noise.
        root.Priors = addRootNoise
            ? MixRootNoise(ExtractPolicy(rootPrediction))
            : PolicyPriors(ExtractPolicy(rootPrediction));

        // Run simulations
        for (int sim = 0; sim < _options.NumSimulations; sim++)
        {
            SimulateFromNode(root);
        }

        var counts = new int[_options.ActionSize];
        foreach (var kvp in root.VisitCounts) counts[kvp.Key] = kvp.Value;
        return counts;
    }

    /// <summary>
    /// p(a) = N(a)^(1/T) / sum_b N(b)^(1/T) over root visit counts; T = 0 puts all mass on the most visited action
    /// (the lowest index on ties), and a search with no visits gives the uniform distribution.
    /// </summary>
    internal static double[] VisitDistribution(int[] visits, double temperature)
    {
        int actions = visits.Length;
        var p = new double[actions];
        int total = visits.Sum();
        if (total == 0)
        {
            for (int a = 0; a < actions; a++) p[a] = 1.0 / actions;
            return p;
        }

        if (temperature <= 0.0)
        {
            int best = 0;
            for (int a = 1; a < actions; a++) if (visits[a] > visits[best]) best = a;
            p[best] = 1.0;
            return p;
        }

        // Scale by the largest count before the power so 1/T up to large values cannot overflow.
        double max = visits.Max();
        double sum = 0.0;
        for (int a = 0; a < actions; a++)
        {
            p[a] = visits[a] == 0 ? 0.0 : Math.Pow(visits[a] / max, 1.0 / temperature);
            sum += p[a];
        }
        for (int a = 0; a < actions; a++) p[a] /= sum;
        return p;
    }

    private int SampleAction(double[] distribution)
    {
        double r = Random.NextDouble();
        double cumulative = 0.0;
        for (int a = 0; a < distribution.Length; a++)
        {
            cumulative += distribution[a];
            if (r < cumulative) return a;
        }
        // Rounding can leave the cumulative sum just under 1: take the last action with mass.
        for (int a = distribution.Length - 1; a > 0; a--) if (distribution[a] > 0.0) return a;
        return 0;
    }

    /// <summary>
    /// The PUCT priors p = softmax(logits) of the prediction head's policy logits (Schrittwieser et al. 2020,
    /// Appendix B). Non-finite logits get no mass; if none is finite the priors are uniform.
    /// </summary>
    internal double[] PolicyPriors(Vector<T> logits)
    {
        int actions = _options.ActionSize;
        var priors = new double[actions];
        var logitValues = RLTensorOps.Head(logits, actions).AsTensor().Cast<double>().ToVector().ToArray();
        double max = double.NegativeInfinity;
        for (int a = 0; a < actions; a++)
        {
            double z = logitValues[a];
            if (!double.IsNaN(z) && !double.IsInfinity(z) && z > max) max = z;
        }

        if (double.IsNegativeInfinity(max))
        {
            for (int a = 0; a < actions; a++) priors[a] = 1.0 / actions;
            return priors;
        }

        double total = 0.0;
        for (int a = 0; a < actions; a++)
        {
            double z = logitValues[a];
            priors[a] = double.IsNaN(z) || double.IsInfinity(z) ? 0.0 : Math.Exp(z - max);
            total += priors[a];
        }
        for (int a = 0; a < actions; a++) priors[a] /= total;
        return priors;
    }

    /// <summary>The root priors (see <see cref="PolicyPriors"/>) with Dirichlet exploration noise mixed in.</summary>
    internal double[] MixRootNoise(Vector<T> policy)
    {
        int actions = _options.ActionSize;
        var policyPriors = PolicyPriors(policy);
        double fraction = _options.RootExplorationFraction;
        var gamma = new AiDotNet.Distributions.GammaDistribution<double>(_options.RootDirichletAlpha, 1.0);
        var noise = new double[actions];
        double noiseTotal = 0.0;
        for (int a = 0; a < actions; a++)
        {
            noise[a] = gamma.Sample(Random);
            noiseTotal += noise[a];
        }

        var priors = new double[actions];
        for (int a = 0; a < actions; a++)
        {
            double eta = noiseTotal > 0.0 ? noise[a] / noiseTotal : 1.0 / actions;
            priors[a] = (1.0 - fraction) * policyPriors[a] + fraction * eta;
        }
        return priors;
    }

    private void SimulateFromNode(MCTSNode<T> node)
    {
        // Selection: traverse tree using PUCT
        var path = new List<(MCTSNode<T> node, int action)>();
        var currentNode = node;

        while (currentNode.Children.Count > 0)
        {
            int action = SelectActionPUCT(currentNode);
            path.Add((currentNode, action));

            if (!currentNode.Children.ContainsKey(action))
            {
                break;
            }

            currentNode = currentNode.Children[action];
        }

        // Expansion: if not terminal, expand
        if (path.Count < _options.UnrollSteps)
        {
            int action = SelectActionPUCT(currentNode);
            var child = ExpandNode(currentNode, action);
            currentNode.Children[action] = child;
            path.Add((currentNode, action));
            currentNode = child;
        }

        // Evaluation: get value from prediction network
        T value = currentNode.Value;

        // Backup: propagate value up the tree with rewards
        // CRITICAL: Must compute backed-up value BEFORE updating Q-values
        for (int i = path.Count - 1; i >= 0; i--)
        {
            var (pathNode, pathAction) = path[i];

            value = BackupEdge(pathNode, pathAction, value);
        }
    }

    /// <summary>
    /// Backs <paramref name="value"/> up one tree edge: returns r + gamma * value (gamma * value with no stored reward)
    /// after folding it into the edge's visit count and incremental-mean Q.
    /// </summary>
    private T BackupEdge(MCTSNode<T> pathNode, int pathAction, T value)
    {
        // Compute the backed-up value first (reward + gamma * child_value)
        // This is the value we'll use to update Q
        T backedUpValue;
        if (pathNode.Rewards.ContainsKey(pathAction))
        {
            var reward = pathNode.Rewards[pathAction];
            backedUpValue = NumOps.Add(reward, NumOps.Multiply(DiscountFactor, value));
        }
        else
        {
            // If no reward stored, just discount (for root node initial actions)
            backedUpValue = NumOps.Multiply(DiscountFactor, value);
        }

        // Initialize visit counts and Q-values if this is first visit
        // This should only happen for root node on first simulation
        if (!pathNode.VisitCounts.ContainsKey(pathAction))
        {
            pathNode.VisitCounts[pathAction] = 0;
            pathNode.QValues[pathAction] = NumOps.Zero;
        }

        // Increment visit counts
        pathNode.VisitCounts[pathAction]++;
        pathNode.TotalVisits++;

        // Update Q-value using incremental mean: Q_new = Q_old + (backed_up_value - Q_old) / n
        // This is mathematically equivalent to: Q = (Q * (n-1) + backed_up_value) / n
        var oldQ = pathNode.QValues[pathAction];
        var n = NumOps.FromDouble(pathNode.VisitCounts[pathAction]);
        var diff = NumOps.Subtract(backedUpValue, oldQ);
        var update = NumOps.Divide(diff, n);
        pathNode.QValues[pathAction] = NumOps.Add(oldQ, update);

        return backedUpValue;
    }

    /// <summary>Q(s, a) as a double, 0 for an unvisited action.</summary>
    private double QValueAsDouble(MCTSNode<T> node, int action)
        => node.QValues.TryGetValue(action, out var q) ? NumOps.ToDouble(q) : 0.0;

    private int SelectActionPUCT(MCTSNode<T> node)
    {
        // PUCT formula: Q(s,a) + c * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
        if (node.HiddenState is null)
            throw new InvalidOperationException("MCTS node HiddenState must be set before action selection.");
        var predictionTensor = Tensor<T>.FromVector(node.HiddenState);
        var predictionOutput = _predictionNetwork.Predict(predictionTensor);
        var prediction = predictionOutput.ToVector();
        var nodePriors = node.Priors ?? PolicyPriors(ExtractPolicy(prediction));

        double bestScore = double.NegativeInfinity;
        int bestAction = 0;

        double sqrtTotalVisits = Math.Sqrt(node.TotalVisits + 1);

        for (int action = 0; action < _options.ActionSize; action++)
        {
            double qValue = QValueAsDouble(node, action);

            int visitCount = node.VisitCounts.ContainsKey(action) ? node.VisitCounts[action] : 0;
            double prior = nodePriors[action];

            double puctScore = qValue + _options.PUCTConstant * prior * sqrtTotalVisits / (1 + visitCount);

            if (puctScore > bestScore)
            {
                bestScore = puctScore;
                bestAction = action;
            }
        }

        return bestAction;
    }

    private MCTSNode<T> ExpandNode(MCTSNode<T> parent, int action)
    {
        // Use dynamics network to predict next hidden state and reward
        var actionVec = RLTensorOps.OneHot<T>(_options.ActionSize, action);

        if (parent.HiddenState is null)
            throw new InvalidOperationException("Parent MCTS node HiddenState must be set before expansion.");
        var dynamicsInput = ConcatenateVectors(parent.HiddenState, actionVec);
        var dynamicsInputTensor = Tensor<T>.FromVector(dynamicsInput);
        var dynamicsOutputTensor = _dynamicsNetwork.Predict(dynamicsInputTensor);
        var dynamicsOutput = dynamicsOutputTensor.ToVector();

        // Extract next hidden state and reward
        // Dynamics output: [hidden_state (latentStateSize), reward (1)]
        var nextHiddenState = dynamicsOutput.GetSubVector(0, _options.LatentStateSize);

        // Extract predicted reward (last element of dynamics output)
        var predictedReward = dynamicsOutput[_options.LatentStateSize];

        // Get value from prediction network
        var predictionTensor = Tensor<T>.FromVector(nextHiddenState);
        var predictionTensorOutput = _predictionNetwork.Predict(predictionTensor);
        var prediction = predictionTensorOutput.ToVector();
        var value = ExtractValue(prediction);

        // Store reward in parent node for this action
        parent.Rewards[action] = predictedReward;

        return new MCTSNode<T>
        {
            HiddenState = nextHiddenState,
            Value = value,
            TotalVisits = 0
        };
    }

    private Vector<T> ExtractPolicy(Vector<T> predictionOutput)
    {
        return predictionOutput.GetSubVector(0, _options.ActionSize);
    }

    private T ExtractValue(Vector<T> predictionOutput)
    {
        return predictionOutput[_options.ActionSize];
    }

    /// <summary>
    /// Supervised one-shot training from a (state, target) pair — the entry point the model-family
    /// invariant harness and any non-RL caller use.
    /// </summary>
    /// <remarks>
    /// Overrides the base Q-transition mapping. MuZero represents a discrete action as a ONE-HOT
    /// vector of length <see cref="MuZeroOptions{T}.ActionSize"/> — Schrittwieser et al. 2020
    /// concatenate that one-hot action with the latent state for the dynamics network — so the
    /// stored action must be exactly <c>ActionSize</c> long. The base implementation builds a
    /// one-hot sized to <c>target.Length</c>, which <see cref="StoreExperience"/> correctly rejects
    /// whenever the caller's target isn't exactly ActionSize wide (the model-family harness sizes
    /// targets from <c>Predict().Length</c> or the shared StateDim, neither of which equals a given
    /// agent's action count). Decode the preferred action from the target's argmax, clamp it into
    /// the valid action range, and store a correctly-sized terminal transition.
    /// </remarks>
    public override void Train(Vector<T> state, Vector<T> target)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (target.Length == 0)
            throw new ArgumentException("target must contain at least one element.", nameof(target));

        // argmax over target selects the preferred action; its value serves as the reward.
        int bestIndex = ArgMax(target);
        T bestValue = target[bestIndex];

        // Encode as a one-hot of length ActionSize (the paper's action representation). Clamp the
        // decoded index so a target wider than the action space still yields a legal action.
        int actionIndex = bestIndex < _options.ActionSize ? bestIndex : _options.ActionSize - 1;
        var actionVec = new Vector<T>(_options.ActionSize);
        actionVec[actionIndex] = NumOps.One;

        // MuZero is replay-based: store one terminal transition (nextState = state, done = true)
        // and apply a single update. No SelectAction priming is needed (unlike the SARSA-style
        // base default), since Train() unrolls directly from the stored experience.
        StoreExperience(state, actionVec, bestValue, state, done: true);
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
    public override void StoreExperience(Vector<T> observation, Vector<T> action, T reward, Vector<T> nextObservation, bool done)
        => StoreExperience(observation, action, reward, nextObservation, done, truncated: false);

    /// <inheritdoc />
    /// <remarks>
    /// A truncated transition ends the sequence, but it is not stored as terminal, so nothing learns that the episode ended there.
    /// </remarks>
    public override void StoreExperience(Vector<T> observation, Vector<T> action, T reward, Vector<T> nextObservation,
        bool terminated, bool truncated)
    {
        // Validate transition shapes at this public ingestion boundary so a malformed experience
        // can't reach Train() (which indexes observations/actions per _options) and crash or build
        // wrong policy/value targets.
        if (observation.Length != _options.ObservationSize)
            throw new ArgumentException($"Observation length must be {_options.ObservationSize}, got {observation.Length}.", nameof(observation));
        if (nextObservation.Length != _options.ObservationSize)
            throw new ArgumentException($"Next observation length must be {_options.ObservationSize}, got {nextObservation.Length}.", nameof(nextObservation));
        if (action.Length != _options.ActionSize)
            throw new ArgumentException($"Action length must be {_options.ActionSize}, got {action.Length}.", nameof(action));

        EnsurePriorityStorage();
        int slot = _replayBuffer.NextWriteSlot;
        _priorities[slot] = _maxPriority;
        _policyTargets[slot] = PolicyTargetFor(observation, action);
        _replayBuffer.Add(new Experience<T, Vector<T>, Vector<T>>(observation, action, reward, nextObservation, terminated)
        {
            Truncated = truncated && !terminated,
        });
    }

    /// <summary>
    /// Sizes the priority table to the buffer. Transitions already in the buffer when the table is created (a
    /// buffer the agent did not fill itself) start at the running maximum, like any new transition.
    /// </summary>
    private void EnsurePriorityStorage()
    {
        if (_policyTargets.Length != _replayBuffer.Capacity) _policyTargets = new double[]?[_replayBuffer.Capacity];
        if (_priorities.Length == _replayBuffer.Capacity) return;
        _priorities = new double[_replayBuffer.Capacity];
        for (int i = 0; i < _replayBuffer.Count; i++) _priorities[i] = _maxPriority;
    }

    /// <summary>
    /// The policy target of a transition: the visit distribution of the search that chose it when the stored
    /// observation is the one last searched, otherwise (a transition the agent did not choose, such as a
    /// demonstration) the one-hot action itself.
    /// </summary>
    private double[] PolicyTargetFor(Vector<T> observation, Vector<T> action)
    {
        if (_lastSearchObservation is { } searched && _lastSearchVisits is { } visits && SameVector(searched, observation))
        {
            _lastSearchObservation = null;
            _lastSearchVisits = null;
            return visits;
        }

        return OneHotTarget(action);
    }

    private double[] OneHotTarget(Vector<T> action)
    {
        var oneHot = new double[_options.ActionSize];
        oneHot[GetDiscreteActionIndex(action)] = 1.0;
        return oneHot;
    }

    private bool SameVector(Vector<T> a, Vector<T> b)
    {
        return RLTensorOps.SameValues(a, b);
    }

    private int GetDiscreteActionIndex(Vector<T> action)
    {
        return RLTensorOps.ArgMax(action);
    }

    /// <summary>The stored policy target of every transition, in buffer-slot order.</summary>
    internal IReadOnlyList<double[]?> ReplayPolicyTargets => _policyTargets.Take(_replayBuffer.Count).ToList();

    /// <summary>The replay priority of every stored transition, in buffer-slot order.</summary>
    internal IReadOnlyList<double> ReplayPriorities => _priorities.Take(_replayBuffer.Count).ToList();

    /// <summary>
    /// Draws a buffer slot with probability P(i) = p_i^alpha / sum_k p_k^alpha and returns it with the importance
    /// weight 1 / (N P(i)) the paper scales that sample's loss by.
    /// </summary>
    private (int Slot, double Weight) SamplePrioritizedSlot(double[] cumulative, double[] scaled)
    {
        int count = cumulative.Length;
        double total = cumulative[count - 1];
        double draw = Random.NextDouble() * total;
        int index = Array.BinarySearch(cumulative, draw);
        if (index < 0) index = ~index;
        if (index >= count) index = count - 1;
        double probability = scaled[index] / total;
        return (index, 1.0 / (count * probability));
    }

    /// <summary>
    /// Draws the start slot of one training window: by priority when <c>UsePrioritizedReplay</c> is set (the paper's
    /// default), otherwise uniformly over the stored slots with unit importance weight.
    /// </summary>
    internal (int Slot, double Weight) DrawReplaySlot(double[] cumulative, double[] scaled)
        => _options.UsePrioritizedReplay
            ? SamplePrioritizedSlot(cumulative, scaled)
            : (Random.Next(cumulative.Length), 1.0);

    /// <inheritdoc />
    public override T Train()
    {
        // Need at least one real transition (o_0, a_0, r_0, o_1) to unroll from. A single Experience
        // already carries both o_0 and its NextState (o_1), which is enough for a 1-step unroll whose
        // value target bootstraps off NextState (see NStepValueTarget), so training can start as soon
        // as the buffer holds one transition.
        if (_replayBuffer.Count < 1 || IsWarmingUp(_replayBuffer.Count, _options.WarmupSteps, _options.ReplayBufferSize))
        {
            return NumOps.Zero;
        }

        // MuZero joint training (Schrittwieser et al. 2020, "Mastering Atari, Go, Chess and Shogi by
        // Planning with a Learned Model", §Training). The representation (h), dynamics (g) and
        // prediction (f) networks are trained TOGETHER by unrolling the learned model K = UnrollSteps
        // steps from a real trajectory window and backpropagating ONE joint loss through the whole
        // unroll: h_0 = h(o_0); for k: (p_k, v_k) = f(h_k), (h_{k+1}, r_k) = g(h_k, a_k). The dynamics
        // network is applied K times, so gradients flow through the recurrence h_0 -> ... -> h_K. A
        // single GradientTape spans all three networks; their parameters are collected after the
        // forward (lazy layers materialize during it) and updated with one joint Adam step. Value
        // targets bootstrap n-step (TDSteps) off the current network, computed DETACHED (off-tape).
        int unroll = Math.Max(1, _options.UnrollSteps);
        int latent = _options.LatentStateSize;
        int actionDim = _options.ActionSize;
        int nStep = Math.Max(1, _options.TDSteps);
        T gamma = DiscountFactor;
        int batchSize = Math.Min(_replayBuffer.Count, _options.BatchSize);

        var repNet = (NeuralNetworkBase<T>)_representationNetwork;
        var dynNet = (NeuralNetworkBase<T>)_dynamicsNetwork;
        var predNet = (NeuralNetworkBase<T>)_predictionNetwork;

        // ForwardForTraining requires training mode for the whole step (its own contract): in eval mode
        // the forward reads inference-cached weights and does not build the trainable tape graph, so the
        // joint gradient would be empty. Set on all three networks for the unroll, restore after.
        repNet.SetTrainingMode(true);
        dynNet.SetTrainingMode(true);
        predNet.SetTrainingMode(true);
        try
        {

        // Every window is laid out as K = UnrollSteps steps, a shorter one (cut at an episode end) padded with a
        // zero mask, so the step's graph depends only on (batch, K) and a compiled plan replays any batch of that
        // size. Per sequence the data holds o_0, then per step the action, the value target, the reward and the
        // step's mask; the last entry is 1 / (the number of real residual elements), the loss normalization.
        // Value targets bootstrap n-step off the current network, computed detached here.
        int stateDim = -1;
        var sequences = new System.Collections.Generic.List<System.Collections.Generic.List<Experience<T, Vector<T>, Vector<T>>>>(batchSize);
        var sampledSlots = new System.Collections.Generic.List<int>(batchSize);
        var importanceWeights = new System.Collections.Generic.List<double>(batchSize);
        int stored = _replayBuffer.Count;
        EnsurePriorityStorage();
        var scaledPriorities = new double[stored];
        var cumulative = new double[stored];
        double running = 0.0;
        for (int i = 0; i < stored; i++)
        {
            scaledPriorities[i] = Math.Pow(_priorities[i], _options.PriorityAlpha);
            running += scaledPriorities[i];
            cumulative[i] = running;
        }
        for (int b = 0; b < batchSize; b++)
        {
            var (slot, weight) = DrawReplaySlot(cumulative, scaledPriorities);
            var seq = _replayBuffer.SequenceFromSlot(slot, unroll + 1);
            if (seq.Count < 1) continue;
            sequences.Add(seq);
            sampledSlots.Add(slot);
            importanceWeights.Add(weight);
            stateDim = seq[0].State.Length;
        }
        if (sequences.Count == 0)
        {
            return NumOps.Zero;
        }

        // Normalise the importance weights by the batch maximum (Schaul et al. 2016, section 3.4), so they only
        // ever scale a loss down: a window drawn at the priority floor would otherwise carry a weight near 1e6.
        double maxWeight = importanceWeights.Max();
        for (int s = 0; s < importanceWeights.Count; s++) importanceWeights[s] /= maxWeight;

        // Per step: action (dynamics input), policy target, value target, reward target, step mask.
        int perStep = 2 * actionDim + 3;
        int perSequence = stateDim + unroll * perStep;
        // Each window packs in sampling order (its value targets reuse a per-window bootstrap cache).
        var packedWindows = Enumerable.Range(0, sequences.Count)
            .Select(w => PackWindow(sequences[w], sampledSlots[w], importanceWeights[w], stateDim, unroll, nStep, gamma))
            .ToList();
        int realElements = 3 * sequences.Sum(seq => Math.Min(unroll, seq.Count));
        var data = RLTensorOps.Concat(packedWindows.Select(window => window.Data)
            .Concat(new[] { Vector<T>.CreateDefault(1, NumOps.FromDouble(1.0 / realElements)) }).ToArray());

        // New priorities, from the current network before this step: p = |v(o_0) - z_0|, the gap between the
        // predicted value of the window's first state and its n-step value target.
        var newPriorities = Enumerable.Range(0, sequences.Count)
            .Select(w => WindowPriority(sequences[w][0].State, packedWindows[w].FirstValueTarget))
            .ToArray();
        var packed = Tensor<T>.FromVector(data);
        int sequenceCount = sequences.Count;

        // h_0 = h(o_0); for k: (p_k, v_k) = f(h_k), (h_{k+1}, r_k) = g(h_k, a_k). The dynamics network is applied K
        // times, so gradients flow through the recurrence. Per step the loss is the paper's l_p + l_v + l_r
        // (Appendix G): the cross-entropy of softmax(policy logits) against the stored visit distribution, plus the
        // value and reward squared errors, averaged over the real steps' terms.
        Tensor<T> JointObjective(Tensor<T> step)
        {
            Tensor<T>? total = null;
            // Keep windows as rows so every unroll step uses batched network products instead of
            // tracing a separate copy of all three networks for each sampled replay window.
            var windows = Engine.Reshape(
                Engine.TensorSlice(step, new[] { 0 }, new[] { sequenceCount * perSequence }),
                new[] { sequenceCount, perSequence });
            Tensor<T> Columns(Tensor<T> matrix, int first, int count) =>
                Engine.TensorSlice(matrix, new[] { 0, first }, new[] { sequenceCount, count });
            var h = repNet.ForwardForTraining(Columns(windows, 0, stateDim));
            for (int k = 0; k < unroll; k++)
            {
                int at = stateDim + k * perStep;
                var action = Columns(windows, at, actionDim);
                var policyTarget = Columns(windows, at + actionDim, actionDim);
                int scalars = at + 2 * actionDim;
                var mask = Columns(windows, scalars + 2, 1);

                var pred = predNet.ForwardForTraining(h);
                var logProbs = Engine.TensorLogSoftmax(Columns(pred, 0, actionDim), 1);
                var policyCrossEntropy = Engine.TensorNegate(
                    Engine.ReduceSum(Engine.TensorMultiply(policyTarget, logProbs), new[] { 1 }, keepDims: true));
                var valueResidual = Engine.TensorSubtract(
                    Columns(pred, actionDim, 1), Columns(windows, scalars, 1));

                var dynOut = dynNet.ForwardForTraining(Engine.TensorConcatenate(new[] { h, action }, 1));
                var rewardResidual = Engine.TensorSubtract(
                    Columns(dynOut, latent, 1), Columns(windows, scalars + 1, 1));

                var squared = Engine.TensorAdd(
                    policyCrossEntropy,
                    Engine.TensorAdd(
                        Engine.TensorMultiply(valueResidual, valueResidual),
                        Engine.TensorMultiply(rewardResidual, rewardResidual)));
                var masked = Engine.Reshape(
                    Engine.ReduceSum(Engine.TensorMultiply(squared, mask), null), new[] { 1 });
                total = total is null ? masked : Engine.TensorAdd(total, masked);
                h = Columns(dynOut, 0, latent);
            }
            var scale = Engine.TensorSlice(step, new[] { step.Length - 1 }, new[] { 1 });
            return Engine.TensorMultiply(total ?? new Tensor<T>(new[] { 1 }), scale);
        }

        // One joint Adam step over all three networks' parameters on the shared training step: the fused plan when
        // it applies, the shared eager step otherwise.
        var layers = repNet.Layers.Concat(dynNet.Layers).Concat(predNet.Layers).ToList();
        var parameters = AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(layers);
        T lossValue = AiDotNet.Training.FusedTrainingStep<T>.Step(
            this, layers.OfType<ITrainableLayer<T>>().ToList(), packed, packed,
            forward: JointObjective,
            computeLoss: (loss, _) => loss,
            optimizer: JointOptimizer,
            extraTensors: parameters);
        for (int s = 0; s < sampledSlots.Count; s++)
        {
            _priorities[sampledSlots[s]] = newPriorities[s];
            _maxPriority = Math.Max(_maxPriority, newPriorities[s]);
        }
        _updateCount++;
        return lossValue;

        }
        finally
        {
            repNet.SetTrainingMode(false);
            dynNet.SetTrainingMode(false);
            predNet.SetTrainingMode(false);
        }
    }

    // Keeps a transition whose value is predicted exactly from never being replayed again.
    private const double PriorityFloor = 1e-6;

    // ── K-step unroll helpers (#1756, Schrittwieser et al. 2020) ───────────────────────────────
    private Tensor<T> ScalarTensor(T value) => new Tensor<T>(new[] { 1 }, new Vector<T>(new[] { value }));

    /// <summary>
    /// One sampled window packed as o_0 then, per unrolled step, the action, the policy target, the n-step value target,
    /// the reward and the step mask (the window's normalised importance weight); steps past the window's end stay zero.
    /// </summary>
    private (Vector<T> Data, T FirstValueTarget) PackWindow(
        System.Collections.Generic.List<Experience<T, Vector<T>, Vector<T>>> seq, int slot, double importanceWeight,
        int stateDim, int unroll, int nStep, T gamma)
    {
        int actionDim = _options.ActionSize;
        int perStep = 2 * actionDim + 3;
        int steps = Math.Min(unroll, seq.Count);
        var bootValueCache = new System.Collections.Generic.Dictionary<int, T>();
        T mask = NumOps.FromDouble(importanceWeight);
        var valueTargets = Enumerable.Range(0, steps).Select(k => NStepValueTarget(seq, k, nStep, gamma, bootValueCache)).ToList();
        var stepBlocks = Enumerable.Range(0, steps).Select(k => RLTensorOps.Concat(
            ActionTensor(seq[k].Action, actionDim).ToVector(),
            PolicyTargetVector(_policyTargets[(slot + k) % _replayBuffer.Capacity] ?? OneHotTarget(seq[k].Action), actionDim),
            Vector<T>.FromEnumerable(new[] { valueTargets[k], seq[k].Reward, mask })));
        var data = RLTensorOps.Concat(new[] { RLTensorOps.Head(seq[0].State, stateDim) }
            .Concat(stepBlocks)
            .Concat(new[] { new Vector<T>((unroll - steps) * perStep) })
            .ToArray());
        return (data, valueTargets.Count > 0 ? valueTargets[0] : NumOps.Zero);
    }

    /// <summary>The first <paramref name="actionDim"/> entries of a stored visit distribution, as T.</summary>
    private static Vector<T> PolicyTargetVector(double[] policyTarget, int actionDim)
        => RLTensorOps.Head(Vector<double>.FromArray(policyTarget), actionDim).AsTensor().Cast<T>().ToVector();

    /// <summary>The replay priority |v(o_0) - z_0| + floor of a window, from the current networks.</summary>
    private double WindowPriority(Vector<T> firstState, T firstValueTarget)
    {
        var latentState = _representationNetwork.Predict(Tensor<T>.FromVector(firstState)).ToVector();
        var predicted = ExtractValue(_predictionNetwork.Predict(Tensor<T>.FromVector(latentState)).ToVector());
        return Math.Abs(NumOps.ToDouble(predicted) - NumOps.ToDouble(firstValueTarget)) + PriorityFloor;
    }

    private Tensor<T> ActionTensor(Vector<T> action, int actionDim)
    {
        // The first actionDim entries, zero-padded when the action is shorter.
        var v = action.Length >= actionDim
            ? action.GetSubVector(0, actionDim)
            : RLTensorOps.Concat(action, new Vector<T>(actionDim - action.Length));
        return Tensor<T>.FromVector(v);
    }

    /// <summary>
    /// n-step bootstrapped value target for trajectory position <paramref name="k"/>:
    /// Σ_{j=0}^{n-1} γ^j·r_{k+j} + γ^n·V(s_{k+n}), truncated at a terminal. Computed DETACHED (via
    /// Predict, off-tape) — MuZero value targets carry no gradient into the online networks.
    /// </summary>
    private T NStepValueTarget(System.Collections.Generic.List<Experience<T, Vector<T>, Vector<T>>> seq, int k, int nStep, T gamma,
        System.Collections.Generic.Dictionary<int, T> bootValueCache)
    {
        T ret = NumOps.Zero;
        T disc = NumOps.One;
        int j = 0;
        for (; j < nStep && k + j < seq.Count; j++)
        {
            ret = NumOps.Add(ret, NumOps.Multiply(disc, seq[k + j].Reward));
            disc = NumOps.Multiply(disc, gamma);
            if (seq[k + j].Done) return ret; // terminal: no bootstrap beyond the episode end
        }

        // Resolve the bootstrap index; index seq.Count is the sentinel for the tail NextState (window ran
        // off the end without a terminal). Memoize V(s) per resolved index so repeated bootstrap targets
        // within this sequence reuse a single detached representation+prediction pass.
        bool withinSeq = k + j < seq.Count;
        int bootIndex = withinSeq ? k + j : seq.Count;
        if (!bootValueCache.TryGetValue(bootIndex, out var bootValue))
        {
            var bootstrapState = withinSeq ? seq[k + j].State : seq[seq.Count - 1].NextState;
            var hB = _representationNetwork.Predict(Tensor<T>.FromVector(bootstrapState)).ToVector();
            var predB = _predictionNetwork.Predict(Tensor<T>.FromVector(hB)).ToVector();
            bootValue = ExtractValue(predB);
            bootValueCache[bootIndex] = bootValue;
        }
        return NumOps.Add(ret, NumOps.Multiply(disc, bootValue));
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _jointOptimizer;

    /// <summary>
    /// The optimizer over the three networks' parameters together, built once per agent: the one
    /// <c>Options.OptimizerFactory</c> returns when it is set, otherwise Adam (β1 = 0.9, β2 = 0.999, ε = 1e-8, clipped
    /// at <c>Options.MaxGradientNorm</c>, by default not at all) at the agent's RESOLVED learning rate (the base-class value with its non-zero fallback, not the
    /// nullable <c>Options.LearningRate</c>). Either way its state is keyed by tensor, so its moments follow the
    /// weights from step to step.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> JointOptimizer => _jointOptimizer ??= _options.OptimizerFactory?.Invoke() ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
        null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = Convert.ToDouble(LearningRate),
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            UseAdaptiveLearningRate = false,
            UseAMSGrad = false,
            EnableGradientClipping = GradientClip(_options.MaxGradientNorm) is not null,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
            MaxGradientNorm = GradientClip(_options.MaxGradientNorm) ?? 1.0,
        });
    private Vector<T> ConcatenateVectors(Vector<T> a, Vector<T> b)
    {
        return RLTensorOps.Concat(a, b);
    }

    private int ArgMax(Vector<T> values)
    {
        return RLTensorOps.ArgMax(values);
    }

    /// <inheritdoc />
    public override Dictionary<string, T> GetMetrics()
    {
        return new Dictionary<string, T>
        {
            ["updates"] = NumOps.FromDouble(_updateCount),
            ["buffer_size"] = NumOps.FromDouble(_replayBuffer.Count)
        };
    }

    /// <inheritdoc />
    public override void ResetEpisode()
    {
        // No episode-specific state
    }

    /// <summary>
    /// IFullModel.Predict surfaces the raw prediction-network output
    /// (policy logits + value) for the input observation rather than the
    /// one-hot committed action. Action commitment is the job of
    /// <see cref="SelectAction"/>; Predict is the policy + value diagnostic
    /// — needed by evaluation harnesses inspecting policy distinguishability
    /// across observations, by MCTS warm-start callers that consume the
    /// raw priors / value estimate, and by off-policy targets.
    /// </summary>
    public override Vector<T> Predict(Vector<T> input)
    {
        var obsTensor = Tensor<T>.FromVector(input);
        var hiddenStateTensorOutput = _representationNetwork.Predict(obsTensor);
        var hiddenState = hiddenStateTensorOutput.ToVector();
        var hiddenStateTensor = Tensor<T>.FromVector(hiddenState);
        var policyValueTensorOutput = _predictionNetwork.Predict(hiddenStateTensor);
        return policyValueTensorOutput.ToVector();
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
    public override int FeatureCount => _options.ObservationSize;

    /// <inheritdoc />
    public override void SaveModel(string filepath)
    {
        var data = Serialize();
        System.IO.File.WriteAllBytes(filepath, data);
    }

    /// <inheritdoc />
    public override void LoadModel(string filepath)
    {
        var data = System.IO.File.ReadAllBytes(filepath);
        Deserialize(data);
    }
}
