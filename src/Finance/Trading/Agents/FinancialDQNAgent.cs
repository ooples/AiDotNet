using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Helpers;
using AiDotNet.Enums;
using AiDotNet.ReinforcementLearning;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using AiDotNet.LossFunctions;

namespace AiDotNet.Finance.Trading.Agents;

/// <summary>
/// Financial Deep Q-Network (DQN) agent for discrete action trading.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The DQN (Deep Q-Network) trading agent learns to make
/// discrete trading decisions (buy, sell, or hold) by estimating the long-term value of
/// each action. It maintains a "memory" of past experiences and learns from random
/// samples of those memories. A separate target network prevents the learning from
/// becoming unstable. DQN is best suited for trading scenarios with a fixed set of
/// possible actions.</para>
/// </remarks>
/// <example>
/// <code>
/// // Define Q-network architecture for discrete trading (10 state features, 3 actions: buy/hold/sell)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 10, outputSize: 3);
///
/// // Create DQN agent for discrete action stock trading
/// var options = new TradingAgentOptions&lt;double&gt;();
/// var model = new FinancialDQNAgent&lt;double&gt;(architecture, options);
///
/// // Parameterless constructor with default 10-feature, 3-action architecture
/// var defaultModel = new FinancialDQNAgent&lt;double&gt;();
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.ReinforcementLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Playing Atari with Deep Reinforcement Learning", "https://arxiv.org/abs/1312.5602", Year = 2013, Authors = "Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Alex Graves, Ioannis Antonoglou, Daan Wierstra, Martin Riedmiller")]
public partial class FinancialDQNAgent<T> : TradingAgentBase<T>, IGradientComputable<T, Vector<T>, Vector<T>>,
    IMaskableAgent<T>
{

    #region Fields

    private readonly TradingAgentOptions<T> _options;
    private readonly INeuralNetwork<T> _qNetwork;
    [Buffer]
    private readonly INeuralNetwork<T> _targetNetwork;
    private readonly UniformReplayBuffer<T, Vector<T>, Vector<T>> ReplayBuffer;
    private readonly NeuralNetworkArchitecture<T> _architecture;

    /// <summary>
    /// The CURRENT exploration rate, annealed from <see cref="TradingAgentOptions{T}.EpsilonStart"/> toward
    /// <see cref="TradingAgentOptions{T}.EpsilonEnd"/> by <see cref="TradingAgentOptions{T}.EpsilonDecay"/>.
    ///
    /// <para>This field did not exist. <c>SelectAction</c> compared its random draw against
    /// <c>TradingOptions.EpsilonStart</c> — a constant — so the behaviour policy never annealed: at the
    /// shipped default of 1.0 the agent chose uniformly at random on EVERY training step, for the whole run,
    /// and its learning curve was pure noise. <c>EpsilonEnd</c> and <c>EpsilonDecay</c> were declared, were
    /// validated against each other in <c>TradingAgentOptions.Validate</c>, were plumbed through
    /// <c>TradingAgentBase.CreateBaseOptions</c>, and were read by nothing.</para>
    ///
    /// <para>Not part of serialized state, and deliberately so: exploration is a TRAINING concern. Every
    /// serving path calls <c>SelectAction(state, training: false)</c>, which never consults epsilon, so a
    /// reloaded checkpoint starting a fresh anneal changes no decision it makes. <see cref="DQNAgent{T}"/>
    /// treats it the same way.</para>
    /// </summary>

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int FeatureCount => TradingOptions.StateSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the FinancialDQNAgent class.
    /// </summary>
    /// <param name="architecture">The user-provided architecture for the Q-network.</param>
    /// <param name="options">Configuration options for the trading agent.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialDQNAgent model, FinancialDQNAgent sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public FinancialDQNAgent()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 3),
            options: new FinancialDQNAgentOptions<T> { StateSize = 10, ActionSize = 3 })
    {
    }

    public FinancialDQNAgent(NeuralNetworkArchitecture<T> architecture, TradingAgentOptions<T> options)
        // The Huber loss with its bend at 1 unless the caller chose a loss: Mnih et al. 2015 clip the TD error to [-1, 1],
        // which gives the same gradient.
        : base(options, new HuberLoss<T>())
    {
        _options = options;
        _architecture = architecture;

        EnsureDqnLayers(architecture, options);

        // Mnih et al. 2015, Extended Data Table 1: centered RMSProp, decay 0.95 for both running averages, 0.01 under
        // the square root, no momentum on the normalized step and no norm clipping. DQNAgent uses the same.
        _qNetwork = new NeuralNetwork<T>(architecture,
            new AiDotNet.Optimizers.RootMeanSquarePropagationOptimizer<T, Tensor<T>, Tensor<T>>(null,
                new RootMeanSquarePropagationOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = NumOps.ToDouble(options.LearningRate),
                    UseAdaptiveLearningRate = false,
                    InitialMomentum = 0.0,
                    UseAdaptiveMomentum = false,
                    Decay = 0.95,
                    Epsilon = 0.01,
                    Centered = true,
                    EpsilonInsideRoot = true,
                    EnableGradientClipping = false,
                }),
            LossFunction);
        _targetNetwork = new NeuralNetwork<T>(architecture.CloneForModelConstruction(), lossFunction: LossFunction);
        Networks.Add(_qNetwork);
        Networks.Add(_targetNetwork);
        ReplayBuffer = new UniformReplayBuffer<T, Vector<T>, Vector<T>>(options.ReplayBufferSize, options.Seed, sampleWithReplacement: true);
        UpdateTargetNetwork();
    }

    // The shared TrainOnTakenActions step with the loss summed over the batch. Row i of the packed target is
    // [one-hot(a_i), y_i], which a compiled step binds afresh on every update.
    private T TrainOnSummedLoss(Tensor<T> states, IReadOnlyList<int> takenActions, Vector<T> tdTargets, int actionCount)
    {
        int n = tdTargets.Length;
        var packed = AiDotNetEngine.Current.TensorConcatenate(new[]
        {
            TakenActionMask(takenActions, actionCount),
            Tensor<T>.FromVector(tdTargets, new[] { n, 1 }),
        }, 1);
        var network = (NeuralNetworkBase<T>)_qNetwork;
        return network.TrainCustomTapeStep(states, packed, network.ForwardForTraining, (q, data) =>
        {
            var engine = AiDotNetEngine.Current;
            var taken = engine.TensorSlice(data, new[] { 0, 0 }, new[] { n, actionCount });
            var target = engine.Reshape(engine.TensorSlice(data, new[] { 0, actionCount }, new[] { n, 1 }), new[] { n });
            return engine.TensorMultiplyScalar(LossFunction.ComputeTapeLoss(TakenActionValues(q, taken), target), NumOps.FromDouble(n));
        });
    }

    /// <summary>
    /// Whether this agent decouples action SELECTION from action EVALUATION in the TD target
    /// (<see cref="FinancialDQNAgentOptions{T}.UseDoubleDQN"/>). Plain <see cref="TradingAgentOptions{T}"/>
    /// carries no such flag, so a non-DQN options object keeps the single-network maximum.
    /// </summary>
    private bool UsesDoubleDQN =>
        _options is FinancialDQNAgentOptions<T> dqnOptions && dqnOptions.UseDoubleDQN;

    /// <summary>
    /// Whether the agent-built Q-network uses a dueling head
    /// (<see cref="FinancialDQNAgentOptions{T}.UseDuelingNetwork"/>).
    /// </summary>
    /// <remarks>
    /// Only meaningful for a network this agent built: an architecture that arrived carrying its own layers
    /// is used exactly as given, so the option cannot silently rebuild it.
    /// </remarks>
    internal bool UsesDuelingNetwork { get; private set; }

    /// <summary>
    /// Builds the Q-network's default layers, honouring
    /// <see cref="FinancialDQNAgentOptions{T}.UseDuelingNetwork"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// With dueling off this is the shared ReLU MLP every trading agent builds. With it on, the hidden
    /// trunk is followed by a <see cref="DuelingCombinationLayer{T}"/>, which holds its own V(s) and
    /// A(s,a) projections and emits Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a)) — the identifiability form of
    /// Wang et al. 2016, Eq. 9. The layer is a valid network output head, so the dueling network is still
    /// an ordinary sequential <see cref="NeuralNetwork{T}"/> and every other code path is unchanged.
    /// </para>
    /// <para><b>For Beginners:</b> A dueling network learns "how good is this state" separately from "how
    /// much better is each action than average", which learns faster in states where the action barely
    /// matters — most bars of a price series.</para>
    /// </remarks>
    private void EnsureDqnLayers(NeuralNetworkArchitecture<T> architecture, TradingAgentOptions<T> options)
    {
        if (architecture is null) throw new ArgumentNullException(nameof(architecture));

        bool wantsDueling = options is FinancialDQNAgentOptions<T> dqnOptions && dqnOptions.UseDuelingNetwork;
        if (!wantsDueling)
        {
            EnsureDefaultLayers(architecture, options.StateSize, options.ActionSize);
            return;
        }

        if (architecture.CalculatedInputSize != options.StateSize)
        {
            throw new ArgumentException(
                $"Architecture input size {architecture.CalculatedInputSize} does not match expected {options.StateSize}.",
                nameof(architecture));
        }

        if (architecture.OutputSize != options.ActionSize)
        {
            throw new ArgumentException(
                $"Architecture output size {architecture.OutputSize} does not match expected {options.ActionSize}.",
                nameof(architecture));
        }

        ApplyNetworkSeed(architecture);

        if (architecture.Layers.Count != 0)
        {
            // Caller-supplied layers win, exactly as for the non-dueling path.
            return;
        }

        var hiddenSizes = GetHiddenLayerSizes();
        if (hiddenSizes.Length == 0)
        {
            throw new ArgumentException(
                "UseDuelingNetwork requires at least one hidden layer: the dueling head projects TRUNK "
                + "features into its value and advantage streams, so HiddenLayers must not be empty.",
                nameof(options));
        }

        int trunkWidth = hiddenSizes[hiddenSizes.Length - 1];
        AddSeededDefaultLayers(architecture, () =>
        {
            var layers = new List<ILayer<T>>(hiddenSizes.Length + 1);
            foreach (int width in hiddenSizes)
            {
                layers.Add(new DenseLayer<T>(width, (IActivationFunction<T>)new ReLUActivation<T>()));
            }

            layers.Add(new DuelingCombinationLayer<T>(trunkWidth, options.ActionSize, seed: architecture.RandomSeed));
            return layers;
        });

        UsesDuelingNetwork = true;
    }

    #endregion

    #region Action Selection

    /// <summary>
    /// Number of gradient updates this agent has applied. Drives the epsilon schedule (and, being
    /// persisted with the agent, lets a reloaded agent resume its schedule instead of restarting it).
    /// </summary>
    private int _updateCount;
    // Counts hard syncs, starting at 1 for the constructor's initial copy. Published so a test can
    // check the SCHEDULE rather than just the total: TargetSyncCount == 1 + updates / frequency is an
    // exact identity under a deterministic sync, and the old 1-in-N coin flip could not satisfy it.
    private int _targetSyncCount;

    /// <summary>
    /// Current exploration rate: <c>max(EpsilonEnd, EpsilonStart * EpsilonDecay^updates)</c>, where
    /// <c>updates</c> counts the gradient updates applied so far (the same per-update multiplicative
    /// schedule as the library's <c>DQNAgent</c>). No decay happens during warmup, while nothing is learned.
    /// </summary>
    public double CurrentEpsilon
    {
        get
        {
            double start = TradingOptions.EpsilonStart;
            double end = TradingOptions.EpsilonEnd;
            double decayed = start * Math.Pow(TradingOptions.EpsilonDecay, _updateCount);
            return Math.Max(end, decayed);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Epsilon-greedy: in training mode, with probability <see cref="CurrentEpsilon"/> a uniformly random
    /// action is taken, otherwise the action with the highest Q-value. Both draws come from the agent's
    /// seeded random stream. Epsilon decays from <see cref="TradingAgentOptions{T}.EpsilonStart"/> toward
    /// <see cref="TradingAgentOptions{T}.EpsilonEnd"/> by <see cref="TradingAgentOptions{T}.EpsilonDecay"/> per
    /// gradient update.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Early in training the agent mostly tries random trades to learn what they do;
    /// as it learns, it increasingly trusts its own Q-value estimates.
    /// </para>
    /// </remarks>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
        => SelectAction(state, training, legalActions: null);

    /// <inheritdoc cref="IMaskableAgent{T}.SelectAction(Vector{T}, bool, bool[])"/>
    /// <remarks>
    /// <para><b>BOTH selection sites are masked, and that is the point.</b> An epsilon-greedy agent has two
    /// ways to choose an action: the exploration draw and the greedy argmax. Masking only the argmax — the
    /// commonest way to get this wrong — leaves exploration selecting illegal actions at rate epsilon, which
    /// early in training is nearly every step, and those are precisely the steps the agent learns most
    /// from.</para>
    ///
    /// <para>The argmax SKIPS illegal indices rather than lowering their Q-value. Lowering invites the
    /// question "how low is low enough", and the answer depends on the numeric range the network happens to
    /// produce; skipping does not.</para>
    /// </remarks>
    public Vector<T> SelectAction(Vector<T> state, bool training, bool[]? legalActions)
    {
        var mask = ActionMasking.Validate(legalActions, TradingOptions.ActionSize);

        // The ANNEALED rate, not the starting one, and the agent's seeded stream rather than a fresh
        // secure Random per call: CurrentEpsilon and Random both arrived on master while this branch
        // was open, and they fix the two defects the masking work would otherwise have preserved --
        // exploration pinned at EpsilonStart, and a non-reproducible draw.
        if (training && Random.NextDouble() < CurrentEpsilon)
        {
            var action = new Vector<T>(TradingOptions.ActionSize);
            int randomAction = ActionMasking.RandomLegal(Random, mask, TradingOptions.ActionSize);
            action[randomAction] = NumOps.One;
            return action;
        }

        var qValues = _qNetwork.Predict(Tensor<T>.FromVector(state)).ToVector();

        var result = new Vector<T>(TradingOptions.ActionSize);
        result[ActionMasking.ArgMaxLegal(qValues, mask, NumOps)] = NumOps.One;
        return result;
    }

    #endregion

    #region Training

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialDQNAgent model, Train performs a training step. This updates the FinancialDQNAgent architecture so it learns from data.
    /// </para>
    /// </remarks>
    public override T Train()
    {
        // A supervised one-shot Train(state, target) call bypasses the autonomous-exploration batch
        // gate and trains on the samples gathered so far (clamped to the buffer); autonomous stepping
        // still requires a full minibatch before updating.
        int effectiveBatchSize = SupervisedUpdateRequested
            ? System.Math.Min(TradingOptions.BatchSize, ReplayBuffer.Count)
            : TradingOptions.BatchSize;
        if (effectiveBatchSize <= 0 || ReplayBuffer.Count < effectiveBatchSize)
            return NumOps.Zero;

        // TradingAgentOptions.WarmupSteps: collect this many transitions before the first update.
        if (IsInWarmup(ReplayBuffer.Count)) return NumOps.Zero;

        var batch = ReplayBuffer.Sample(effectiveBatchSize);
        int n = batch.Count;
        if (n == 0) return NumOps.Zero;

        // Batched DQN update: run the online and target Q-networks once over the whole minibatch,
        // build the per-row TD target, then do ONE batched backward — instead of an autograd tape
        // per experience (the per-sample loop dominated RL training time — see profiling).
        int stateDim = batch[0].State.Length;
        var gamma = NumOps.FromDouble(Convert.ToDouble(TradingOptions.DiscountFactor));

        var engine = AiDotNetEngine.Current;
        using var states = engine.TensorStack(
            batch.Select(exp => Tensor<T>.FromVector(exp.State)).ToArray(), 0);
        using var nextStates = engine.TensorStack(
            batch.Select(exp => Tensor<T>.FromVector(exp.NextState)).ToArray(), 0);

        // Predict returns an owned tensor; ToVector copies out of it, so the tensor itself has to be
        // released or its pooled storage is held until finalization.
        using var currentQTensor = _qNetwork.Predict(states);
        var currentQ = currentQTensor.ToVector();                   // [n * actionCount], row-major
        using var nextQTensor = _targetNetwork.Predict(nextStates);
        var nextQ = nextQTensor.ToVector();                         // [n * actionCount]
        int actionCount = currentQ.Length / n;

        // Double DQN (van Hasselt et al. 2016) decouples selection from evaluation: the ONLINE network
        // picks argmax_a' Q(s',a') and the TARGET network supplies that action's value. Plain DQN takes
        // max_a' Q'(s',a') from the target alone, where the same network both picks and scores the action
        // and its own positive noise is therefore systematically selected for — the overestimation bias.
        bool doubleDqn = UsesDoubleDQN;
        Vector<T>? onlineNextQ = null;
        if (doubleDqn)
        {
            using var onlineNextQTensor = _qNetwork.Predict(nextStates);
            onlineNextQ = onlineNextQTensor.ToVector();
        }

        // TD targets at the taken-action slots (the other slots hold the current Q and are not trained on).
        var shape = new[] { n, actionCount };
        var legal = batch
            .SelectMany(exp => ActionMasking.Validate(exp.NextLegalActions, actionCount)
                ?? Enumerable.Repeat(true, actionCount).ToArray())
            .ToArray();
        var actionRows = engine.TensorStack(batch.Select(exp => Tensor<T>.FromVector(exp.Action)).ToArray(), 0);
        using var expected = TemporalDifferenceTargets(
            engine.Reshape(currentQTensor, shape),
            engine.Reshape(Tensor<T>.FromVector(onlineNextQ ?? nextQ), shape),
            engine.Reshape(Tensor<T>.FromVector(nextQ), shape),
            legal,
            new Tensor<T>(batch.Select(exp => exp.Reward).ToArray(), new[] { n }),
            batch.Select(exp => exp.Done).ToArray(),
            actionRows,
            gamma);
        // One minibatch step on the loss of Q(s, a) for the action taken, summed over the batch as in the code of Mnih
        // et al. 2015 (the 0.01 in its RMSProp is not small against an averaged gradient; DQNAgent does the same).
        var takenActions = ActionIndices(actionRows).ToVector().ToArray();
        var tdTargets = TakenActionValues(expected, TakenActionMask(takenActions, actionCount)).ToVector();
        T loss = TrainOnSummedLoss(states, takenActions, tdTargets, actionCount);

        CompleteGradientUpdate();


        // Anneal AFTER a real update, never on the early-return paths above: those bail out because the
        // replay buffer has not filled a minibatch yet, so nothing was learned and exploration has not
        // earned a reduction. Same schedule and floor as DQNAgent.

        return loss;
    }

    /// <summary>
    /// Trading metrics plus the CURRENT exploration rate.
    /// </summary>
    /// <remarks>
    /// <para><c>GetTradingMetrics</c> reports Sharpe, drawdown, cumulative return, win rate, trade count,
    /// portfolio value and initial capital — every one an OUTCOME. None of them distinguishes a policy that
    /// learned from one acting uniformly at random, which is how a never-annealing epsilon stayed invisible
    /// while the agent produced noise. Publishing the rate makes the exploration schedule observable from
    /// outside, so a regression in it fails a test instead of quietly degrading every result.</para>
    /// </remarks>
    public override Dictionary<string, T> GetMetrics()
    {
        var metrics = base.GetMetrics();
        metrics["Epsilon"] = NumOps.FromDouble(CurrentEpsilon);
        return metrics;
    }

    /// <summary>
    /// Executes UpdateTargetNetwork for the FinancialDQNAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialDQNAgent model, UpdateTargetNetwork updates internal parameters or state. This keeps the FinancialDQNAgent architecture aligned with the latest values.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Advances the schedules that one applied gradient update earns: the epsilon anneal and the
    /// deterministic target sync.
    /// </summary>
    /// <remarks>
    /// Shared by Train() and ApplyGradients() so a caller driving the network directly follows the same
    /// schedule. ApplyGradients previously hard-synced on EVERY call, which kept the target identical to
    /// the online network and erased the very lag that makes the TD target stable.
    ///
    /// The sync used to fire on an unseeded 1-in-N coin flip, so the target could go stale for arbitrarily
    /// long stretches and two runs with the same seed synced at different steps.
    /// </remarks>
    private void CompleteGradientUpdate()
    {
        int targetUpdateFrequency = Math.Max(1, TradingOptions.TargetUpdateFrequency);
        // Past the end of int the count goes back by whole intervals, so the targets keep their schedule.
        _updateCount = _updateCount < int.MaxValue ? _updateCount + 1 : int.MaxValue - targetUpdateFrequency + 1;
        if (_updateCount % targetUpdateFrequency == 0)
        {
            UpdateTargetNetwork();
        }
    }

    private void UpdateTargetNetwork()
    {
        _targetSyncCount++;
        _targetNetwork.UpdateParameters(_qNetwork.GetParameters());
    }

    /// <summary>
    /// The DQN regression targets <c>[n, actions]</c>: <paramref name="currentQ"/> with each row's taken-action slot
    /// replaced by the TD target <c>r + gamma * Q_eval(s', a*)</c> (<c>r</c> alone on terminal rows), where
    /// <c>a*</c> is the first legal action of greatest <paramref name="selectionQ"/> (the online network under
    /// Double DQN, the target network otherwise) and <paramref name="evaluationQ"/> is the target network.
    /// </summary>
    /// <remarks>
    /// Action indices stay <c>int</c> throughout (argmax, gather, one-hot): comparing indices in
    /// <typeparamref name="T"/> merges neighbouring actions once they exceed what <typeparamref name="T"/>
    /// represents exactly (2048 in Half, where 2049 rounds to 2048).
    /// </remarks>
    internal static Tensor<T> TemporalDifferenceTargets(
        Tensor<T> currentQ, Tensor<T> selectionQ, Tensor<T> evaluationQ, bool[] legal,
        Tensor<T> rewards, bool[] done, Tensor<T> actions, T gamma)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = currentQ.Shape[0];
        var negativeInfinity = new Tensor<T>(currentQ.Shape.ToArray());
        engine.TensorFill(negativeInfinity, ops.FromDouble(double.NegativeInfinity));

        var bestAction = engine.Reshape(
            engine.TensorArgMax(engine.TensorWhere(legal, selectionQ, negativeInfinity), 1), new[] { n, 1 });
        var maxNextQ = engine.Reshape(engine.TensorTakeAlongDim(evaluationQ, bestAction, 1), new[] { n });
        var tdTarget = engine.TensorWhere(
            done, rewards, engine.TensorAdd(rewards, engine.TensorMultiplyScalar(maxNextQ, gamma)));

        var takenSlot = engine.TensorOneHot<T>(ActionIndices(actions), currentQ.Shape[1]);
        return engine.TensorWhere(
            takenSlot,
            engine.TensorBroadcastTo(engine.Reshape(tdTarget, new[] { n, 1 }), currentQ.Shape.ToArray()),
            currentQ);
    }

    /// <summary>
    /// Per row of one-hot actions <c>[rows, actions]</c>: the first slot within 1e-5 of 1, or 0 when none is
    /// (the argmax of the 0/1 hit mask, whose first maximum is the first hit).
    /// </summary>
    private static Tensor<int> ActionIndices(Tensor<T> actions)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var hit = engine.TensorLessThan(
            engine.TensorAbs(engine.TensorSubtractScalar(actions, ops.One)), ops.FromDouble(1e-5));
        return engine.TensorArgMax(hit, 1);
    }

    #endregion

    #region Base Implementation

    /// <summary>
    /// Executes LoadModel for the FinancialDQNAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialDQNAgent model, LoadModel performs a supporting step in the workflow. It keeps the FinancialDQNAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override void LoadModel(string filepath)
    {
        var data = File.ReadAllBytes(filepath);
        Deserialize(data);
    }

    /// <summary>
    /// Executes SaveModel for the FinancialDQNAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialDQNAgent model, SaveModel performs a supporting step in the workflow. It keeps the FinancialDQNAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override void SaveModel(string filepath)
    {
        var data = Serialize();
        File.WriteAllBytes(filepath, data);
    }

    /// <summary>
    /// Executes StoreExperience for the FinancialDQNAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialDQNAgent model, StoreExperience performs a supporting step in the workflow. It keeps the FinancialDQNAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
        => StoreExperience(state, action, reward, nextState, done, nextLegalActions: null);

    /// <inheritdoc/>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool done, bool[]? nextLegalActions)
        => Remember(state, action, reward, nextState, done, truncated: false, nextLegalActions);

    /// <inheritdoc/>
    /// <remarks>
    /// A truncated (time-limit) transition still bootstraps from its successor: only <paramref name="terminated"/>
    /// removes the successor value.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
        => Remember(state, action, reward, nextState, terminated, truncated, nextLegalActions: null);

    private void Remember(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool terminated, bool truncated,
        bool[]? nextLegalActions)
    {
        ValidateTransitionShape(state, action, nextState);
        var mask = terminated ? null : ActionMasking.Validate(nextLegalActions, TradingOptions.ActionSize);
        var experience = new Experience<T>(state, action, ScaleReward(reward), nextState, terminated)
        {
            NextLegalActions = mask,
            Truncated = truncated && !terminated,
        };
        ReplayBuffer.Add(experience);
    }

    #endregion

    #region Serialization

    #endregion

    #region Model Metadata

    /// <inheritdoc/>
    /// <remarks>Adds the current exploration rate under the key <c>"Epsilon"</c>.</remarks>
    public override Dictionary<string, T> GetTradingMetrics()
    {
        var metrics = base.GetTradingMetrics();
        metrics["Epsilon"] = NumOps.FromDouble(CurrentEpsilon);
        metrics["TargetSyncCount"] = NumOps.FromDouble(_targetSyncCount);
        metrics["TrainingSteps"] = NumOps.FromDouble(_updateCount);
        return metrics;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialDQNAgent model, GetModelMetadata performs a supporting step in the workflow. It keeps the FinancialDQNAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "AgentType", "FinancialDQN" },
                { "ParameterCount", ParameterCount }
            }
        };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialDQNAgent model, ComputeGradients performs a supporting step in the workflow. It keeps the FinancialDQNAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public Vector<T> ComputeGradients(Vector<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        return _qNetwork.ComputeGradients(Tensor<T>.FromVector(input), Tensor<T>.FromVector(target), lossFunction);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialDQNAgent model, ApplyGradients performs a supporting step in the workflow. It keeps the FinancialDQNAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        _qNetwork.ApplyGradients(gradients, learningRate);
        CompleteGradientUpdate();
    }

    #endregion
}
