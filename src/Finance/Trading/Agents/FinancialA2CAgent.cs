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
using AiDotNet.Validation;
using AiDotNet.LossFunctions;
using System.Runtime.CompilerServices;

namespace AiDotNet.Finance.Trading.Agents;

/// <summary>
/// Financial Advantage Actor-Critic (A2C) agent for fast trading policy learning.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The A2C (Advantage Actor-Critic) trading agent uses two
/// neural networks working together: an "actor" that decides what trades to make, and a
/// "critic" that evaluates how good those decisions are. The advantage of A2C is that it
/// learns quickly because the critic provides immediate feedback to the actor after each
/// trade, rather than waiting for the end result. It is well-suited for fast-paced trading
/// environments where quick adaptation is important.</para>
/// <para>
/// This is an n-step, on-policy categorical actor-critic: the critic is fit to the n-step return over the
/// rollout (<see cref="FinancialA2CAgentOptions{T}.NSteps"/> steps, or fewer when an episode ends early),
/// not to a one-step TD target, so raising NSteps trades variance for bias in the usual direction. Collect
/// actions with
/// <c>SelectAction(state, training: true)</c> and store them before changing the actor. Each update
/// consumes the current rollout once; it never replays transitions from an older actor.
/// Agent parameter/gradient/checkpoint updates discard pending behavior. Ordinary writes to stable
/// live actor tensors are also detected by storage identity and mutation version.
/// </para>
/// <para>
/// Custom layers with opaque/detached parameter storage, retained raw writable spans and mutations
/// under tensor inference mode must use the agent's explicit update boundary. Do not mutate a policy
/// concurrently with collection. Public collection accepts each sampled action object exactly once
/// for the state values used to select it. Caller-created, copied, foreign, greedy, changed and stale
/// actions are rejected. The explicit supervised <c>Train(state, target)</c> API instead isolates its
/// labelled transition from pending on-policy data. Pending behavior and selection stamps are
/// runtime-only and are not restored from checkpoints.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define actor and critic architectures for A2C trading (30 state features, 3 actions)
/// var actorArch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 30, outputSize: 3);
/// var criticArch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 30, outputSize: 1);
///
/// // Create A2C agent for fast-adapting trading policy
/// var options = new TradingAgentOptions&lt;double&gt;();
/// var model = new FinancialA2CAgent&lt;double&gt;(actorArch, criticArch, options);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.ReinforcementLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ReinforcementLearningAgent)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("Asynchronous Methods for Deep Reinforcement Learning", "https://arxiv.org/abs/1602.01783")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
public partial class FinancialA2CAgent<T> : TradingAgentBase<T>, IGradientComputable<T, Vector<T>, Vector<T>>,
    IMaskableAgent<T>
{

    #region Fields

    private readonly TradingAgentOptions<T> _options;
    private readonly INeuralNetwork<T> _actor;
    private readonly INeuralNetwork<T> _critic;
    private readonly PolicyRuntimeState _policyRuntime = new();
    private bool _initialWarmupComplete;
    private readonly NeuralNetworkArchitecture<T> _actorArchitecture;
    private readonly NeuralNetworkArchitecture<T> _criticArchitecture;
    // One optimizer over both networks, as Stable-Baselines3's ActorCriticPolicy has.
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int FeatureCount => TradingOptions.StateSize;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the FinancialA2CAgent class.
    /// </summary>
    /// <param name="actorArchitecture">User-provided architecture for the policy (actor).</param>
    /// <param name="criticArchitecture">User-provided architecture for the value (critic).</param>
    /// <param name="options">Configuration options for the trading agent.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialA2CAgent model, FinancialA2CAgent sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    public FinancialA2CAgent(
        NeuralNetworkArchitecture<T> actorArchitecture,
        NeuralNetworkArchitecture<T> criticArchitecture,
        TradingAgentOptions<T> options)
        : base(options)
    {
        Guard.NotNull(actorArchitecture);
        Guard.NotNull(criticArchitecture);
        _options = options;
        _actorArchitecture = actorArchitecture;
        _criticArchitecture = criticArchitecture;

        EnsureDefaultLayers(actorArchitecture, options.StateSize, options.ActionSize);
        EnsureDefaultLayers(criticArchitecture, options.StateSize, 1);

        var lossFunction = TradingOptions.LossFunction ?? new MeanSquaredErrorLoss<T>();
        // The joint optimizer below clips once at 0.5. A network that also clipped at its own norm would scale large
        // gradients twice, each time by norm / (norm + 1e-6).
        var networkOptions = new AiDotNet.NeuralNetworks.Options.NeuralNetworkDefaultOptions { MaxGradNorm = 0.0 };
        _actor = new NeuralNetwork<T>(actorArchitecture, optimizer: null, lossFunction: lossFunction, options: networkOptions);
        _critic = new NeuralNetwork<T>(criticArchitecture, optimizer: null, lossFunction: lossFunction, options: networkOptions);
        // Registered for disposal. The replay buffer that used to be built here went with master's
        // move to a rollout held in _policyRuntime.Pending; the two networks still need owning.
        Networks.Add(_actor);
        Networks.Add(_critic);
        // Mnih et al. 2016, section 4 and 8: RMSProp without momentum, decay 0.99, epsilon under the square root. The
        // paper gives no epsilon, start value or clipping: Stable-Baselines3 a2c/a2c.py and common/sb2_compat/
        // rmsprop_tf_like.py use 1e-5, running averages that start at 1, and the gradient norm of both networks
        // together clipped at 0.5.
        _optimizer = new AiDotNet.Optimizers.RootMeanSquarePropagationOptimizer<T, Tensor<T>, Tensor<T>>(
            (IFullModel<T, Tensor<T>, Tensor<T>>)_actor,
            new RootMeanSquarePropagationOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = NumOps.ToDouble(options.LearningRate),
                UseAdaptiveLearningRate = false,
                InitialMomentum = 0.0,
                UseAdaptiveMomentum = false,
                Decay = 0.99,
                Epsilon = 1e-5,
                EpsilonInsideRoot = true,
                InitialMeanSquare = 1.0,
                EnableGradientClipping = true,
                GradientClippingMethod = GradientClippingMethod.ByNorm,
                MaxGradientNorm = 0.5,
            });
    }

    // Both networks, under one optimizer.
    private IReadOnlyList<Tensor<T>> TrainedTensors()
    {
        var tensors = new List<Tensor<T>>(((NeuralNetworkBase<T>)_actor).CollectModelTrainableTensors());
        tensors.AddRange(((NeuralNetworkBase<T>)_critic).CollectModelTrainableTensors());
        return tensors;
    }

    /// <summary>
    /// Transitions collected since the last policy update.
    /// </summary>
    public int PendingRolloutLength => _policyRuntime.Pending.Count;

    /// <summary>
    /// Environment steps collected before each update, from
    /// <see cref="FinancialA2CAgentOptions{T}.NSteps"/> per environment stream, times
    /// <see cref="FinancialA2CAgentOptions{T}.NumEnvironments"/> interleaved streams (a rollout of NSteps steps of
    /// every environment). Falls back to the batch size when the options object carries no A2C section.
    /// </summary>
    /// <remarks>
    /// Clamped by the pending-rollout capacity for the same reason <see cref="TradingAgentBase{T}.IsInWarmup"/>
    /// clamps its threshold: <see cref="EnqueueTransition"/> caps the rollout at
    /// <see cref="TradingAgentOptions{T}.ReplayBufferSize"/> and drops the oldest transition, so an NSteps
    /// larger than that capacity could never be reached and a continuing episode would silently never
    /// produce an update.
    /// </remarks>
    private int StepsPerUpdate => Math.Min(
        TradingOptions is FinancialA2CAgentOptions<T> a2cOptions
            ? Math.Max(1, a2cOptions.NSteps) * Math.Max(1, a2cOptions.NumEnvironments)
            : Math.Max(1, TradingOptions.BatchSize),
        Math.Max(1, TradingOptions.ReplayBufferSize));

    /// <summary>
    /// Number of interleaved environment streams in the rollout, from
    /// <see cref="FinancialA2CAgentOptions{T}.NumEnvironments"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// With more than one environment the caller stores transitions round-robin, so the rollout holds
    /// <c>NumEnvironments</c> interleaved streams and transition <c>t</c> belongs to stream
    /// <c>t % NumEnvironments</c>. The n-step return must chain along a STREAM, not along the interleaved
    /// list, or each step would bootstrap from an unrelated environment's next state.
    /// </para>
    /// </remarks>
    private int EnvironmentCount => TradingOptions is FinancialA2CAgentOptions<T> a2cOptions
        ? Math.Max(1, a2cOptions.NumEnvironments)
        : 1;

    #endregion

    #region Action Selection

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// The actor emits one LOGIT per discrete action (its output layer is linear, so the values are
    /// unbounded and do not sum to one). The policy is the categorical distribution
    /// <c>pi(a|s) = softmax(logits)[a]</c>: in training mode an action is sampled from it (using the agent's
    /// seeded random stream), otherwise the most probable action is returned. The same distribution is the
    /// one <see cref="Train()"/> differentiates, so exploration and learning agree.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The actor scores every trade option; softmax turns the scores into
    /// probabilities. While training the agent rolls a weighted die over those probabilities (so it keeps
    /// trying every option in proportion to how good it currently thinks it is); when trading for real it
    /// picks the highest-probability option.
    /// </para>
    /// </remarks>
    public override Vector<T> SelectAction(Vector<T> state, bool training = true)
        => SelectAction(state, training, legalActions: null);

    /// <inheritdoc cref="IMaskableAgent{T}.SelectAction(Vector{T}, bool, bool[])"/>
    /// <remarks>
    /// <para><b>The mask is applied to the distribution, not to the logits</b> — zeroing the illegal entries
    /// and RENORMALISING what remains. The actor does emit logits, so <c>ActionMasking.MaskLogits</c>
    /// would normally be the place for it, but <see cref="SoftmaxProbabilities"/> throws on a non-finite
    /// logit as its diverged-actor guard and MaskLogits works by writing negative infinity. Nothing is lost:
    /// renormalising a softmax over the legal set gives the same numbers as a softmax over the legal logits.</para>
    ///
    /// <para>The renormalisation is the whole point. <see cref="SampleCategorical"/> walks a cumulative sum
    /// and returns <c>probabilities.Length - 1</c> if it falls off the end. Zeroing without renormalising
    /// leaves the entries summing to less than one, so any draw above that reduced total falls through and
    /// returns the LAST index — whether or not it is legal.</para>
    ///
    /// <para>Both branches are masked. Masking only the sampling path would leave greedy evaluation free to
    /// argmax onto an illegal action, which is the same defect wearing evaluation clothes.</para>
    /// </remarks>
    public Vector<T> SelectAction(Vector<T> state, bool training, bool[]? legalActions)
    {
        Guard.NotNull(state);
        if (state.Length != TradingOptions.StateSize)
            throw new ArgumentException("State length must match StateSize.", nameof(state));
        if (legalActions is not null) _ = ActionMasking.NegativeInfinity(NumOps);
        // Move the rollout's state copy to selection so the returned action is tied to the
        // actual input values. Successful storage takes ownership of this snapshot without
        // making a second state copy. Evaluation does not allocate a rollout snapshot.
        var selectedState = training ? state.Clone() : null;
        var logits = _actor.Predict(Tensor<T>.FromVector(selectedState ?? state)).ToVector();

        // Provenance work belongs to training selections only. An evaluation selection cannot be stored
        // (StoreExperience rejects a stamp whose Sampled is false), so stamping it only inserted an
        // unusable entry, and the next training selection and StoreExperience both synchronize storage
        // anyway — so skipping it here cannot miss a policy change.
        if (training)
        {
            SynchronizePolicyStorage();
        }

        // Masked AFTER the softmax, not before it. MaskLogits would be the cheaper and more usual
        // choice, but SoftmaxProbabilities throws on a non-finite logit -- deliberately, as the
        // diverged-actor guard -- and MaskLogits works by writing negative infinity. The two are
        // equivalent anyway: renormalising a softmax over the legal set gives the same numbers as a
        // softmax over the legal logits.
        var mask = ActionMasking.Validate(legalActions, TradingOptions.ActionSize);
        var probabilities = ActionMasking.MaskProbabilities(SoftmaxProbabilities(logits), mask, NumOps);

        // Both branches are masked. SampleCategorical is safe on a masked distribution because
        // MaskProbabilities renormalises -- without that the entries sum to less than one, and a
        // draw above the reduced total falls through the cumulative loop and returns the LAST index
        // whether or not it is legal. ArgMaxLegal rather than ArgMaxIndex on the greedy branch so
        // the skip is stated rather than inferred from the zeroes.
        int actionIndex = training
            ? SampleCategorical(probabilities)
            : ActionMasking.ArgMaxLegal(probabilities, mask, NumOps);
        var action = new Vector<T>(TradingOptions.ActionSize);
        action[actionIndex] = NumOps.One;
        if (training)
        {
            _policyRuntime.Selections.Add(
                action, new SelectionStamp(_policyRuntime.Epoch, training, actionIndex, selectedState, legalActions));
        }

        return action;
    }

    /// <summary>
    /// Numerically stable softmax of the actor logits (the engine softmax subtracts the max before
    /// exponentiating), in the agent's numeric type.
    /// </summary>
    private static Vector<T> SoftmaxProbabilities(Vector<T> logits)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var values = logits.AsTensor();

        // Fail on a diverged actor rather than converting it into a trade. A non-finite logit makes the
        // softmax NaN; SampleCategorical then never satisfies r < cumulative so it returns the LAST tier
        // while the greedy branch returns the FIRST -- a specific position decision silently produced by a
        // numerical failure.
        var nonFinite = engine.TensorWhere(
            engine.TensorIsFinite(values), engine.TensorZerosLike(values), engine.TensorOnesLike(values));
        if (numOps.GreaterThan(engine.TensorSum(nonFinite), numOps.Zero))
        {
            int index = engine.TensorArgMax(nonFinite, 0).GetFlat(0);
            throw new InvalidOperationException(
                $"Policy logit[{index}] is {logits.AsSpan()[index]}, so the actor has diverged and no action "
                + "distribution can be formed. Refusing to select a trade from a non-finite policy.");
        }

        return engine.Softmax(logits);
    }

    /// <summary>
    /// Samples an action index from a categorical distribution using the agent's seeded random stream:
    /// the first index whose cumulative probability exceeds one uniform draw.
    /// </summary>
    private int SampleCategorical(Vector<T> probabilities)
    {
        var engine = AiDotNetEngine.Current;
        double r = Random.NextDouble();
        var cumulative = engine.TensorCumSum(probabilities.AsTensor(), 0);

        // The cumulative sum is non-decreasing, so the entries at or below r form a prefix and their count is
        // the first index above r (counted in int, which holds any action count exactly).
        var above = engine.TensorGreaterThan(cumulative, NumOps.FromDouble(r)).Cast<int>();
        int index = probabilities.Length - engine.TensorSum(above);
        if (index < probabilities.Length) return index;

        // Round-off left the whole cumulative sum at or below r. The last legal entry takes the remainder, as in
        // FinancialPPOAgent: the largest position (1-based, so 0 never wins) whose probability is positive. The last
        // index could be a masked, zero-probability action.
        var positivePositions = engine.TensorMultiply(
            engine.TensorGreaterThan(probabilities.AsTensor(), NumOps.Zero).Cast<int>(),
            engine.TensorArange<int>(1, probabilities.Length + 1, 1));
        int last = engine.TensorMaxValue(positivePositions);
        return last > 0 ? last - 1 : probabilities.Length - 1;
    }

    #endregion

    #region Training

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Consumes all pending current-policy transitions once, fits the critic to the n-step return
    /// <c>G_t = r_t + gamma*r_{t+1} + ... </c> (chained backwards along each environment stream and
    /// bootstrapped with <c>V(s')</c> at the tail of an unfinished rollout and wherever an episode was cut off
    /// without ending, so the advantage is <c>G_t - V(s_t)</c>), and moves the actor's softmax policy along its
    /// advantage-weighted gradient (plus an <see cref="TradingAgentOptions{T}.EntropyCoefficient"/> entropy bonus).
    /// Both networks take one joint step on the returned loss: the policy loss plus
    /// <see cref="TradingAgentOptions{T}.ValueCoefficient"/> times the critic loss (Stable-Baselines3 a2c/a2c.py).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialA2CAgent model, Train performs a training step. This updates the FinancialA2CAgent architecture so it learns from data.
    /// </para>
    /// </remarks>
    public override T Train()
    {
        // A supervised one-shot Train(state, target) call bypasses the on-policy rollout gate and trains on
        // whatever has been collected so far; autonomous stepping waits for a full rollout.
        SynchronizePolicyStorage();
        int n = _policyRuntime.Pending.Count;
        if (n == 0) return NumOps.Zero;

        // TradingAgentOptions.WarmupSteps governs the FIRST update only; batch readiness governs every
        // update after it.
        if (!_initialWarmupComplete && IsInWarmup(n)) return NumOps.Zero;

        // On-policy gate: learn from the rollout just collected, once it is a full NSteps long, or the
        // episode ended and at least a batch has accumulated. A terminal step closes a short rollout
        // early (it cannot grow further), but does not force an update on a sub-batch rollout.
        var batch = _policyRuntime.Pending.ToArray();
        bool episodeClosed = batch[n - 1].Done || batch[n - 1].Truncated;
        if (!SupervisedUpdateRequested && n < StepsPerUpdate && !(episodeClosed && n >= TradingOptions.BatchSize))
        {
            return NumOps.Zero;
        }

        // The rollout IS the batch, in collection order — no sampling, so no stale off-policy data.
        // Consume before the first forward/update: a partially failed critic/actor update must never
        // retry this behavior.
        // Only an AUTONOMOUS update retires the warmup gate. IsInWarmup returns false while a supervised
        // Train(state, target) is in flight, so letting that path set the flag would let one explicit
        // supervised call cancel the configured WarmupSteps for every later autonomous update.
        if (!SupervisedUpdateRequested)
        {
            _initialWarmupComplete = true;
        }

        InvalidatePolicy();

        // Batched advantage-actor-critic update: one batched forward/backward for the critic and
        // the actor instead of one autograd tape per experience (the per-sample loop dominated RL
        // training time — see profiling). Standard mini-batch update.
        var engine = AiDotNetEngine.Current;
        var states = engine.TensorStack(batch.Select(step => step.State.AsTensor()).ToArray(), 0);
        var nextStates = engine.TensorStack(batch.Select(step => step.NextState.AsTensor()).ToArray(), 0);

        // n-step returns along each environment stream, bootstrapped from the critic at the end of the
        // rollout:  G_t = r_t + gamma*r_{t+1} + ... + gamma^k * V(s_end),  A_t = G_t - V(s_t).
        // The critic is evaluated BEFORE this step's update (the standard A2C ordering) and the advantage
        // is a constant as far as the actor is concerned. With NumEnvironments > 1 the rollout interleaves
        // that many streams, so the recursion walks each stream separately — chaining along the
        // interleaved list would bootstrap every step from a DIFFERENT environment's next state.
        var vCurrent = engine.Reshape(_critic.Predict(states), new[] { n });
        var vNext = engine.Reshape(_critic.Predict(nextStates), new[] { n });
        T gamma = TradingOptions.DiscountFactor;
        var rewards = new Vector<T>(batch.Select(step => step.Reward)).AsTensor();
        var dones = Tensor<int>.FromVector(
            Vector<int>.Wrap(batch.Select(step => step.Done ? 1 : 0).ToArray()), new[] { n }).Cast<T>();
        var returns = new Tensor<T>(new[] { n });
        int streams = EnvironmentCount;
        for (int stream = 0; stream < streams && stream < n; stream++)
        {
            var members = Enumerable.Range(0, ((n - 1 - stream) / streams) + 1).Select(k => stream + (k * streams)).ToArray();
            var index = Tensor<int>.FromVector(Vector<int>.Wrap(members), new[] { members.Length });
            var lastIndex = Tensor<int>.FromVector(Vector<int>.Wrap(new[] { members[members.Length - 1] }), new[] { 1 });
            // A time limit cut the episode off, or the next stored state is not where this step led: the caller did. Its
            // step then bootstraps from V(s') and the return stops there (Stable-Baselines3 on_policy_algorithm.py,
            // collect_rollouts: a time limit adds gamma * V(terminal observation) to the reward).
            var cutOff = Tensor<int>.FromVector(Vector<int>.Wrap(members.Select((member, k) =>
                k + 1 < members.Length && !batch[member].Done
                    && (batch[member].Truncated || !StateMatches(batch[member].NextState, batch[members[k + 1]].State))
                    ? 1 : 0).ToArray()), new[] { members.Length }).Cast<T>();
            var streamRewards = engine.TensorAdd(engine.TensorTake(rewards, index),
                engine.TensorMultiplyScalar(engine.TensorMultiply(engine.TensorTake(vNext, index), cutOff), gamma));
            var streamReturns = EpisodicRecurrence<T>.SolveBackward(
                streamRewards, engine.TensorAdd(engine.TensorTake(dones, index), cutOff), gamma, engine.TensorTake(vNext, lastIndex));
            returns = engine.TensorScatter(returns, index, streamReturns, 0);
        }

        var targets = engine.Reshape(returns, new[] { n, 1 });
        // Consumed only inside the synchronous custom-loss step below, so it is released when this update returns.
        using var advantages = engine.TensorSubtract(returns, vCurrent);

        // Policy-gradient step on the SAME distribution SelectAction samples from:
        //   L = -mean_i( A_i * log softmax(z_i)[a_i] ) - beta * mean_i( H(softmax(z_i)) ).
        // The previous update regressed the logits onto the sampled one-hot action with MSE, which ignores
        // the advantage entirely (a punished action was reinforced exactly like a rewarded one) and treats
        // unbounded logits as probabilities.
        // Every stored action is a validated one-hot vector; stack them as [n, actionSize] so the
        // fused objective slices per-step data along axis 0 without host array captures.
        int stateSize = states.Shape[1];
        int actionSize = TradingOptions.ActionSize;
        var actionMask = engine.TensorStack(batch.Select(step => step.Action.AsTensor()).ToArray(), 0);
        using var maskBias = BuildMaskBias(batch);
        bool hasMask = maskBias is not null;
        var advantageColumn = engine.Reshape(advantages, [n, 1]);
        var stepData = maskBias is not null
            ? engine.TensorConcatenate([states, actionMask, maskBias, advantageColumn, targets], axis: 1)
            : engine.TensorConcatenate([states, actionMask, advantageColumn, targets], axis: 1);

        var entropyCoefficient = NumOps.FromDouble(TradingOptions.EntropyCoefficient);
        var valueCoefficient = NumOps.FromDouble(TradingOptions.ValueCoefficient);
        var valueLoss = TradingOptions.LossFunction ?? new MeanSquaredErrorLoss<T>();
        var trainableActor = (NeuralNetworkBase<T>)_actor;
        var trainableCritic = (NeuralNetworkBase<T>)_critic;
        T loss;
        trainableActor.SetTrainingMode(true);
        trainableCritic.SetTrainingMode(true);
        try
        {
            loss = trainableActor.TrainObjectiveFused(stepData, packed =>
            {
                int rows = packed.Shape[0];
                var stepStates = engine.TensorSlice(packed, [0, 0], [rows, stateSize]);
                var stepActions = engine.TensorSlice(packed, [0, stateSize], [rows, actionSize]);
                int advOffset = stateSize + actionSize;
                Tensor<T>? stepMaskBias = null;
                if (hasMask)
                {
                    stepMaskBias = engine.TensorSlice(packed, [0, advOffset], [rows, actionSize]);
                    advOffset += actionSize;
                }

                var stepAdvantages = engine.Reshape(engine.TensorSlice(packed, [0, advOffset], [rows, 1]), [rows]);
                var actorOutput = trainableActor.ForwardForTraining(stepStates);
                var logits = stepMaskBias is null ? actorOutput : engine.TensorAdd(actorOutput, stepMaskBias);
                var logProbsAll = engine.TensorLogSoftmax(logits, axis: 1);
                var logProbs = PolicyDistributionHelper<T>.SelectDiscreteLogProbFromLogProbs(engine, logProbsAll, stepActions);
                var policyObjective = engine.TensorMultiply(logProbs, stepAdvantages);
                var entropy = PolicyDistributionHelper<T>.ComputeDiscreteEntropyFromLogProbs(engine, logProbsAll);
                var objective = engine.TensorAdd(policyObjective, engine.TensorMultiplyScalar(entropy, entropyCoefficient));
                var allAxes = Enumerable.Range(0, objective.Shape.Length).ToArray();
                var policyLoss = engine.TensorNegate(engine.ReduceMean(objective, allAxes, keepDims: false));

                var stepReturns = engine.TensorSlice(packed, [0, advOffset + 1], [rows, 1]);
                var values = engine.Reshape(trainableCritic.ForwardForTraining(stepStates), [rows, 1]);
                var criticLoss = valueLoss.ComputeTapeLoss(values, stepReturns);
                return engine.TensorAdd(policyLoss, engine.TensorMultiplyScalar(criticLoss, valueCoefficient));
            }, _optimizer, TrainedTensors);
        }
        finally
        {
            trainableActor.SetTrainingMode(false);
            trainableCritic.SetTrainingMode(false);
        }

        LossHistory.Add(loss);

        return loss;
    }

    private Tensor<T>? BuildMaskBias(PolicyExperience[] batch)
    {
        if (!batch.Any(step => step.LegalActions is not null)) return null;
        int width = TradingOptions.ActionSize;
        var data = new T[batch.Length * width];
        var blocked = ActionMasking.NegativeInfinity(NumOps);
        for (int row = 0; row < batch.Length; row++)
        {
            var mask = batch[row].LegalActions;
            if (mask is null) continue;
            for (int col = 0; col < width; col++)
                if (!mask[col]) data[row * width + col] = blocked;
        }
        return new Tensor<T>(data, [batch.Length, width]);
    }


    #endregion

    #region Base Implementation

    /// <summary>
    /// Executes LoadModel for the FinancialA2CAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialA2CAgent model, LoadModel performs a supporting step in the workflow. It keeps the FinancialA2CAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override void LoadModel(string filepath)
    {
        var data = File.ReadAllBytes(filepath);
        Deserialize(data);
    }

    /// <summary>
    /// Executes SaveModel for the FinancialA2CAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialA2CAgent model, SaveModel performs a supporting step in the workflow. It keeps the FinancialA2CAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override void SaveModel(string filepath)
    {
        var data = Serialize();
        File.WriteAllBytes(filepath, data);
    }

    /// <summary>
    /// Copies one current-policy transition into the bounded pending rollout.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Store the original exact one-hot action returned by this agent's
    /// training-mode selection, once, with the matching state values. Copied or caller-created
    /// actions cannot establish which policy sampled them. The state snapshot made at selection,
    /// and copies of the remaining vectors, prevent later environment changes to the transition.
    /// <see cref="TradingAgentOptions{T}.ReplayBufferSize"/> bounds this current rollout; at capacity
    /// the oldest pending transition is dropped. It is not an off-policy replay history.
    /// </para>
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool done, bool[]? nextLegalActions)
    {
        if (!done) ActionMasking.Validate(nextLegalActions, TradingOptions.ActionSize);
        // A2C bootstraps V(s'), not a maximization over next-state actions.
        StoreExperience(state, action, reward, nextState, done);
    }

    /// <inheritdoc/>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
        => StoreExperience(state, action, reward, nextState, done, truncated: false);

    /// <inheritdoc/>
    /// <remarks>
    /// Both ends close the episode. After a truncated (time-limit) step the return still takes in V(s'); after a
    /// terminated one it does not.
    /// </remarks>
    public override void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        int selected = ValidateTransition(state, action, nextState);
        if (!_policyRuntime.Selections.TryGetValue(action, out var selection) ||
            !ReferenceEquals(selection.Epoch, _policyRuntime.Epoch) || !selection.Sampled ||
            selected != selection.ActionIndex || selection.State is not { } selectedState ||
            !StateMatches(state, selectedState))
        {
            throw new InvalidOperationException("Use an unconsumed action sampled by this agent from the current policy for these state values.");
        }

        SynchronizePolicyStorage();
        if (!ReferenceEquals(selection.Epoch, _policyRuntime.Epoch))
            throw new InvalidOperationException("The actor policy changed after this action was sampled.");

        EnqueueTransition(new PolicyExperience(selectedState, action.Clone(), reward, nextState.Clone(), terminated,
            selection.LegalActions is null ? null : (bool[])selection.LegalActions.Clone())
        {
            Truncated = truncated && !terminated,
        });
        // Validation/allocation failure leaves the selection available for a corrected attempt.
        _policyRuntime.Selections.Remove(action);
    }

    /// <inheritdoc/>
    protected override void StoreSupervisedExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
    {
        ValidateTransition(state, action, nextState);
        var experience = new PolicyExperience(state.Clone(), action.Clone(), reward, nextState.Clone(), done, null);
        // A target-specified action is labelled supervision, not sampled behavior. Keep its
        // explicit one-shot update separate and invalidate all outstanding behavior tokens.
        InvalidatePolicy();
        EnqueueTransition(experience);
    }

    private int ValidateTransition(Vector<T> state, Vector<T> action, Vector<T> nextState)
    {
        Guard.NotNull(state);
        Guard.NotNull(action);
        Guard.NotNull(nextState);
        if (state.Length != TradingOptions.StateSize)
            throw new ArgumentException("State length must match StateSize.", nameof(state));
        if (nextState.Length != TradingOptions.StateSize)
            throw new ArgumentException("Next-state length must match StateSize.", nameof(nextState));
        return ValidateOneHotAction(action);
    }

    private static bool StateMatches(Vector<T> state, Vector<T> selectedState)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (state.Length != selectedState.Length) return false;
        var engine = AiDotNetEngine.Current;
        return numOps.Equals(
            engine.TensorSum(engine.TensorNotEquals(state.AsTensor(), selectedState.AsTensor())), numOps.Zero);
    }

    private void EnqueueTransition(PolicyExperience experience)
    {
        _policyRuntime.Pending.Enqueue(experience);
        if (_policyRuntime.Pending.Count > TradingOptions.ReplayBufferSize)
            _policyRuntime.Pending.Dequeue();
    }

    private int ValidateOneHotAction(Vector<T> action)
    {
        if (action.Length != TradingOptions.ActionSize)
            throw new ArgumentException("Action length must match ActionSize.", nameof(action));
        // Compare in T, before any floating conversion: decimal values adjacent to one can round to 1.0 as
        // double but are not valid one-hot values. Valid means every entry is 0 or 1 and exactly one is 1.
        var engine = AiDotNetEngine.Current;
        var values = action.AsTensor();
        var isOne = engine.TensorEquals(values, NumOps.One);
        var isZero = engine.TensorEquals(values, NumOps.Zero);
        T ones = engine.TensorSum(isOne);
        T valid = NumOps.Add(ones, engine.TensorSum(isZero));
        if (!NumOps.Equals(ones, NumOps.One) || !NumOps.Equals(valid, NumOps.FromDouble(action.Length)))
            throw new ArgumentException("Action must contain exactly one 1 and otherwise only 0.", nameof(action));
        return engine.TensorArgMax(isOne, 0).GetFlat(0);
    }

    /// <inheritdoc/>
    protected override void OnParametersRestoring() => InvalidatePolicy();

    private void InvalidatePolicy()
    {
        _policyRuntime.Pending.Clear();
        _policyRuntime.Epoch = new object();
        _policyRuntime.Storage.Clear();
        _policyRuntime.NextStorage.Clear();
        _policyRuntime.HasSnapshot = false;
    }

    private void SynchronizePolicyStorage()
    {
        var actor = (NeuralNetworkBase<T>)_actor;
        // Read physical storage, not checkpoint payloads: opaque children and fp16 slots can
        // produce newly allocated value snapshots on every checkpoint enumeration. Those copies
        // are neither cheap mutation stamps nor evidence that an unchanged actor was replaced.
        var current = _policyRuntime.NextStorage;
        current.Clear();
        foreach (var knownLayer in actor.Layers.OfType<LayerBase<T>>())
            foreach (var stamp in knownLayer.GetParameterStorageVersions())
                current[stamp.Storage] = stamp.Version;
        bool changed = current.Count != _policyRuntime.Storage.Count;
        foreach (var stamp in current)
            changed |= !_policyRuntime.Storage.TryGetValue(stamp.Key, out int previous) || previous != stamp.Value;
        if (_policyRuntime.HasSnapshot && changed)
        {
            _policyRuntime.Pending.Clear();
            _policyRuntime.Epoch = new object();
        }
        _policyRuntime.NextStorage = _policyRuntime.Storage;
        _policyRuntime.Storage = current;
        _policyRuntime.HasSnapshot = true;
    }

    // Runtime-only ownership state: never serialize an action's provenance or pending rollout.
    private sealed class PolicyRuntimeState
    {
        public Queue<PolicyExperience> Pending { get; } = new();
        public ConditionalWeakTable<Vector<T>, SelectionStamp> Selections { get; } = new();
        public Dictionary<object, int> Storage { get; set; } = new(TensorReferenceComparer<object>.Instance);
        public Dictionary<object, int> NextStorage { get; set; } = new(TensorReferenceComparer<object>.Instance);
        public object Epoch { get; set; } = new();
        public bool HasSnapshot { get; set; }
    }

    private sealed record PolicyExperience(Vector<T> State, Vector<T> Action, T Reward,
        Vector<T> NextState, bool Done, bool[]? LegalActions)
        : Experience<T>(State, Action, Reward, NextState, Done);

    private sealed class SelectionStamp
    {
        public SelectionStamp(object epoch, bool sampled, int actionIndex, Vector<T>? state, bool[]? legalActions)
        {
            Epoch = epoch; Sampled = sampled; ActionIndex = actionIndex; State = state;
            LegalActions = legalActions is null ? null : (bool[])legalActions.Clone();
        }
        public object Epoch { get; }
        public bool Sampled { get; }
        public int ActionIndex { get; }
        public Vector<T>? State { get; }
        public bool[]? LegalActions { get; }
    }

    #endregion

    #region Serialization

    #endregion

    #region Model Metadata

    /// <summary>
    /// Executes GetModelMetadata for the FinancialA2CAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialA2CAgent model, GetModelMetadata performs a supporting step in the workflow. It keeps the FinancialA2CAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "AgentType", "FinancialA2C" },
                { "ParameterCount", ParameterCount }
            }
        };
    }

    /// <summary>
    /// Executes ComputeGradients for the FinancialA2CAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialA2CAgent model, ComputeGradients performs a supporting step in the workflow. It keeps the FinancialA2CAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public Vector<T> ComputeGradients(Vector<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        return _actor.ComputeGradients(Tensor<T>.FromVector(input), Tensor<T>.FromVector(target), lossFunction);
    }

    /// <summary>
    /// Executes ApplyGradients for the FinancialA2CAgent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FinancialA2CAgent model, ApplyGradients performs a supporting step in the workflow. It keeps the FinancialA2CAgent architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        OnParametersRestoring();
        _actor.ApplyGradients(gradients, learningRate);
    }

    #endregion
}
