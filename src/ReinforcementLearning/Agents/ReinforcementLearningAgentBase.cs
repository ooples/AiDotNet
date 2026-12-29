using AiDotNet.Configuration;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Training;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Validation;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Base class for all reinforcement learning agents, providing common functionality and structure.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// This abstract base class defines the core structure that all RL agents must follow, ensuring
/// consistency across different RL algorithms while allowing for specialized implementations.
/// It integrates deeply with AiDotNet's existing architecture, using Vector, Matrix, and Tensor types,
/// and following established patterns like OptimizerBase and NeuralNetworkBase.
/// </para>
/// <para><b>For Beginners:</b> This is the foundation for all RL agents in AiDotNet.
///
/// Think of this base class as the blueprint that defines what every RL agent must be able to do:
/// - Select actions based on observations
/// - Store experiences for learning
/// - Train/update from experiences
/// - Save and load trained models
/// - Integrate with AiDotNet's neural networks and optimizers
///
/// All specific RL algorithms (DQN, PPO, SAC, etc.) inherit from this base and implement
/// their own unique learning logic while sharing common functionality.
/// </para>
/// </remarks>
public abstract partial class ReinforcementLearningAgentBase<T> : IRecordsUsedSeed, IRLAgent<T>, IConfigurableModel<T>, IModelShape, IDisposable,
    AiDotNet.Models.Parameters.IParameterManifestProvider, AiDotNet.Models.Parameters.IParameterChunkSource<T>
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <summary>The scaling of observations and rewards this agent was trained with, or null for none.</summary>
    internal TrainingScaling? Scaling { get; set; }

    /// <summary>Streams state in manifest order without flattening tensor-backed components.</summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
        => GetParameterStateChunks().Select(chunk => chunk.Tensor);

    /// <summary>Restores canonical tensor chunks on their device, preserving custom setters and hooks.</summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        _ = Components;
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(ReinforcementLearningAgentBase<T>), chunks, _parameterRegistry, SetParameters, OnParametersRestored, OnParametersRestoring);
    }

    // --- declared state (ModelStateRegistry) ---
    // Identical in every model base because these bases are siblings over the same interfaces rather
    // than one hierarchy; the logic itself lives once in ModelStateRegistry/ModelStateEnvelope.

    /// <summary>State that is not a parameter vector, declared once and persisted by this base.</summary>
    private readonly AiDotNet.Models.ModelStateRegistry<T> _declaredState = new();
    private bool _declaredStateRegistered;

    /// <summary>
    /// Declare state here that the parameter vector does not carry -- a retained training set,
    /// fitted knots, kernel centres, an ensemble's children. Both halves of the payload are driven
    /// by the declaration, so they cannot drift.
    /// </summary>
    /// <param name="state">The registry to declare into.</param>
    protected virtual void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        AiDotNet.Helpers.FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
        state.DeclareByteVector(
            nameof(Scaling),
            () => Scaling is { } scaling ? new Vector<byte>(scaling.ToBytes()) : null,
            value => Scaling = value is null ? null : TrainingScaling.FromBytes(value.ToArray()));
    }
    /// <summary>Generated state declarations for fields declared across this model's hierarchy.</summary>
    /// <param name="state">The registry to declare into.</param>
    /// <remarks>
    /// Emitted by ModelStateGenerator into the partial model, so a model author declares nothing. The
    /// hand-written <c>RegisterState</c> beside it exists only for state the classifier genuinely
    /// cannot place; anything it CAN place belongs here, where it cannot be forgotten.
    /// </remarks>
    protected virtual void RegisterGeneratedState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        RegisterGeneratedStateCore(state);
    }

    /// <summary>The declared state, registered once and lazily so it runs after the constructor.</summary>
    protected AiDotNet.Models.ModelStateRegistry<T> DeclaredState
    {
        get
        {
            if (!_declaredStateRegistered)
            {
                _declaredStateRegistered = true;
                RegisterGeneratedState(_declaredState);
                RegisterState(_declaredState);
                _declaredState.DeclareConstruction(this);
            }
            return _declaredState;
        }
    }
    /// <summary>
    /// Numeric operations provider for type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Random number generator for stochastic operations.
    /// </summary>
    protected readonly Random Random;

    /// <summary>
    /// Loss function used for training.
    /// </summary>
    protected readonly ILossFunction<T> LossFunction;

    /// <summary>
    /// Learning rate for gradient updates.
    /// </summary>
    protected T LearningRate;

    /// <summary>
    /// Discount factor (gamma) for future rewards.
    /// </summary>
    protected T DiscountFactor;

    /// <summary>
    /// Number of training steps completed.
    /// </summary>
    protected int TrainingSteps;

    /// <summary>
    /// Number of episodes completed.
    /// </summary>
    protected int Episodes;

    /// <summary>
    /// Set by the supervised <see cref="Train(Vector{T}, Vector{T})"/> entry point to signal an
    /// explicit one-shot supervised update. Replay-based agents (the DQN family) honour this by
    /// bypassing their autonomous-exploration warmup and training on the samples gathered so far,
    /// so that a handful of supervised Train(state, target) calls actually update the network
    /// (the documented "applies one update" contract). Autonomous stepping leaves this false and
    /// still respects warmup.
    /// </summary>
    protected bool SupervisedUpdateRequested;

    /// <summary>
    /// History of losses during training.
    /// </summary>
    protected readonly List<T> LossHistory;

    /// <summary>
    /// History of episode rewards.
    /// </summary>
    protected readonly List<T> RewardHistory;

    /// <summary>
    /// Configuration options for this agent.
    /// </summary>
    protected ReinforcementLearningOptions<T> Options;

    /// <inheritdoc/>
    public virtual ModelOptions GetOptions() => Options;

    /// <summary>
    /// Initializes a new instance of the ReinforcementLearningAgentBase class.
    /// </summary>
    /// <param name="options">Configuration options for the agent.</param>
    protected ReinforcementLearningAgentBase(ReinforcementLearningOptions<T> options)
    {
        Guard.NotNull(options);
        Options = options;
        NumOps = MathHelper.GetNumericOperations<T>();
        // With no seed from the options or the ambient scope, the agent draws one and records it.
        Random = AiDotNet.Helpers.FitSeed.Start(options.Seed ?? LayerInitializationSeedScope.AmbientFallbackSeed, out int usedSeed);
        UsedSeed = usedSeed;
        // Arm the per-layer initialization seed scope before any layer is built: this agent is not a NeuralNetworkBase,
        // so its layers otherwise drew their seeds from whatever sequence the last model constructed on this thread left
        // armed, and equal seeds gave run-order-dependent weights.
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(usedSeed);
        // Above, an explicit Seed always wins. Failing that, honour the ambient deterministic-initialisation
        // scope the surrounding code may have opened: an agent built inside one is expected to be
        // reproducible, and its exploration draws and replay sampling are as much a part of that as
        // its layer weights. Reading AmbientFallbackSeed does NOT consume the scope's per-layer seed
        // stream, so the weights an agent's networks receive are unchanged either way. The property
        // is null unless a caller sets it, so an agent constructed normally still gets a random seed.

        // Apply sensible defaults for required properties per facade pattern.
        // For unconstrained generic T, `options.LearningRate` is annotated `T?` but
        // for value-type T (the common case — float/double) it is NOT wrapped in
        // Nullable<T>, so `??` against a default-initialized struct never fires:
        // the runtime sees 0.0, not null, and the fallback is silently skipped.
        // Treat `default(T)` (i.e. zero for numeric T) as "not configured" — a
        // zero learning rate or discount factor is meaningless for Bellman updates
        // (every Q-update collapses to "Q ← Q + 0 = Q", which is the symptom that
        // surfaced as the entire RL test family failing Training_ShouldChangeParameters).
        LossFunction = options.LossFunction ?? new MeanSquaredErrorLoss<T>();
        LearningRate = options.LearningRate ?? NumOps.FromDouble(0.001);
        DiscountFactor = options.DiscountFactor ?? NumOps.FromDouble(0.99);
        TrainingSteps = 0;
        Episodes = 0;
        LossHistory = new List<T>();
        RewardHistory = new List<T>();
    }

    // ===== IRLAgent<T> Implementation =====

    /// <summary>
    /// Selects an action given the current state observation.
    /// </summary>
    /// <param name="state">The current state observation as a Vector.</param>
    /// <param name="training">Whether the agent is in training mode (affects exploration).</param>
    /// <returns>Action as a Vector (can be discrete or continuous).</returns>
    public abstract Vector<T> SelectAction(Vector<T> state, bool training = true);

    /// <summary>
    /// Stores an experience tuple for later learning.
    /// </summary>
    /// <param name="state">The state before action.</param>
    /// <param name="action">The action taken.</param>
    /// <param name="reward">The reward received.</param>
    /// <param name="nextState">The state after action.</param>
    /// <param name="done">Whether the episode terminated.</param>
    public abstract void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done);

    /// <summary>Stores a transition with a snapshot of next-state legality, or rejects unsupported nonterminal masks.</summary>
    public virtual void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool done, bool[]? nextLegalActions)
    {
        if (!done && nextLegalActions is not null)
            throw new InvalidOperationException("This agent does not support next-state action masks.");
        StoreExperience(state, action, reward, nextState, done);
    }

    /// <summary>
    /// Stores a transition, telling termination apart from truncation.
    /// </summary>
    /// <remarks>
    /// Agents that bootstrap on truncation (the on-policy rollout agents) override this. The default treats either
    /// as the end of the episode, as <see cref="StoreExperience(Vector{T}, Vector{T}, T, Vector{T}, bool)"/> with
    /// <c>done = terminated || truncated</c>.
    /// </remarks>
    public virtual void StoreExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState,
        bool terminated, bool truncated)
    {
        StoreExperience(state, action, reward, nextState, terminated || truncated);
    }


    /// <summary>
    /// Performs one training step, updating the agent's policy/value function.
    /// </summary>
    /// <returns>The training loss for monitoring.</returns>
    public abstract T Train();

    /// <summary>The discount factor, for the training loop.</summary>
    internal T TrainingDiscountFactor => DiscountFactor;

    /// <summary>When the training loop asks this agent to learn.</summary>
    internal virtual LearningSchedule Learning => LearningSchedule.EveryStep;

    /// <summary>The number of weight updates made so far, or null for an agent that does not count them.</summary>
    internal virtual long? WeightUpdates => null;

    /// <summary>
    /// Takes over the settings of <paramref name="options"/> that concern the agent rather than the loop. A setting this
    /// agent has no use for is an error, so that none is ignored.
    /// </summary>
    internal virtual void ApplyTrainingOptions(RLTrainingOptions<T> options)
        => RejectAgentTrainingOptions(options, GetType().Name);

    /// <summary>Throws when any training option that only the agent could honour is set.</summary>
    internal static void RejectAgentTrainingOptions(RLTrainingOptions<T> options, string agent)
    {
        Guard.NotNull(options);
        RejectTrainingOption(options.WarmupSteps is not null, nameof(options.WarmupSteps), agent);
        RejectTrainingOption(options.TrainFrequency is not null, nameof(options.TrainFrequency), agent);
        RejectTrainingOption(options.GradientSteps is not null, nameof(options.GradientSteps), agent);
        RejectTrainingOption(options.BatchSize is not null, nameof(options.BatchSize), agent);
        RejectTrainingOption(options.ReplayBuffer is not null, nameof(options.ReplayBuffer), agent);
        RejectTrainingOption(options.UsePrioritizedReplay, nameof(options.UsePrioritizedReplay), agent);
        RejectTrainingOption(options.PrioritizedReplayConfig is not null, nameof(options.PrioritizedReplayConfig), agent);
        RejectTrainingOption(options.TargetNetworkConfig is not null, nameof(options.TargetNetworkConfig), agent);
        RejectTrainingOption(options.ExplorationSchedule is not null, nameof(options.ExplorationSchedule), agent);
    }

    /// <summary>Throws when <paramref name="isSet"/>: the agent cannot use the named training option.</summary>
    private protected void RejectTrainingOption(bool isSet, string option) => RejectTrainingOption(isSet, option, GetType().Name);

    private static void RejectTrainingOption(bool isSet, string option, string agent)
    {
        if (isSet)
            throw new NotSupportedException(
                $"{agent} cannot use RLTrainingOptions.{option}. Leave it unset, or set the matching value in the agent's own options.");
    }

    /// <summary>
    /// Resets episode-specific state (if any).
    /// </summary>
    public virtual void ResetEpisode()
    {
        // Base implementation - can be overridden by derived classes
    }

    /// <summary>
    /// Computes a deterministic, state-dependent fallback action index for tabular
    /// agents whose Q-values are tied (typical for unvisited states with zero-init).
    /// Default argmax always returns 0 in that case, producing a degenerate policy
    /// that's identical for every unseen state — Sutton &amp; Barto §2.3 prescribes
    /// random tie-breaking; we substitute a state-key hash so the policy stays
    /// reproducible across runs while still varying with the input.
    /// </summary>
    /// <param name="stateKey">The discretized state key from <c>VectorToStateKey</c>.</param>
    /// <param name="actionSize">The size of the action space.</param>
    /// <returns>An action index in <c>[0, actionSize)</c>.</returns>
    protected static int HashStateToAction(string stateKey, int actionSize)
    {
        if (actionSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(actionSize), "actionSize must be positive.");
        if (stateKey is null) throw new ArgumentNullException(nameof(stateKey));

        // SHA1 of the state key, then sum a spread of indices through the
        // digest so the result samples bits from across the whole digest
        // rather than relying on any single 32-bit window. Position-aligned
        // sampling (e.g. just the first 4 bytes) is statistically equivalent
        // to a random uniform 50/50 for actionSize=2, which means specific
        // input pairs collide ~half the time — empirically the boundary
        // states the RL test suite uses ("0.1,0.1,..." vs "0.9,0.9,...")
        // hit those collisions. Adding bytes from positions 0/5/10/15 picks
        // up four independent quarters of the digest and gives different
        // results across all observed boundary pairs.
        var bytes = System.Text.Encoding.UTF8.GetBytes(stateKey);
        using var sha = System.Security.Cryptography.SHA1.Create();
        var digest = sha.ComputeHash(bytes);
        uint hash = (uint)digest[0] + (uint)digest[5] + (uint)digest[10] + (uint)digest[15];
        return (int)(hash % (uint)actionSize);
    }

    // ===== IFullModel<T, Vector<T>, Vector<T>> Implementation =====

    /// <summary>
    /// Makes a prediction using the trained agent.
    /// </summary>
    public virtual Vector<T> Predict(Vector<T> input)
    {
        return SelectAction(input, training: false);
    }

    /// <summary>
    /// One minibatch Q-learning step on <paramref name="qNetwork"/>: the configured loss between the online Q-value of each
    /// transition's taken action and its TD target, averaged over the batch, then one step of the network's optimizer.
    /// </summary>
    /// <param name="qNetwork">The online Q-network, mapping [batch, stateSize] states to [batch, actionCount] Q-values.</param>
    /// <param name="states">The sampled states, [batch, stateSize].</param>
    /// <param name="takenActions">The action index each transition took.</param>
    /// <param name="tdTargets">The TD target of each transition, computed before the step.</param>
    /// <param name="actionCount">The number of actions (the Q-network's output width).</param>
    /// <param name="loss">The TD loss (squared error by default; Huber for the error clipping of Mnih et al. 2015).</param>
    /// <returns>The batch loss before the step.</returns>
    /// <remarks>
    /// This is the update of DQN (Mnih et al. 2015), Double DQN (van Hasselt et al. 2016) and Dueling DQN (Wang et al.
    /// 2016): the loss is taken on Q(s, a) for the action taken only. Regressing all actionCount outputs onto a target
    /// that copies the untaken actions' current values gives the same direction but averages over batch x actionCount
    /// entries, so the reported loss and the gradient were both divided by actionCount.
    /// </remarks>
    private protected T TrainOnTakenActions(INeuralNetwork<T> qNetwork, Tensor<T> states, IReadOnlyList<int> takenActions,
        Vector<T> tdTargets, int actionCount, ILossFunction<T> loss)
    {
        if (qNetwork is null) throw new ArgumentNullException(nameof(qNetwork));
        if (loss is null) throw new ArgumentNullException(nameof(loss));
        var network = qNetwork as NeuralNetworkBase<T>
            ?? throw new ArgumentException($"The Q-network must derive from NeuralNetworkBase<T> to train on a custom loss; got {qNetwork.GetType().Name}.", nameof(qNetwork));
        if (takenActions is null) throw new ArgumentNullException(nameof(takenActions));
        if (tdTargets is null) throw new ArgumentNullException(nameof(tdTargets));
        if (tdTargets.Length != takenActions.Count)
            throw new ArgumentException(
                $"Expected one TD target per transition ({takenActions.Count}); got {tdTargets.Length}.", nameof(tdTargets));

        // The taken actions travel IN the target, not in the loss closure: a compiled step binds its input and target
        // afresh every step but freezes every other tensor its loss reads. A mask captured by the closure was the first
        // batch's mask for the whole run, so every later update regressed the first batch's actions onto the new TD
        // targets: which action an agent took stopped mattering (its exploration options changed nothing) and DQN could
        // not learn a two-armed bandit. Row i is [one-hot(a_i), y_i].
        var engine = AiDotNetEngine.Current;
        var packed = engine.Concat(new[]
        {
            TakenActionMask(takenActions, actionCount),
            engine.Reshape(Tensor<T>.FromVector(tdTargets), new[] { tdTargets.Length, 1 }),
        }, 1);

        // The standard custom tape step (not TrainWithCustomLoss) so the network's own gradient clipping (MaxGradNorm)
        // still bounds the update, as it did when the agents called Train.
        return network.TrainCustomTapeStep(states, packed, network.ForwardForTraining,
            (q, y) => loss.ComputeTapeLoss(
                TakenActionValues(q, SliceColumns(y, 0, actionCount)),
                AiDotNetEngine.Current.Reshape(SliceColumns(y, actionCount, 1), new[] { y.Shape[0] })));
    }

    /// <summary>Columns [<paramref name="start"/>, <paramref name="start"/> + <paramref name="width"/>) of a [rows, columns] tensor.</summary>
    private static Tensor<T> SliceColumns(Tensor<T> matrix, int start, int width) =>
        AiDotNetEngine.Current.TensorSlice(matrix, new[] { 0, start }, new[] { matrix.Shape[0], width });

    /// <summary>
    /// The loss between the Q-values of the taken actions and their TD targets, and its gradient with respect to each
    /// taken Q-value, for a network that runs its own backward pass (the dueling network): the gradient of
    /// transition i is <c>gradient[i]</c> at its taken action and 0 at every other action.
    /// </summary>
    private protected static (T Loss, Vector<T> Gradient) TakenActionLoss(Vector<T> takenQValues, Vector<T> tdTargets, ILossFunction<T> loss)
    {
        if (loss is null) throw new ArgumentNullException(nameof(loss));
        return (loss.CalculateLoss(takenQValues, tdTargets), loss.ComputeGradient(takenQValues, tdTargets));
    }

    /// <summary>A [batch, actionCount] one-hot mask of the taken actions.</summary>
    private protected static Tensor<T> TakenActionMask(IReadOnlyList<int> takenActions, int actionCount)
    {
        if (takenActions is null) throw new ArgumentNullException(nameof(takenActions));
        return RLTensorOps.Batch(takenActions.Select(action => RLTensorOps.OneHot<T>(actionCount, action)), actionCount);
    }

    /// <summary>Q(s, a) of the taken action in each row of <paramref name="qValues"/> ([batch, actionCount]), as [batch].</summary>
    private protected static Tensor<T> TakenActionValues(Tensor<T> qValues, Tensor<T> takenActionMask) =>
        AiDotNetEngine.Current.ReduceSum(AiDotNetEngine.Current.TensorMultiply(qValues, takenActionMask), new[] { 1 }, keepDims: false);

    /// <summary>
    /// Gets the default loss function for this agent.
    /// </summary>
    public virtual ILossFunction<T> DefaultLossFunction => LossFunction;

    /// <summary>
    /// Gets model metadata.
    /// </summary>
    public abstract ModelMetadata<T> GetModelMetadata();

    /// <summary>Width of a discrete replay action when the supervised scores need not cover every action.</summary>
    private protected virtual int? SupervisedActionCount => null;

    /// <summary>
    /// Trains the agent on a single (state, target) supervised pair by translating it into
    /// a one-step RL transition and dispatching through the standard
    /// <see cref="StoreExperience"/> + <see cref="Train()"/> pipeline.
    /// </summary>
    /// <remarks>
    /// <para>
    /// RL agents are normally driven by an environment (<see cref="BuildAsync"/> with a
    /// trajectory of <c>(s, a, r, s', done)</c> transitions), but supervised-learning
    /// callers and the IFullModel contract still need a way to feed a single labelled
    /// pair. We treat <paramref name="target"/> as a one-hot or scalar-encoded preferred
    /// action / value: the action is the argmax index, the reward is the magnitude at
    /// that index, and the transition is treated as terminal (next state = state,
    /// done = true). This drives the agent's normal Q-update without requiring callers
    /// to construct an environment, which is exactly how the integration tests in
    /// <c>ReinforcementLearningTestBase</c> exercise the agent.
    /// </para>
    /// <para>
    /// Deep Q agents accept fewer scores than actions, but reject a winning index outside
    /// the action space. Continuous agents override this method to construct continuous actions.
    /// </para>
    /// </remarks>
    public virtual void Train(Vector<T> state, Vector<T> target)
    {
        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (target.Length == 0)
            throw new ArgumentException("target must contain at least one element.", nameof(target));

        // Decode the supervised target into an (action, reward) pair. argmax over
        // target gives the preferred action; the value at that index is its reward.
        int bestIndex = RLTensorOps.ArgMax(target);
        T bestValue = target[bestIndex];
        int? actionCount = SupervisedActionCount;
        if (actionCount is int width && bestIndex >= width)
            throw new ArgumentException(
                $"The preferred action {bestIndex} is outside the agent's {width} actions.", nameof(target));

        // SARSA-style agents need a previous action before their first update. Discrete replay agents
        // instead store the labelled action directly, without drawing from the exploration policy.
        if (actionCount is null) SelectAction(state, training: true);
        var actionVec = RLTensorOps.OneHot<T>(actionCount ?? target.Length, bestIndex);

        // Treat as a single terminal transition: nextState = state, done = true. This
        // collapses the Bellman update to Q(s,a) ← Q(s,a) + α·(r − Q(s,a)) which is
        // exactly the one-shot supervised semantics callers expect. The abstract
        // <see cref="Train()"/> consumes the stored experience and applies one update.
        StoreSupervisedExperience(state, actionVec, bestValue, state, done: true);
        // Flag the one-shot supervised update so replay agents bypass warmup and train now.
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

    /// <summary>
    /// Stores the labelled transition created by <see cref="Train(Vector{T}, Vector{T})"/>.
    /// </summary>
    /// <param name="state">The labelled input state.</param>
    /// <param name="action">The preferred action decoded from the supervised target.</param>
    /// <param name="reward">The target value associated with that action.</param>
    /// <param name="nextState">The terminal successor state.</param>
    /// <param name="done">Whether this labelled transition is terminal.</param>
    /// <remarks>
    /// The default retains the existing public store dispatch. On-policy agents can isolate
    /// explicitly labelled updates without admitting unverified actions through public collection.
    /// </remarks>
    protected virtual void StoreSupervisedExperience(Vector<T> state, Vector<T> action, T reward, Vector<T> nextState, bool done)
        => StoreExperience(state, action, reward, nextState, done);

    /// <summary>
    /// Serializes the agent to bytes.
    /// </summary>
    public abstract byte[] Serialize();

    /// <summary>
    /// Implements the common generated serialization surface for agents that do not own a legacy
    /// external format. ModelStateGenerator emits the public override that delegates here.
    /// </summary>
    protected byte[] SerializeGeneratedModelState()
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();

        var parameters = GetParameters();
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true);

        writer.Write(SavedLayoutVersion > 1 ? AgentSerializationMagicV3 : AgentSerializationMagicV2);
        writer.Write(GetType().FullName ?? GetType().Name);
        if (SavedLayoutVersion > 1) writer.Write(SavedLayoutVersion);
        writer.Write(parameters.Length);
        for (int i = 0; i < parameters.Length; i++)
        {
            writer.Write(Convert.ToDouble(parameters[i]));
        }

        _parameterRegistry.WriteParameterTopologies(writer);
        writer.Flush();
        // The block ends with a marker, so a loader can find how the agent was constructed before it has an agent.
        return AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, stream.ToArray());
    }

    /// <summary>
    /// Deserializes the agent from bytes.
    /// </summary>
    public abstract void Deserialize(byte[] data);

    /// <summary>
    /// Implements the common generated deserialization surface paired with
    /// <see cref="SerializeGeneratedModelState"/>.
    /// </summary>
    protected void DeserializeGeneratedModelState(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        ModelPersistenceGuard.EnforceBeforeDeserialize();

        using var stream = new MemoryStream(data);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);

        int magic = reader.ReadInt32();
        if (magic != AgentSerializationMagicV1 && magic != AgentSerializationMagicV2 && magic != AgentSerializationMagicV3)
        {
            throw new InvalidDataException(
                $"{GetType().Name}: payload is not an AiDotNet reinforcement-learning agent state block.");
        }

        string savedType = reader.ReadString();
        string liveType = GetType().FullName ?? GetType().Name;
        if (!string.Equals(savedType, liveType, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"State was saved from '{savedType}' and is being loaded into '{liveType}'.");
        }

        int savedLayout = magic == AgentSerializationMagicV3 ? reader.ReadInt32() : 1;
        if (savedLayout != SavedLayoutVersion)
        {
            throw new InvalidDataException(
                $"This {GetType().Name} was saved by a different version of AiDotNet (layout {savedLayout}, this version " +
                $"reads layout {SavedLayoutVersion}), and its networks have changed since. Train the agent again and save it.");
        }

        int count = reader.ReadInt32();
        if (count < 0)
        {
            throw new InvalidDataException($"Agent parameter count cannot be negative ({count}).");
        }

        var parameters = new Vector<T>(count);
        for (int i = 0; i < count; i++)
        {
            parameters[i] = NumOps.FromDouble(reader.ReadDouble());
        }

        // Structural compatibility is decided HERE, against the agent's real current shape, and before a
        // single byte of it is mutated. It cannot move later: the V2 topology read below deliberately
        // RESHAPES components to the checkpoint's own topology, so by the time the flat vector is applied
        // the counts always agree and a genuinely incompatible checkpoint has already been absorbed.
        // Opt-in, so the sparse and tabular agents that rely on exactly that reshaping are unaffected.
        string? incompatibility = DescribeIncompatibleCheckpoint(count, ParameterCount);
        if (incompatibility is not null && count != ParameterCount)
        {
            throw new InvalidDataException(
                $"{GetType().Name} cannot load this checkpoint: it holds {count} parameters but this agent "
                + $"has {ParameterCount}. {incompatibility}");
        }

        // Keys and shapes are state, not values. Recreate them before generated state and the flat
        // vector are restored so sparse/tabular sources expose the same slots as the checkpoint.
        OnParametersRestoring();
        if (magic != AgentSerializationMagicV1)
        {
            _ = Components;
            _parameterRegistry.ReadParameterTopologies(reader);
        }

        // State can materialize variable-length storage and child components. Restore it before the
        // flat vector so SetParameters sees the saved structure and remains authoritative for values.
        bool stateRestored = false;
        if (reader.BaseStream.Position < reader.BaseStream.Length)
        {
            DeclaredState.ReadAll(reader);
            stateRestored = true;
        }

        RestoringSavedState = stateRestored;
        try
        {
            SetParameters(parameters);
        }
        finally
        {
            RestoringSavedState = false;
        }
    }

    /// <summary>
    /// Lets an agent explain, in its own terms, why a checkpoint's parameter layout no longer matches it.
    /// </summary>
    /// <param name="savedParameterCount">Parameter count found in the checkpoint.</param>
    /// <param name="currentParameterCount">Parameter count this agent now has.</param>
    /// <returns>
    /// A sentence appended to the mismatch error, or <c>null</c> to say nothing — the default, which leaves
    /// restore behaviour exactly as it was.
    /// </returns>
    /// <remarks>
    /// <para>
    /// Returning non-null turns a layout mismatch into an immediate, specific failure instead of a generic
    /// length error raised while the parameter registry is folding components. Override it when an agent has
    /// gained or lost networks and an older checkpoint therefore cannot be loaded: the reader of that
    /// exception is someone holding a file they believed was still valid, and what they need to know is what
    /// changed and whether anything can be recovered.
    /// </para>
    /// <para>
    /// It is deliberately opt-in. Restore is shared by every agent in the library, including tabular and
    /// sparse ones whose component sizes are materialized from the payload itself, so the base must not
    /// assume a count difference is always an error.
    /// </para>
    /// </remarks>
    protected virtual string? DescribeIncompatibleCheckpoint(int savedParameterCount, long currentParameterCount)
        => null;

    /// <summary>
    /// The version of what this kind of agent saves. An agent whose networks changed in a way older files can't fill
    /// raises it, so that loading such a file says so instead of failing somewhere inside.
    /// </summary>
    private protected virtual int SavedLayoutVersion => 1;

    private const int AgentSerializationMagicV1 = unchecked((int)0xA1D0A63E);
    private const int AgentSerializationMagicV2 = unchecked((int)0xA1D0A63F);
    private const int AgentSerializationMagicV3 = unchecked((int)0xA1D0A640); // V2 with a layout version after the type

    /// <summary>
    /// Gets the agent's parameters.
    /// </summary>
    /// <summary>
    /// The components this agent's parameters live in, in registration order, which is also the
    /// serialization order.
    /// </summary>
    private readonly AiDotNet.Models.Parameters.ParameterComponentRegistry<T> _parameterRegistry = new();
    private bool _componentsRegistered;

    /// <summary>
    /// Declares a component whose parameters belong to this agent's surface. Registration order is
    /// serialization order, so keep it stable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Register only what is TRAINED. A target network is a periodically-refreshed copy of an
    /// online network, not an independent parameter: registering one doubles the count and hands an
    /// optimizer weights that are only ever meant to be copied into. The agents disagreed about
    /// this -- DQNAgent excluded its target network from GetParameters while RainbowDQNAgent
    /// included its own -- which is the drift a single registration point removes.
    /// </para>
    /// <para>Null is tolerated, so an agent may register a component a configuration did not build,
    /// and registration is idempotent by reference.</para>
    /// </remarks>
    protected void RegisterParameterComponent(
        IParameterSource<T>? component,
        [System.Runtime.CompilerServices.CallerArgumentExpression(nameof(component))] string? componentExpression = null,
        [System.Runtime.CompilerServices.CallerMemberName] string? memberName = null)
        => _parameterRegistry.RegisterLegacy(GetType().FullName ?? GetType().Name,
            memberName, componentExpression, component);

    protected void RegisterParameterComponent(string stableId, IParameterSource<T>? component,
        AiDotNet.Models.Parameters.ParameterSlotRole role = AiDotNet.Models.Parameters.ParameterSlotRole.Trainable)
        => _parameterRegistry.Register(stableId, component, role);

    /// <summary>
    /// Declare this agent's trainable components here with <see cref="RegisterParameterComponent"/>.
    /// Called once, lazily, so it runs after the constructor has built the networks.
    /// </summary>
    protected virtual void RegisterComponents()
    {
    }

    protected virtual void RegisterGeneratedParameterComponents(
        AiDotNet.Models.Parameters.ParameterComponentRegistry<T> registry)
    {
    }

    /// <summary>
    /// Runs before an explicit parameter update or checkpoint restore can mutate components.
    /// </summary>
    /// <remarks>
    /// On-policy agents invalidate pending behavior here, including when a later component restore
    /// fails after an earlier one changed. Implementations must be idempotent: checkpoint restore
    /// enters this boundary before restoring structure and again when distributing parameter values.
    /// The default is a no-op; successful-update behavior remains in <see cref="OnParametersRestored"/>.
    /// </remarks>
    protected virtual void OnParametersRestoring()
    {
    }

    /// <summary>
    /// Whether the weights now being set come with the agent's saved state. Target networks were then restored from that
    /// state and must not be reset to the online weights.
    /// </summary>
    [AiDotNet.Attributes.Scratch]
    private protected bool RestoringSavedState { get; private set; }

    /// <summary>
    /// Runs after <see cref="SetParameters"/> has distributed values into the components. Override
    /// to refresh anything DERIVED from them.
    /// </summary>
    /// <remarks>
    /// Target-network syncs live here. DQNAgent, DoubleDQNAgent, DDPGAgent and SACAgent each copied
    /// the online weights into a target network at the end of SetParameters. Dropping that would
    /// fail no test -- the agent would simply train against a stale target and diverge quietly.
    /// </remarks>
    protected virtual void OnParametersRestored()
    {
    }

    private IReadOnlyList<IParameterSource<T>> Components
    {
        get
        {
            if (!_componentsRegistered)
            {
                RegisterGeneratedParameterComponents(_parameterRegistry);
                RegisterComponents();
                _componentsRegistered = true;
            }
            return _parameterRegistry.Components;
        }
    }

    /// <inheritdoc />
    public AiDotNet.Models.Parameters.ParameterLayoutSnapshot ParameterLayout
    {
        get { _ = Components; return _parameterRegistry.ParameterLayout; }
    }

    /// <inheritdoc />
    /// <remarks>Concatenates the registered components in registration order, so the length is
    /// <see cref="ParameterCount"/> by construction rather than by agreement.</remarks>
    public virtual Vector<T> GetParameters()
    {
        _ = Components;
        return _parameterRegistry.GetParameters();
    }

    /// <summary>
    /// A vector the length of <see cref="GetParameters"/> that holds <paramref name="values"/> where
    /// <paramref name="component"/> has its parameters, and zero everywhere else.
    /// </summary>
    private protected Vector<T> PlaceInParameters(IParameterSource<T> component, Vector<T> values)
    {
        var all = new Vector<T>(checked((int)ParameterCount));
        int offset = 0;
        foreach (var registered in _parameterRegistry.CurrentComponents)
        {
            int width = checked((int)registered.ParameterCount);
            if (ReferenceEquals(registered, component))
            {
                if (values.Length != width)
                    throw new InvalidOperationException(
                        $"{component.GetType().Name} has {width} parameters, but {values.Length} values were given for them.");
                values.AsSpan().CopyTo(all.AsWritableSpan().Slice(offset, width));
                return all;
            }

            offset += width;
        }

        throw new InvalidOperationException($"{component.GetType().Name} is not among the parameters of {GetType().Name}.");
    }

    /// <summary>
    /// Yields this agent's registered state as per-component chunks, each carrying the stable ID and
    /// role of the component it came from.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="NeuralNetworks.NeuralNetworkBase{T}"/> has exposed this for a while; agents did not,
    /// so anything outside the agent could only see one anonymous flat vector. That is precisely the
    /// resolution at which a dead component is invisible: an actor-critic agent concatenates several
    /// networks into that vector, so a policy network receiving no gradient at all still leaves the
    /// vector changing, because the critics train.
    /// </para>
    /// <para>
    /// Reconstructing the split from <see cref="ParameterLayout"/> offsets is not a substitute: the
    /// running offset is accumulated from each slot's anticipated <c>ParameterCount</c>, while a lazily
    /// shaped component reports a smaller <c>MaterializedParameterCount</c>, so the two disagree exactly
    /// where the arithmetic matters. Reading the chunks directly avoids the reconstruction entirely.
    /// </para>
    /// </remarks>
    public virtual IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
    {
        _ = Components;
        return AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Read(
            this, typeof(ReinforcementLearningAgentBase<T>), _parameterRegistry, GetParameters);
    }

    /// <summary>
    /// Sets the agent's parameters.
    /// </summary>
    /// <inheritdoc />
    /// <remarks>The inverse of <see cref="GetParameters"/>: each component takes back the slice it
    /// contributed, then <see cref="OnParametersRestored"/> refreshes whatever derives from them.
    /// </remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));

        OnParametersRestoring();
        _ = Components;
        _parameterRegistry.SetParameters(parameters);
        OnParametersRestored();
    }

    /// <summary>
    /// Gets the number of parameters in the agent.
    /// </summary>
    /// <remarks>
    /// Deep RL agents return parameter counts from neural networks.
    /// Classical RL agents (tabular, linear) may have different implementations.
    /// </remarks>
    /// <inheritdoc />
    /// <remarks>Sums the same components the vector concatenates, so the two cannot drift.</remarks>
    public virtual long ParameterCount
    {
        get { _ = Components; return _parameterRegistry.ParameterCount; }
    }

    /// <inheritdoc/>
    public virtual bool SupportsParameterInitialization => ParameterCount > 0;
    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;


    /// <summary>
    /// Gets the number of input features (state dimensions).
    /// </summary>
    public abstract int FeatureCount { get; }

    /// <summary>
    /// Gets the number of action dimensions. Override in agents with multi-dimensional action spaces.
    /// Default is 1 (scalar action).
    /// </summary>
    public virtual int ActionDimension => 1;

    /// <summary>
    /// Gets the names of input features.
    /// </summary>
    public virtual string[] FeatureNames => Enumerable.Range(0, FeatureCount)
        .Select(i => $"State_{i}")
        .ToArray();

    /// <summary>
    /// Gets feature importance scores. Default returns an empty dictionary —
    /// the industry-standard "no feature-importance signal available" response
    /// (mirrors scikit-learn estimators that don't expose
    /// <c>feature_importances_</c> and PyTorch / HuggingFace / Keras which
    /// don't have a feature-importance API at all). Concrete agents that
    /// have a discriminative signal MUST override this method to return real
    /// scores; the base class deliberately does not fabricate uniform-prior
    /// values that look like real importance to downstream consumers.
    /// </summary>
    /// <remarks>
    /// Examples of real signals concrete agents can use:
    /// <list type="bullet">
    /// <item>Tabular Q-learning agents: per-dimension Q-value variance across
    /// the replay buffer (high variance → that dimension drives policy
    /// disagreement → high importance).</item>
    /// <item>Neural-net agents: input-gradient saliency
    /// (<c>∂Q/∂s ⊙ s</c>, averaged over a replay sample) — the same signal
    /// used by Integrated Gradients (Sundararajan, Taly &amp; Yan 2017).</item>
    /// </list>
    /// Returning an empty dictionary (vs throwing) keeps the interface
    /// uniform across agents and lets callers test
    /// <c>importance.ContainsKey(name)</c> to decide whether a real signal
    /// is available.
    /// </remarks>
    public virtual Dictionary<string, T> GetFeatureImportance()
        => new Dictionary<string, T>();

    /// <summary>
    /// Clones the agent.
    /// </summary>
    /// <remarks>
    /// <para>
    /// No longer abstract. Configuration is rebuilt from the compile-time clone plan, which records
    /// the constructor the type was built with; learned state is carried through the model's own
    /// public Serialize and Deserialize, so a model that persists something extra keeps it. The
    /// persistence guard is told this is an internal operation because a clone is not a save.
    /// </para>
    /// <para>
    /// A model overrides this only when the generator reports that it cannot rebuild the type --
    /// a constructor parameter with no member holding its value -- and the build names which one.
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Vector<T>, Vector<T>> Clone()
    {
        using (ModelPersistenceGuard.InternalOperation())
        {
            byte[] state = Serialize();
            var copy = (ReinforcementLearningAgentBase<T>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);
            copy.Deserialize(state);
            return copy;
        }
    }

    /// <summary>
    /// Creates a deep copy of the agent.
    /// </summary>
    public virtual IFullModel<T, Vector<T>, Vector<T>> DeepCopy()
    {
        return Clone();
    }

    /// <summary>
    /// Creates a new instance with the specified parameters.
    /// </summary>
    public virtual IFullModel<T, Vector<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var clone = Clone();
        ((IParameterizable<T, Vector<T>, Vector<T>>)clone).SetParameters(parameters);
        return clone;
    }

    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        if (FeatureCount <= 0)
        {
            throw new InvalidOperationException(
                $"FeatureCount must be positive but was {FeatureCount}. " +
                "Ensure the agent is initialized with a valid state/feature dimension.");
        }

        return new[] { FeatureCount };
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        int dim = ActionDimension;
        if (dim <= 0)
        {
            throw new InvalidOperationException(
                $"ActionDimension must be positive but was {dim}. " +
                "Override ActionDimension in the derived agent to return a valid value.");
        }

        return new[] { dim };
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        return DynamicShapeInfo.None;
    }


    /// <summary>
    /// Saves the agent's state to a file with an AIMF envelope header.
    /// </summary>
    /// <param name="filepath">Path to save the agent.</param>
    /// <exception cref="ArgumentException">Thrown when the path is null or empty.</exception>
    public virtual void SaveModel(string filepath)
    {
        if (string.IsNullOrWhiteSpace(filepath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filepath));
        }

        var fullPath = Path.GetFullPath(filepath);
        var resolvedDir = Path.GetDirectoryName(fullPath) ?? string.Empty;

        if (!string.IsNullOrEmpty(resolvedDir) && !Directory.Exists(resolvedDir))
        {
            Directory.CreateDirectory(resolvedDir);
        }

        byte[] serializedData = Serialize();
        byte[] envelopedData = ModelFileHeader.WrapWithHeader(
            serializedData, this, GetInputShape(), GetOutputShape(), SerializationFormat.Binary);
        File.WriteAllBytes(fullPath, envelopedData);
    }

    /// <summary>
    /// Loads the agent's state from a file, stripping the AIMF header if present.
    /// </summary>
    /// <param name="filepath">Path to load the agent from.</param>
    /// <exception cref="ArgumentException">Thrown when the path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist.</exception>
    public virtual void LoadModel(string filepath)
    {
        if (string.IsNullOrWhiteSpace(filepath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filepath));
        }

        var fullPath = Path.GetFullPath(filepath);

        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException($"Model file not found: {fullPath}", fullPath);
        }

        byte[] data = File.ReadAllBytes(fullPath);

        // Extract payload from AIMF envelope if present; use raw bytes for legacy files
        if (ModelFileHeader.HasHeader(data))
        {
            data = ModelFileHeader.ExtractPayload(data);
        }

        Deserialize(data);
    }

    /// <summary>
    /// Gets the current training metrics.
    /// </summary>
    /// <returns>Dictionary of metric names to values.</returns>
    public virtual Dictionary<string, T> GetMetrics()
    {
        // Use Skip/Take instead of TakeLast for net462 compatibility
        var recentLosses = LossHistory.Count > 0
            ? LossHistory.Skip(Math.Max(0, LossHistory.Count - 100)).Take(100)
            : Enumerable.Empty<T>();
        var recentRewards = RewardHistory.Count > 0
            ? RewardHistory.Skip(Math.Max(0, RewardHistory.Count - 100)).Take(100)
            : Enumerable.Empty<T>();

        return new Dictionary<string, T>
        {
            { "TrainingSteps", NumOps.FromDouble(TrainingSteps) },
            { "Episodes", NumOps.FromDouble(Episodes) },
            { "AverageLoss", LossHistory.Count > 0 ? ComputeAverage(recentLosses) : NumOps.Zero },
            { "AverageReward", RewardHistory.Count > 0 ? ComputeAverage(recentRewards) : NumOps.Zero }
        };
    }

    /// <summary>
    /// Computes the average of a collection of values.
    /// </summary>
    protected T ComputeAverage(IEnumerable<T> values)
    {
        var list = values.ToList();
        if (list.Count == 0) return NumOps.Zero;

        return RLTensorOps.Average(list);
    }

    /// <summary>
    /// Disposes of resources used by the agent.
    /// </summary>
    public virtual void Dispose()
    {
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Saves the agent's current state (parameters and configuration) to a stream.
    /// </summary>
    /// <param name="stream">The stream to write the agent state to.</param>
    public virtual void SaveState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        try
        {
            var data = this.Serialize();
            stream.Write(data, 0, data.Length);
            stream.Flush();
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to save agent state to stream: {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Unexpected error while saving agent state: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loads the agent's state (parameters and configuration) from a stream.
    /// </summary>
    /// <param name="stream">The stream to read the agent state from.</param>
    public virtual void LoadState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        try
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            var data = ms.ToArray();

            if (data.Length == 0)
                throw new InvalidOperationException("Stream contains no data.");

            this.Deserialize(data);
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to read agent state from stream: {ex.Message}", ex);
        }
        catch (InvalidOperationException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException(
                $"Failed to deserialize agent state. The stream may contain corrupted or incompatible data: {ex.Message}", ex);
        }
    }

}


/// <summary>
/// Configuration options for reinforcement learning agents.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ReinforcementLearningOptions<T> : ModelOptions
{
    /// <summary>Initializes the options with a learning rate of 0.001 and a discount factor of 0.99.</summary>
    public ReinforcementLearningOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        LearningRate = numOps.FromDouble(0.001);
        DiscountFactor = numOps.FromDouble(0.99);
    }

    /// <summary>
    /// Learning rate for gradient updates.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.A3C.A3CAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MADDPG.MADDPGAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.EveryVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.FirstVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OnPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm uses closed-form/sample-average updates or dedicated actor/critic/policy/value learning rates rather than this inherited scalar.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TRPO.TRPOAgent<>))]
    public T? LearningRate { get; init; }

    /// <summary>
    /// Discount factor (gamma) for future rewards.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm is a single-step bandit or undiscounted sequence/world-model formulation that does not apply this inherited gamma.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm is a single-step bandit or undiscounted sequence/world-model formulation that does not apply this inherited gamma.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm is a single-step bandit or undiscounted sequence/world-model formulation that does not apply this inherited gamma.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm is a single-step bandit or undiscounted sequence/world-model formulation that does not apply this inherited gamma.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm is a single-step bandit or undiscounted sequence/world-model formulation that does not apply this inherited gamma.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DecisionTransformer.DecisionTransformerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm is a single-step bandit or undiscounted sequence/world-model formulation that does not apply this inherited gamma.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.WorldModels.WorldModelsAgent<>))]
    public T? DiscountFactor { get; init; }

    /// <summary>
    /// Loss function to use for training.
    /// </summary>
    public ILossFunction<T>? LossFunction { get; init; }

    // Note: Seed property is inherited from ModelOptions.

    /// <summary>
    /// Batch size for training updates.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.A3C.A3CAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DoubleQLearning.DoubleQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.QLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.SARSALambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.WatkinsQLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.ExpectedSARSA.ExpectedSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.EveryVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.FirstVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OnPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepQLearning.NStepQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepSARSA.NStepSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQPlusAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.PrioritizedSweepingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.SARSA.SARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TRPO.TRPOAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm updates online per step or per trajectory rather than sampling minibatches; this inherited setting applies to minibatch agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TabularQLearning.TabularQLearningAgent<>))]
    public int BatchSize { get; init; } = 32;

    /// <summary>
    /// Size of the replay buffer (if applicable).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.A3C.A3CAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DecisionTransformer.DecisionTransformerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DoubleQLearning.DoubleQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.QLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.SARSALambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.WatkinsQLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.ExpectedSARSA.ExpectedSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.EveryVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.FirstVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OnPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepQLearning.NStepQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepSARSA.NStepSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQPlusAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.PrioritizedSweepingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.SARSA.SARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TRPO.TRPOAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use a fixed-capacity experience replay buffer; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TabularQLearning.TabularQLearningAgent<>))]
    public int ReplayBufferSize { get; init; } = 100000;

    /// <summary>
    /// Frequency of target network updates (if applicable).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.A3C.A3CAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DecisionTransformer.DecisionTransformerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DoubleQLearning.DoubleQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Dreamer.DreamerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.QLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.SARSALambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.WatkinsQLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.ExpectedSARSA.ExpectedSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.EveryVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.FirstVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OnPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MuZero.MuZeroAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepQLearning.NStepQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepSARSA.NStepSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQPlusAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.PrioritizedSweepingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.SARSA.SARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TRPO.TRPOAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TabularQLearning.TabularQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not maintain a periodic target network; this inherited setting applies to target-network agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.WorldModels.WorldModelsAgent<>))]
    public int TargetUpdateFrequency { get; init; } = 100;

    /// <summary>
    /// Whether to use prioritized experience replay.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.A3C.A3CAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DecisionTransformer.DecisionTransformerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DoubleQLearning.DoubleQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Dreamer.DreamerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.QLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.SARSALambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.WatkinsQLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.ExpectedSARSA.ExpectedSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MADDPG.MADDPGAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.EveryVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.FirstVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OnPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepQLearning.NStepQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepSARSA.NStepSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQPlusAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.PrioritizedSweepingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.QMIX.QMIXAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.SARSA.SARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TRPO.TRPOAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TabularQLearning.TabularQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use prioritized experience replay; this inherited setting applies to off-policy replay-buffer agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.WorldModels.WorldModelsAgent<>))]
    public bool UsePrioritizedReplay { get; init; } = false;

    /// <summary>
    /// Initial exploration rate (for epsilon-greedy policies).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.A3C.A3CAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DecisionTransformer.DecisionTransformerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Dreamer.DreamerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MADDPG.MADDPGAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MuZero.MuZeroAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TRPO.TRPOAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.WorldModels.WorldModelsAgent<>))]
    public double EpsilonStart { get; init; } = 1.0;

    /// <summary>
    /// Final exploration rate.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.A3C.A3CAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DecisionTransformer.DecisionTransformerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Dreamer.DreamerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MADDPG.MADDPGAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MuZero.MuZeroAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TRPO.TRPOAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited epsilon-greedy exploration; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.WorldModels.WorldModelsAgent<>))]
    public double EpsilonEnd { get; init; } = 0.01;

    /// <summary>
    /// Exploration decay rate.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "QMIX uses linear EpsilonAnnealSteps annealing; this inherited exponential-decay setting applies to other agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.QMIX.QMIXAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.A3C.A3CAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DecisionTransformer.DecisionTransformerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Dreamer.DreamerAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MADDPG.MADDPGAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MuZero.MuZeroAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TRPO.TRPOAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not use inherited exponential epsilon decay; exploration is governed by its own policy or algorithm-specific schedule.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.WorldModels.WorldModelsAgent<>))]
    public double EpsilonDecay { get; init; } = 0.995;

    /// <summary>
    /// Number of warmup steps before training.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.A3C.A3CAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LinearSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DoubleQLearning.DoubleQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.QLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.SARSALambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.WatkinsQLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.ExpectedSARSA.ExpectedSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.EveryVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.FirstVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OnPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepQLearning.NStepQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepSARSA.NStepSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQPlusAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.PrioritizedSweepingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.SARSA.SARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TRPO.TRPOAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not defer updates for replay-buffer warmup; this inherited setting applies to off-policy replay agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TabularQLearning.TabularQLearningAgent<>))]
    public int WarmupSteps { get; init; } = 1000;

    /// <summary>
    /// Maximum gradient norm for clipping (0 = no clipping).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSPIAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.LSTDAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.AdvancedRL.TabularActorCriticAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.EpsilonGreedyBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.GradientBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.ThompsonSamplingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Bandits.UCBBanditAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DoubleQLearning.DoubleQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ModifiedPolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.PolicyIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.DynamicProgramming.ValueIterationAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.QLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.SARSALambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.EligibilityTraces.WatkinsQLambdaAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.ExpectedSARSA.ExpectedSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.EveryVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.FirstVisitMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.MonteCarloExploringStartsAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OffPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.MonteCarlo.OnPolicyMonteCarloAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepQLearning.NStepQLearningAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.NStepSARSA.NStepSARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.DynaQPlusAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.Planning.PrioritizedSweepingAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.SARSA.SARSAAgent<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt(
        "This algorithm does not compute neural or semi-gradient updates; this inherited gradient-clipping setting applies to gradient-based agents.",
        ModelType = typeof(AiDotNet.ReinforcementLearning.Agents.TabularQLearning.TabularQLearningAgent<>))]
    public double MaxGradientNorm { get; init; } = 0.5;
}
