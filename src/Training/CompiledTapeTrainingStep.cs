using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

internal static class FirstCompiledStepAllocationGate
{
    internal static readonly object Instance = new();
}

/// <summary>
/// Compiled training step — auto-compiles the forward + backward pass on the first step,
/// then replays the compiled plan on subsequent steps for near-zero overhead training.
///
/// <para><b>How it works:</b></para>
/// <list type="number">
/// <item><b>Step 1 (tracing):</b> Enables GraphMode, traces the forward pass + loss computation
/// through the layer stack, compiles a CompiledTrainingPlan with backward pass, and executes it.</item>
/// <item><b>Steps 2+ (replay):</b> Calls plan.Step() which replays the compiled forward + backward
/// as flat delegate arrays with pre-allocated gradient buffers. Zero allocation, zero dispatch overhead.</item>
/// </list>
///
/// <para><b>Recompilation triggers:</b></para>
/// <list type="bullet">
/// <item>Input shape changes (different batch size, sequence length, etc.)</item>
/// <item>Explicit Invalidate() call (model structure changed)</item>
/// <item>Compilation failure (falls back to eager TapeTrainingStep for that shape)</item>
/// </list>
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
public static partial class CompiledTapeTrainingStep<T>
{
    /// <summary>
    /// Gives a newly compiled plan zero-initialized, exact-size scratch storage for its trace and
    /// first replay, then restores the caller's pooling policy. Compiled actions retain the traced
    /// buffers across later replays, so allowing an uninitialized pooled buffer into that first
    /// lifecycle can preserve unwritten values and poison every subsequent optimizer step.
    /// </summary>
    private readonly struct FirstCompiledStepAllocationScope : IDisposable
    {
        private readonly bool _entered;
        private readonly bool _previousForceFresh;

        private FirstCompiledStepAllocationScope(bool entered, bool previousForceFresh)
        {
            _entered = entered;
            _previousForceFresh = previousForceFresh;
        }

        /// <summary>
        /// The same fresh, exact-size allocations for the calling thread only, without the process-wide gate. A
        /// data-parallel step runs collectives inside the scope (the vote that engages the in-plan update, the plan's
        /// gradient exchange), and ranks that are threads of one process (an in-memory backend) then deadlock on the
        /// gate: the rank holding it waits in a collective for its peer, which waits for the gate, until the collective
        /// times out. The thread-scoped policy needs no gate, as no other thread's pooling changes.
        /// </summary>
        public static IDisposable? EnterOnThisThread(bool required)
            => required ? TensorPool.ForceFreshAllocationsScope(true) : null;

        public static FirstCompiledStepAllocationScope Enter(bool required)
        {
            if (!required)
                return default;

            System.Threading.Monitor.Enter(FirstCompiledStepAllocationGate.Instance);
            bool previousForceFresh = TensorPool.ForceFreshAllocations;
            TensorPool.ForceFreshAllocations = true;
            return new FirstCompiledStepAllocationScope(true, previousForceFresh);
        }

        public void Dispose()
        {
            if (!_entered)
                return;

            try
            {
                TensorPool.ForceFreshAllocations = _previousForceFresh;
            }
            finally
            {
                System.Threading.Monitor.Exit(FirstCompiledStepAllocationGate.Instance);
            }
        }
    }

    /// <summary>
    /// The compiled-training state of ONE model: its traced plan, the fused optimizer's configuration and
    /// moment-carrying plan, the persistent input/target leaves, the fused step counter (Adam's bias-correction
    /// step), and the mixed-precision plans.
    /// </summary>
    /// <remarks>
    /// This used to live in <c>[ThreadStatic]</c> fields, which tied a model's optimizer trajectory to whichever
    /// thread happened to run its step. An <c>await</c> between two steps (the streaming builder awaits every
    /// batch) resumes on an arbitrary pool thread, so a step could see a fresh plan (moments and step count back
    /// at zero) or a stale plan another model left on that thread. Identical runs then disagreed by a full
    /// learning-rate step per affected parameter: Adam's m/sqrt(v) is about +/-1 for any non-zero gradient.
    /// Keying the state by its owner makes a model's trajectory independent of the thread that trains it, while
    /// different models still never share state.
    /// </remarks>
    private sealed class TrainingState
    {
        internal CompiledModelCache<T>? cache;
        internal Tensor<T>[]? cachedParameters;
        internal Tensor<T>[]? cachedSelectionIdentities;
        internal bool cachedUsesExplicitSelection;
        internal object?[]? cachedLayerSetIdentities;
        internal Tensor<T>? persistentInput;
        internal Tensor<T>? persistentTarget;
        internal object? configuredPlan;
        internal OptimizerContract? optimizerContract;
        internal (int OptType, double Lr, double B1, double B2, double Eps, double Wd)? configuredOptimizerConfig;
        internal double configuredL2;
        internal bool configuredL2AfterClip;
        internal double configuredMaxGradNorm;
        // Mixed precision (FusedMixedPrecision): the configuration the plan was committed with, and the plan whose loss
        // scaling is configured (a new plan for a new shape takes the previous one's scaler state).
        internal AiDotNet.Tensors.Engines.Compilation.ExternalLrSchedule? externalLrSchedule;
        internal string? mixedPrecisionSignature;
        internal object? lossScaledPlan;
        internal long fusedStepCount;
        internal bool workspaceRetired;
        // The configured plan's optimizer step (1-based after its first Step), counted from configuration; -1 when it
        // is unknown (an imported checkpoint set it, or the last fused step ran a different plan).
        internal int planOptimizerStep = -1;
        internal System.Collections.Generic.HashSet<AiDotNet.Tensors.Engines.Compilation.OptimizerType>? fusedUnavailableTypes;
        internal System.Exception? lastFallbackException;
        // Unexpected replay-contract failures are surfaced without an automatic eager route.
        internal List<(Tensor<T> Input, Tensor<T> Target)>? persistentByShape;
        internal int[]? cachedCompositeShapeKey;
        [AiDotNet.Attributes.Scratch] internal Dictionary<Tensor<T>, Tensor<T>>? distributedGradMap;
        internal string? distributedReplayDisagreementReason;
        internal bool distributedReplayEvaluated;
        // The data-parallel in-plan update, once engaged (DistributedCompiledUpdate).
        internal object? distributedCompiledUpdate;
        internal object? shapeSwitchFrom;
        internal CompiledModelCache<T>? retiringCache;
        // Plans replaying a closure objective, keyed by its traced signature (see ClosureObjectiveState).
        internal ClosureObjectiveState<T>? closureState;
        internal int cachedParameterSurfaceEpoch = -1;
        internal bool cachedHasUnversionedLayer;
        internal bool cachedHasExtras;
        internal UncertaintyQuantification.Layers.BayesianDenseLayer<T>[]? cachedBayesianLayers;
        internal Dictionary<Tensor<T>, Tensor<T>>? publishedGradMap;
        internal Tensor<T>[]? lastPublishedParams;
        internal Tensor<T>[]? lastPublishedGrads;
    }


    /// <summary>
    /// Every compiled-training state of ONE owner (a model), one per layer set it trains. A GAN's discriminator and
    /// generator phases, or TimeGAN's embedding and supervisor phases, are different layer sets of the same model;
    /// each keeps its own plan and optimizer moments, so alternating phases never discards the other's state.
    /// </summary>
    private sealed class OwnerStates
    {
        /// <summary>Keyed by the layer set's identity: its first layer, or its first extra tensor.</summary>
        internal readonly Dictionary<object, TrainingState> ByLayerSet = new(ReferenceIdentityComparer.Instance);

        /// <summary>Guards the bookkeeping below; never held while a step runs.</summary>
        internal readonly object Sync = new();

        /// <summary>Managed id of the thread currently stepping this owner, or 0.</summary>
        internal int BusyThread;

        /// <summary>Nesting depth of that thread's steps for this owner (a step may run inside another's forward).</summary>
        internal int Depth;
    }

    private sealed class ReferenceIdentityComparer : IEqualityComparer<object>
    {
        internal static readonly ReferenceIdentityComparer Instance = new();
        public new bool Equals(object? x, object? y) => ReferenceEquals(x, y);
        public int GetHashCode(object obj) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(obj);
    }

    /// <summary>Per-owner training states. Weak keys: a collected model takes its compiled plans with it.</summary>
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<object, OwnerStates> States = new();

    /// <summary>
    /// The state the current step is operating on. Set on entry to every step from the owner, so it is only a
    /// pointer to per-owner state, never state itself; the thread it is read on does not matter.
    /// </summary>
    [ThreadStatic]
    private static TrainingState? _currentState;

    [ThreadStatic]
    private static int _stepDepth;

    private static TrainingState CurrentState => _currentState ??= new TrainingState();

    /// <summary>
    /// Claims <paramref name="owner"/> for a step on this thread and selects the state of the layer set it trains.
    /// Returns <c>false</c>, claiming nothing, when another thread is already stepping the same owner: training one
    /// model from two threads at once would race on a single plan, so that caller takes the eager path instead. The
    /// claim never blocks, so it cannot deadlock against the first-compiled-step allocation gate.
    /// </summary>
    private static bool TryEnterState(object owner, object layerSetKey, out OwnerStates ownerStates, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out TrainingState? state)
    {
        ownerStates = States.GetValue(owner, _ => new OwnerStates());
        int me = System.Environment.CurrentManagedThreadId;
        lock (ownerStates.Sync)
        {
            if (ownerStates.BusyThread != 0 && ownerStates.BusyThread != me)
            {
                state = null;
                return false;
            }

            ownerStates.BusyThread = me;
            ownerStates.Depth++;
            if (ownerStates.ByLayerSet.TryGetValue(layerSetKey, out var existing))
            {
                state = existing;
            }
            else
            {
                state = new TrainingState();
                ownerStates.ByLayerSet[layerSetKey] = state;
            }
        }

        return true;
    }

    private static void ExitState(OwnerStates ownerStates)
    {
        lock (ownerStates.Sync)
        {
            if (--ownerStates.Depth == 0) ownerStates.BusyThread = 0;
        }
    }

    /// <summary>The identity of a layer set: its first layer, else its first extra tensor, else the owner itself.</summary>
    private static object LayerSetKey<TLayer>(object owner, IReadOnlyList<TLayer> layers, IReadOnlyList<Tensor<T>>? extraTensors)
        where TLayer : class
        => layers.Count > 0 ? layers[0] : extraTensors is { Count: > 0 } ? extraTensors[0] : owner;

    private static TrainingState[] SnapshotStates(object owner)
    {
        if (!States.TryGetValue(owner, out var ownerStates)) return System.Array.Empty<TrainingState>();
        lock (ownerStates.Sync)
        {
            var result = new TrainingState[ownerStates.ByLayerSet.Count];
            ownerStates.ByLayerSet.Values.CopyTo(result, 0);
            return result;
        }
    }

    /// <summary>
    /// The global gradient norm the compiled plan of one of <paramref name="owner"/>'s slots computed for its clip in the
    /// last step it took, when that plan has clipped since <paramref name="lastSeenSteps"/> (which is updated). Null
    /// when no plan of the owner clipped since, or when the norm is on the device and <paramref name="allowDeviceRead"/>
    /// is false (reading it waits for the step's work).
    /// </summary>
    internal static double? TryReadPlanGradientNorm(object owner, ref long lastSeenSteps, bool allowDeviceRead)
    {
        if (owner is null) throw new System.ArgumentNullException(nameof(owner));
        foreach (var state in SnapshotStates(owner))
        {
            if (state.configuredPlan is not AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanGradientNorm norms)
                continue;
            long steps = norms.GradientNormSteps;
            if (steps == 0 || steps == lastSeenSteps) continue;
            lastSeenSteps = steps;
            if (!allowDeviceRead) return null;
            return norms.TryGetLastGradientNorm(out double norm) ? norm : null;
        }
        return null;
    }

    /// <summary>
    /// The plans currently configured for <paramref name="owner"/>, one per layer set it has trained. A plan holds
    /// its optimizer moments, so the same instance from one step to the next is what shows the moments carried over.
    /// </summary>
    internal static IReadOnlyList<object> ConfiguredPlansOf(object owner)
    {
        if (owner is null) throw new System.ArgumentNullException(nameof(owner));
        var plans = new List<object>();
        foreach (var state in SnapshotStates(owner))
        {
            if (state.configuredPlan is { } plan) plans.Add(plan);
        }

        return plans;
    }

    /// <summary>The fused audit across all slots, including those with retired workspaces.</summary>
    internal static long FusedStepsOf(object owner) => SnapshotStates(owner).Sum(state => state.fusedStepCount);

    /// <summary>
    /// At the end of a fit, retire one CPU workspace while keeping the actual AdamW state. Other
    /// runs, composite objectives and distributed or loss-scaled plans retain their normal lifetime.
    /// </summary>
    internal static bool TryReleaseFinishedPlan(object owner, Optimizers.AdamWOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        if (!States.TryGetValue(owner, out var slots)) return false;
        TrainingState state;
        lock (slots.Sync)
        {
            if (slots.BusyThread != 0 || slots.ByLayerSet.Count != 1) return false;
            state = slots.ByLayerSet.Values.Single();
            if (state.configuredPlan is not CompiledTrainingPlan<T>
                || !ReferenceEquals(state.optimizerContract?.Optimizer, optimizer)
                // lossScaledPlan also caches a plan whose scaling is disabled. Only an
                // empty signature confirms the step used no mixed-precision configuration.
                || state.distributedCompiledUpdate is not null || state.mixedPrecisionSignature != string.Empty
                || state.closureState is not null || optimizer.PeekPendingFusedOptimizerState() is not null) return false;
            slots.BusyThread = Environment.CurrentManagedThreadId;
            slots.Depth++;
        }

        var previous = _currentState;
        try
        {
            // Export before invalidating. A plan without an export must remain authoritative.
            optimizer.CarryLiveFusedStateToNextPlan();
            if (optimizer.PeekPendingFusedOptimizerState() is null) return false;
            _currentState = state;
            long steps = state.fusedStepCount;
            Invalidate();
            // A workspace release is not a new training history. The optimizer keeps its own
            // step and schedule in the pending state, this count is the caller's fused audit.
            state.fusedStepCount = steps;
            state.workspaceRetired = true;
            return true;
        }
        finally
        {
            _currentState = previous;
            ExitState(slots);
        }
    }

    /// <summary>Drops every compiled plan, optimizer moment and step counter of <paramref name="owner"/>.</summary>
    /// <param name="owner">The model (or, for owner-less callers, the first layer) the state belongs to.</param>
    internal static void Invalidate(object owner)
    {
        if (owner is null) throw new System.ArgumentNullException(nameof(owner));
        var previous = _currentState;
        try
        {
            foreach (var state in SnapshotStates(owner))
            {
                _currentState = state;
                Invalidate();
            }
        }
        finally { _currentState = previous; }
    }

    /// <summary>
    /// Drops the compiled plan, optimizer moments and step counter of one of <paramref name="owner"/>'s slots, the one
    /// a step keyed by <paramref name="stateKey"/> trains; the owner's other slots keep theirs.
    /// </summary>
    internal static void Invalidate(object owner, object stateKey)
    {
        if (owner is null) throw new System.ArgumentNullException(nameof(owner));
        if (stateKey is null) throw new System.ArgumentNullException(nameof(stateKey));
        if (!States.TryGetValue(owner, out var ownerStates)) return;
        TrainingState? state;
        lock (ownerStates.Sync)
        {
            if (!ownerStates.ByLayerSet.TryGetValue(stateKey, out state)) return;
        }

        var previous = _currentState;
        try
        {
            _currentState = state;
            Invalidate();
        }
        finally { _currentState = previous; }
    }

    /// <summary>Forgets <paramref name="owner"/>'s state entirely, e.g. when the model is disposed.</summary>
    /// <param name="owner">The model whose state to drop.</param>
    internal static void Forget(object owner)
    {
        if (owner is null) throw new System.ArgumentNullException(nameof(owner));
        Invalidate(owner);
        States.Remove(owner);
    }

    /// <summary>Resets every fused step counter of <paramref name="owner"/>.</summary>
    /// <param name="owner">The model (or first layer) the counters belong to.</param>
    internal static void ResetFusedStepCount(object owner)
    {
        if (owner is null) throw new System.ArgumentNullException(nameof(owner));
        foreach (var state in SnapshotStates(owner)) state.fusedStepCount = 0;
    }

    private static CompiledModelCache<T>? _cache { get => CurrentState.cache; set => CurrentState.cache = value; }
    private static Tensor<T>[]? _cachedParameters { get => CurrentState.cachedParameters; set => CurrentState.cachedParameters = value; }

    /// <summary>
    /// Tensor identities of the explicit partial-freeze selection that produced
    /// <see cref="_cachedParameters"/>. Count alone is insufficient: two paper-defined
    /// stages may select different tensors while keeping the same cardinality.
    /// </summary>
    private static Tensor<T>[]? _cachedSelectionIdentities { get => CurrentState.cachedSelectionIdentities; set => CurrentState.cachedSelectionIdentities = value; }
    private static bool _cachedUsesExplicitSelection { get => CurrentState.cachedUsesExplicitSelection; set => CurrentState.cachedUsesExplicitSelection = value; }

    /// <summary>
    /// AiDotNet#1406: identity of the trainable-layer set that produced
    /// <see cref="_cachedParameters"/> and the cached compiled plan. The
    /// per-thread cache above keys plans by tensor shape only, so two
    /// distinct models with the same input/target shapes — created in
    /// sequence on the same test thread, for example — would otherwise
    /// share a single compiled plan. The plan's tensor leaves capture the
    /// FIRST model's parameter refs, and a replay then "trains" model A's
    /// (potentially garbage-collected) tensors while model B's params sit
    /// untouched. Surfaced as
    /// <c>ScientificMLTests.{Hamiltonian,Lagrangian}NeuralNetwork_TrainUpdatesParameters</c>
    /// failing only when run after
    /// <c>UniversalDifferentialEquation_TrainUpdatesParameters</c>.
    /// We track the layer-set identity (element-wise <see cref="object.ReferenceEquals"/>)
    /// and force <see cref="Invalidate"/> when it diverges from the cached
    /// one. Per-instance optimizer state is reset as part of Invalidate, so
    /// the next model gets a clean compile.
    /// </summary>
    private static object?[]? _cachedLayerSetIdentities { get => CurrentState.cachedLayerSetIdentities; set => CurrentState.cachedLayerSetIdentities = value; }

    /// <summary>
    /// AiDotNet#1331: persistent input tensor reused across <see cref="TryStepWithFusedOptimizer"/>
    /// calls. The compiled plan captures whatever tensor ref the trace lambda saw — if every call
    /// allocated a fresh <c>Tensor&lt;T&gt;</c> for <c>input</c> (the canonical PyTorch-style
    /// <c>model.Train(input_k, target_k)</c> pattern), the plan's captured ref points at the
    /// FIRST tensor forever and <c>plan.Step()</c> replays with stale data — gradients become
    /// disconnected from the actual training data, loss drifts upward, model never converges.
    /// We solve this by tracing through a SINGLE persistent tensor and copying the caller's
    /// fresh data into it on every step. See <c>InputDataMustRefreshAcrossStep_NotFrozenAtCompileTime</c>
    /// in the Tensors test suite for the diagnostic that proves this pattern.
    /// </summary>
    private static Tensor<T>? _persistentInput { get => CurrentState.persistentInput; set => CurrentState.persistentInput = value; }

    /// <summary>
    /// AiDotNet#1331: persistent target tensor. Same rationale as <see cref="_persistentInput"/> —
    /// the loss-computation lambda captures <c>target</c> by reference, so per-call fresh target
    /// tensors are invisible to <c>plan.Step()</c>. Funnelling every <c>Train</c> call through
    /// this single tensor (with in-place data copy) keeps the captured graph leaf in sync with
    /// the caller's data.
    /// </summary>
    private static Tensor<T>? _persistentTarget { get => CurrentState.persistentTarget; set => CurrentState.persistentTarget = value; }

    // Whether the training entry point running on this thread normalized every input's leading axis to the batch.
    [ThreadStatic] private static bool t_leadingAxisIsBatch;

    /// <summary>Whether a batch-axis declaration is active on this thread (diagnostic and test hook).</summary>
    internal static bool LeadingAxisIsBatchOnThisThread => t_leadingAxisIsBatch;

    /// <summary>
    /// Declares, for the fused steps this thread runs until the scope is disposed, that each input's leading axis is the
    /// batch: the caller normalized it (NeuralNetworkBase.TrainCore's batch promotion). Only then may the
    /// lazy-initialization forward run on one sample; without it the whole input is used.
    /// </summary>
    internal static BatchAxisScope DeclareLeadingAxisIsBatch() => new BatchAxisScope(t_leadingAxisIsBatch);

    /// <summary>Restores the previous batch-axis declaration on dispose; a default instance does nothing.</summary>
    internal readonly struct BatchAxisScope : IDisposable
    {
        private readonly bool _active;
        private readonly bool _previous;

        internal BatchAxisScope(bool previous)
        {
            _active = true;
            _previous = previous;
            t_leadingAxisIsBatch = true;
        }

        public void Dispose()
        {
            if (_active) t_leadingAxisIsBatch = _previous;
        }
    }

    /// <summary>
    /// The input the lazy-initialization forward runs on: one sample when the caller declared the leading axis the
    /// batch (<paramref name="leadingAxisIsBatch"/>) and the input and target agree it holds more than one, else the
    /// whole input.
    /// </summary>
    /// <remarks>
    /// That forward exists only to make lazily-sized weights exist (they depend on feature, channel and spatial sizes,
    /// never the batch; the layers' own shape probe initializes with a batch of one). Its result is discarded, but at
    /// full batch it computed a whole inference forward: on DenseNet-121 at batch 64, about a gigabyte of activations
    /// paged in only to be freed, which stayed in the process's working set through training. A leading axis the
    /// target does not share (a time-major sequence) is not sliced.
    /// </remarks>
    internal static Tensor<T> LazyInitializationSample(Tensor<T> input, Tensor<T>? target, bool leadingAxisIsBatch)
        => leadingAxisIsBatch && input.Rank >= 2 && target is not null && target.Rank >= 1 && input.Shape[0] > 1
            && target.Shape[0] == input.Shape[0]
            ? input.Slice(0, 0, 1)
            : input;
    /// <summary>
    /// One persistent input/target pair per batch shape seen since the last full invalidation, so a loop that
    /// alternates shapes - full batches and the short last batch of every epoch - keeps each shape's compiled plan
    /// (whose graph leaves point at that pair) instead of recompiling twice an epoch. Bounded by
    /// <see cref="MaxBatchShapesPerLifecycle"/>. Per owner and layer set like every other lifecycle field: a
    /// thread-static list let two models on one thread swap persistent pairs, and lost the pending switch when a
    /// step resumed on another pool thread.
    /// </summary>
    private static List<(Tensor<T> Input, Tensor<T> Target)>? _persistentByShape { get => CurrentState.persistentByShape; set => CurrentState.persistentByShape = value; }

    /// <summary>
    /// The configured plan to continue the optimizer from when a batch-shape change switches plans, set on the switch
    /// and consumed by the configure step. Null when no switch is pending.
    /// </summary>
    private static object? _shapeSwitchFrom { get => CurrentState.shapeSwitchFrom; set => CurrentState.shapeSwitchFrom = value; }

    /// <summary>
    /// A plan cache retired by a shape change past <see cref="MaxBatchShapesPerLifecycle"/>. Kept alive until the new
    /// plan has continued the optimizer from the retired cache's plan, then invalidated.
    /// </summary>
    private static CompiledModelCache<T>? _retiringCache { get => CurrentState.retiringCache; set => CurrentState.retiringCache = value; }

    private const int MaxBatchShapesPerLifecycle = 4;

    // Reflection-cached ICompiledTrainingPlan<T>.ContinueOptimizerFrom (Tensors 973dcff): lets a plan compiled for a new
    // batch shape continue the configured plan's optimizer. Absent on older Tensors builds, where a shape change still
    // invalidates and restarts the fused optimizer.
    private static System.Reflection.MethodInfo? s_continueOptimizerMethod;
    private static bool s_continueOptimizerProbed;
    private static bool PlanSupportsContinueOptimizer()
    {
        if (!s_continueOptimizerProbed)
        {
            s_continueOptimizerMethod = typeof(ICompiledTrainingPlan<T>).GetMethod(
                "ContinueOptimizerFrom", new[] { typeof(ICompiledTrainingPlan<T>) });
            s_continueOptimizerProbed = true;
        }
        return s_continueOptimizerMethod is not null;
    }

    /// <summary>
    /// The single plan that has been configured with an optimizer on this
    /// thread. <b>Strict single-plan semantics</b>: Adam/AdamW/SGD moment
    /// buffers live INSIDE the compiled plan (via
    /// <c>ICompiledTrainingPlan.ConfigureOptimizer</c>), so allowing multiple
    /// plans to each accumulate their own state would silently fork
    /// optimizer state across variable-shape batches and diverge from the
    /// reference eager semantics (one optimizer, one state vector). Any
    /// attempt to engage a DIFFERENT plan on the same thread returns
    /// <c>false</c> from <see cref="TryStepWithFusedOptimizer"/> — the
    /// caller must decide whether to halt or continue via eager (the
    /// NeuralNetworkBase caller enforces a strict commitment so the
    /// state-loss cannot happen silently).
    /// </summary>
    private static object? _configuredPlan { get => CurrentState.configuredPlan; set => CurrentState.configuredPlan = value; }

    /// <summary>
    /// Snapshot of the hyperparameters passed to
    /// <c>ICompiledTrainingPlan.ConfigureOptimizer</c> on
    /// <see cref="_configuredPlan"/>. Used to detect drift on the same
    /// plan (LR change between steps, beta change) — reconfiguring would
    /// reset m/v buffers and silently corrupt training, so on drift we
    /// also return <c>false</c>.
    /// </summary>
    private static (int OptType, double Lr, double B1, double B2, double Eps, double Wd)? _configuredOptimizerConfig { get => CurrentState.configuredOptimizerConfig; set => CurrentState.configuredOptimizerConfig = value; }

    /// <summary>The L2 regularization strength the configured plan applies (0 = none).</summary>
    private static double _configuredL2 { get => CurrentState.configuredL2; set => CurrentState.configuredL2 = value; }

    /// <summary>Whether the configured plan adds its L2 term after the gradient clip (PyTorch's order) rather than before.</summary>
    private static bool _configuredL2AfterClip { get => CurrentState.configuredL2AfterClip; set => CurrentState.configuredL2AfterClip = value; }

    /// <summary>The global-norm clip threshold the configured plan applies (0 = none).</summary>
    private static double _configuredMaxGradNorm { get => CurrentState.configuredMaxGradNorm; set => CurrentState.configuredMaxGradNorm = value; }

    /// <summary>
    /// Counter of successful fused-step executions on this thread. Exposed
    /// via <see cref="GetFusedStepCount"/>/<see cref="ResetFusedStepCount"/>
    /// so integration tests can assert that the fused compiled path
    /// <i>actually engaged</i> rather than silently falling back to eager
    /// (a test that only checks "finite loss" cannot distinguish the two).
    /// </summary>
    private static long _fusedStepCount { get => CurrentState.fusedStepCount; set => CurrentState.fusedStepCount = value; }

    /// <summary>
    /// The optimizer types this model's layer set could not run compiled (<see cref="CurrentState"/>: one model's
    /// verdict never reaches another model). Its later steps with such a type
    /// then skip the fused attempt outright (returning false straight to the eager
    /// tape) instead of reconfiguring → throwing → catching → warning every step,
    /// which would turn a one-time capability gap into per-step exception + log churn.
    /// </summary>
    private static System.Collections.Generic.HashSet<AiDotNet.Tensors.Engines.Compilation.OptimizerType>? _fusedUnavailableTypes { get => CurrentState.fusedUnavailableTypes; set => CurrentState.fusedUnavailableTypes = value; }

    /// <summary>Gets the count of successful fused-step executions on the calling thread.</summary>
    public static long GetFusedStepCount() => _fusedStepCount;

    /// <summary>
    /// The optimizer step the configured plan applied most recently, the index its learning-rate schedule was evaluated
    /// at (1 for its first step). False when it is not known: a checkpoint import set the plan's step, or the last
    /// fused step ran a mixed-precision plan instead.
    /// </summary>
    internal static bool TryGetPlanOptimizerStep(out int step)
    {
        step = CurrentState.planOptimizerStep;
        return step >= 0;
    }

    /// <summary>
    /// Whether the plan that ran the last fused step updates only tensors in <paramref name="liveParameters"/>, by
    /// reference, as the plan itself reports them (AiDotNet.Tensors plan introspection). False is proof the plan has
    /// come loose from the model (ooples/AiDotNet#1822). Null when that cannot be read: no configured plan ran the
    /// last step (a mixed-precision plan, or none), or the plan does not report its parameters.
    /// </summary>
    /// <summary>The compiled plan the last fused step configured (null if none), compared by reference: a session that
    /// verified one plan's updates numerically trusts its later replays, but not a plan compiled since.</summary>
    internal static object? ConfiguredPlanIdentity => _configuredPlan;

    /// <summary>Whether the configured plan's last step skipped its update because its loss scaler found non-finite
    /// gradients (a routine mixed-precision overflow): the weights legitimately did not move.</summary>
    internal static bool ConfiguredPlanSkippedLastUpdate
        => _configuredPlan is CompiledTrainingPlan<T> { LastStepSkippedNonFiniteGradients: true };

    internal static bool TryConsumeDistributedReplayDisagreement(
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out string? reason)
    {
        reason = CurrentState.distributedReplayDisagreementReason;
        CurrentState.distributedReplayDisagreementReason = null;
        return reason is not null;
    }

    internal static bool WasLastDistributedReplayEvaluated()
        => CurrentState.distributedReplayEvaluated;

    // Optimizer invariants are checked before either execution route can update parameters.
    // Frozen optimizer inputs shared by compiled replay and explicitly declared graph breaks.
    internal sealed class OptimizerContract
    {
        internal readonly (int, double, double, double, double, double) Configuration;
        internal readonly object? Optimizer;
        internal readonly object? Scheduler;
        internal readonly object? SchedulerMode;
        internal readonly int SchedulerModeRaw;
        internal readonly bool Scheduled;
        internal readonly bool Bf16;
        internal readonly int Int8Block, Int8Minimum;
        internal readonly double L2;
        internal readonly bool L2AfterClip;
        internal readonly object?[] Extras;
        internal readonly Tensor<T>[] Parameters;
        internal readonly object[]? LayerOwners;
        internal readonly Tensor<T>[][]? LayerSlots;
        internal readonly int[][][]? LayerSlotShapes;

        // The plan's parameter groups (null: every parameter alike) and what they were resolved from.
        internal FusedParameterGroups? Groups { get; private set; }
        internal FusedParameterGroupPolicy<T>.CacheKey? GroupKey { get; private set; }

        /// <summary>Records groups with the same partition whose rate factors or policy changed.</summary>
        internal void AdoptGroups(OptimizerContract current)
        {
            Groups = current.Groups;
            GroupKey = current.GroupKey;
        }

        internal OptimizerContract(Tensor<T>[] parameters, int type, double rate, double beta1, double beta2,
            double epsilon, double decay, AiDotNet.Tensors.Engines.Compilation.LrSchedule? schedule,
            object? optimizer, bool bf16, int int8Block, int int8Minimum,
            AiDotNet.Tensors.Engines.Compilation.FusedOptimizerExtras? extras, double l2, bool l2AfterClip,
            IReadOnlyList<ITrainableLayer<T>>? layers = null, FusedParameterGroupPolicy<T>? groupPolicy = null)
        {
            Groups = groupPolicy?.Resolve(parameters);
            GroupKey = groupPolicy?.Key;
            Configuration = (type, schedule is null ? rate : 0.0, beta1, beta2, epsilon, decay);
            Optimizer = optimizer;
            Scheduled = schedule is not null;
            if (optimizer is AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> source)
            {
                Scheduler = (object?)source.LearningRateScheduler ?? schedule;
                SchedulerMode = source.SchedulerStepMode;
                SchedulerModeRaw = (int)source.SchedulerStepMode;
            }
            else
            {
                Scheduler = schedule;
                SchedulerModeRaw = -1;
            }
            Bf16 = bf16;
            Int8Block = int8Block;
            Int8Minimum = int8Minimum;
            L2 = l2;
            L2AfterClip = l2AfterClip;
            Extras = extras is null ? Array.Empty<object?>() : ExtraProperties.Select(p => p.GetValue(extras)).ToArray();
            Parameters = (Tensor<T>[])parameters.Clone();
            LayerOwners = layers?.Cast<object>().ToArray();
            LayerSlots = layers?.Select(layer => layer.GetTrainableParameters().ToArray()).ToArray();
            LayerSlotShapes = LayerSlots?.Select(slots => slots.Select(parameter => parameter._shape.ToArray()).ToArray()).ToArray();
        }

        /// <summary>The unscheduled learning rate, or 0 when the plan reads a schedule.</summary>
        internal double LearningRate => Configuration.Item2;

        /// <summary>Whether both have the same coefficients; the learning rate may differ.</summary>
        internal bool HasCoefficientsOf(OptimizerContract other)
        {
            var (_, _, beta1, beta2, epsilon, decay) = other.Configuration;
            return Configuration.Equals((Configuration.Item1, Configuration.Item2, beta1, beta2, epsilon, decay));
        }

        /// <summary>This contract with the learning rate and coefficients of <paramref name="other"/>.</summary>
        internal OptimizerContract WithCoefficientsOf(OptimizerContract other) => new(this, Scheduler, other.Configuration);

        private OptimizerContract(OptimizerContract source, object? scheduler,
            (int, double, double, double, double, double)? configuration = null)
        {
            Groups = source.Groups;
            GroupKey = source.GroupKey;
            Configuration = configuration ?? source.Configuration;
            Optimizer = source.Optimizer;
            Scheduler = scheduler;
            SchedulerMode = source.SchedulerMode;
            SchedulerModeRaw = source.SchedulerModeRaw;
            Scheduled = source.Scheduled;
            Bf16 = source.Bf16;
            Int8Block = source.Int8Block;
            Int8Minimum = source.Int8Minimum;
            L2 = source.L2;
            L2AfterClip = source.L2AfterClip;
            Extras = source.Extras;
            Parameters = source.Parameters;
            LayerOwners = source.LayerOwners;
            LayerSlots = source.LayerSlots;
            LayerSlotShapes = source.LayerSlotShapes;
        }

        /// <summary>
        /// Returns this contract with its schedule replaced by <paramref name="replacement"/> when it currently records
        /// exactly <paramref name="previous"/> (the internally created external schedule a checkpoint import rebuilt);
        /// otherwise returns this contract unchanged, so a user-supplied scheduler is never swapped.
        /// </summary>
        internal OptimizerContract WithReboundSchedule(object? previous, object replacement)
            => previous is not null && ReferenceEquals(Scheduler, previous) && !ReferenceEquals(previous, replacement)
                ? new OptimizerContract(this, replacement)
                : this;

        internal bool MatchesSteadyStateReplay(
            int type,
            double rate,
            double beta1,
            double beta2,
            double epsilon,
            double decay,
            AiDotNet.Tensors.Engines.Compilation.LrSchedule? schedule,
            object? optimizer,
            bool bf16,
            int int8Block,
            int int8Minimum,
            AiDotNet.Tensors.Engines.Compilation.FusedOptimizerExtras? extras,
            double l2,
            bool l2AfterClip,
            FusedParameterGroupPolicy<T>? groupPolicy)
        {
            if (extras is not null || Extras.Length != 0 || !Nullable.Equals(GroupKey, groupPolicy?.Key))
                return false;
            var expectedConfig = (type, schedule is null ? rate : 0.0, beta1, beta2, epsilon, decay);
            if (!Configuration.Equals(expectedConfig)
                || !ReferenceEquals(Optimizer, optimizer)
                || Scheduled != (schedule is not null)
                || Bf16 != bf16
                || Int8Block != int8Block
                || Int8Minimum != int8Minimum
                || !L2.Equals(l2)
                || L2AfterClip != l2AfterClip)
            {
                return false;
            }

            object? currentScheduler;
            int currentSchedulerModeRaw;
            if (optimizer is AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> source)
            {
                currentScheduler = (object?)source.LearningRateScheduler ?? schedule;
                currentSchedulerModeRaw = (int)source.SchedulerStepMode;
            }
            else
            {
                currentScheduler = schedule;
                currentSchedulerModeRaw = -1;
            }

            return ReferenceEquals(Scheduler, currentScheduler) && SchedulerModeRaw == currentSchedulerModeRaw;
        }

        internal bool Matches(OptimizerContract other, bool compareParameters = true)
            => Configuration.Equals(other.Configuration) && MatchesExceptCoefficients(other, compareParameters);

        /// <summary>
        /// Whether <paramref name="other"/> differs at most in the learning rate and the update's coefficients (beta1, beta2,
        /// epsilon, weight decay), which leave the meaning of the optimizer state unchanged.
        /// </summary>
        internal bool MatchesExceptCoefficients(OptimizerContract other, bool compareParameters = true)
            => Configuration.Item1 == other.Configuration.Item1
                && ReferenceEquals(Optimizer, other.Optimizer)
                && ReferenceEquals(Scheduler, other.Scheduler)
                && Equals(SchedulerMode, other.SchedulerMode)
                && Scheduled == other.Scheduled && Bf16 == other.Bf16
                && Int8Block == other.Int8Block && Int8Minimum == other.Int8Minimum
                && L2.Equals(other.L2) && L2AfterClip == other.L2AfterClip
                && Extras.SequenceEqual(other.Extras)
                && (!compareParameters || FusedParameterGroups.SamePartition(Groups, other.Groups))
                && (!compareParameters || (Parameters.Length == other.Parameters.Length
                    && Parameters.Zip(other.Parameters, (left, right) => ReferenceEquals(left, right)).All(equal => equal)));

        /// <summary>Which of the compared settings <paramref name="other"/> changes, for the message of a refused step.</summary>
        internal string ChangedSettings(OptimizerContract other, bool compareParameters = true)
        {
            var changed = new List<string>();
            void Add(bool same, string name) { if (!same) changed.Add(name); }
            var (type, rate, beta1, beta2, epsilon, decay) = Configuration;
            var (otherType, otherRate, otherBeta1, otherBeta2, otherEpsilon, otherDecay) = other.Configuration;
            Add(type == otherType, "optimizer type");
            Add(ReferenceEquals(Optimizer, other.Optimizer), "optimizer instance");
            Add(rate.Equals(otherRate), "learning rate");
            Add(beta1.Equals(otherBeta1) && beta2.Equals(otherBeta2) && epsilon.Equals(otherEpsilon) && decay.Equals(otherDecay),
                "optimizer coefficients");
            Add(ReferenceEquals(Scheduler, other.Scheduler) && Scheduled == other.Scheduled, "learning-rate schedule");
            Add(Equals(SchedulerMode, other.SchedulerMode), "schedule step mode");
            Add(Bf16 == other.Bf16 && Int8Block == other.Int8Block && Int8Minimum == other.Int8Minimum, "optimizer state storage");
            Add(L2.Equals(other.L2) && L2AfterClip == other.L2AfterClip, "L2 regularization");
            Add(Extras.SequenceEqual(other.Extras), "optimizer extras");
            Add(!compareParameters || FusedParameterGroups.SamePartition(Groups, other.Groups), "parameter groups");
            Add(!compareParameters || (Parameters.Length == other.Parameters.Length
                && Parameters.Zip(other.Parameters, (left, right) => ReferenceEquals(left, right)).All(equal => equal)), "parameters");
            return string.Join(", ", changed);
        }
    }

    private static readonly System.Reflection.PropertyInfo[] ExtraProperties =
        typeof(AiDotNet.Tensors.Engines.Compilation.FusedOptimizerExtras)
            .GetProperties(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public)
            .OrderBy(p => p.Name, StringComparer.Ordinal).ToArray();

    // Replacement is a layer-slot lifecycle, never permission to retarget a raw or hybrid parameter list.
    private static bool CanRebindLayerSlots(OptimizerContract previous, OptimizerContract current)
    {
        if (!previous.Matches(current, compareParameters: false)
            || !FusedParameterGroups.SamePartition(previous.Groups, current.Groups)
            || previous.LayerOwners is null || current.LayerOwners is null
            || previous.LayerSlots is null || current.LayerSlots is null || previous.LayerSlotShapes is null
            || previous.LayerOwners.Length == 0 || previous.LayerOwners.Length != current.LayerOwners.Length
            || previous.Parameters.Length != current.Parameters.Length)
            return false;
        var oldParameters = new HashSet<Tensor<T>>(previous.Parameters, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        var replacements = new Dictionary<Tensor<T>, Tensor<T>>(Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        var newSlots = new Dictionary<Tensor<T>, Tensor<T>>(Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        bool changed = false;
        for (int layer = 0; layer < previous.LayerOwners.Length; layer++)
        {
            if (!ReferenceEquals(previous.LayerOwners[layer], current.LayerOwners[layer])
                || previous.LayerSlots[layer].Length != current.LayerSlots[layer].Length)
                return false;
            for (int slot = 0; slot < previous.LayerSlots[layer].Length; slot++)
            {
                var oldParameter = previous.LayerSlots[layer][slot];
                var newParameter = current.LayerSlots[layer][slot];
                if (!ShapesEqual(previous.LayerSlotShapes[layer][slot], newParameter._shape)
                    || (!ReferenceEquals(oldParameter, newParameter) && oldParameters.Contains(newParameter))
                    || (replacements.TryGetValue(oldParameter, out var mapped) && !ReferenceEquals(mapped, newParameter))
                    || (newSlots.TryGetValue(newParameter, out var source) && !ReferenceEquals(source, oldParameter)))
                    return false;
                replacements[oldParameter] = newParameter;
                newSlots[newParameter] = oldParameter;
                changed |= !ReferenceEquals(oldParameter, newParameter);
            }
        }
        for (int parameter = 0; parameter < previous.Parameters.Length; parameter++)
            if (!replacements.TryGetValue(previous.Parameters[parameter], out var replacement)
                || !ReferenceEquals(replacement, current.Parameters[parameter]))
                return false;
        return changed;
    }

    // Compile and restore off to the side. A rejected checkpoint or graph leaves the old optimizer untouched.
    private static bool TryRebindLayerSlots(OptimizerContract contract, Tensor<T> input, Tensor<T> target,
        Func<Tensor<T>, Tensor<T>> forward, Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss,
        IReadOnlyList<ITrainableLayer<T>> layers, object? optimizer)
    {
        CompiledModelCache<T>? replacementCache = null;
        bool published = false;
        try
        {
            if (_configuredPlan is not CompiledTrainingPlan<T> previous)
                throw new NotSupportedException("This compiled plan cannot checkpoint a layer-slot replacement.");
            var checkpoint = previous.CaptureFusedOptimizerCheckpoint()
                ?? throw new NotSupportedException("The configured optimizer has no checkpoint for a layer-slot replacement.");
            var schedules = previous.LearningRateSchedules.ToArray();
            using var fresh = FirstCompiledStepAllocationScope.Enter(true);
            using var noArena = TensorArena.Suspend();
            var persistentInput = new Tensor<T>(input._shape);
            var persistentTarget = new Tensor<T>(target._shape);
            input.Contiguous().AsSpan().CopyTo(persistentInput.AsWritableSpan());
            target.Contiguous().AsSpan().CopyTo(persistentTarget.AsWritableSpan());
            var key = new int[input.Rank + 1 + target.Rank];
            Array.Copy(input._shape, 0, key, 0, input.Rank);
            key[input.Rank] = -1;
            Array.Copy(target._shape, 0, key, input.Rank + 1, target.Rank);
            // Newly bound float parameters need the same residency preparation as an initial compiled lifecycle.
            if (typeof(T) == typeof(float)
                && ((AiDotNet.Tensors.Engines.Compilation.OptimizerType)contract.Configuration.Item1 is
                    AiDotNet.Tensors.Engines.Compilation.OptimizerType.Adam or
                    AiDotNet.Tensors.Engines.Compilation.OptimizerType.AdamW or
                    AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD)
                && Environment.GetEnvironmentVariable("AIDOTNET_GPU_RESIDENT_PARAMS") != "0"
                && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
                foreach (var parameter in contract.Parameters) parameter.Gpu();
            replacementCache = new CompiledModelCache<T>();
            using var draws = CompiledStepRandom<T>.BeginRecording();
            var replacement = replacementCache.GetOrCompileTraining(key,
                () => TraceStepObjective(() => computeLoss(forward(persistentInput), persistentTarget)), contract.Parameters);
            if (replacement is not CompiledTrainingPlan<T> next)
                throw new NotSupportedException("The replacement plan cannot restore a layer-slot optimizer checkpoint.");
            var expectedOwners = contract.LayerOwners!;
            if (layers.Count != expectedOwners.Length)
                throw new InvalidOperationException("The layer layout changed while the replacement graph was traced.");
            for (int layer = 0; layer < layers.Count; layer++)
            {
                if (!ReferenceEquals(layers[layer], expectedOwners[layer]))
                    throw new InvalidOperationException("A layer owner changed while the replacement graph was traced.");
                var slots = layers[layer].GetTrainableParameters();
                var expectedSlots = contract.LayerSlots![layer];
                var expectedShapes = contract.LayerSlotShapes![layer];
                if (slots.Count != expectedSlots.Length
                    || !slots.Zip(expectedSlots, (left, right) => ReferenceEquals(left, right)).All(same => same)
                    || !slots.Zip(expectedShapes, (slot, shape) => ShapesEqual(slot._shape, shape)).All(same => same))
                    throw new InvalidOperationException("A parameter slot or shape changed while the replacement graph was traced.");
            }
            CompiledStepRandom<T>.Attach(next, draws);
            next.RestoreFusedOptimizerCheckpoint(checkpoint, schedules);
            next.SetL2Regularization(_configuredL2, _configuredL2AfterClip
                ? GradientRegularizationOrder.ClipThenRegularize : GradientRegularizationOrder.RegularizeThenClip);

            var oldCache = _cache;
            published = true;
            _cache = replacementCache;
            replacementCache = null;
            _configuredPlan = next;
            CurrentState.optimizerContract = contract;
            CurrentState.planOptimizerStep = next.OptimizerStep;
            _cachedParameters = contract.Parameters;
            RememberLayerSet(layers);
            RememberSelection(null);
            _persistentInput = persistentInput;
            _persistentTarget = persistentTarget;
            _persistentByShape = new List<(Tensor<T>, Tensor<T>)> { (persistentInput, persistentTarget) };
            CurrentState.cachedCompositeShapeKey = null;
            _shapeSwitchFrom = null;
            if (optimizer is AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> linked)
                AttachFusedOptimizerStateLink(next, linked);
            oldCache?.Invalidate();
            if (!ReferenceEquals(_retiringCache, oldCache)) _retiringCache?.Invalidate();
            _retiringCache = null;
            _lastFallbackException = null;
            return true;
        }
        catch (Exception ex) when (!published)
        {
            replacementCache?.Invalidate();
            _lastFallbackException = new InvalidOperationException(
                "The layer-slot replacement could not preserve the configured optimizer state.", ex);
            return false;
        }
    }


    // An optimizer may change its own coefficients between steps (an adaptive momentum or rho, once per epoch), and a
    // trainer may set another learning rate. The plan goes on with the new values and keeps its moments and step count, as
    // the eager step does.
    private static void TryChangePlanCoefficients(OptimizerContract running, OptimizerContract contract)
    {
        bool rateChanged = !running.LearningRate.Equals(contract.LearningRate);
        if (rateChanged && (double.IsNaN(contract.LearningRate) || double.IsInfinity(contract.LearningRate) || contract.LearningRate < 0.0))
            return;
        // SetGroupLearningRates gives a grouped plan its rates before every step, so only the contract has to follow.
        bool planReadsRate = !(contract.Groups is not null && running.HasCoefficientsOf(contract));
        if (planReadsRate)
        {
            if (_configuredPlan is not AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan<T> plan
                || plan.CaptureFusedOptimizerCheckpoint() is not { IsGrouped: false } state)
                return;
            (_, _, state.Beta1, state.Beta2, state.Epsilon, state.WeightDecay) = contract.Configuration;
            // Rprop takes no learning rate, so its plan keeps the schedule it has.
            var schedules = rateChanged && state.OptimizerType != AiDotNet.Tensors.Engines.Compilation.OptimizerType.Rprop
                ? new[] { AiDotNet.Tensors.Engines.Compilation.LrSchedule.Constant(contract.LearningRate) }
                : plan.LearningRateSchedules.ToArray();
            plan.RestoreFusedOptimizerCheckpoint(state, schedules);
        }

        CurrentState.optimizerContract = contract;
        _configuredOptimizerConfig = contract.Configuration;
    }

    // The clip, learning rate and coefficients of the running plan are updated only after every invariant passed.
    // With adoptCoefficients false, changed coefficients are refused like any other changed setting.
    private static bool TryPreflightOptimizer(OptimizerContract current, double clip, bool updateClip,
        bool newSelectionLifecycle = false, bool adoptCoefficients = true)
    {
        if (_configuredPlan is null) return true;
        if (CurrentState.optimizerContract is { } running && !running.Configuration.Equals(current.Configuration)
            && (adoptCoefficients || running.HasCoefficientsOf(current))
            && running.MatchesExceptCoefficients(current, compareParameters: !newSelectionLifecycle))
            TryChangePlanCoefficients(running, running.WithCoefficientsOf(current));
        if (CurrentState.optimizerContract is not { } configured || !configured.Matches(current, compareParameters: !newSelectionLifecycle))
        {
            _lastFallbackException = new InvalidOperationException(
                "Configured optimizer, parameters, schedule, storage, or hyperparameters changed between steps: "
                + (CurrentState.optimizerContract?.ChangedSettings(current, compareParameters: !newSelectionLifecycle) ?? "no settings recorded") + ".");
            return false;
        }
        if (updateClip && !_configuredMaxGradNorm.Equals(clip))
        {
            TrySetPlanMaxGradNorm((ICompiledTrainingPlan<T>)_configuredPlan, clip);
            _configuredMaxGradNorm = clip;
        }
        return true;
    }

    private static AiDotNet.Tensors.Engines.Compilation.LrSchedule? ResolveEffectivePlanSchedule(
        AiDotNet.Tensors.Engines.Compilation.OptimizerType optimizerType,
        double learningRate,
        AiDotNet.Tensors.Engines.Compilation.LrSchedule? configuredSchedule)
    {
        if (configuredSchedule is not null)
            return configuredSchedule;
        // Zero is a valid rate (warmup from zero, a manual pause): it stays on the external schedule so the change from
        // or to a positive rate keeps the committed plan and its moments. Only a rate the schedule cannot hold (negative
        // or non-finite) and Rprop, which takes no learning rate, run unscheduled.
        if (optimizerType == AiDotNet.Tensors.Engines.Compilation.OptimizerType.Rprop
            || double.IsNaN(learningRate) || double.IsInfinity(learningRate) || learningRate < 0.0)
            return null;
        // The external handle exists to keep per-step rate changes off the captured device plan (GPU-resident scalars,
        // CUDA Graph replay). Off a DirectGpu engine there is nothing to capture, and wrapping a constant rate in a
        // schedule changes what a fused checkpoint carries: a CPU fused run resumed from its own checkpoint diverged,
        // and a fused checkpoint no longer resumed on the compiled path (StreamingStepTrainingTests).
        if (!AiDotNet.Configuration.CompilationRuntimeSettings.GpuResidentOptimizerScalarsEnabled
            || AiDotNetEngine.Current.Unwrap() is not AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
            return null;
        var extSchedule = CurrentState.externalLrSchedule
            ??= AiDotNet.Tensors.Engines.Compilation.LrSchedule.External(learningRate);
        extSchedule.LearningRate = learningRate;
        return extSchedule;
    }

    /// <summary>
    /// Runs a step no plan can replay through the already configured optimizer: a caller-declared graph break, or a batch
    /// shape whose trace was refused.
    /// </summary>
    internal static bool TryDeclaredGraphBreak(object owner, object? stateKey, FusedTrainingStepRequest<T> request,
        AiDotNet.Optimizers.Fused.FusedOptimizerConfig config, double l2, bool l2AfterClip, double clip,
        FusedParameterGroupPolicy<T>? groupPolicy, out Tensor<T>? loss)
    {
        loss = null;
        if (!TryEnterState(owner, stateKey ?? LayerSetKey(owner, request.Layers, request.ExtraParameters),
                out var ownerStates, out var state))
            throw new InvalidOperationException("Another thread is training this model.");
        var previous = _currentState;
        _stepDepth++;
        try
        {
            _currentState = state;
            _lastFallbackException = null;
            var parameters = CollectDeduplicatedParametersWithExtras(request.Layers, request.ExtraParameters, request.Selection);
            var effectiveSchedule = ResolveEffectivePlanSchedule(config.Type, (float)config.LearningRate, config.Schedule);
            var contract = new OptimizerContract(parameters, (int)config.Type, config.LearningRate,
                config.Beta1, config.Beta2, config.Epsilon, config.WeightDecay, effectiveSchedule, request.Optimizer,
                config.UseBf16Moments || config.MomentStorage == AiDotNet.Enums.OptimizerMomentStorage.BFloat16,
                config.MomentStorage == AiDotNet.Enums.OptimizerMomentStorage.Int8Blockwise ? config.Int8MomentBlockSize : 0,
                config.Int8MinQuantizedLength, config.Extras,
                l2, l2AfterClip && l2 > 0, groupPolicy: groupPolicy);
            // A declared break continues the committed optimizer, so its settings must be the plan's. Only an optimizer
            // that adapts its own momentum or rho may differ; a beta changed from outside is refused.
            bool adaptsItself = config.Type switch
            {
                AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGDMomentum => request.Optimizer.GetOptions().UseAdaptiveMomentum,
                AiDotNet.Tensors.Engines.Compilation.OptimizerType.AdaDelta => request.Optimizer.GetOptions()
                    is AiDotNet.Models.Options.AdaDeltaOptimizerOptions<T, Tensor<T>, Tensor<T>> { UseAdaptiveRho: true },
                _ => false,
            };
            if (_configuredPlan is not AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan<T>
                || !TryPreflightOptimizer(contract, clip, updateClip: false, adoptCoefficients: adaptsItself))
            {
                _lastFallbackException ??= new InvalidOperationException("A declared graph break requires a configured optimizer.");
                return false;
            }
            Dictionary<Tensor<T>, Tensor<T>> gradients;
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>(TrainingTapeOptions.Step);
            loss = request.ClosureObjective is { } closureObjective
                ? closureObjective()
                : request.ComputeLoss(request.Forward(request.Input), request.Target);
            gradients = tape.ComputeGradients(loss, parameters);
            using var postBackwardNoGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var trained = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Length, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
            foreach (var parameter in parameters)
                if (gradients.TryGetValue(parameter, out var gradient) && gradient is not null)
                    trained[parameter] = gradient;
            (request.OnEagerGradients ?? request.OnGradients)?.Invoke(trained);
            if (!TryPreflightOptimizer(contract, clip, updateClip: true, adoptCoefficients: adaptsItself)
                || !TryApplyGradientsThroughConfiguredPlan(trained, contract.Groups, effectiveSchedule, config.LearningRate, request.Optimizer)) return false;
            CurrentState.closureState?.RecordOutsidePlanStep(request.GraphBreakReason);
            if (CurrentState.closureState is { } closure)
            {
                t_lastClosureOutsidePlanSteps = closure.OutsidePlanSteps;
                t_lastClosureCompileCount = closure.Compiles;
                t_lastClosurePlanCount = closure.PlanCount;
                t_lastClosureIsDynamic = closure.IsDynamic;
            }
            if (AiDotNet.Tensors.Engines.Autodiff.RetainedOutputCapture<T>.IsActive
                && _configuredPlan is AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan<T> appliedPlan
                && !appliedPlan.LastStepSkippedNonFiniteGradients)
                AiDotNet.Tensors.Engines.Autodiff.RetainedOutputCapture<T>.PublishEager(tape);

            return true;
        }
        finally
        {
            if (--_stepDepth > 0) _currentState = previous;
            ExitState(ownerStates);
        }
    }


    /// <summary>
    /// Applies external gradients through the configured optimizer (with its clip and L2
    /// term), for a step no plan can replay: the optimizer's moments, step count and schedule stay in the plan, so
    /// the run continues as one optimizer that saw those gradients would. False when no configured plan can.
    /// </summary>
    private static bool TryApplyGradientsThroughConfiguredPlan(IReadOnlyDictionary<Tensor<T>, Tensor<T>> gradients,
        FusedParameterGroups? groups, AiDotNet.Tensors.Engines.Compilation.LrSchedule? schedule, double learningRate,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
    {
        if (_configuredPlan is not AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan<T> plan) return false;
        SetGroupLearningRates(plan, groups, schedule, learningRate, RateSetOverSchedule(optimizer));
        var ownSchedules = SetRateOverSchedule(plan, groups, optimizer);
        bool applied = plan.TryApplyGradients(gradients);
        if (ownSchedules is not null) SetPlanSchedules(plan, ownSchedules);
        if (!applied) return false;
        if (CurrentState.planOptimizerStep >= 0) CurrentState.planOptimizerStep++;
        return true;
    }

    /// <summary>
    /// Configures <paramref name="plan"/>'s optimizer, in parameter groups when <paramref name="groups"/> is given. Each
    /// group then reads an external schedule, which <see cref="SetGroupLearningRates"/> sets before every step.
    /// </summary>
    private static void ConfigurePlanOptimizer(ICompiledTrainingPlan<T> plan,
        AiDotNet.Tensors.Engines.Compilation.OptimizerType type, FusedParameterGroups? groups,
        AiDotNet.Tensors.Engines.Compilation.LrSchedule? schedule, double learningRate,
        double beta1, double beta2, double epsilon, double weightDecay,
        AiDotNet.Tensors.Engines.Compilation.FusedOptimizerExtras? extras)
    {
        if (groups is not null)
        {
            var schedules = groups.RateFactors
                .Select(factor => (AiDotNet.Tensors.Engines.Compilation.LrSchedule)
                    AiDotNet.Tensors.Engines.Compilation.LrSchedule.External(learningRate * factor))
                .ToArray();
            plan.ConfigureOptimizerGrouped(type, null, schedules, groups.Assignments, beta1, beta2, epsilon, weightDecay,
                groups.WeightDecays, extras);
        }
        else if (schedule is not null)
        {
            plan.ConfigureOptimizer(type, schedule, beta1, beta2, epsilon, weightDecay, extras);
        }
        else
        {
            plan.ConfigureOptimizer(type, learningRate, beta1, beta2, epsilon, weightDecay, extras);
        }
    }

    /// <summary>
    /// Gives each parameter group its rate for the plan's next update: the scheduled rate times the group's factor. The
    /// schedules are read from the plan, because a checkpoint import or a new batch shape's plan can hold other instances.
    /// </summary>
    private static void SetGroupLearningRates(ICompiledTrainingPlan<T> plan, FusedParameterGroups? groups,
        AiDotNet.Tensors.Engines.Compilation.LrSchedule? schedule, double learningRate, double? rateOverSchedule)
    {
        if (groups is null) return;
        if (plan is not AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanIntrospection<T> view)
            throw new NotSupportedException("The compiled plan does not expose its parameter groups' learning rates.");
        // The plan evaluates a schedule at the number of the update it is about to make, counted from 1. An external
        // schedule ignores the number, so the plan's step (a wait for the device under loss scaling) is not read for it.
        double rate = rateOverSchedule ?? schedule switch
        {
            null => learningRate,
            AiDotNet.Tensors.Engines.Compilation.ExternalLrSchedule external => external.LearningRate,
            _ => schedule.GetLr(view.OptimizerStep + 1),
        };
        var schedules = view.LearningRateSchedules;
        if (schedules.Count != groups.RateFactors.Length)
            throw new InvalidOperationException(
                $"The compiled plan has {schedules.Count} parameter group(s) but the model trains with {groups.RateFactors.Length}.");
        for (int group = 0; group < schedules.Count; group++)
        {
            if (schedules[group] is not AiDotNet.Tensors.Engines.Compilation.ExternalLrSchedule own)
                throw new InvalidOperationException("The compiled plan's parameter groups do not take their rates from the trainer.");
            own.LearningRate = rate * groups.RateFactors[group];
        }
    }

    private static double? RateSetOverSchedule(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer) =>
        (optimizer as AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)?.RateSetOverSchedule;

    /// <summary>
    /// Gives an ungrouped plan the rate a trainer set over its schedule, for one step. A plan evaluates a mapped schedule
    /// itself, so it stepped at the schedule's rate where the eager step used the one that was set.
    /// </summary>
    /// <returns>The plan's own schedules, to put back after the step; null when the plan already reads the right rate.</returns>
    private static AiDotNet.Tensors.Engines.Compilation.LrSchedule[]? SetRateOverSchedule(ICompiledTrainingPlan<T> plan,
        FusedParameterGroups? groups, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
    {
        if (groups is not null || RateSetOverSchedule(optimizer) is not { } rate) return null;
        if (plan is not AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan<T> concrete)
            throw new NotSupportedException("The compiled plan cannot take a learning rate set over its schedule.");
        var own = concrete.LearningRateSchedules.ToArray();
        // The optimizer keeps an external schedule at its current rate.
        if (own.All(schedule => schedule is AiDotNet.Tensors.Engines.Compilation.ExternalLrSchedule)) return null;
        SetPlanSchedules(concrete, AiDotNet.Tensors.Engines.Compilation.LrSchedule.Constant(rate));
        return own;
    }

    /// <summary>Replaces an ungrouped plan's schedule; its moments and step count stay.</summary>
    private static void SetPlanSchedules(ICompiledTrainingPlan<T> plan, params AiDotNet.Tensors.Engines.Compilation.LrSchedule[] schedules)
    {
        if (plan is not AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan<T> concrete
            || concrete.CaptureFusedOptimizerCheckpoint() is not { IsGrouped: false } state)
            throw new NotSupportedException("The compiled plan cannot change its learning-rate schedule.");
        // Rprop takes no learning rate.
        if (state.OptimizerType == AiDotNet.Tensors.Engines.Compilation.OptimizerType.Rprop) return;
        concrete.RestoreFusedOptimizerCheckpoint(state, schedules);
    }

    internal static bool? ConfiguredPlanTrainsLiveParameters(IEnumerable<Tensor<T>> liveParameters)
    {
        if (CurrentState.planOptimizerStep == -2 && _cachedParameters is { Length: > 0 } distributedCached)
        {
            var liveSet = new HashSet<Tensor<T>>(liveParameters, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
            for (int i = 0; i < distributedCached.Length; i++)
            {
                if (!liveSet.Contains(distributedCached[i])) return false;
            }
            return true;
        }
        if (CurrentState.planOptimizerStep < 0) return null;
        if (_configuredPlan is not AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanIntrospection<T> plan) return null;
        var live = new HashSet<Tensor<T>>(liveParameters, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        foreach (var parameter in plan.OptimizedParameters)
        {
            if (!live.Contains(parameter)) return false;
        }
        return true;
    }

    /// <summary>
    /// The learning-rate schedules the plan that ran the last fused step evaluates, as the plan reports them
    /// (AiDotNet.Tensors plan introspection). Null when no configured plan ran the last step or the plan does not
    /// report them.
    /// </summary>
    internal static IReadOnlyList<AiDotNet.Tensors.Engines.Compilation.LrSchedule>? ConfiguredPlanLearningRateSchedules()
    {
        if (CurrentState.planOptimizerStep < 0) return null;
        return (_configuredPlan as AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanIntrospection<T>)?.LearningRateSchedules;
    }

    /// <summary>Resets the fused-step counter on the calling thread to zero.</summary>
    public static void ResetFusedStepCount() { _fusedStepCount = 0; }

    /// <summary>
    /// AiDotNet#1395: when <see cref="TryStepWithFusedOptimizer"/> falls back via
    /// the catch path, the underlying exception is stored here so the caller
    /// (NeuralNetworkBase) can surface it in the "fused has committed but step N
    /// can't engage" InvalidOperationException. Previously the catch's exception
    /// was logged to Trace only — users debugging from a failing test never saw
    /// the actual root cause (e.g. "Parameter N non-contiguous CPU layout" from
    /// <see cref="Tensors.Engines.Compilation.CompiledTrainingPlan{T}.ConfigureOptimizer"/>,
    /// a shape mismatch from a backward kernel, a NaN guard trip). Now the
    /// caller can quote the original exception's type + message + stack so the
    /// error is self-diagnosing.
    /// </summary>
    private static System.Exception? _lastFallbackException { get => CurrentState.lastFallbackException; set => CurrentState.lastFallbackException = value; }

    /// <summary>
    /// AiDotNet#1395: read the last exception that caused
    /// <see cref="TryStepWithFusedOptimizer"/> to fall back, or <c>null</c> if
    /// the most recent fallback was due to one of the explicit return-false
    /// paths (plan switch, config drift, EnableCompilation=false, etc.) rather
    /// than a swallowed exception.
    /// </summary>
    public static System.Exception? GetLastFallbackException() => _lastFallbackException;

    // TEMP DIAGNOSTIC (AIDOTNET_FUSED_DEBUG=1): surface exactly which gate turns the
    // fused compiled path off, so "(unspecified gate)" is no longer a black box.
    private static readonly bool s_fusedDebug =
        System.Environment.GetEnvironmentVariable("AIDOTNET_FUSED_DEBUG") == "1";
    // One gate and one sink for every fused diagnostic, so there is a single place to swap in a real
    // logging abstraction later. The tag is a parameter rather than baked in because the two kinds of
    // event -- a gate turning the path off, and the path actually running -- have to stay separable in
    // a log.
    private static void FdTagged(string tag, string message)
    {
        if (s_fusedDebug) System.Console.Error.WriteLine($"[{tag}] {message}");
    }

    /// <summary>Reports the gate that turned the fused compiled path off.</summary>
    private static void Fd(string why) => FdTagged("FUSED-MISS", why);

    /// <summary>Reports a fused step that actually ran.</summary>
    private static void FdStep(string what) => FdTagged("FUSED-STEP", what);

    // Reflection-cached lookup of ICompiledTrainingPlan<T>.SetMaxGradNorm(double).
    // Populated lazily on first call per process and reused on every subsequent
    // step. Returns null when the underlying Tensors assembly pre-dates the
    // SetMaxGradNorm API addition (AiDotNet.Tensors PR #359 / first release
    // after 0.81.0), at which point we silently skip the plan-side clip and
    // rely on the eager NeuralNetworkBase.TrainWithTape clipping. This shim is
    // intentionally tolerant — it's the single API-presence check we need to
    // keep AiDotNet building against any 0.8x AiDotNet.Tensors NuGet.
    private static System.Reflection.MethodInfo? s_setMaxGradNormMethod;
    private static bool s_setMaxGradNormProbed;

    // Reflection-cached ICompiledTrainingPlan<T>.SetL2Regularization(double) (the pre-clip L2 the optimizers apply to
    // a flat gradient). Unlike the clip shim this one is NOT tolerant: a plan that cannot apply the configured L2 would
    // train a different objective, so its absence makes the fused path decline and the eager path (which applies it)
    // run instead.
    private static System.Reflection.MethodInfo? s_setL2Method;

    /// <summary>
    /// Invokes a plan method found by reflection, rethrowing whatever the method itself threw rather than the
    /// TargetInvocationException wrapper, so callers classify the real exception.
    /// </summary>
    private static void InvokePlanMethod(System.Reflection.MethodInfo? method, string name, object plan, object argument)
    {
        if (method is null)
            throw new MissingMethodException(plan.GetType().FullName, name);
        try
        {
            method.Invoke(plan, new[] { argument });
        }
        catch (System.Reflection.TargetInvocationException tie) when (tie.InnerException is not null)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(tie.InnerException).Throw();
            throw;
        }
    }
    private static bool s_setL2Probed;
    private static bool PlanSupportsL2Regularization()
    {
        if (!s_setL2Probed)
        {
            s_setL2Method = typeof(ICompiledTrainingPlan<T>).GetMethod("SetL2Regularization", new[] { typeof(double) });
            s_setL2Probed = true;
        }
        return s_setL2Method is not null;
    }

    private static void TrySetPlanMaxGradNorm(ICompiledTrainingPlan<T> plan, double maxGradNorm)
    {
        if (!s_setMaxGradNormProbed)
        {
            s_setMaxGradNormMethod = typeof(ICompiledTrainingPlan<T>).GetMethod(
                "SetMaxGradNorm", new[] { typeof(double) });
            s_setMaxGradNormProbed = true;
        }
        if (s_setMaxGradNormMethod is null) return; // older Tensors NuGet — eager path clips.
        s_setMaxGradNormMethod.Invoke(plan, new object[] { maxGradNorm });
    }

    /// <summary>
    /// Executes a single compiled training step.
    /// First call traces and compiles; subsequent calls replay the compiled plan.
    /// Falls back to eager execution if compilation fails.
    /// </summary>
    public static T Step(
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T> input,
        Tensor<T> target,
        T learningRate,
        Func<Tensor<T>, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss,
        object? owner = null)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        // A replay updates weights on the device without advancing their versions; derived caches must rebuild.
        AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.NoteLayersMutated(layers);
        object ownerKey = owner ?? (layers.Count > 0 ? layers[0] : new object());
        if (!TryEnterState(ownerKey, LayerSetKey(ownerKey, layers, null), out var ownerStates, out var state))
        {
            // Another thread is training this model right now; its compiled plan is not ours to touch.
            return TapeTrainingStep<T>.Step(layers, input, target, learningRate, forward, computeLoss);
        }

        var previous = _currentState;
        _stepDepth++;
        try
        {
            _currentState = state;
            return StepCore(layers, input, target, learningRate, forward, computeLoss, owner);
        }
        finally
        {
            // A step nested inside another model's forward must hand the outer step its own state back; the
            // outermost step leaves its state current for GetLastFallbackException / GetFusedStepCount.
            if (--_stepDepth > 0) _currentState = previous;
            ExitState(ownerStates);
        }
    }

    private static T StepCore(
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T> input,
        Tensor<T> target,
        T learningRate,
        Func<Tensor<T>, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss,
        object? owner = null)
    {
        if (!TensorCodecOptions.Current.EnableCompilation)
            return TapeTrainingStep<T>.Step(layers, input, target, learningRate, forward, computeLoss);

        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;

        if (owner is NeuralNetworks.NeuralNetworkBase<T> { DistributedCoordinator: { } distCoord } distNet)
        {
            return StepDistributedCompiledSgd(
                distNet, distCoord, layers, input, target, learningRate, forward, computeLoss, numOps, engine);
        }

        if (PlainStepWasRefused(layers, input, target))
            return TapeTrainingStep<T>.Step(layers, input, target, learningRate, forward, computeLoss);

        RefusedTraceUndo<T>? undo = null;
        try
        {
            // AiDotNet#1406: drop the cached compiled plan + parameter array
            // when the caller has switched to a different layer set. Without
            // this the next non-matching model on the same thread would
            // replay the previous model's plan against its own (uninvolved)
            // tensors — the plan was compiled with the FIRST model's leaf
            // refs and the optimizer step would update those tensors, not
            // the caller's.
            InvalidateIfLayerSetChanged(layers);   // caches cleared; cache field rebound below
            InvalidateIfSelectionChanged(null);
            var cache = _cache ??= new CompiledModelCache<T>();

            // Force layer initialization before collecting parameters.
            // DenseLayer.EnsureInitialized() replaces _weights with a new tensor on
            // first Forward — collecting before that captures stale placeholder tensors.
            // It is no training step: it draws nothing and leaves the running buffers alone.
            if (_cachedParameters is null)
            {
                using var noDraws = CompiledStepRandom<T>.SuppressDraws();
                FusedTrainingSession<T>.WithoutAdvancingStepState(layers, Array.Empty<Tensor<T>>(), () => forward(input));
            }

            // Use the dedup-aware collector here too so the cached array is
            // safe to reuse if a subsequent caller routes through
            // TryStepWithFusedOptimizer. Shared/tied weights would otherwise
            // appear twice in the array — wrong for both eager-SGD here AND
            // wrong for the fused kernel's m/v buffers downstream.
            bool firstCollectThisLifecycle = _cachedParameters is null;
            var parameters = _cachedParameters ??= CollectDeduplicatedParameters(layers);
            if (firstCollectThisLifecycle)
            {
                RememberLayerSet(layers);
                RememberSelection(null);
            }

            // Zero gradients before forward pass
            foreach (var layer in layers)
                layer.ZeroGrad();

            // Compile key must include BOTH input AND target shapes — the
            // traced lambda captures target via computeLoss. A plan compiled
            // for input=[B,D], target=[B,C] would otherwise silently replay
            // the wrong op graph if the next call arrives with the same
            // input shape but a different target shape (e.g., a regression
            // output scalar vs. a classification class-index). Build a
            // composite synthetic key (input + separator + target) matching
            // the TryStepWithFusedOptimizer convention so distinct
            // {input, target} pairs hit distinct cache entries.
            var inputShape = input._shape;
            var targetShape = target._shape;
            var compositeKey = GetOrBuildCompositeShapeKey(inputShape, targetShape, shapeChanged: false);

            if (!s_tracedShapes.GetOrCreateValue(cache).Contains(string.Join(",", compositeKey)))
                undo = new RefusedTraceUndo<T>(layers, null, parameters);

            bool compiledNow = false;
            ICompiledTrainingPlan<T> plan;
            using (var stepRandom = CompiledStepRandom<T>.BeginRecording())
            {
                plan = cache.GetOrCompileTraining(
                    compositeKey,
                    () =>
                    {
                        compiledNow = true;
                        // Tensors 0.50.1 changed GetOrCompileTraining to take a
                        // Func<Tensor<T>> — the trace lambda must return the
                        // scalar output (loss) so the compile-graph has a single
                        // terminal node to differentiate from.
                        return TraceStepObjective(() => computeLoss(forward(input), target));
                    },
                    parameters);
                if (compiledNow)
                    CompiledStepRandom<T>.Attach(plan, stepRandom);
            }
            if (!compiledNow)
                CompiledStepRandom<T>.RedrawFor(plan);

            // Execute compiled forward + backward
            var lossOutput = plan.Step();
            if (undo is not null) s_tracedShapes.GetOrCreateValue(cache).Add(string.Join(",", compositeKey));

            // In-place SGD: param -= lr * grad (zero allocation)
            UpdateParametersSGD(parameters, plan.Gradients, learningRate, numOps);

            return lossOutput.Length > 0 ? lossOutput[0] : numOps.Zero;
        }
        catch (Exception failure)
        {
            // Fall back to eager for this step. The next step compiles again, unless the trace was refused for a host read.
            RememberPlainStepRefusal(failure, input, target);
            var draws = undo?.Undo();
            undo?.Dispose();
            using var replay = draws is null ? null : CompiledStepRandom<T>.ReplayDraws(draws);
            return TapeTrainingStep<T>.Step(layers, input, target, learningRate, forward, computeLoss);
        }
        finally
        {
            undo?.Dispose();
        }
    }

    // The shapes each cache has a plan for: a step of another shape traces, and a refused trace is undone.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<CompiledModelCache<T>, HashSet<string>> s_tracedShapes = new();

    /// <summary>
    /// Invalidates the compiled plan cache. Call when model structure changes.
    /// </summary>
    /// <summary>
    /// AiDotNet#1406: invalidates the per-thread compiled-plan cache when the
    /// supplied trainable-layer set is not the same one that produced the
    /// currently-cached parameters (compared element-wise by reference
    /// identity). Returns <c>true</c> if an invalidation occurred. Cheap on
    /// the steady state (single ref-compare per layer when the set matches);
    /// only allocates on a model switch.
    /// </summary>
    private static bool InvalidateIfLayerSetChanged<TLayer>(IReadOnlyList<TLayer> layers) where TLayer : class
    {
        var cached = _cachedLayerSetIdentities;
        if (cached is null) return false;

        if (cached.Length != layers.Count)
        {
            Invalidate();
            return true;
        }
        for (int i = 0; i < cached.Length; i++)
        {
            if (!ReferenceEquals(cached[i], layers[i]))
            {
                Invalidate();
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Invalidates the thread-local compiled training state only when it belongs
    /// to the supplied layer set. Used during model disposal so releasing an
    /// older model cannot erase a different live model's fused optimizer plan.
    /// </summary>
    internal static void InvalidateIfOwnedBy<TLayer>(IReadOnlyList<TLayer> layers) where TLayer : class
    {
        var cached = _cachedLayerSetIdentities;
        if (cached is null || cached.Length != layers.Count) return;

        for (int i = 0; i < cached.Length; i++)
        {
            if (!ReferenceEquals(cached[i], layers[i])) return;
        }

        Invalidate();
    }

    /// <summary>
    /// Captures the current trainable-layer set's reference identities so a
    /// subsequent call can detect a model switch. Called immediately after
    /// the cache is populated for the first time in a given lifecycle.
    /// </summary>
    private static bool HasLayerSetChanged<TLayer>(IReadOnlyList<TLayer> layers) where TLayer : class
    {
        var cached = _cachedLayerSetIdentities;
        if (cached is null) return false;
        if (cached.Length != layers.Count) return true;
        for (int i = 0; i < cached.Length; i++)
        {
            if (!ReferenceEquals(cached[i], layers[i])) return true;
        }
        return false;
    }

    private static void RememberLayerSet<TLayer>(IReadOnlyList<TLayer> layers) where TLayer : class
    {
        var ids = new object?[layers.Count];
        bool hasUnversioned = false;
        List<UncertaintyQuantification.Layers.BayesianDenseLayer<T>>? bayesian = null;
        HashSet<ILayer<T>>? visited = null;
        for (int i = 0; i < layers.Count; i++)
        {
            var item = layers[i];
            ids[i] = item;
            if (item is ILayer<T> layerObj)
            {
                visited ??= new HashSet<ILayer<T>>(TensorReferenceComparer<ILayer<T>>.Instance);
                ScanLayerMetadataRecursive(layerObj, visited, ref hasUnversioned, ref bayesian);
            }
            else if (item is not null)
            {
                hasUnversioned = true;
            }
        }
        _cachedLayerSetIdentities = ids;
        CurrentState.cachedParameterSurfaceEpoch = AiDotNet.NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;
        CurrentState.cachedHasUnversionedLayer = hasUnversioned;
        CurrentState.cachedBayesianLayers = bayesian is { Count: > 0 }
            ? bayesian.ToArray()
            : System.Array.Empty<UncertaintyQuantification.Layers.BayesianDenseLayer<T>>();
    }

    private static void ScanLayerMetadataRecursive(
        ILayer<T> layer,
        HashSet<ILayer<T>> visited,
        ref bool hasUnversioned,
        ref List<UncertaintyQuantification.Layers.BayesianDenseLayer<T>>? bayesian)
    {
        if (!visited.Add(layer)) return;
        if (layer is ITrainableLayer<T> && layer is not AiDotNet.NeuralNetworks.Layers.LayerBase<T>)
            hasUnversioned = true;
        if (layer is UncertaintyQuantification.Layers.BayesianDenseLayer<T> b)
            (bayesian ??= new List<UncertaintyQuantification.Layers.BayesianDenseLayer<T>>()).Add(b);
        var subs = layer.GetSubLayers();
        for (int i = 0; i < subs.Count; i++)
            ScanLayerMetadataRecursive(subs[i], visited, ref hasUnversioned, ref bayesian);
    }

    /// <summary>
    /// Invalidates when a cached compiled plan was built for a different explicit
    /// parameter subset. The comparison is ordered reference identity, matching the
    /// parameter order captured by the optimizer plan.
    /// </summary>
    private static bool SelectionChanged(IReadOnlyCollection<Tensor<T>>? selection)
    {
        if (_cachedParameters is null) return false;
        bool usesExplicitSelection = selection is not null;
        if (_cachedUsesExplicitSelection != usesExplicitSelection) return true;
        if (!usesExplicitSelection) return false;
        var cached = _cachedSelectionIdentities;
        if (cached is null || cached.Length != selection!.Count) return true;
        return !cached.Zip(selection!, (left, right) => ReferenceEquals(left, right)).All(equal => equal);
    }

    private static bool InvalidateIfSelectionChanged(IReadOnlyCollection<Tensor<T>>? selection)
    {
        if (!SelectionChanged(selection)) return false;
        Invalidate();
        return true;
    }

    private static void RememberSelection(IReadOnlyCollection<Tensor<T>>? selection)
    {
        _cachedUsesExplicitSelection = selection is not null;
        _cachedSelectionIdentities = selection?.ToArray();
    }

    /// <summary>
    /// Points the persistent input/target at the pair for this batch shape, creating it on first sight, and marks the
    /// configured plan as the one the next configure step continues the optimizer from. Past
    /// <see cref="MaxBatchShapesPerLifecycle"/> shapes the plan cache is retired (after that continuation) so
    /// variable-shape training does not accumulate compiled plans without bound.
    /// </summary>
    private static void SwitchPersistentShape(int[] inputShape, int[] targetShape)
    {
        _shapeSwitchFrom = _configuredPlan;
        var shapes = _persistentByShape ??= new List<(Tensor<T>, Tensor<T>)>();
        foreach (var (pairInput, pairTarget) in shapes)
        {
            if (ShapesEqual(pairInput._shape, inputShape) && ShapesEqual(pairTarget._shape, targetShape))
            {
                _persistentInput = pairInput;
                _persistentTarget = pairTarget;
                return;
            }
        }
        if (shapes.Count >= MaxCompiledBatchShapes)
        {
            _retiringCache?.Invalidate();
            _retiringCache = _cache;
            _cache = null;
            shapes.Clear();
        }
        _persistentInput = new Tensor<T>(inputShape);
        _persistentTarget = new Tensor<T>(targetShape);
        shapes.Add((_persistentInput, _persistentTarget));
    }

    /// <summary>How many batch shapes keep their plans; one more retires them all.</summary>
    internal static int MaxCompiledBatchShapes
        => AiDotNet.Configuration.CompilationRuntimeSettings.MultiBucketShapeRoutingEnabled
            ? System.Math.Max(
                MaxBatchShapesPerLifecycle,
                AiDotNet.Configuration.CompilationRuntimeSettings.Current.SequenceLengthBuckets.Length
                + AiDotNet.Configuration.CompilationRuntimeSettings.Current.BatchSizeBuckets.Length)
            : MaxBatchShapesPerLifecycle;

    /// <summary>
    /// Makes the next fused step collect the layers' parameters afresh instead of reusing the cached list. The cached
    /// list is reused while the parameter-surface epoch is unchanged, but many layers still rebind a parameter field
    /// without advancing it (legacy UpdateParameters/UpdateParametersGpu/SetParameterTensors paths), and a plan that
    /// kept the old tensor would go on training it. The session calls this before each persistence check, so such a
    /// rebind is picked up (and rebound in place) within one check interval.
    /// </summary>
    internal static void RequireFreshParameterCollection() => CurrentState.cachedParameterSurfaceEpoch = -1;

    public static void Invalidate()
    {
        // The data-parallel engagement belongs to the dropped lifecycle's plan: detach its exchange and forget it, so
        // the next DDP step agrees on engagement again and configures a fresh plan instead of continuing the old one.
        // (A new batch shape does not come through here; it carries the engagement forward to the new plan.)
        // Forgotten first and detached BEFORE the cache is invalidated: invalidating the cache disposes its plans, and
        // detaching from a disposed plan threw ObjectDisposedException, which left the engagement in place so every
        // later Invalidate on the thread threw again. A plan already disposed elsewhere has no exchange left to detach.
        var engagedUpdate = CurrentState.distributedCompiledUpdate as DistributedCompiledUpdate;
        CurrentState.distributedCompiledUpdate = null;
        if (engagedUpdate?.Plan is CompiledTrainingPlan<T> engagedPlan)
        {
            try { engagedPlan.SetGradientExchange(null); }
            catch (ObjectDisposedException) { }
        }

        // Without its plans the cache traces every shape again, and a refused trace must be undone again.
        if (_cache is { } traced)
        {
            s_tracedShapes.Remove(traced);
            s_refusedShapes.Remove(traced);
        }
        _cache?.Invalidate();
        _cachedParameters = null;
        _cachedLayerSetIdentities = null;
        _cachedSelectionIdentities = null;
        _cachedUsesExplicitSelection = false;
        CurrentState.cachedParameterSurfaceEpoch = -1;
        CurrentState.cachedHasUnversionedLayer = false;
        CurrentState.cachedHasExtras = false;
        CurrentState.cachedBayesianLayers = null;
        CurrentState.publishedGradMap = null;
        CurrentState.lastPublishedParams = null;
        CurrentState.lastPublishedGrads = null;
        _configuredPlan = null;
        CurrentState.mixedPrecisionSignature = null;
        CurrentState.lossScaledPlan = null;
        _configuredOptimizerConfig = null;
        CurrentState.optimizerContract = null;
        _configuredL2 = 0.0;
        _configuredL2AfterClip = false;
        // AiDotNet#1331: drop the persistent input/target tensors so the next
        // call traces a fresh plan with new captured leaves. Forgetting this
        // would re-use the old tensors with whatever shape they had — a
        // shape-changed call would then hit ValidateShapesMatch in SetInputs
        // and throw, masking what is really a model-structure change.
        _persistentInput = null;
        _persistentTarget = null;
        _persistentByShape = null;
        CurrentState.cachedCompositeShapeKey = null;
        CurrentState.distributedGradMap = null;
        CurrentState.distributedReplayDisagreementReason = null;
        CurrentState.distributedReplayEvaluated = false;
        _shapeSwitchFrom = null;
        _retiringCache?.Invalidate();
        _retiringCache = null;
        CurrentState.closureState?.Clear(keepAlive: null);
        CurrentState.closureState = null;
        // Reset the fused-engagement counter — from this point on, any
        // assertion about "fused ran at least N times" should reflect the
        // new lifecycle.
        _fusedStepCount = 0;
        CurrentState.workspaceRetired = false;
        // AiDotNet#1469 review: a fresh lifecycle must be able to re-enable fused execution. The
        // unavailable-type latch records capability gaps seen during the PREVIOUS lifecycle; clear
        // it here so a re-traced plan (e.g. the same model with new layers) retries the fused path
        // instead of inheriting a stale "disabled" verdict.
        _fusedUnavailableTypes?.Clear();
    }

    /// <summary>
    /// Compiled training step with <b>fused optimizer</b> — forward + backward +
    /// parameter update all run in one compiled kernel. No materialized gradient
    /// tensors between backward and the optimizer step. SIMD-accelerated update
    /// via <see cref="FusedOptimizer"/> (float-only).
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is faster than <see cref="Step"/> even for SGD because the parameter
    /// update happens inside the compiled plan's replay kernel — zero allocation,
    /// zero dispatch between backward and update, tight SIMD inner loop.
    /// </para>
    /// <para>
    /// <b>Constraints:</b>
    /// <list type="bullet">
    /// <item>Only <c>T = float</c> is supported (Tensors-side limitation — the
    /// fused optimizer kernels operate on <c>float*</c> directly).</item>
    /// <item>Only SGD, Adam, and AdamW are supported by
    /// <see cref="CompiledTrainingPlan{T}.ConfigureOptimizer"/>. Other optimizer
    /// types must use the plain <see cref="Step"/> method or the eager tape path.</item>
    /// <item>Hyperparameters (LR, betas, eps, weight decay) are <b>baked at the
    /// first configure call per compile</b>. Re-calling with different LR would
    /// reset the Adam momentum buffers — so callers that use learning-rate
    /// schedulers or adaptive rates should use <see cref="Step"/> instead.</item>
    /// </list>
    /// </para>
    /// <para>
    /// The method returns <c>false</c> on compilation failure OR when the fused
    /// path isn't applicable, letting the caller fall through to the eager path.
    /// The out <paramref name="lossValue"/> is meaningful only when the return
    /// is <c>true</c>.
    /// </para>
    /// </remarks>
    /// <returns><c>true</c> when the fused compiled step ran successfully.</returns>
    /// <summary>
    /// Hands the compiled plan's gradients to <paramref name="onGradients"/>, keyed by the
    /// parameter tensor each one belongs to.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Pairing is POSITIONAL, exactly as <c>UpdateParametersSGD</c> pairs them: the plan is compiled
    /// against <paramref name="parameters"/> and allocates one gradient buffer per traced tensor in
    /// that order. A length disagreement therefore means the plan was compiled against a different
    /// parameter set than the one supplied, so nothing is published rather than publishing a
    /// mis-keyed map -- gradients attributed to the wrong parameters would be far worse than the
    /// absent ones this replaces.
    /// </para>
    /// <para>
    /// Buffers are handed over by reference, not copied. They are pre-allocated per plan and
    /// overwritten on the next step, so a consumer that needs them beyond this step copies them --
    /// which is what the scatter on the model side does.
    /// </para>
    /// </remarks>
    private static void PublishFusedGradients(
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients,
        Tensor<T>[] parameters,
        ICompiledTrainingPlan<T> plan)
    {
        if (onGradients is null) return;

        var gradients = plan.Gradients;
        if (gradients is null || parameters is null) return;
        if (gradients.Length != parameters.Length)
        {
            Fd($"gradient publish skipped: {parameters.Length} parameters vs {gradients.Length} gradients");
            return;
        }

        var map = CurrentState.publishedGradMap;
        bool mapValid = map is not null
            && ReferenceEquals(CurrentState.lastPublishedParams, parameters)
            && ReferenceEquals(CurrentState.lastPublishedGrads, gradients);
        if (mapValid && map is not null)
        {
            for (int i = 0; i < parameters.Length; i++)
            {
                var p = parameters[i];
                var g = gradients[i];
                if (p is null || g is null) continue;
                if (!map.TryGetValue(p, out var existing) || !ReferenceEquals(existing, g))
                {
                    mapValid = false;
                    break;
                }
            }
        }

        if (!mapValid || map is null)
        {
            map ??= new Dictionary<Tensor<T>, Tensor<T>>(parameters.Length, AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
            map.Clear();
            for (int i = 0; i < parameters.Length; i++)
            {
                var p = parameters[i];
                var g = gradients[i];
                if (p is null || g is null) continue;
                map[p] = g;
            }
            CurrentState.publishedGradMap = map;
            CurrentState.lastPublishedParams = parameters;
            CurrentState.lastPublishedGrads = gradients;
        }

        if (map.Count > 0) onGradients(map);
    }

    internal static bool TryStepWithFusedOptimizer(
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T> input,
        Tensor<T> target,
        Func<Tensor<T>, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss,
        AiDotNet.Tensors.Engines.Compilation.OptimizerType optimizerType,
        double learningRate,
        double beta1,
        double beta2,
        double epsilon,
        double weightDecay,
        out T lossValue,
        double maxGradNorm = 0.0,
        AiDotNet.Tensors.Engines.Compilation.LrSchedule? lrSchedule = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? eagerOptimizer = null,
        bool useBf16Moments = false,
        IReadOnlyList<Tensor<T>>? extraTensors = null,
        // > 0: 8-bit block-wise Adam/AdamW moments with this block size (bitsandbytes' Adam8bit / AdamW8bit).
        int int8MomentBlockSize = 0,
        int int8MinQuantizedLength = AiDotNet.Enums.OptimizerMomentDefaults.MinQuantizedLength,
        // Optimizer-specific coefficients for the kernels that do not read them from the
        // beta/epsilon slots: LARS (momentum, trust coefficient), FTRL (L1, L2, lr power),
        // ASGD and Rprop. Null for every other kernel — see FusedOptimizerConfig.Extras for
        // why this is not defaulted to a fresh instance.
        AiDotNet.Tensors.Engines.Compilation.FusedOptimizerExtras? fusedExtras = null,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients = null,
        // The subset of layer/extra tensors the model's published recipe actually optimizes
        // (see NeuralNetworkBase.SelectTrainableParametersForTraining). Null = optimize
        // everything, which is what all but the partial-freeze models want.
        IReadOnlyCollection<Tensor<T>>? trainableSelection = null,
        // The model the step trains. Its compiled plan and optimizer moments are kept per owner, not per
        // thread; null uses the first layer, which belongs to exactly one model.
        object? owner = null,
        // L2 regularization strength added to each parameter gradient (the optimizer's configured
        // L2Regularization; 0 = none), before the clip unless l2AfterClip. Declines when the linked plan cannot.
        double l2Regularization = 0.0,
        // When set, a compiled step hands back its loss TENSOR here instead of reading the scalar (lossValue is then
        // zero). Reading the scalar waits for the device to finish the step; a caller that may never look at the
        // loss lets the host prepare the next step while the device runs this one.
        System.Runtime.CompilerServices.StrongBox<Tensor<T>?>? deferredLoss = null,
        // The slot that keeps this step's plan, moments and step counter, when the layer set does not identify it:
        // one model's objectives train different parameters with different optimizers over the same layers, and
        // each needs its own (see FusedTrainingSession's state key). Null keys the slot by the layer set.
        object? stateKey = null,
        // Add the L2 term after the gradient clip (PyTorch's order) instead of before it.
        bool l2AfterClip = false,
        bool verifyDistributedReplay = false,
        double? distributedEagerReplayLoss = null,
        double distributedReplayTolerance = 0.0,
        Func<Tensor<T>>? closureObjective = null,
        FusedMixedPrecision? mixedPrecision = null,
        // Re-collects the trainable layers after the lazy-initialization forward; see
        // FusedTrainingStepRequest.LayersAfterLazyInitialization. Null = layers is final.
        Func<IReadOnlyList<ITrainableLayer<T>>>? layersAfterLazyInitialization = null,
        // The parameters' own learning rates and weight decays; null when all of them train alike.
        FusedParameterGroupPolicy<T>? groupPolicy = null)
    {
        // A replay updates weights on the device without advancing their versions; derived caches must rebuild.
        AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.NoteLayersMutated(layers, extraTensors);
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        // A model whose whole training surface is raw extra tensors passes no layers; its first extra tensor then
        // identifies it, so its plan and moments still persist across steps.
        object ownerKey = owner
            ?? (layers.Count > 0 ? layers[0] : extraTensors is { Count: > 0 } ? extraTensors[0] : new object());
        if (!TryEnterState(ownerKey, stateKey ?? LayerSetKey(ownerKey, layers, extraTensors), out var ownerStates, out var state))
        {
            // Another thread is training this model right now; its compiled plan is not ours to touch, so this call
            // takes the caller's eager path.
            lossValue = MathHelper.GetNumericOperations<T>().Zero;
            return false;
        }

        var previous = _currentState;
        _stepDepth++;
        try
        {
            _currentState = state;
            return TryStepWithFusedOptimizerCore(
                layers: layers,
                input: input,
                target: target,
                forward: forward,
                computeLoss: computeLoss,
                optimizerType: optimizerType,
                learningRate: learningRate,
                beta1: beta1,
                beta2: beta2,
                epsilon: epsilon,
                weightDecay: weightDecay,
                lossValue: out lossValue,
                maxGradNorm: maxGradNorm,
                lrSchedule: lrSchedule,
                eagerOptimizer: eagerOptimizer,
                useBf16Moments: useBf16Moments,
                extraTensors: extraTensors,
                int8MomentBlockSize: int8MomentBlockSize,
                int8MinQuantizedLength: int8MinQuantizedLength,
                fusedExtras: fusedExtras,
                onGradients: onGradients,
                trainableSelection: trainableSelection,
                l2Regularization: l2Regularization,
                deferredLoss: deferredLoss,
                l2AfterClip: l2AfterClip,
                owner: owner,
                verifyDistributedReplay: verifyDistributedReplay,
                distributedEagerReplayLoss: distributedEagerReplayLoss,
                distributedReplayTolerance: distributedReplayTolerance,
                closureObjective: closureObjective,
                mixedPrecision: mixedPrecision,
                layersAfterLazyInitialization: layersAfterLazyInitialization,
                groupPolicy: groupPolicy);
        }
        finally
        {
            if (--_stepDepth > 0) _currentState = previous;
            ExitState(ownerStates);
        }
    }

    /// <summary>
    /// Mixed precision on the plan about to step (see <see cref="FusedMixedPrecision"/>): the configuration is fixed when
    /// the first plan is configured, a later change is refused (the eager path would restart the plan's moments), and a
    /// plan that takes over from another (a new batch shape) continues its scaler state. The matmul precision itself is
    /// the caller's autocast scope around the step.
    /// </summary>
    private static bool TryConfigureMixedPrecision(ICompiledTrainingPlan<T> plan, FusedMixedPrecision? mixedPrecision)
    {
        string signature = mixedPrecision?.Signature ?? "";
        CurrentState.mixedPrecisionSignature ??= signature;
        if (!string.Equals(CurrentState.mixedPrecisionSignature, signature, StringComparison.Ordinal))
        {
            Fd("mixed-precision configuration changed after the plan was configured");
            _lastFallbackException = new InvalidOperationException(
                "Mixed precision was turned on, off or reconfigured after fused training had committed; the compiled "
                + "plan's optimizer moments cannot move to the eager optimizer. Configure mixed precision before the "
                + "first Train call.");
            return false;
        }
        var scaling = mixedPrecision?.LossScaling;
        if (ReferenceEquals(CurrentState.lossScaledPlan, plan))
        {
            // A checkpoint restore, a Reset or an eager step replaced the host scaler's state: the plan continues from it
            // and becomes the state's source again.
            if (scaling is not null && mixedPrecision!.HostScaler?.TakeHostStateChange() == true
                && plan is ICompiledTrainingPlanLossScaling restored)
            {
                restored.ConfigureLossScaling(scaling, mixedPrecision.HostState());
                mixedPrecision.AttachHostScaler(restored);
            }
            return true;
        }
        if (scaling is null)
        {
            CurrentState.lossScaledPlan = plan;
            return true;
        }
        if (typeof(T) != typeof(float) || plan is not ICompiledTrainingPlanLossScaling scaled)
        {
            Fd("loss scaling requested but the linked plan cannot scale its loss");
            return false;
        }
        LossScaleState? start = CurrentState.lossScaledPlan is ICompiledTrainingPlanLossScaling previous
            ? previous.ReadLossScaleState()
            : mixedPrecision!.HostState();
        try
        {
            scaled.ConfigureLossScaling(scaling, start);
        }
        catch (InvalidOperationException ex)
        {
            Fd("loss scaling refused: " + ex.Message);
            _lastFallbackException = ex;
            return false;
        }
        CurrentState.lossScaledPlan = plan;
        mixedPrecision!.HostScaler?.TakeHostStateChange();
        mixedPrecision.AttachHostScaler(scaled);
        return true;
    }

    /// <summary>
    /// Picks the compiled plan a closure objective's step runs on. The first step compiles from its own trace (that
    /// trace holds this step's data). Later steps probe the closure without executing it: a signature matching a
    /// cached plan copies this step's leaf data into that plan, which then replays; anything else (a new signature, a
    /// host read, uncomparable captured state, or an objective the dynamic rule gave up caching) compiles a plan from
    /// a real trace of this step, which continues the configured plan's optimizer. No path replays another step's
    /// data, and once a plan has trained none restarts the optimizer's moments on the eager tape.
    /// </summary>
    /// <returns>False only on the first step, when the objective cannot be signed: it then trains on the eager tape
    /// from the start.</returns>
    private static bool TrySelectClosurePlan(
        Func<Tensor<T>> objective,
        Tensor<T>[] parameters,
        out ICompiledTrainingPlan<T>? plan,
        out bool compiledThisCall,
        out ClosureObjectiveState<T>.Entry? rebound)
    {
        var closure = CurrentState.closureState ??= new ClosureObjectiveState<T>();
        plan = null;
        compiledThisCall = false;
        rebound = null;
        // Every plan after the first continues the configured one's optimizer; without that a signature change could
        // only restart the moments.
        if (!PlanSupportsContinueOptimizer())
        {
            Fd("closure objective needs ICompiledTrainingPlan.ContinueOptimizerFrom, which the linked Tensors build lacks");
            _lastFallbackException = new InvalidOperationException("The linked training plan has no optimizer-continuation replay contract.");
            return false;
        }
        if (closure.UnsignableReason is { } unsignable)
        {
            Fd("closure objective is unsignable: " + unsignable);
            _lastFallbackException = new InvalidOperationException("Closure objective replay contract is missing: " + unsignable);
            return false;
        }

        var configured = _configuredPlan;
        ClosureObjectiveState<T>.Entry? entry = null;
        // The probe runs the closure for real on the host side, so its random draws are this step's draws. A retrace
        // of the same step must reuse them, or the step consumes the model's generator twice.
        CompiledStepRandom<T>.CaptureScope? probeDraws = null;
        if (configured is null && closure.PlanCount == 0)
        {
            var first = CompileClosurePlan(objective, parameters, out var firstGuard, out var firstLeaves, out var firstShapes, out _, out var firstReason);
            if (firstGuard is null)
            {
                first.Dispose();
                string why = firstReason ?? "the objective could not be signed";
                _lastFallbackException = new InvalidOperationException("Closure objective replay contract is missing: " + why);
                closure.MarkUnsignable(why);
                ReportClosureFallback(closure, ClosureFallbackReason.Unsignable, why);
                return false;
            }
            entry = new ClosureObjectiveState<T>.Entry(first, firstGuard, firstLeaves, firstShapes);
            closure.Add(entry, keepAlive: null);
            closure.RecordStep(failed: false, reason: null);
            compiledThisCall = true;
        }
        else
        {
            if (!closure.IsDynamic)
            {
                ClosureGuardResult probe;
                ObjectiveSignature? signature;
                object[] leaves;
                string? reason;
                CompiledOpShapeCache? primaryShapes = null;
                var cachedEntries = closure.Entries;
                for (int i = 0; i < cachedEntries.Count; i++)
                {
                    if (cachedEntries[i].Shapes is { } candidateShapes)
                    {
                        primaryShapes = candidateShapes;
                        break;
                    }
                }

                using (probeDraws = CompiledStepRandom<T>.CaptureDraws())
                    probe = primaryShapes is null
                        ? closure.Probe(objective, parameters, out signature, out leaves, out reason)
                        : ClosureObjectiveGuard<T>.Probe(objective, parameters, out signature, out leaves, out reason, primaryShapes);
                if (probe == ClosureGuardResult.Aborted
                    && reason is not null
                    && reason.IndexOf("(no matching trace-time shape)", StringComparison.Ordinal) >= 0)
                {
                    for (int i = 0; i < cachedEntries.Count; i++)
                    {
                        if (cachedEntries[i].Shapes is not { } alternateShapes
                            || ReferenceEquals(alternateShapes, primaryShapes))
                        {
                            continue;
                        }

                        using (probeDraws is null ? null : CompiledStepRandom<T>.ReplayDraws(probeDraws))
                            probe = ClosureObjectiveGuard<T>.Probe(objective, parameters, out signature, out leaves, out reason, alternateShapes);
                        if (probe == ClosureGuardResult.Matched
                            || reason is null
                            || reason.IndexOf("(no matching trace-time shape)", StringComparison.Ordinal) < 0)
                        {
                            break;
                        }
                    }
                }

                bool shapeCacheMiss = probe == ClosureGuardResult.Aborted
                    && reason is not null
                    && reason.IndexOf("(no matching trace-time shape)", StringComparison.Ordinal) >= 0;
                if (probe == ClosureGuardResult.Matched && signature is not null)
                {
                    entry = closure.Find(signature);
                    if (entry is null)
                        reason = "no cached plan for this signature (" + signature.NodeCount + " ops)";
                    else if (entry.TryRebind(leaves, out reason))
                    {
                        // The plan's leaves now hold this step's data; they get their own back after the step.
                        rebound = entry;
                    }
                    else
                    {
                        closure.Remove(entry, keepAlive: configured);
                        entry = null;
                    }
                }
                else if (shapeCacheMiss)
                {
                    // New tensor geometry for a cached-shape op (e.g. PadNd / STFT on a different utterance length):
                    // treat as a plan cache miss so a plan for this shape is compiled below.
                    entry = null;
                }
                else if (probe == ClosureGuardResult.Unsignable)
                {
                    // Nothing can tell whether a cached plan still fits, so none replays. A plan traced from this
                    // step holds this step's data and continues the optimizer: compiled below, used once.
                    ReportClosureFallback(closure, ClosureFallbackReason.Unsignable, reason);
                    entry = null;
                }
                else
                {
                    ReportClosureFallback(closure, ClosureFallbackReason.Aborted, reason);
                    // A missing replay contract is an error, never authorization to run eager gradients.
                    _lastFallbackException = new InvalidOperationException(
                        "Closure objective replay failed (" + probe + "): " + reason);
                    return false;
                }

                closure.RecordStep(failed: entry is null, reason: reason);
                if (entry is null) Fd("closure objective plan cache miss, compiling this step: " + reason);
                if (closure.IsDynamic)
                    ReportClosureFallback(closure, ClosureFallbackReason.Dynamic,
                        "its structure changed on more than " + ClosureObjectiveState<T>.MaxEarlyFailures + " of its first "
                        + ClosureObjectiveState<T>.ObservationSteps + " steps (last: " + reason + "); each step now compiles "
                        + "from its own trace, which can be slower than the eager tape");
            }

            if (entry is null)
            {
                ICompiledTrainingPlan<T> traced;
                ClosureObjectiveGuard<T>? tracedGuard;
                object[]? tracedLeaves;
                CompiledOpShapeCache? tracedShapes;
                bool trainsItsOwnStep;
                string? tracedReason;
                try
                {
                    using (probeDraws is null ? null : CompiledStepRandom<T>.ReplayDraws(probeDraws))
                        traced = CompileClosurePlan(objective, parameters, out tracedGuard, out tracedLeaves, out tracedShapes, out trainsItsOwnStep, out tracedReason);
                }
                catch (Exception ex) when (configured is not null)
                {
                    // Only this step's trace failed. The configured plan holds the optimizer's moments and has not run,
                    // so it stays: the caller's general failure path would drop it, and the moments with it.
                    Fd($"closure objective could not be compiled for this step: {ex.GetType().Name}: {ex.Message}");
                    _lastFallbackException = ex;
                    return false;
                }
                if (tracedGuard is null && !trainsItsOwnStep)
                {
                    traced.Dispose();
                    _lastFallbackException = new InvalidOperationException("Closure objective replay contract is missing: " + tracedReason);
                    return false;
                }
                entry = new ClosureObjectiveState<T>.Entry(traced, closure.IsDynamic ? null : tracedGuard, tracedLeaves, tracedShapes);
                closure.Add(entry, keepAlive: configured);
                compiledThisCall = true;
            }
        }

        if (compiledThisCall) closure.Compiles++;
        t_lastClosurePlanCount = closure.PlanCount;
        t_lastClosureIsDynamic = closure.IsDynamic;
        t_lastClosureCompileCount = closure.Compiles;
        t_lastClosureOutsidePlanSteps = closure.OutsidePlanSteps;
        plan = entry.Plan;
        // A different plan continues the configured one's optimizer (moments, step count) through the shape-switch
        // path below, exactly as a new batch shape does.
        if (configured is not null && !ReferenceEquals(configured, plan))
            _shapeSwitchFrom = configured;
        return true;
    }

    /// <summary>
    /// Traces <paramref name="objective"/> once and compiles it, recording the trace's signature for replay
    /// (<paramref name="guard"/> is null, with <paramref name="reason"/>, when the trace cannot be signed).
    /// <paramref name="trainsItsOwnStep"/> is true when the plan computes the traced step correctly, even if it has no
    /// guard to replay another: nothing is wrong with it but a captured value that cannot be compared.
    /// </summary>
    internal static ICompiledTrainingPlan<T> CompileClosurePlan(
        Func<Tensor<T>> objective,
        Tensor<T>[] parameters,
        out ClosureObjectiveGuard<T>? guard,
        out object[]? leaves,
        out CompiledOpShapeCache? shapes,
        out bool trainsItsOwnStep,
        out string? reason)
    {
        // A compiled plan keeps its traced buffers: they must be fresh and outside any per-step arena.
        using var freshAllocations = FirstCompiledStepAllocationScope.Enter(true);
        using var closureRecording = ClosureObjectiveGuard<T>.BeginRecording();
        using var stepRandom = CompiledStepRandom<T>.BeginRecording();
        CompiledTrainingPlan<T> plan;
        string? unsignable;
        using (TensorArena.Suspend())
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var loss = objective();
            if (loss.LazySource is LazyNode<T> { BackwardFn: null })
                throw new InvalidOperationException("The closure loss has no backward operation.");
            if (scope.NodeCount == 0)
                throw new InvalidOperationException("The closure objective recorded no tensor operations.");
            // The plan's external leaves, in the order the guard copies a later step's data into them: the entry
            // saves and restores what they hold around every replay (some are the caller's own tensors). Read before
            // compilation, which may rewrite the node list.
            var traced = ObjectiveSignature.Build(scope.Nodes, parameters, out var tracedLeaves);
            leaves = traced.Signable ? tracedLeaves : null;
            unsignable = traced.UnsignableReason;
            shapes = scope.CompiledOpShapes.Snapshot();
            plan = scope.CompileTraining(parameters, loss);
        }
        CompiledStepRandom<T>.Attach(plan, stepRandom);
        guard = ClosureObjectiveGuard<T>.TakeRecorded(out reason);
        // The guard also refuses traces whose gradient the plan would lose; those must not train.
        trainsItsOwnStep = guard is not null
            || (unsignable is not null && string.Equals(reason, unsignable, StringComparison.Ordinal));
        guard?.AttachTo(plan);
        return plan;
    }

    [ThreadStatic] private static int t_lastClosurePlanCount;
    [ThreadStatic] private static bool t_lastClosureIsDynamic;

    /// <summary>Plans the last closure-objective step on this thread held (diagnostics and tests).</summary>
    internal static int LastClosurePlanCount => t_lastClosurePlanCount;

    /// <summary>Whether the last closure-objective step on this thread had given up caching (the dynamic rule).</summary>
    internal static bool LastClosureIsDynamic => t_lastClosureIsDynamic;

    [ThreadStatic] private static int t_lastClosureCompileCount;
    [ThreadStatic] private static int t_lastClosureOutsidePlanSteps;

    /// <summary>Plans the last closure objective on this thread has traced and compiled (diagnostics and tests).</summary>
    internal static int LastClosureCompileCount => t_lastClosureCompileCount;

    /// <summary>Steps the last closure objective on this thread ran outside its plans (diagnostics and tests).</summary>
    internal static int LastClosureOutsidePlanSteps => t_lastClosureOutsidePlanSteps;

    private static void ReportClosureFallback(ClosureObjectiveState<T> closure, ClosureFallbackReason kind, string? reason)
    {
        if (closure.ReportedReasons.Add(kind))
            FdTagged("CLOSURE-OBJECTIVE", kind + ": " + (reason ?? "no reason recorded"));
    }

    private static bool TryStepWithFusedOptimizerCore(
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T> input,
        Tensor<T> target,
        Func<Tensor<T>, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss,
        AiDotNet.Tensors.Engines.Compilation.OptimizerType optimizerType,
        double learningRate,
        double beta1,
        double beta2,
        double epsilon,
        double weightDecay,
        out T lossValue,
        double maxGradNorm = 0.0,
        AiDotNet.Tensors.Engines.Compilation.LrSchedule? lrSchedule = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? eagerOptimizer = null,
        bool useBf16Moments = false,
        IReadOnlyList<Tensor<T>>? extraTensors = null,
        // > 0: 8-bit block-wise Adam/AdamW moments with this block size (bitsandbytes' Adam8bit / AdamW8bit).
        int int8MomentBlockSize = 0,
        int int8MinQuantizedLength = AiDotNet.Enums.OptimizerMomentDefaults.MinQuantizedLength,
        // Optimizer-specific coefficients for the kernels that do not read them from the
        // beta/epsilon slots: LARS (momentum, trust coefficient), FTRL (L1, L2, lr power),
        // ASGD and Rprop. Null for every other kernel — see FusedOptimizerConfig.Extras for
        // why this is not defaulted to a fresh instance.
        AiDotNet.Tensors.Engines.Compilation.FusedOptimizerExtras? fusedExtras = null,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients = null,
        // The subset of layer/extra tensors the model's published recipe actually optimizes
        // (see NeuralNetworkBase.SelectTrainableParametersForTraining). Null = optimize
        // everything, which is what all but the partial-freeze models want.
        IReadOnlyCollection<Tensor<T>>? trainableSelection = null,
        double l2Regularization = 0.0,
        System.Runtime.CompilerServices.StrongBox<Tensor<T>?>? deferredLoss = null,
        bool l2AfterClip = false,
        object? owner = null,
        bool verifyDistributedReplay = false,
        double? distributedEagerReplayLoss = null,
        double distributedReplayTolerance = 0.0,
        Func<Tensor<T>>? closureObjective = null,
        FusedMixedPrecision? mixedPrecision = null,
        // Re-collects the trainable layers after the lazy-initialization forward; see
        // FusedTrainingStepRequest.LayersAfterLazyInitialization. Null = layers is final.
        Func<IReadOnlyList<ITrainableLayer<T>>>? layersAfterLazyInitialization = null,
        // The parameters' own learning rates and weight decays; null when all of them train alike.
        FusedParameterGroupPolicy<T>? groupPolicy = null)
    {
        lossValue = MathHelper.GetNumericOperations<T>().Zero;
        if (deferredLoss is not null) deferredLoss.Value = null;
        // AiDotNet#1395: clear the previous-call's exception buffer so the
        // caller's GetLastFallbackException reflects only the outcome of THIS
        // call. (Cleared on entry, not on success, so a successful step doesn't
        // leak a stale exception from earlier.)
        _lastFallbackException = null;
        CurrentState.distributedReplayDisagreementReason = null;
        CurrentState.distributedReplayEvaluated = false;

        // Keep constant/externally-adjusted learning rates live on a dynamic ExternalLrSchedule handle so
        // warmup, cosine annealing, or manual per-step LR updates never invalidate _configuredPlan or break
        // captured full-step CUDA Graphs. (Rprop takes no learning rate and requires lrSchedule == null.)
        lrSchedule = ResolveEffectivePlanSchedule(optimizerType, learningRate, lrSchedule);
        // Declared graph breaks bypass probing and consume their random draws once.

        if (!TensorCodecOptions.Current.EnableCompilation) { Fd("EnableCompilation=false"); return false; }
        // Fused optimizer kernels support float and double on the Tensors
        // side (PR #319 / FusedOptimizer.{SGD,Adam,AdamW}UpdateSimd double
        // overloads + CompiledTrainingPlan.ConfigureOptimizerDouble). Other
        // numeric types still fall through to the eager autograd path.
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double)) { Fd($"type {typeof(T).Name} unsupported"); return false; }

        if (owner is NeuralNetworks.NeuralNetworkBase<T> { DistributedCoordinator: { } distCoord } distNet)
        {
            return TryStepDistributedCompiledPlan(
                distNet,
                distCoord,
                layers,
                input,
                target,
                forward,
                computeLoss,
                maxGradNorm,
                eagerOptimizer,
                extraTensors,
                onGradients,
                trainableSelection,
                deferredLoss,
                verifyDistributedReplay,
                distributedEagerReplayLoss,
                distributedReplayTolerance,
                new DistributedFusedConfig(optimizerType, learningRate, beta1, beta2, epsilon, weightDecay, lrSchedule,
                    fusedExtras, l2Regularization, l2AfterClip, useBf16Moments, int8MomentBlockSize, groupPolicy),
                mixedPrecision,
                out lossValue);
        }
        // Allowlist of optimizer kernels wired through ConfigureOptimizer in the
        // linked AiDotNet.Tensors build (0.88.0: ConfigureOptimizerFloat handles
        // all of these on CPU). Only OptimizerTypes an IFusedOptimizerSpec
        // actually emits are reachable here; the allowlist is the belt-and-braces
        // guard so a spec that names a type the linked Tensors build can't run
        // falls back loudly (via the catch below + the per-type latch) rather
        // than throwing per step — never a wrong update.
        if (optimizerType is not (AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGDMomentum
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.Adam
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.AdamW
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.AMSGrad
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.Nadam
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.RAdam
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.AdaMax
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.AdaDelta
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.Adagrad
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.RMSprop
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.Lion
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.LARS
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.LAMB
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.FTRL
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.ASGD
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.Rprop
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.HypergradientSGD
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.ScheduleFreeSGD
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.DAdaptationSGD
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.ProximalL1
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.TrustRegion
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.LBFGS))
            { Fd($"optimizerType {optimizerType} not in allowlist"); return false; }

        // If a prior fused step already proved that THIS MODEL's plan can't
        // run with this optimizer kernel, don't retry the fused path — go straight to
        // the eager tape. Otherwise every step would reconfigure, throw, catch and
        // warn, turning a one-time capability gap into per-step exception/log churn.
        if (_fusedUnavailableTypes is not null && _fusedUnavailableTypes.Contains(optimizerType))
            { Fd($"optimizerType {optimizerType} latched-unavailable"); return false; }
        if (l2Regularization > 0.0 && !PlanSupportsL2Regularization())
            { Fd("L2 regularization configured but the linked Tensors plan has no SetL2Regularization"); return false; }
        // Keep the chosen L2 order stable even when this step disables clipping.
        l2AfterClip = l2AfterClip && l2Regularization > 0.0;

        AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>? restoredStateAwaitingStep = null;
        ClosureObjectiveState<T>.Entry? reboundClosureEntry = null;
        OptimizerContract? requestedContract = null;
        bool reboundLayerSlots = false;
        (Tensor<T>? Input, Tensor<T>? Target) beforeSwitch = default;
        List<(Tensor<T> Input, Tensor<T> Target)>? shapesBeforeSwitch = null;
        if (_configuredPlan is not null)
        {
            if (closureObjective is null
                && CurrentState.optimizerContract is { } previousContractFast
                && _cachedParameters is not null
                && !HasLayerSetChanged(layers)
                && !SelectionChanged(trainableSelection)
                && (extraTensors is null || extraTensors.Count == 0)
                && !CurrentState.cachedHasExtras
                && !CurrentState.cachedHasUnversionedLayer
                && CurrentState.cachedParameterSurfaceEpoch == AiDotNet.NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch
                && previousContractFast.MatchesSteadyStateReplay(
                    (int)optimizerType, learningRate, beta1, beta2, epsilon, weightDecay, lrSchedule,
                    eagerOptimizer, useBf16Moments, int8MomentBlockSize, int8MinQuantizedLength,
                    fusedExtras, l2Regularization, l2AfterClip, groupPolicy))
            {
                requestedContract = previousContractFast;
                if (!TryPreflightOptimizer(requestedContract, maxGradNorm, updateClip: false, newSelectionLifecycle: false))
                    return false;
            }
            else
            {
                requestedContract = new OptimizerContract(
                    CollectDeduplicatedParametersWithExtras(layers, extraTensors, trainableSelection),
                    (int)optimizerType, learningRate, beta1, beta2, epsilon, weightDecay, lrSchedule,
                    eagerOptimizer, useBf16Moments, int8MomentBlockSize, int8MinQuantizedLength,
                    fusedExtras, l2Regularization, l2AfterClip, layers, groupPolicy);
                bool canRebind = closureObjective is null && trainableSelection is null && !_cachedUsesExplicitSelection
                    && (extraTensors is null || extraTensors.Count == 0)
                    && CurrentState.optimizerContract is { } previousContract
                    && CanRebindLayerSlots(previousContract, requestedContract);
                // A changed explicit subset is the established new-selection lifecycle; a layer-slot rebind preserves state.
                if (!TryPreflightOptimizer(requestedContract, maxGradNorm, updateClip: false,
                        newSelectionLifecycle: SelectionChanged(trainableSelection) || canRebind)) return false;
                if (canRebind)
                {
                    if (!TryRebindLayerSlots(requestedContract, input, target, forward, computeLoss, layers, eagerOptimizer))
                        return false;
                    reboundLayerSlots = true;
                }
                else if (CurrentState.optimizerContract is { } continued && continued.Matches(requestedContract))
                {
                    continued.AdoptGroups(requestedContract);
                }
            }
        }
        try
        {
            // AiDotNet#1406: drop the cached compiled plan + parameter array
            // when the caller has switched to a different layer set. The
            // per-thread cache keys plans by shape only, so two distinct
            // models with the same (input, target) shapes — chained on the
            // same test thread, for example — would otherwise replay the
            // FIRST model's compiled plan against tensors that no longer
            // exist on the live model. Symptom: post-Train params identical
            // to pre-Train, even though LastLoss reports a non-zero loss
            // (the plan ran on the previous model's now-stale tensors).
            InvalidateIfLayerSetChanged(layers);
            // Cached optimizer state is tied to the exact ordered tensor subset, not merely
            // its size. A same-cardinality stage switch must compile a fresh plan.
            InvalidateIfSelectionChanged(trainableSelection);
            var cache = _cache ??= new CompiledModelCache<T>();

            // AiDotNet#1331: ensure the persistent input/target tensors exist
            // with shapes matching the caller's data. If shape changed since
            // the last call (different batch size, sequence length, ...) the
            // single-plan policy below would refuse the new plan anyway — we
            // pre-empt that by invalidating up front so the user gets a clean
            // recompile rather than a confusing rejection.
            if (_persistentInput is null
                || !ShapesEqual(_persistentInput._shape, input._shape)
                || _persistentTarget is null
                || !ShapesEqual(_persistentTarget._shape, target._shape))
            {
                if (_configuredPlan is not null && _persistentInput is not null && PlanSupportsContinueOptimizer()
                    && _configuredOptimizerConfig is not null
                    && _configuredOptimizerConfig.Value.Equals(((int)optimizerType, lrSchedule is null ? learningRate : 0f, beta1, beta2, epsilon, weightDecay))
                    && _configuredL2.Equals(l2Regularization)
                    && _configuredL2AfterClip == l2AfterClip)
                {
                    // A batch-shape change on a configured lifecycle - typically the short last batch of an epoch.
                    // Switch to this shape's plan and let it continue the optimizer (moments, step count) from the
                    // configured one; invalidating here restarted fused Adam from zero moments twice an epoch.
                    beforeSwitch = (_persistentInput, _persistentTarget);
                    shapesBeforeSwitch = _persistentByShape is null ? null : new List<(Tensor<T>, Tensor<T>)>(_persistentByShape);
                    SwitchPersistentShape(input._shape, target._shape);
                    cache = _cache ??= new CompiledModelCache<T>();
                }
                else
                {
                    // A completed fit may already have retired the cache and its input leaves.
                    // Invalidating a second time here would clear that run's fused step audit.
                    if (!CurrentState.workspaceRetired) Invalidate();
                    CurrentState.workspaceRetired = false;
                    _persistentInput = new Tensor<T>(input._shape);
                    _persistentTarget = new Tensor<T>(target._shape);
                    _persistentByShape = new List<(Tensor<T>, Tensor<T>)> { (_persistentInput, _persistentTarget) };
                    // Re-acquire the cache reference after Invalidate cleared it.
                    cache = _cache ??= new CompiledModelCache<T>();
                }
            }

            // Fresh allocations whenever this call can compile: a new lifecycle (including one Invalidate just
            // reset) or a batch-shape switch, which keeps _configuredPlan non-null but compiles a plan for the new
            // shape. Deciding this before the shape check let the switch path - the short last batch of every
            // epoch - trace its new plan on pooled, unwritten scratch, which the compiled actions then keep.
            using var firstCompiledStepAllocations =
                FirstCompiledStepAllocationScope.Enter(_configuredPlan is null || _shapeSwitchFrom is not null);

            // Copy the caller's fresh per-call data into the persistent
            // tensors BEFORE compilation or replay. The compiled plan's
            // lazy graph leaves point at _persistentInput / _persistentTarget;
            // every plan.Step() (including the implicit one inside the
            // compile lambda) reads from these refs, so writing to them
            // here makes the new data visible.
            // A view (a slice, a shifted window) is materialized first: only a contiguous tensor has one span, and a
            // view input used to throw here, sending every step of a model that passes slices to the eager tape.
            CopyStepData(input, _persistentInput);
            CopyStepData(target, _persistentTarget ?? throw new InvalidOperationException("_persistentTarget is null where it is required."));

            // Force layer initialization before collecting parameters — DenseLayer
            // replaces _weights with a new tensor on first Forward.
            //
            // Issue #350 v3 (compile-vs-eager parity): the pre-trace forward
            // call here MUST NOT consume the same per-step random state that
            // the trace lambda's forward will consume. The trace lambda is
            // called immediately after, runs ForwardForTraining in TRAINING
            // MODE, and any Dropout / sampling op pulls values from the
            // shared ThreadSafeRandom counter at that point. If THIS pre-init
            // forward also runs in training mode, it consumes the SAME
            // counter values FIRST — leaving the trace forward to consume
            // the NEXT batch of values. EAGER mode (TapeTrainingStep) only
            // calls forward once per Step, so its dropout masks come from
            // the counter values that compile-mode's pre-init swallowed.
            // Net effect: every Dropout layer's mask diverges between the
            // two execution paths, and on a deep network like the 53-layer
            // GraFPrint pyramid the cumulative activation drift makes
            // every downstream gradient differ in sign and magnitude.
            //
            // Fix: drop into inference mode for the pre-init forward so
            // Dropout returns input unchanged (no mask, no RNG consumed).
            // Other lazy-init code paths (DenseLayer weights, etc.) still
            // run; only stochastic ops short-circuit. Restore training mode
            // before the trace lambda fires so the actual training forward
            // sees the same RNG state the eager path would.
            // A closure objective is more than a forward (its own draws, a nested tape): its caller sized the lazy layers
            // already (NeuralNetworkBase.TrainCustomTapeStep), so it is not run an extra time here.
            // With no layers the parameters are exactly the caller's extras (DDPM's U-Net), which the caller collects
            // after a sizing forward of its own, so another one cannot change them; it only left a batch of eval-mode scratch (1.1 GB on DDPM at
            // batch 64) on the device for the model's life.
            if (_cachedParameters is null && closureObjective is null && layers.Count > 0)
            {
                // TryStepWithFusedOptimizer is the training entry — every layer
                // is in training mode here by precondition (NeuralNetworkBase
                // calls SetTrainingMode(true) before invoking this). Drop them
                // into inference mode for the lazy-init forward, then restore
                // to training mode before the trace lambda fires. This avoids
                // burning the deterministic random counter on Dropout masks
                // that are immediately discarded.
                var heldInEvaluation = EnterInferenceMode(layers);
                try
                {
                    // Per-step random draws (CompiledStepRandom) are suppressed for the same reason.
                    using var noDraws = CompiledStepRandom<T>.SuppressDraws();
                    // Its activations are dead once it returns: freed here, not left to the garbage collector across
                    // the first traced step (~270 MB on a DCGAN generator step at batch 64). The weights it sized
                    // are kept.
                    using var sizingScope = AiDotNet.Tensors.Engines.TensorScope.Begin();
                    forward(LazyInitializationSample(_persistentInput, _persistentTarget, t_leadingAxisIsBatch));
                    // The forward may have built child layers (a composite sized from its first input). From here on
                    // the step trains, remembers and compares the set that includes them, which is the set every
                    // later step arrives with.
                    if (layersAfterLazyInitialization is not null
                        && layersAfterLazyInitialization() is { Count: > 0 } sizedLayers)
                    {
                        layers = sizedLayers;
                    }

                    foreach (var sized in CollectDeduplicatedParametersWithExtras(layers, extraTensors, trainableSelection))
                        sizingScope.Keep(sized);
                    // The rest of what a layer keeps between forwards: a parameter the selection above leaves out (a
                    // frozen one is still read by every later forward) and every registered non-trainable buffer
                    // (running statistics, a cached table). A lazy layer creates these in this forward too, and the
                    // scope would free their device copy with the activations.
                    foreach (var sized in CollectDeduplicatedParameters(layers))
                        sizingScope.Keep(sized);
                    KeepRegisteredBuffers(layers, sizingScope);
                }
                finally
                {
                    RestoreTrainingMode(layers, heldInEvaluation);
                }
            }

            // Use the dedup-aware collector for the fused path. Shared/tied
            // weights (same Tensor<T> instance referenced by multiple layers)
            // would otherwise drive the fused kernel's m/v buffers to update
            // the same parameter twice per step, breaking Adam's moment math.
            bool firstCollectThisLifecycle = _cachedParameters is null;
            var parameters = _cachedParameters ??=
                CollectDeduplicatedParametersWithExtras(layers, extraTensors, trainableSelection);
            if (firstCollectThisLifecycle)
            {
                RememberLayerSet(layers);
                RememberSelection(trainableSelection);
                CurrentState.cachedHasExtras = extraTensors is { Count: > 0 };
            }
            requestedContract ??= new OptimizerContract(parameters, (int)optimizerType, learningRate,
                beta1, beta2, epsilon, weightDecay, lrSchedule, eagerOptimizer, useBf16Moments,
                int8MomentBlockSize, int8MinQuantizedLength, fusedExtras, l2Regularization, l2AfterClip, layers, groupPolicy);

            // GPU-RESIDENCY (campaign M1): on the DirectGpu engine, make the parameters GPU-resident ONCE so
            // CompiledTrainingPlan.ConfigureOptimizerFloat takes its GPU Adam branch (param.TryGetGpuBuffer()
            // != null) — Adam/m/v run on-device and the forward reads weights from the resident buffer instead
            // of re-uploading per op (the ~10%-util host ping-pong). .Gpu() mutates in place and no-ops when no
            // GPU engine is available. Gated to float + Adam/AdamW/SGD (the only GPU-supported optimizer
            // kernels; others would NotSupported on the GPU branch). Opt out with AIDOTNET_GPU_RESIDENT_PARAMS=0.
            if (firstCollectThisLifecycle && typeof(T) == typeof(float)
                && (optimizerType == AiDotNet.Tensors.Engines.Compilation.OptimizerType.Adam
                    || optimizerType == AiDotNet.Tensors.Engines.Compilation.OptimizerType.AdamW
                    || optimizerType == AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD)
                && Environment.GetEnvironmentVariable("AIDOTNET_GPU_RESIDENT_PARAMS") != "0"
                && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
            {
                foreach (var p in parameters) p.Gpu();
            }

            foreach (var layer in layers)
                layer.ZeroGrad();

            // Compile key must include BOTH input AND target shapes. The traced
            // lambda captures target shape via computeLoss — a plan compiled for
            // input=[B,D], target=[B,C] would silently replay wrong ops if the
            // next call arrives with input=[B,D], target=[1,B,C] (different
            // reshape/loss graph). Concatenate input + separator + target into
            // one synthetic shape key so distinct {input, target} pairs hit
            // distinct cache entries.
            var inputShape = input._shape;
            var targetShape = target._shape;
            var compositeKey = GetOrBuildCompositeShapeKey(inputShape, targetShape, shapeChanged: false);

            ICompiledTrainingPlan<T> plan;
            bool compiledThisCall = false;
            if (closureObjective is not null)
            {
                if (!TrySelectClosurePlan(closureObjective, parameters, out var closurePlan, out compiledThisCall,
                        out reboundClosureEntry)
                    || closurePlan is null)
                    return false;
                plan = closurePlan;
            }
            else
            {
                // Per-step random tensors the forward draws (CompiledStepRandom) are recorded with the plan the
                // trace produces, so every later replay redraws them instead of reusing the traced draw.
                using var stepRandom = CompiledStepRandom<T>.BeginRecording();
                plan = cache.GetOrCompileTraining(
                    compositeKey,
                    () =>
                    {
                        compiledThisCall = true;
                        // Trace through the persistent tensors so plan.Step()
                        // reads from the same refs we update each call.
                        return TraceStepObjective(() => computeLoss(forward(_persistentInput), _persistentTarget));
                    },
                    parameters);
                if (compiledThisCall)
                    CompiledStepRandom<T>.Attach(plan, stepRandom);
            }

            // STRICT SINGLE-PLAN POLICY: optimizer state lives inside the
            // compiled plan (ConfigureOptimizer attaches m/v buffers directly
            // to the plan object). Letting multiple plans each accumulate
            // their own m/v would fork Adam state across variable-shape
            // batches and silently diverge from eager semantics (where one
            // optimizer holds one state vector across all shapes).
            //
            // So: the FIRST plan we see on this thread is the only plan we'll
            // configure. Any subsequent call with a different plan (e.g., a
            // new {input, target} shape combo producing a new compiled plan)
            // returns false — the caller (NeuralNetworkBase) then enforces
            // its commitment rule so state loss cannot happen silently.
            //
            // A changed learning rate or coefficient on the SAME plan was already adopted by TryPreflightOptimizer, which
            // keeps m/v. Any other drift returns false.
            // With a schedule the plan evaluates the learning rate itself, per step, so the rate passed in is the host's view of
            // the current step and moves every step. Comparing it would report every scheduled step as drift and refuse the
            // committed plan; only a constant rate is part of the configuration.
            var currentConfig = ((int)optimizerType, lrSchedule is null ? learningRate : 0f, beta1, beta2, epsilon, weightDecay);

            bool isFirstStepForConfiguredPlan = _configuredPlan is null || reboundLayerSlots;
            if (_shapeSwitchFrom is ICompiledTrainingPlan<T> switchedFrom
                && !ReferenceEquals(switchedFrom, plan)
                && _configuredOptimizerConfig is not null
                && _configuredOptimizerConfig.Value.Equals(currentConfig)
                && _configuredL2.Equals(l2Regularization)
                && _configuredL2AfterClip == l2AfterClip)
            {
                // Same optimizer, new batch shape: this shape's plan takes over the optimizer state (and the clip
                // and L2 it was configured with). A plan compiled just now used its trace's stochastic draw.
                InvokePlanMethod(s_continueOptimizerMethod, "ContinueOptimizerFrom", plan, switchedFrom);
                _configuredPlan = plan;
                isFirstStepForConfiguredPlan = compiledThisCall;
                // The optimizer's link exports from the plan it was attached with; point it at the plan that now
                // holds the moments, or a checkpoint written after the switch has no fused optimizer state.
                if (eagerOptimizer is AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> continued)
                    AttachFusedOptimizerStateLink(plan, continued);
            }
            _shapeSwitchFrom = null;
            _retiringCache?.Invalidate();
            _retiringCache = null;
            if (_configuredPlan is null)
            {
                // #1745: request bf16 moment storage BEFORE ConfigureOptimizer so the
                // plan allocates the half-size m/v buffers. Honored only for the CPU
                // float Adam/AdamW kernel; a safe no-op for every other configuration.
                if (useBf16Moments)
                    plan.RequestBf16MomentStorage(true);
                // Last request wins: 8-bit moments take precedence over bf16 when both are asked for.
                if (int8MomentBlockSize > 0)
                    plan.RequestInt8MomentStorage(true, int8MomentBlockSize, int8MinQuantizedLength);

                // First fused call on this thread. Configure the plan and
                // commit to single-plan semantics from here on. When the
                // caller passed an lrSchedule, use the LrSchedule overload
                // so the fused kernel evaluates the per-step learning rate
                // inline (cosine, exponential, etc.) — no perf penalty vs
                // constant LR, but it lets paper-faithful schedulers
                // (cosine annealing, OneCycle, linear-warmup-cosine) run
                // through the fused path instead of falling back to eager.
                ConfigurePlanOptimizer(plan, optimizerType, requestedContract.Groups, lrSchedule, learningRate,
                    beta1, beta2, epsilon, weightDecay, fusedExtras);
                _configuredPlan = plan;
                CurrentState.planOptimizerStep = 0;
                _configuredOptimizerConfig = currentConfig;
                CurrentState.optimizerContract = requestedContract;
                // Apply the global gradient-norm clip threshold to the plan
                // when the underlying ICompiledTrainingPlan<T> exposes
                // SetMaxGradNorm. The fused-plan-side clip executes between
                // backward and the optimizer update so the optimizer sees
                // clipped gradients — matching the eager path's semantics
                // (NeuralNetworkBase.TrainWithTape clips before calling
                // opt.Step). Reflection-shim so AiDotNet still builds
                // against AiDotNet.Tensors versions that pre-date the
                // SetMaxGradNorm addition (AiDotNet.Tensors PR #359); on
                // those older versions the eager path's clipping is the
                // only line of defense, which is still correct just not
                // fused. Pass 0 to disable.
                if (maxGradNorm > 0.0)
                    TrySetPlanMaxGradNorm(plan, maxGradNorm);
                if (s_fusedDebug)
                    FdStep($"configured: clip {maxGradNorm}, l2 {l2Regularization} after clip {l2AfterClip}, type {optimizerType}, "
                        + $"wd {weightDecay}, eps {epsilon}, schedule {(lrSchedule is null ? "none" : lrSchedule.GetType().Name)}, "
                        + $"mixed precision {mixedPrecision?.Signature ?? "off"}");
                _configuredMaxGradNorm = maxGradNorm;
                if (l2AfterClip)
                {
                    // PyTorch's order: clip the loss gradient, then add the L2 term.
                    if (plan is not AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanRegularizationOrder ordered)
                    {
                        Fd("L2 after the clip configured but the linked plan has no regularization order");
                        return false;
                    }
                    ordered.SetL2Regularization(l2Regularization,
                        AiDotNet.Tensors.Engines.Compilation.GradientRegularizationOrder.ClipThenRegularize);
                }
                else if (l2Regularization > 0.0)
                    InvokePlanMethod(s_setL2Method, "SetL2Regularization", plan, l2Regularization);
                _configuredL2 = l2Regularization;
                _configuredL2AfterClip = l2AfterClip;
                restoredStateAwaitingStep = LinkFusedOptimizerState(plan, eagerOptimizer, requestedContract.Groups);
            }
            else if (!ReferenceEquals(_configuredPlan, plan))
            {
                // Plan switch → different shape or structure produced a new
                // compiled plan. Using a fresh plan would fork optimizer
                // state, so refuse and let the caller handle it (the
                // NeuralNetworkBase caller throws once fused has committed).
                Fd("plan switched (different shape/structure than _configuredPlan)");
                return false;
            }
            else if (_configuredOptimizerConfig is null
                || !_configuredOptimizerConfig.Value.Equals(currentConfig)
                || !_configuredL2.Equals(l2Regularization)
                || _configuredL2AfterClip != l2AfterClip)
            {
                // Same plan, drifted hyperparameters between steps. Refuse
                // to re-configure (would reset m/v) and let the caller
                // handle the drift.
                Fd("optimizer config drift between steps");
                return false;
            }

            // The eager tape clips by the threshold of each call, so a threshold that changed since the plan was
            // configured (or since the plan this one continues was) is applied before the step, 0 included.
            if (!TryPreflightOptimizer(requestedContract, maxGradNorm, updateClip: true)) return false;

            // The trace captured stochastic layer tensors by reference. A static replay
            // would otherwise reuse the first dropout mask or Bayesian posterior sample
            // forever and optimize a different objective than eager training. Keep the
            // first traced draw for step one, then refresh captured tensors in place before
            // later replays. The fused plan and optimizer moments remain intact.
            // A closure objective's step has already drawn: its probe ran the closure, whose dropout masks and
            // CompiledStepRandom draws are this step's leaves and were copied into the plan (or the plan was traced
            // from this step). Redrawing here would advance every generator twice per step and train on a different
            // random stream than the eager tape.
            if (!isFirstStepForConfiguredPlan && closureObjective is null)
            {
                RefreshCompiledStochasticState(layers);
                CompiledStepRandom<T>.RedrawFor(plan);
            }

            var ownSchedules = SetRateOverSchedule(plan, requestedContract.Groups, eagerOptimizer);

            if (!TryConfigureMixedPrecision(plan, mixedPrecision)) return false;

            SetGroupLearningRates(plan, requestedContract.Groups, lrSchedule, learningRate, RateSetOverSchedule(eagerOptimizer));

            // Execute forward + backward + fused parameter update in one replay.
            var lossOutput = plan.Step();
            if (ownSchedules is not null) SetPlanSchedules(plan, ownSchedules);
            // The gate is repeated here, not left to FdStep, only to keep the ToDouble/ToString
            // formatting off the hot path when diagnostics are off.
            if (s_fusedDebug)
            {
                string reportedLoss = lossOutput.Length > 0
                    ? MathHelper.GetNumericOperations<T>().ToDouble(lossOutput[0]).ToString("G17")
                    : "<empty>";
                FdStep($"model-parameters={parameters.Length} loss-length={lossOutput.Length} " +
                       $"loss={reportedLoss} optimizer={optimizerType} {PlanStepDiagnostics(plan)}");
            }
            // Hand the freshly-computed gradients back before returning. The fused kernel does the
            // parameter update in-replay, but it does NOT discard the gradients: CompiledTrainingPlan
            // pre-allocates a buffer per traced tensor and exposes them, index-aligned with the
            // parameters it was compiled against (the same pairing UpdateParametersSGD relies on).
            // Publishing them keeps the model's gradient surface truthful WITHOUT giving up fusion,
            // which is strictly better than framework baseline -- PyTorch keeps param.grad populated
            // only because its fused optimizers leave backward as a separate phase.
            PublishFusedGradients(onGradients, parameters, plan);

            if (deferredLoss is not null)
                deferredLoss.Value = lossOutput;
            else
                lossValue = lossOutput.Length > 0 ? lossOutput[0] : MathHelper.GetNumericOperations<T>().Zero;
            // Signal successful fused engagement so tests/diagnostics can
            // assert the compiled path actually ran — distinguishing it from
            // a silent fallback to the eager path.
            _fusedStepCount++;
            if (CurrentState.planOptimizerStep >= 0) CurrentState.planOptimizerStep++;
            // Only now has the restored checkpoint state been carried through a whole fused step. Until here a failure
            // drops the plan, and the state must still be pending: the next attempt re-imports it, and the eager
            // fallback refuses to run rather than silently restart the optimizer.
            restoredStateAwaitingStep?.MarkPendingFusedOptimizerStateInstalled();
            return true;
        }
        catch (Exceptions.TensorShapeMismatchException ex)
            when (_shapeSwitchFrom is not null && ReferenceEquals(_shapeSwitchFrom, _configuredPlan))
        {
            // The model refused a batch of another shape while it was traced. The configured plan has not run: it keeps the
            // optimizer's moments and step count for the next batch, and the refused shape is forgotten.
            _lastFallbackException = ex;
            _shapeSwitchFrom = null;
            (_persistentInput, _persistentTarget) = beforeSwitch;
            _persistentByShape = shapesBeforeSwitch;
            if (_retiringCache is not null)
            {
                // The switch had put the configured plan's cache aside.
                _cache?.Invalidate();
                _cache = _retiringCache;
                _retiringCache = null;
            }

            return false;
        }
        catch (Exception ex)
        {
            // Trace the failure so fused-path regressions are observable in
            // production telemetry. Include ex.ToString() so stack trace +
            // inner exceptions reach telemetry — without these, diagnosing
            // a fused-path regression from logs requires reproducing the
            // failure locally. Clear the single-slot config state so any
            // next attempt reconfigures fresh.
            //
            // AiDotNet#1395: also stash the exception so the caller's
            // "fused has committed but step cannot engage" InvalidOperationException
            // can quote the underlying cause (Parameter N non-contiguous CPU
            // layout, shape mismatch, NaN guard, etc.). Trace alone wasn't
            // enough — failing tests don't surface Trace output by default.
            _lastFallbackException = ex;
            Fd($"EXCEPTION {ex.GetType().Name}: {ex.Message}\n--- STACK ---\n{ex.StackTrace}\n--- INNER ---\n{ex.InnerException}");
            System.Diagnostics.Trace.TraceWarning(
                $"CompiledTapeTrainingStep.TryStepWithFusedOptimizer failed, falling back to eager: " +
                $"{ex}");
            if (KeepsConfiguredPlanAfterRefusal(ex)) return false;
            // Latch THIS optimizer type as fused-unsupported for this model's layer set (CurrentState) ONLY for capability-gap
            // exceptions — a missing kernel/method/type/native-entry won't change within this
            // process, so latching avoids reconfigure/throw/warn churn every step. Transient runtime
            // failures (shape mismatch, NaN guard, a one-off non-contiguous CPU layout) must fall
            // back THIS step but NOT permanently disable fused for the type. Other models keep their own latch:
            // one model's unsupported op says nothing about theirs (AiDotNet#1469 review). Generalized from the
            // original AMSGrad-only latch.
            // Classify the real failure: a reflected plan call surfaces as TargetInvocationException, which would
            // otherwise never latch and turn a permanent capability gap into a reconfigure-from-zero every switch.
            var cause = ex is System.Reflection.TargetInvocationException { InnerException: { } inner } ? inner : ex;
            if (cause is NotSupportedException or MissingMethodException or TypeLoadException
                or EntryPointNotFoundException or DllNotFoundException)
            {
                (_fusedUnavailableTypes ??= new System.Collections.Generic.HashSet<AiDotNet.Tensors.Engines.Compilation.OptimizerType>())
                    .Add(optimizerType);
            }
            _configuredPlan = null;
            CurrentState.mixedPrecisionSignature = null;
            CurrentState.lossScaledPlan = null;
            _configuredOptimizerConfig = null;
            CurrentState.optimizerContract = null;
            CurrentState.planOptimizerStep = -1;
            _configuredL2 = 0.0;
            _configuredL2AfterClip = false;
            return false;
        }
        finally
        {
            // A replayed closure plan read this step's data through the tensors it was traced from; they get their
            // own contents back whether the step ran, declined or threw.
            reboundClosureEntry?.RestoreLeaves();
        }
    }

    /// <summary>
    /// Connects a freshly configured plan to the optimizer whose update it runs. A fused optimizer's moments, step
    /// counter and schedule position live inside the plan, so the optimizer must be able to read them when it is
    /// serialized, and a state restored from a checkpoint must be installed into the plan before its first step.
    /// </summary>
    /// <returns>The optimizer whose restored checkpoint state was imported, to be marked installed once the first fused
    /// step succeeds; <c>null</c> when there was none.</returns>
    private static AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>? LinkFusedOptimizerState(
        ICompiledTrainingPlan<T> plan,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? eagerOptimizer,
        FusedParameterGroups? groups)
    {
        if (eagerOptimizer is not AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer)
            return null;

        AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>? imported = null;
        optimizer.AlignPendingFusedVelocityForm();
        if (optimizer.PeekPendingFusedOptimizerState() is { } restored)
        {
            // Reconfigures the plan's optimizer from the checkpoint (hyperparameters, schedule position, step and
            // moments), so the next Step continues the checkpointed trajectory exactly. NOT marked installed here: the
            // caller marks it once the whole fused step has succeeded, so a failure in the import, the step or the
            // gradient publication leaves it pending and the eager fallback still refuses to run.
            ImportFusedOptimizerState(plan, restored);
            imported = optimizer;
            // The import carried the checkpoint's step; the plan reports it (AiDotNet.Tensors plan introspection), so a
            // schedule evaluated after a resume uses the resumed step rather than an unknown one.
            CurrentState.planOptimizerStep = plan is AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanIntrospection<T> resumed
                ? resumed.OptimizerStep
                : -1;
            // The import rebuilt the plan's schedules. A per-epoch schedule is external: hand the optimizer the restored
            // instance so its epoch-end rate changes keep reaching the plan.
            var withSchedules = plan as AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanIntrospection<T>;
            int restoredGroups = withSchedules?.LearningRateSchedules.Count ?? 1;
            if (restoredGroups != (groups?.RateFactors.Length ?? 1))
                throw new InvalidOperationException(
                    $"The checkpoint's optimizer has {restoredGroups} parameter group(s) and this model trains with "
                    + $"{groups?.RateFactors.Length ?? 1}. Resume with the layer-wise learning-rate decay, layer learning rates and "
                    + "weight-decay exemption the checkpoint was written with.");
            // A grouped plan's rates are set from the live schedule before every step (SetGroupLearningRates).
            if (withSchedules is not null && groups is null)
            {
                foreach (var schedule in withSchedules.LearningRateSchedules)
                {
                    if (schedule is AiDotNet.Tensors.Engines.Compilation.ExternalLrSchedule external)
                    {
                        // The committed contract recorded the external schedule created for this run; the import
                        // replaced it, and the next call resolves the restored instance. Rebind the contract to it
                        // (only when it recorded that internal instance, so a user scheduler still has to match),
                        // or every step after the first resumed one would be rejected as a schedule change.
                        var previousExternal = CurrentState.externalLrSchedule;
                        CurrentState.externalLrSchedule = external;
                        if (CurrentState.optimizerContract is { } committedContract)
                            CurrentState.optimizerContract = committedContract.WithReboundSchedule(previousExternal, external);
                        optimizer.AdoptRestoredFusedLrSchedule(external);
                    }
                }
            }
        }
        else if (plan is AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan<T> concrete
            && optimizer.TryInstallEagerStateIntoPlan(concrete))
        {
            // Eager moments (from an eager-written checkpoint, or eager steps taken before this plan engaged) now live
            // in the plan with the eager step count, so the plan continues the eager trajectory instead of restarting
            // Adam. The eager copy is dropped once the first fused step succeeds.
            imported = optimizer;
            CurrentState.planOptimizerStep = concrete.OptimizerStep;
        }
        else
        {
            optimizer.EnsureRestoredStateUsableByFusedPlan();
        }

        AttachFusedOptimizerStateLink(plan, optimizer);
        return imported;
    }

    /// <summary>
    /// The plan's fused optimizer state, streamed into chunks when the plan supports it: the moments of a few hundred
    /// million parameters exceed the 2 GB a single array (the plan's array export) can hold.
    /// </summary>
    private static AiDotNet.Optimizers.FusedPlanStateBuffer? ExportFusedOptimizerState(ICompiledTrainingPlan<T> plan)
    {
        if (plan is AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanStreamedState streamed)
            return AiDotNet.Optimizers.FusedPlanStateBuffer.Capture(streamed.ExportOptimizerState);
        return plan.ExportOptimizerState() is { } bytes ? AiDotNet.Optimizers.FusedPlanStateBuffer.FromBytes(bytes) : null;
    }

    /// <summary>Installs a restored fused optimizer state into <paramref name="plan"/>, streamed when the plan supports it.</summary>
    private static void ImportFusedOptimizerState(ICompiledTrainingPlan<T> plan, AiDotNet.Optimizers.FusedPlanStateBuffer state)
    {
        if (plan is AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlanStreamedState streamed)
        {
            using var source = state.OpenRead();
            streamed.ImportOptimizerState(source);
            return;
        }
        plan.ImportOptimizerState(state.ToArray());
    }

    /// <summary>Makes <paramref name="plan"/> the one <paramref name="optimizer"/> exports its fused state from and releases.</summary>
    private static void AttachFusedOptimizerStateLink(
        ICompiledTrainingPlan<T> plan,
        AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer)
    {
        var state = CurrentState;
        optimizer.AttachFusedOptimizerState(new AiDotNet.Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>.FusedOptimizerStateLink(
            export: () => ReferenceEquals(state.configuredPlan, plan) ? ExportFusedOptimizerState(plan) : null,
            release: () =>
            {
                var previous = _currentState;
                _currentState = state;
                try
                {
                    if (ReferenceEquals(state.configuredPlan, plan))
                        Invalidate();
                }
                finally { _currentState = previous; }
            }));
    }

    internal static void KeepRegisteredBuffers(IReadOnlyList<ITrainableLayer<T>> layers, AiDotNet.Tensors.Engines.TensorScope scope)
    {
        var visited = new HashSet<ILayer<T>>(TensorReferenceComparer<ILayer<T>>.Instance);
        for (int i = 0; i < layers.Count; i++)
            KeepRegisteredBuffersRecursive(layers[i], scope, visited);
    }

    private static void KeepRegisteredBuffersRecursive(ILayer<T> layer, AiDotNet.Tensors.Engines.TensorScope scope,
        HashSet<ILayer<T>> visited)
    {
        if (!visited.Add(layer))
            return;
        if (layer is AiDotNet.NeuralNetworks.Layers.LayerBase<T> withBuffers)
        {
            foreach (var (_, buffer) in withBuffers.GetRegisteredBuffers())
            {
                if (buffer is not null) scope.Keep(buffer);
            }
        }

        var subLayers = layer.GetSubLayers();
        for (int i = 0; i < subLayers.Count; i++)
            KeepRegisteredBuffersRecursive(subLayers[i], scope, visited);
    }

    private static void RefreshCompiledStochasticState(IReadOnlyList<ITrainableLayer<T>> layers)
    {
        if (CurrentState.cachedBayesianLayers is { } cachedBayesian)
        {
            for (int i = 0; i < cachedBayesian.Length; i++)
                cachedBayesian[i].RefreshCompiledTrainingSample();
            return;
        }
        var visited = new HashSet<ILayer<T>>(TensorReferenceComparer<ILayer<T>>.Instance);
        for (int i = 0; i < layers.Count; i++)
            RefreshCompiledStochasticStateRecursive(layers[i], visited);
    }

    private static void RefreshCompiledStochasticStateRecursive(
        ILayer<T> layer,
        HashSet<ILayer<T>> visited)
    {
        if (!visited.Add(layer))
            return;

        // DropoutLayer registers every traced mask tensor directly with CompiledStepRandom<T> so multi-call
        // recurrent/prenet dropout layers and closure-objective plans refresh all masks once per replay via RedrawFor.
        if (layer is UncertaintyQuantification.Layers.BayesianDenseLayer<T> bayesianDense)
            bayesianDense.RefreshCompiledTrainingSample();

        var subLayers = layer.GetSubLayers();
        for (int i = 0; i < subLayers.Count; i++)
            RefreshCompiledStochasticStateRecursive(subLayers[i], visited);
    }


    /// <summary>
    /// Deduplicates trainable parameter tensors by reference identity. The eager
    /// <see cref="TapeTrainingStep{T}"/> path also dedupes (shared/tied weights
    /// must be updated once per step, not once per layer that holds the alias).
    /// </summary>
    private static Tensor<T>[] CollectDeduplicatedParameters(IReadOnlyList<ITrainableLayer<T>> layers)
    {
        var seen = new HashSet<Tensor<T>>(AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        var result = new List<Tensor<T>>();
        foreach (var layer in layers)
        {
            if (layer is ILayer<T> compositeLayer)
            {
                TapeTrainingStep<T>.CollectLayerParameters(compositeLayer, result, seen, materializedOnly: false);
            }
            else
            {
                foreach (var p in layer.GetTrainableParameters())
                {
                    if (p is not null && seen.Add(p))
                        result.Add(p);
                }
            }
        }
        return result.ToArray();
    }

    /// <summary>
    /// Layer-carried parameters plus any extra raw trainable tensors the caller
    /// wants tracked by the fused optimizer (e.g. GOGGLE's soft adjacency, CLAP's
    /// learned temperature — trainable state that isn't naturally an ILayer).
    /// Dedup is by <c>Tensor&lt;T&gt;</c> reference across BOTH sources, so an
    /// extra tensor that also happens to be layer-carried is only registered once.
    /// </summary>
    /// <summary>The parameter order a fused plan compiled from these inputs uses: the canonical order its optimizer
    /// state (and so a fused checkpoint) is indexed by.</summary>
    internal static Tensor<T>[] FusedParameterOrder(
        IReadOnlyList<ITrainableLayer<T>> layers,
        IReadOnlyList<Tensor<T>>? extras,
        IReadOnlyCollection<Tensor<T>>? selection)
        => CollectDeduplicatedParametersWithExtras(layers, extras, selection);

    private static Tensor<T>[] CollectDeduplicatedParametersWithExtras(
        IReadOnlyList<ITrainableLayer<T>> layers,
        IReadOnlyList<Tensor<T>>? extras,
        IReadOnlyCollection<Tensor<T>>? selection)
    {
        var seen = new HashSet<Tensor<T>>(AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        var result = new List<Tensor<T>>();
        // A model whose published recipe fine-tunes only part of a pretrained backbone
        // (VisionTS's LayerNorm-only adaptation, TOTEM's frozen tokenizer) narrows the
        // optimized set through NeuralNetworkBase.SelectTrainableParametersForTraining.
        // Honour it here so the fused kernel is configured with — and therefore updates —
        // exactly those leaves. The forward graph is unchanged: the frozen tensors are
        // still traced, they simply carry no optimizer state and are never written.
        HashSet<Tensor<T>>? allowed = selection is null
            ? null
            : new HashSet<Tensor<T>>(selection, AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);

        var layerCandidates = new List<Tensor<T>>();
        var layerSeen = new HashSet<Tensor<T>>(AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        foreach (var layer in layers)
        {
            if (layer is ILayer<T> compositeLayer)
            {
                TapeTrainingStep<T>.CollectLayerParameters(compositeLayer, layerCandidates, layerSeen, materializedOnly: false);
            }
            else
            {
                foreach (var p in layer.GetTrainableParameters())
                {
                    if (p is not null && layerSeen.Add(p))
                        layerCandidates.Add(p);
                }
            }
        }

        for (int i = 0; i < layerCandidates.Count; i++)
        {
            var p = layerCandidates[i];
            if (allowed is not null && !allowed.Contains(p))
                continue;
            if (seen.Add(p))
                result.Add(p);
        }
        if (extras is not null)
        {
            for (int i = 0; i < extras.Count; i++)
            {
                var p = extras[i];
                if (p is null || (allowed is not null && !allowed.Contains(p)))
                    continue;
                if (seen.Add(p))
                    result.Add(p);
            }
        }
        return result.ToArray();
    }

    /// <summary>
    /// AiDotNet#1331 helper: structural shape equality. We need this on the
    /// hot path where every <c>Train</c> call decides whether the persistent
    /// input/target tensors are still usable — Tensor's default
    /// <c>Equals</c> compares data, not shape, so a per-call data difference
    /// would force an unnecessary recompile.
    /// </summary>
    /// <summary>
    /// Copies one step's batch into the persistent tensor the compiled plan reads. A device-resident batch (a generated
    /// sample, a batch assembled on the device) is copied on the device into the plan's own input buffer: copying it
    /// through host spans downloaded the whole batch every step, waiting for the device to produce it, only for the
    /// plan to upload it again.
    /// </summary>
    internal static void CopyStepData(Tensor<T> source, Tensor<T> destination)
    {
        if ((source.IsGpuResident || source.HasPendingGpuData)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine engine)
        {
            ((AiDotNet.Tensors.Engines.IEngine)engine).TensorCopy(source.IsContiguous ? source : source.Contiguous(), destination);
            return;
        }
        source.Contiguous().AsSpan().CopyTo(destination.AsWritableSpan());
    }

    private static bool ShapesEqual(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    private static Tensor<T>[] CollectParameterArray(IReadOnlyList<ITrainableLayer<T>> layers)
    {
        var allParams = new List<Tensor<T>>();
        foreach (var layer in layers)
            allParams.AddRange(layer.GetTrainableParameters());
        return allParams.ToArray();
    }

    /// <summary>
    /// In-place SGD: param[i] -= lr * grad[i] for each element.
    /// Zero allocation — operates directly on the parameter backing arrays.
    /// </summary>
    private static void UpdateParametersSGD(
        Tensor<T>[] parameters, Tensor<T>[] gradients,
        T learningRate, INumericOperations<T> numOps)
    {
        if (parameters.Length != gradients.Length)
            throw new InvalidOperationException(
                $"Parameter count ({parameters.Length}) does not match gradient count ({gradients.Length}). " +
                "The compiled plan produced a different number of gradients than expected.");

        for (int i = 0; i < parameters.Length; i++)
        {
            if (gradients[i] is null) continue;

            var paramSpan = parameters[i].Data.Span;
            var gradSpan = gradients[i].AsSpan();
            // p <- p + g * (-lr), one vectorized pass.
            numOps.MultiplyAdd(paramSpan, gradSpan.Slice(0, paramSpan.Length), numOps.Negate(learningRate), paramSpan);
            // The span writes the host copy only. Without a new version a GPU plan keeps stepping on the weights it
            // uploaded first, so every step repeats the first loss and gradient.
            parameters[i].IncrementVersion();
            AiDotNetEngine.Current.InvalidatePersistentTensor(parameters[i]);
        }
    }

    // The mean reduction each distributed plan's objective traced (null: no loss that leaves targets out of its mean
    // scored it). A replay does not score again, so the token count reads the plan's own reduction, never what the
    // same loss instance scored since (another call with another target layout).
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<ICompiledTrainingPlan<T>,
        System.Runtime.CompilerServices.StrongBox<LossFunctions.MeanReductionRecord<T>?>> s_tracedReductions = new();

    private static void RecordTracedReduction(ICompiledTrainingPlan<T> plan, LossFunctions.MeanReductionRecord<T>? traced)
    {
        s_tracedReductions.Remove(plan);
        s_tracedReductions.Add(plan, new System.Runtime.CompilerServices.StrongBox<LossFunctions.MeanReductionRecord<T>?>(traced));
    }

    /// <summary>
    /// This rank's token count for a distributed step on <paramref name="plan"/>: the count the mean reduction of the
    /// loss that formed the plan's gradient divides by, so the rank weight and the gradient share one loss contract.
    /// A plan traced outside these steps (no recorded reduction) counts with the model's default loss.
    /// </summary>
    private static long CountTracedTokens(ICompiledTrainingPlan<T> plan, Tensor<T> target,
        NeuralNetworks.NeuralNetworkBase<T> distNet)
        => s_tracedReductions.TryGetValue(plan, out var traced)
            ? DistributedTraining.DistributedTapeCoordinator<T>.CountValidElements(target, traced.Value)
            : DistributedTraining.DistributedTapeCoordinator<T>.CountValidElements(target, distNet.DefaultLossFunction);

    private static T StepDistributedCompiledSgd(
        NeuralNetworks.NeuralNetworkBase<T> distNet,
        DistributedTraining.DistributedTapeCoordinator<T> distCoord,
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T> input,
        Tensor<T> target,
        T learningRate,
        Func<Tensor<T>, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss,
        INumericOperations<T> numOps,
        AiDotNet.Tensors.Engines.IEngine engine)
    {
        if (distNet.ActiveMixedPrecisionContext is not null)
        {
            return TapeTrainingStepper<T>.EagerTapeStep(
                () => computeLoss(forward(input), target),
                () => CollectDeduplicatedParameters(layers),
                ctx => ApplyCompiledSgdContextUpdate(ctx, learningRate, engine),
                input,
                target,
                (x, _) => forward(x),
                (predicted, y) => computeLoss(predicted, y),
                new TapeTrainingStepper<T>.EagerStepHooks
                {
                    Owner = distNet,
                    ModelGradientClip = distNet.MaxGradNormValue,
                });
        }

        try
        {
            InvalidateIfLayerSetChanged(layers);
            InvalidateIfSelectionChanged(null);

            bool hasNonEmpty = input.Length > 0 && target.Length > 0;
            bool shapeChanged = false;
            Tensor<T>? persistentIn = null;
            Tensor<T>? persistentTgt = null;
            if (hasNonEmpty)
            {
                (shapeChanged, persistentIn, persistentTgt) = EnsurePersistentPairForShape(input._shape, target._shape);
                input.Contiguous().AsSpan().CopyTo(persistentIn.AsWritableSpan());
                target.Contiguous().AsSpan().CopyTo(persistentTgt.AsWritableSpan());
            }

            var parameters = EnsureDistributedParametersInitialized(
                distNet,
                distCoord,
                layers,
                extraTensors: null,
                trainableSelection: null,
                forward,
                persistentIn,
                persistentTgt);

            if (!hasNonEmpty)
            {
                var (_, idleGlobalLoss, _) = distCoord.SynchronizeStepMetadata(0L, 0.0);
                T idleLossT = numOps.FromDouble(idleGlobalLoss);
                distNet.SetLastLossFromStepper(idleLossT);
                distCoord.BeginBackwardStep(parameters, 0.0);

                var emptyGrads = CurrentState.distributedGradMap
                    ??= new Dictionary<Tensor<T>, Tensor<T>>(parameters.Length, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
                emptyGrads.Clear();
                distNet.MarkDistributedMutationStarted();
                bool idleStepped = distCoord.SynchronizeUnscaleClipAndStep(
                    parameters,
                    emptyGrads,
                    optimizer: null,
                    distNet.ActiveMixedPrecisionContext,
                    restoreFp32Masters: null,
                    syncFp32MastersFromWorking: null,
                    regularizeGradients: null,
                    distNet.MaxGradNormValue,
                    ctx => ApplyCompiledSgdContextUpdate(ctx, learningRate, engine),
                    distNet.InvalidateLayerWeightCaches);
                if (idleStepped)
                    distNet.FinalizeDistributedStepPostUpdate(null);
                return idleLossT;
            }

            if (persistentIn is null || persistentTgt is null)
                throw new InvalidOperationException("Persistent input/target buffers were not initialized for non-empty distributed step.");

            var cache = _cache ??= new CompiledModelCache<T>();
            foreach (var layer in layers)
                layer.ZeroGrad();

            var compositeKey = GetOrBuildCompositeShapeKey(input._shape, target._shape, shapeChanged);
            ICompiledTrainingPlan<T> plan;
            Tensor<T> lossOutput;
            using (FirstCompiledStepAllocationScope.Enter(_configuredPlan is null || shapeChanged))
            {
                bool compiledNow = false;
                LossFunctions.MeanReductionRecord<T>? tracedReduction = null;
                using (var stepRandom = CompiledStepRandom<T>.BeginRecording())
                {
                    plan = cache.GetOrCompileTraining(
                        compositeKey,
                        () =>
                        {
                            compiledNow = true;
                            using var scoring = LossFunctions.MeanReductionCapture<T>.Begin();
                            var predicted = forward(persistentIn);
                            var traced = computeLoss(predicted, persistentTgt);
                            tracedReduction = scoring.Captured;
                            return traced;
                        },
                        parameters);
                    if (compiledNow)
                    {
                        CompiledStepRandom<T>.Attach(plan, stepRandom);
                        RecordTracedReduction(plan, tracedReduction);
                    }
                }

                if (!compiledNow)
                {
                    RefreshCompiledStochasticState(layers);
                    CompiledStepRandom<T>.RedrawFor(plan);
                }

                lossOutput = plan.Step();
            }

            double localLoss = lossOutput.Length > 0 ? numOps.ToDouble(lossOutput.Data.Span[0]) : 0.0;
            long localTokens = CountTracedTokens(plan, target, distNet);
            var (rankWeight, globalLoss, _) = distCoord.SynchronizeStepMetadata(localTokens, localLoss);
            T globalLossT = numOps.FromDouble(globalLoss);
            distNet.SetLastLossFromStepper(globalLossT);
            distCoord.BeginBackwardStep(parameters, rankWeight);

            // Before the exchange, which can scale and reduce the plan's gradients in place.
            bool reaches = LossReachesAWeight(distCoord, plan, layers, parameters, input, target, forward, computeLoss);
            var gradMap = PopulateDistributedPlanGradients(distCoord, parameters, plan.Gradients);
            distNet.MarkDistributedMutationStarted();
            bool stepped = distCoord.SynchronizeUnscaleClipAndStep(
                parameters,
                gradMap,
                optimizer: null,
                distNet.ActiveMixedPrecisionContext,
                restoreFp32Masters: null,
                syncFp32MastersFromWorking: null,
                regularizeGradients: null,
                distNet.MaxGradNormValue,
                ctx => ApplyCompiledSgdContextUpdate(ctx, learningRate, engine),
                distNet.InvalidateLayerWeightCaches,
                reaches);
            if (stepped)
                distNet.FinalizeDistributedStepPostUpdate(null);

            return globalLossT;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException && ex is not OperationCanceledException)
        {
            System.Diagnostics.Trace.TraceError(
                $"CompiledTapeTrainingStep.StepDistributedCompiledSgd failed on rank {distCoord.Rank}: {ex}");
            throw;
        }
    }

    private static bool TryStepDistributedCompiledPlan(
        NeuralNetworks.NeuralNetworkBase<T> distNet,
        DistributedTraining.DistributedTapeCoordinator<T> distCoord,
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T> input,
        Tensor<T> target,
        Func<Tensor<T>, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss,
        double maxGradNorm,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? eagerOptimizer,
        IReadOnlyList<Tensor<T>>? extraTensors,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients,
        IReadOnlyCollection<Tensor<T>>? trainableSelection,
        System.Runtime.CompilerServices.StrongBox<Tensor<T>?>? deferredLoss,
        bool verifyDistributedReplay,
        double? distributedEagerReplayLoss,
        double distributedReplayTolerance,
        DistributedFusedConfig fusedConfig,
        FusedMixedPrecision? mixedPrecision,
        out T lossValue)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        lossValue = numOps.Zero;
        if (deferredLoss is not null) deferredLoss.Value = null;
        CurrentState.distributedReplayDisagreementReason = null;
        CurrentState.distributedReplayEvaluated = false;

        // Mixed precision has no reference path here (the coordinator's mixed precision is the eager tape's), so it runs
        // only with the update in the plan, whose loss scaler checks the reduced gradient (every rank's verdict alike).
        bool planMixedPrecision = mixedPrecision is not null && distCoord.CompiledOptimizerUpdate;
        if (distNet.ActiveMixedPrecisionContext is not null && !planMixedPrecision)
        {
            Fd("distributed compiled step declined: mixed precision active");
            return false;
        }

        if (eagerOptimizer is null)
        {
            Fd("distributed compiled step requires an eagerOptimizer instance");
            return false;
        }

        bool collectivesStarted = false;
        try
        {
            InvalidateIfLayerSetChanged(layers);
            InvalidateIfSelectionChanged(trainableSelection);

            bool hasNonEmpty = input.Length > 0 && target.Length > 0;
            bool shapeChanged = false;
            Tensor<T>? persistentIn = null;
            Tensor<T>? persistentTgt = null;
            if (hasNonEmpty)
            {
                (shapeChanged, persistentIn, persistentTgt) = EnsurePersistentPairForShape(input._shape, target._shape);
                input.Contiguous().AsSpan().CopyTo(persistentIn.AsWritableSpan());
                target.Contiguous().AsSpan().CopyTo(persistentTgt.AsWritableSpan());
            }

            collectivesStarted = true;
            var parameters = EnsureDistributedParametersInitialized(
                distNet,
                distCoord,
                layers,
                extraTensors,
                trainableSelection,
                forward,
                persistentIn,
                persistentTgt);
            collectivesStarted = false;

            var engaged = CurrentState.distributedCompiledUpdate as DistributedCompiledUpdate;
            if (!hasNonEmpty && engaged?.Plan is { } idlePlan)
            {
                // Engaged and idle: the step still has to apply the global gradient on this rank. The last plan runs on
                // its last batch with weight 0 (no tokens), so it contributes nothing to the sum and gets the same update.
                collectivesStarted = true;
                lossValue = RunDistributedCompiledUpdate(distNet, distCoord, idlePlan, parameters, eagerOptimizer,
                    fusedConfig, mixedPrecision, maxGradNorm, localTokens: 0, verifyDistributedReplay, distributedEagerReplayLoss,
                    distributedReplayTolerance, onGradients);
                distCoord.RecordWhetherAWeightWasReached(reachedHere: false);
                CurrentState.planOptimizerStep = -2;
                _fusedStepCount++;
                return true;
            }

            if (!hasNonEmpty)
            {
                collectivesStarted = true;
                if (engaged is null && distCoord.CompiledOptimizerUpdate)
                {
                    AgreeOnDistributedCompiledUpdate(distCoord, localReady: false);
                    if (planMixedPrecision)
                        throw new InvalidOperationException(
                            "Mixed-precision data-parallel training runs only with the update in the compiled plan, which this "
                            + "rank cannot engage without a batch on the first step.");
                }
                if (verifyDistributedReplay
                    && !VerifyDistributedReplayAgreement(
                        distCoord,
                        numOps,
                        hasLocalSample: false,
                        localCompiledLoss: 0.0,
                        distributedEagerReplayLoss,
                        distributedReplayTolerance))
                {
                    return false;
                }

                var (_, idleGlobalLoss, _) = distCoord.SynchronizeStepMetadata(0L, 0.0);
                T idleLossT = numOps.FromDouble(idleGlobalLoss);
                distNet.SetLastLossFromStepper(idleLossT);
                distCoord.BeginBackwardStep(parameters, 0.0);

                var emptyGrads = CurrentState.distributedGradMap
                    ??= new Dictionary<Tensor<T>, Tensor<T>>(parameters.Length, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
                emptyGrads.Clear();
                distNet.MarkDistributedMutationStarted();
                bool idleStepped = distCoord.SynchronizeUnscaleClipAndStep(
                    parameters,
                    emptyGrads,
                    eagerOptimizer,
                    distNet.ActiveMixedPrecisionContext,
                    restoreFp32Masters: null,
                    syncFp32MastersFromWorking: null,
                    distNet.GetDistributedOptimizerRegularizer(eagerOptimizer),
                    maxGradNorm,
                    ctx => distNet.ExecuteDistributedOptimizerContextStep(ctx, eagerOptimizer, parameters),
                    distNet.InvalidateLayerWeightCaches);
                if (idleStepped)
                    distNet.FinalizeDistributedStepPostUpdate(eagerOptimizer);

                onGradients?.Invoke(emptyGrads);
                lossValue = idleLossT;
                CurrentState.planOptimizerStep = -2;
                _fusedStepCount++;
                return true;
            }

            if (persistentIn is null || persistentTgt is null)
                throw new InvalidOperationException("Persistent input/target buffers were not initialized for non-empty distributed step.");

            var cache = _cache ??= new CompiledModelCache<T>();
            foreach (var layer in layers)
                layer.ZeroGrad();

            var compositeKey = GetOrBuildCompositeShapeKey(input._shape, target._shape, shapeChanged);
            ICompiledTrainingPlan<T> plan;
            Tensor<T> lossOutput;
            // Thread-scoped: this block runs collectives (see EnterOnThisThread).
            using (FirstCompiledStepAllocationScope.EnterOnThisThread(_configuredPlan is null || shapeChanged))
            {
                bool compiledNow = false;
                LossFunctions.MeanReductionRecord<T>? tracedReduction = null;
                using (var stepRandom = CompiledStepRandom<T>.BeginRecording())
                {
                    plan = cache.GetOrCompileTraining(
                        compositeKey,
                        () =>
                        {
                            compiledNow = true;
                            using var scoring = LossFunctions.MeanReductionCapture<T>.Begin();
                            var predicted = forward(persistentIn);
                            var traced = computeLoss(predicted, persistentTgt);
                            tracedReduction = scoring.Captured;
                            return traced;
                        },
                        parameters);
                    if (compiledNow)
                    {
                        CompiledStepRandom<T>.Attach(plan, stepRandom);
                        RecordTracedReduction(plan, tracedReduction);
                    }
                }

                if (!compiledNow)
                {
                    RefreshCompiledStochasticState(layers);
                    CompiledStepRandom<T>.RedrawFor(plan);
                }

                bool useInPlanUpdate = engaged is not null;
                if (!useInPlanUpdate && distCoord.CompiledOptimizerUpdate)
                {
                    collectivesStarted = true;
                    bool eligible = DistributedCompiledUpdateEligible(distNet, distCoord, eagerOptimizer, fusedConfig, mixedPrecision);
                    // Mixed precision engages from the first step: there is no reference step to run before it.
                    useInPlanUpdate = AgreeOnDistributedCompiledUpdate(distCoord,
                        localReady: eligible && (planMixedPrecision || (!compiledNow && !verifyDistributedReplay)));
                    if (!useInPlanUpdate)
                        Fd($"distributed in-plan update not engaged this step (traced now={compiledNow}, replay check="
                            + $"{verifyDistributedReplay}, eligible={eligible}, every rank ready=false)");
                    if (!useInPlanUpdate && planMixedPrecision)
                        throw new InvalidOperationException(
                            "Mixed-precision data-parallel training runs only with the update in the compiled plan, and not "
                            + "every rank could engage it this step (a rank without a batch or an ineligible configuration).");
                }
                if (useInPlanUpdate)
                {
                    collectivesStarted = true;
                    long tokens = CountTracedTokens(plan, target, distNet);
                    lossValue = RunDistributedCompiledUpdate(distNet, distCoord, plan, parameters, eagerOptimizer,
                        fusedConfig, mixedPrecision, maxGradNorm, tokens, verifyDistributedReplay, distributedEagerReplayLoss,
                        distributedReplayTolerance, onGradients);
                    distCoord.RecordWhetherAWeightWasReached(
                        LossReachesAWeight(distCoord, plan, layers, parameters, input, target, forward, computeLoss));
                    _configuredPlan = plan;
                    CurrentState.planOptimizerStep = -2;
                    _fusedStepCount++;
                    return true;
                }

                // Execute compiled forward + backward ONLY (ConfigureOptimizer is intentionally omitted so
                // per-rank gradients are reduced via DistributedTapeCoordinator ahead of clipping and stepping).
                lossOutput = plan.Step();
            }

            double localLoss = lossOutput.Length > 0 ? numOps.ToDouble(lossOutput.Data.Span[0]) : 0.0;
            collectivesStarted = true;
            if (verifyDistributedReplay
                && !VerifyDistributedReplayAgreement(
                    distCoord,
                    numOps,
                    hasLocalSample: true,
                    localCompiledLoss: localLoss,
                    distributedEagerReplayLoss,
                    distributedReplayTolerance))
            {
                return false;
            }

            long localTokens = CountTracedTokens(plan, target, distNet);
            var (rankWeight, globalLoss, _) = distCoord.SynchronizeStepMetadata(localTokens, localLoss);
            if (s_fusedDebug)
                Fd($"distributed reference step: eager lr {eagerOptimizer.GetCurrentLearningRate():G9}, global loss {globalLoss:G9}, tokens {localTokens}");
            T globalLossT = numOps.FromDouble(globalLoss);
            distNet.SetLastLossFromStepper(globalLossT);
            distCoord.BeginBackwardStep(parameters, rankWeight);

            // Before the exchange, which can scale and reduce the plan's gradients in place.
            bool reaches = LossReachesAWeight(distCoord, plan, layers, parameters, input, target, forward, computeLoss);
            var gradMap = PopulateDistributedPlanGradients(distCoord, parameters, plan.Gradients);
            distNet.MarkDistributedMutationStarted();
            bool stepped = distCoord.SynchronizeUnscaleClipAndStep(
                parameters,
                gradMap,
                eagerOptimizer,
                distNet.ActiveMixedPrecisionContext,
                restoreFp32Masters: null,
                syncFp32MastersFromWorking: null,
                distNet.GetDistributedOptimizerRegularizer(eagerOptimizer),
                maxGradNorm,
                ctx => distNet.ExecuteDistributedOptimizerContextStep(ctx, eagerOptimizer, parameters),
                distNet.InvalidateLayerWeightCaches,
                reaches);
            if (stepped)
                distNet.FinalizeDistributedStepPostUpdate(eagerOptimizer);

            onGradients?.Invoke(gradMap);
            _configuredPlan = plan;
            CurrentState.planOptimizerStep = -2;
            lossValue = globalLossT;
            _fusedStepCount++;
            return true;
        }
        catch (Exception ex) when (!collectivesStarted && ex is not OutOfMemoryException && ex is not OperationCanceledException)
        {
            _lastFallbackException = ex;
            Fd($"DISTRIBUTED COMPILED EXCEPTION {ex.GetType().Name}: {ex.Message}");
            System.Diagnostics.Trace.TraceWarning(
                $"CompiledTapeTrainingStep.TryStepDistributedCompiledPlan failed, falling back to eager: {ex}");
            _configuredPlan = null;
            CurrentState.mixedPrecisionSignature = null;
            CurrentState.lossScaledPlan = null;
            CurrentState.planOptimizerStep = -1;
            return false;
        }
    }

    private static Tensor<T>[] EnsureDistributedParametersInitialized(
        NeuralNetworks.NeuralNetworkBase<T> distNet,
        DistributedTraining.DistributedTapeCoordinator<T> distCoord,
        IReadOnlyList<ITrainableLayer<T>> layers,
        IReadOnlyList<Tensor<T>>? extraTensors,
        IReadOnlyCollection<Tensor<T>>? trainableSelection,
        Func<Tensor<T>, Tensor<T>> forward,
        Tensor<T>? persistentIn,
        Tensor<T>? persistentTgt)
    {
        if (_cachedParameters is { } alreadyCached)
        {
            distCoord.EnsureInitialParametersSynchronized(alreadyCached, distNet.InvalidateLayerWeightCaches);
            return alreadyCached;
        }

        int[]? localInShape = persistentIn?._shape;
        int[]? localTgtShape = persistentTgt?._shape;
        if (distCoord.CoordinateLazyWarmupShapes(
                localNeedsWarmup: true,
                localInShape,
                localTgtShape,
                out var donorInShape,
                out var donorTgtShape))
        {
            if (persistentIn is not null && persistentTgt is not null)
            {
                WarmupLayersInInferenceMode(layers, persistentIn, persistentTgt, forward);
            }
            else if (donorInShape is not null && donorTgtShape is not null)
            {
                WarmupLayersInInferenceMode(layers, new Tensor<T>(donorInShape), new Tensor<T>(donorTgtShape), forward);
            }

            var collected = extraTensors is null && trainableSelection is null
                ? CollectDeduplicatedParameters(layers)
                : CollectDeduplicatedParametersWithExtras(layers, extraTensors, trainableSelection);
            _cachedParameters = collected;
            RememberLayerSet(layers);
            RememberSelection(trainableSelection);
            distCoord.EnsureInitialParametersSynchronized(collected, distNet.InvalidateLayerWeightCaches);
            return collected;
        }

        var fallbackCollected = extraTensors is null && trainableSelection is null
            ? CollectDeduplicatedParameters(layers)
            : CollectDeduplicatedParametersWithExtras(layers, extraTensors, trainableSelection);
        if (!distNet.HasLazyUninitializedLayers())
        {
            _cachedParameters = fallbackCollected;
            RememberLayerSet(layers);
            RememberSelection(trainableSelection);
        }

        distCoord.EnsureInitialParametersSynchronized(fallbackCollected, distNet.InvalidateLayerWeightCaches);
        return fallbackCollected;
    }

    private static bool VerifyDistributedReplayAgreement(
        DistributedTraining.DistributedTapeCoordinator<T> distCoord,
        INumericOperations<T> numOps,
        bool hasLocalSample,
        double localCompiledLoss,
        double? expectedLocalEagerLoss,
        double tolerance)
    {
        bool localEvaluated = hasLocalSample && expectedLocalEagerLoss.HasValue;
        bool localAgree = true;
        string? localMismatch = null;
        if (localEvaluated)
        {
            double eagerVal = expectedLocalEagerLoss.GetValueOrDefault();
            double scale = Math.Max(1.0, Math.Max(Math.Abs(eagerVal), Math.Abs(localCompiledLoss)));
            localAgree = (double.IsNaN(eagerVal) && double.IsNaN(localCompiledLoss))
                || Math.Abs(eagerVal - localCompiledLoss) <= tolerance * scale;
            if (!localAgree)
            {
                localMismatch = "the compiled plan's loss on new data (" + localCompiledLoss.ToString("G6")
                    + ") disagrees with the eager forward (" + eagerVal.ToString("G6") + "): the training forward "
                    + "depends on more than its input tensor (a host-side read or captured per-step state), so the "
                    + "replay was aborted before updating weights and training continues on the eager tape";
            }
        }

        bool globalAgree = localAgree;
        bool anyEvaluated = localEvaluated;
        if (distCoord.WorldSize > 1)
        {
            var verdict = new Vector<T>(2);
            {
                Span<T> writeSpan = verdict.AsWritableSpan();
                writeSpan[0] = numOps.FromDouble(localAgree ? 1.0 : 0.0);
                writeSpan[1] = numOps.FromDouble(localEvaluated ? 0.0 : 1.0);
            }

            distCoord.Backend.AllReduce(verdict, DistributedTraining.ReductionOperation.Min);
            ReadOnlySpan<T> readSpan = verdict.AsSpan();
            globalAgree = numOps.ToDouble(readSpan[0]) >= 0.5;
            anyEvaluated = numOps.ToDouble(readSpan[1]) < 0.5;
        }

        if (!globalAgree)
        {
            CurrentState.distributedReplayDisagreementReason = localMismatch
                ?? "a peer distributed rank detected a replay loss disagreement between the compiled plan and eager forward; "
                + "all ranks aborted the replay in lockstep and continue on the eager tape";
            CurrentState.distributedReplayEvaluated = true;
            _configuredPlan = null;
            CurrentState.mixedPrecisionSignature = null;
            CurrentState.lossScaledPlan = null;
            CurrentState.planOptimizerStep = -1;
            return false;
        }

        CurrentState.distributedReplayEvaluated = anyEvaluated;
        return true;
    }

    private static (bool ShapeChanged, Tensor<T> PersistentInput, Tensor<T> PersistentTarget) EnsurePersistentPairForShape(
        int[] inputShape,
        int[] targetShape)
    {
        if (_persistentInput is { } currentIn
            && _persistentTarget is { } currentTgt
            && ShapesEqual(currentIn._shape, inputShape)
            && ShapesEqual(currentTgt._shape, targetShape))
        {
            return (false, currentIn, currentTgt);
        }

        var list = _persistentByShape ??= new List<(Tensor<T> Input, Tensor<T> Target)>();
        for (int i = 0; i < list.Count; i++)
        {
            var pair = list[i];
            if (ShapesEqual(pair.Input._shape, inputShape) && ShapesEqual(pair.Target._shape, targetShape))
            {
                _persistentInput = pair.Input;
                _persistentTarget = pair.Target;
                return (false, pair.Input, pair.Target);
            }
        }

        if (list.Count >= MaxBatchShapesPerLifecycle)
        {
            _cache?.Invalidate();
            _cache = new CompiledModelCache<T>();
            list.Clear();
        }

        var createdIn = new Tensor<T>((int[])inputShape.Clone());
        var createdTgt = new Tensor<T>((int[])targetShape.Clone());
        list.Add((createdIn, createdTgt));
        _persistentInput = createdIn;
        _persistentTarget = createdTgt;
        return (true, createdIn, createdTgt);
    }

    /// <summary>Puts the layers of a training step in inference mode for a sizing forward.</summary>
    /// <returns>The layers that already were: a frozen backbone, whose batch norms must keep their statistics.</returns>
    internal static HashSet<ITrainableLayer<T>> EnterInferenceMode(IReadOnlyList<ITrainableLayer<T>> layers)
    {
        // Read before the first change, which a composite layer passes on to its children.
        var held = new HashSet<ITrainableLayer<T>>(layers.Where(layer => layer is LayerBase<T> { InTrainingMode: false }));
        for (int i = 0; i < layers.Count; i++) layers[i].SetTrainingMode(false);
        return held;
    }

    /// <summary>Puts the layers back in training mode, except the ones <see cref="EnterInferenceMode"/> named.</summary>
    internal static void RestoreTrainingMode(IReadOnlyList<ITrainableLayer<T>> layers, HashSet<ITrainableLayer<T>> heldInEvaluation)
    {
        for (int i = 0; i < layers.Count; i++) layers[i].SetTrainingMode(!heldInEvaluation.Contains(layers[i]));
    }

    private static void WarmupLayersInInferenceMode(
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T> persistentInput,
        Tensor<T> persistentTarget,
        Func<Tensor<T>, Tensor<T>> forward)
    {
        var heldInEvaluation = EnterInferenceMode(layers);
        try
        {
            using var noDraws = CompiledStepRandom<T>.SuppressDraws();
            forward(LazyInitializationSample(persistentInput, persistentTarget, t_leadingAxisIsBatch));
        }
        finally
        {
            RestoreTrainingMode(layers, heldInEvaluation);
        }
    }

    private static bool CompositeShapeKeyMatches(int[] cached, int[] inputShape, int[] targetShape)
    {
        if (cached.Length != inputShape.Length + 1 + targetShape.Length || cached[inputShape.Length] != -1)
        {
            return false;
        }

        for (int i = 0; i < inputShape.Length; i++)
        {
            if (cached[i] != inputShape[i])
            {
                return false;
            }
        }

        int targetOffset = inputShape.Length + 1;
        for (int i = 0; i < targetShape.Length; i++)
        {
            if (cached[targetOffset + i] != targetShape[i])
            {
                return false;
            }
        }

        return true;
    }

    private static int[] GetOrBuildCompositeShapeKey(int[] inputShape, int[] targetShape, bool shapeChanged)
    {
        if (!shapeChanged
            && CurrentState.cachedCompositeShapeKey is { } cached
            && CompositeShapeKeyMatches(cached, inputShape, targetShape))
        {
            return cached;
        }

        int expectedLength = inputShape.Length + 1 + targetShape.Length;
        var compositeKey = new int[expectedLength];
        Array.Copy(inputShape, 0, compositeKey, 0, inputShape.Length);
        compositeKey[inputShape.Length] = -1;
        Array.Copy(targetShape, 0, compositeKey, inputShape.Length + 1, targetShape.Length);
        CurrentState.cachedCompositeShapeKey = compositeKey;
        return compositeKey;
    }

    // A plan has a buffer of zeros for a weight its loss does not reach, so only the eager tape can tell that from a zero
    // gradient. Asked only while no rank has reached a weight and every gradient of this step is zero.
    private static bool LossReachesAWeight(
        DistributedTraining.DistributedTapeCoordinator<T> distCoord,
        ICompiledTrainingPlan<T> plan,
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T>[] parameters,
        Tensor<T> input,
        Tensor<T> target,
        Func<Tensor<T>, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss)
    {
        if (distCoord.AGradientReachedAWeight) return true;
        if (plan.Gradients is { } planned && FusedTrainingSession<T>.AnyGradientNonZero(planned)) return true;

        return FusedTrainingSession<T>.WithoutAdvancingStepState(layers, parameters, () =>
        {
            using var noDraws = CompiledStepRandom<T>.SuppressDraws();
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>();
            var loss = computeLoss(forward(input), target);
            var gradients = tape.ComputeGradients(loss, parameters);
            return parameters.Any(gradients.ContainsKey);
        });
    }

    private static Dictionary<Tensor<T>, Tensor<T>> PopulateDistributedPlanGradients(
        DistributedTraining.DistributedTapeCoordinator<T> distCoord,
        Tensor<T>[] parameters,
        Tensor<T>[]? planGradients)
    {
        var gradMap = CurrentState.distributedGradMap
            ??= new Dictionary<Tensor<T>, Tensor<T>>(parameters.Length, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        gradMap.Clear();
        if (planGradients is null) return gradMap;
        int count = Math.Min(parameters.Length, planGradients.Length);
        bool multiRank = distCoord.WorldSize > 1;
        for (int i = 0; i < count; i++)
        {
            var param = parameters[i];
            var grad = planGradients[i];
            if (param is null || grad is null || grad.Length == 0 || gradMap.ContainsKey(param)) continue;
            if (multiRank)
            {
                distCoord.OnParameterGradientReady(param, grad);
                gradMap[param] = distCoord.GetOrCreateGradientSlot(param);
            }
            else
            {
                gradMap[param] = distCoord.CopyIntoGradientSlot(param, grad);
            }
        }
        return gradMap;
    }

    private static void ApplyCompiledSgdContextUpdate(
        AiDotNet.Tensors.Engines.Autodiff.TapeStepContext<T> ctx,
        T learningRate,
        AiDotNet.Tensors.Engines.IEngine engine)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        for (int i = 0; i < ctx.Parameters.Count; i++)
        {
            var param = ctx.Parameters[i];
            if (param is null || !ctx.Gradients.TryGetValue(param, out var grad) || grad is null || grad.Length == 0)
                continue;
            engine.TensorSubtractInPlace(param, engine.TensorMultiplyScalar(grad, learningRate));
        }
    }
}

/// <summary>
/// The compiled forward and backward of one training step, without an optimizer update: the plan computes the loss and
/// every parameter's gradient, and the caller hands them to an optimizer that has no fused kernel (its own
/// <c>Step(TapeStepContext)</c>). The optimizer's state stays in the optimizer, so a later step may run on the eager
/// tape without losing anything.
/// </summary>
/// <remarks>
/// One instance per model. A plan is compiled per (input, target) shape and replayed while the layer set and the
/// parameter surface stay the same; the batch is copied into persistent tensors the plan reads, as the fused path does.
/// </remarks>
internal sealed class CompiledGradientsStep<T> : IDisposable
{
    private CompiledModelCache<T>? _cache;
    private readonly Dictionary<string, (Tensor<T> Input, Tensor<T> Target)> _persistent = new(StringComparer.Ordinal);
    private Tensor<T>[]? _parameters;
    private ITrainableLayer<T>[]? _layers;
    private long _surfaceEpoch;
    // Why compiling failed; null while compiled gradients are in use.
    private string? _failure;
    // The optimizer the plans were compiled for: an optimizer that needs layer statistics hooks the backward while the
    // plan compiles (the beforeCompile callback), so a plan compiled for another optimizer cannot serve it.
    private WeakReference<object>? _optimizer;
    private long _layerStatisticsGeneration;

    // Distinct (input, target) shapes kept at once. Training cycles through a full batch and a last short batch, so a few
    // shapes cover it; a run with more distinct shapes drops every plan and buffer and starts again, which bounds the
    // persistent batch buffers as well as the plans.
    internal const int MaxShapes = 4;

    /// <summary>Why the last step did not run compiled, or null when it did.</summary>
    internal string? LastMissReason { get; private set; }

    /// <summary>Steps that ran compiled.</summary>
    internal long CompiledStepCount { get; private set; }

    /// <summary>Whether the loss of the current plans reaches a weight; null until a step has shown it. Forgotten with the plans.</summary>
    internal bool? LossReachesAWeight { get; set; }

    /// <summary>
    /// Runs the compiled forward and backward for <paramref name="request"/>'s batch.
    /// <paramref name="beforeCompile"/> sees the parameters before a plan is compiled over them.
    /// </summary>
    internal bool TryStep(
        FusedTrainingStepRequest<T> request,
        Action<IReadOnlyList<Tensor<T>>>? beforeCompile,
        out Tensor<T>[] parameters,
        out Dictionary<Tensor<T>, Tensor<T>> gradients,
        out Tensor<T> loss)
    {
        parameters = Array.Empty<Tensor<T>>();
        gradients = new Dictionary<Tensor<T>, Tensor<T>>(Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        loss = Tensor<T>.Empty();
        LastMissReason = null;
        if (_failure is not null)
            return Miss("compiled gradients disabled after a failed compile: " + _failure);
        if (!AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation)
            return Miss("TensorCodecOptions.EnableCompilation = false");
        if (request.ClosureObjective is not null)
            return Miss("a closure objective runs on the eager tape");

        var layers = request.Layers;
        long generation = (request.Optimizer as Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)?.LayerStatisticsGeneration ?? 0;
        if (_optimizer is not null && (!_optimizer.TryGetTarget(out var compiledFor) || !ReferenceEquals(compiledFor, request.Optimizer)
            || generation != _layerStatisticsGeneration))
            Reset();
        if (LayersChanged(layers))
            Reset();
        else if (_parameters is not null && _surfaceEpoch != NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch)
        {
            // The epoch is process-wide: a layer of any model that registers or materializes a parameter advances it
            // (an evaluation copy between epochs did, recompiling every plan once per epoch). Recompile only when this
            // model's own parameter tensors changed.
            var current = CompiledTapeTrainingStep<T>.FusedParameterOrder(layers, request.ExtraParameters, request.Selection);
            if (SameTensors(current, _parameters)) _surfaceEpoch = NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;
            else Reset();
        }

        string key = ShapeKey(request.Input._shape, request.Target._shape);
        if (!_persistent.ContainsKey(key) && _persistent.Count >= MaxShapes)
            Reset();   // retires the plans before the buffers they read
        bool traces = _parameters is null;
        if (!_persistent.TryGetValue(key, out var persistent))
        {
            traces = true;
            persistent = (new Tensor<T>(request.Input._shape), new Tensor<T>(request.Target._shape));
            _persistent[key] = persistent;
        }
        CompiledTapeTrainingStep<T>.CopyStepData(request.Input, persistent.Input);
        CompiledTapeTrainingStep<T>.CopyStepData(request.Target, persistent.Target);

        bool compiledThisCall = false;
        RefusedTraceUndo<T>? undo = null;
        try
        {
            if (_parameters is null)
            {
                layers = SizeLazyLayers(request, persistent);
                _parameters = CompiledTapeTrainingStep<T>.FusedParameterOrder(layers, request.ExtraParameters, request.Selection);
                _layers = layers.ToArray();
                _surfaceEpoch = NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;
            }
            _optimizer = new WeakReference<object>(request.Optimizer);
            _layerStatisticsGeneration = generation;

            var cache = _cache ??= new CompiledModelCache<T>();
            foreach (var layer in layers)
                layer.ZeroGrad();

            ICompiledTrainingPlan<T> plan;
            var trainedParameters = _parameters;
            if (traces) undo = new RefusedTraceUndo<T>(layers, request.StepState, trainedParameters);
            using (var stepRandom = CompiledStepRandom<T>.BeginRecording())
            {
                plan = cache.GetOrCompileTraining(
                    CompositeShape(request.Input._shape, request.Target._shape),
                    () =>
                    {
                        compiledThisCall = true;
                        beforeCompile?.Invoke(trainedParameters);
                        return CompiledTapeTrainingStep<T>.TraceStepObjective(
                            () => request.ComputeLoss(request.Forward(persistent.Input), persistent.Target));
                    },
                    trainedParameters);
                if (compiledThisCall)
                    CompiledStepRandom<T>.Attach(plan, stepRandom);
            }
            if (!compiledThisCall)
                CompiledStepRandom<T>.RedrawFor(plan);

            loss = plan.Step();
            var planGradients = plan.Gradients;
            for (int i = 0; i < trainedParameters.Length && i < planGradients.Length; i++)
                if (planGradients[i] is { } gradient)
                    gradients[trainedParameters[i]] = gradient;
            parameters = trainedParameters;
            CompiledStepCount++;
            return true;
        }
        catch (Exception ex) when (ex is NotSupportedException or InvalidOperationException or ArgumentException)
        {
            // The plan cannot represent this model; the eager tape keeps training it, with the optimizer's state intact.
            _failure = $"compile or replay failed ({ex.GetType().Name}: {ex.Message})";
            if (undo is not null) request.RetryDraws = undo.Undo();
            Reset();
            return Miss(_failure);
        }
        finally
        {
            undo?.Dispose();
        }
    }

    private bool Miss(string reason)
    {
        LastMissReason = reason;
        return false;
    }

    // Runs the forward once in inference mode, without per-step random draws, so lazily sized layers create their
    // parameters before they are collected; returns the layer set as it stands afterwards.
    private static IReadOnlyList<ITrainableLayer<T>> SizeLazyLayers(
        FusedTrainingStepRequest<T> request, (Tensor<T> Input, Tensor<T> Target) persistent)
    {
        var layers = request.Layers;
        if (layers.Count == 0) return layers;
        var heldInEvaluation = CompiledTapeTrainingStep<T>.EnterInferenceMode(layers);
        try
        {
            using var noDraws = CompiledStepRandom<T>.SuppressDraws();
            using var sizingScope = AiDotNet.Tensors.Engines.TensorScope.Begin();
            request.Forward(CompiledTapeTrainingStep<T>.LazyInitializationSample(
                persistent.Input, persistent.Target, CompiledTapeTrainingStep<T>.LeadingAxisIsBatchOnThisThread));
            if (request.LayersAfterLazyInitialization?.Invoke() is { Count: > 0 } sized)
                layers = sized;
            foreach (var kept in CompiledTapeTrainingStep<T>.FusedParameterOrder(layers, request.ExtraParameters, null))
                sizingScope.Keep(kept);
            CompiledTapeTrainingStep<T>.KeepRegisteredBuffers(layers, sizingScope);
        }
        finally
        {
            CompiledTapeTrainingStep<T>.RestoreTrainingMode(layers, heldInEvaluation);
        }
        return layers;
    }

    private bool LayersChanged(IReadOnlyList<ITrainableLayer<T>> layers)
    {
        if (_layers is null) return false;
        if (_layers.Length != layers.Count) return true;
        for (int i = 0; i < _layers.Length; i++)
            if (!ReferenceEquals(_layers[i], layers[i])) return true;
        return false;
    }

    private static bool SameTensors(Tensor<T>[] a, Tensor<T>[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
            if (!ReferenceEquals(a[i], b[i])) return false;
        return true;
    }

    private static string ShapeKey(int[] input, int[] target)
        => string.Join(",", input) + "|" + string.Join(",", target);

    // The cache keys plans by one shape; input and target are joined with a -1 separator, as the fused path does.
    private static int[] CompositeShape(int[] input, int[] target)
    {
        var composite = new int[input.Length + 1 + target.Length];
        Array.Copy(input, composite, input.Length);
        composite[input.Length] = -1;
        Array.Copy(target, 0, composite, input.Length + 1, target.Length);
        return composite;
    }

    /// <summary>Drops every compiled plan and the collected parameters (the next step recompiles).</summary>
    internal void Reset()
    {
        _cache?.Dispose();
        _cache = null;
        _persistent.Clear();
        _parameters = null;
        _layers = null;
        _optimizer = null;
        LossReachesAWeight = null;
    }

    /// <summary>Drops every compiled plan; called when a plan's capture settings change (a restored checkpoint).</summary>
    internal void Invalidate() => Reset();

    public void Dispose() => Reset();
}
