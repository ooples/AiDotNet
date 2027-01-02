using AiDotNet.Helpers;
using AiDotNet.Caching;
using AiDotNet.Attributes;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Data.Sampling;
using AiDotNet.Engines;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.MixedPrecision;
// Alias the namespace because `Regularization` is also a property name on the
// base class, which would otherwise shadow the namespace at member-access sites.
using RegularizationNs = AiDotNet.Regularization;
// 0.68.0 of AiDotNet.Tensors introduced its own MixedPrecisionConfig under
// Engines.Autodiff (the engine-side fp16/bf16 mixed-precision plumbing the
// repo asked for in ooples/AiDotNet.Tensors#276). Alias the local one to a
// distinct name so the two coexist without ambiguity at every reference.
using LocalMixedPrecisionConfig = AiDotNet.MixedPrecision.MixedPrecisionConfig;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Autodiff;
using System.Collections.Concurrent;
using System.Globalization;
using System.Reflection;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Optimizers;

/// <summary>
/// Represents a base class for gradient-based optimization algorithms.
/// </summary>
/// <remarks>
/// <para>
/// Gradient-based optimizers use the gradient of the loss function to update the model parameters
/// in a direction that minimizes the loss. This base class provides common functionality for
/// various gradient-based optimization techniques.
/// </para>
/// <para><b>For Beginners:</b> Think of gradient-based optimization like finding the bottom of a valley:
/// 
/// - You start at a random point on a hilly landscape (your initial model parameters)
/// - You look around to see which way is steepest downhill (calculate the gradient)
/// - You take a step in that direction (update the parameters)
/// - You repeat this process until you reach the bottom of the valley (optimize the model)
/// 
/// This approach helps the model learn by gradually adjusting its parameters to minimize errors.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
public abstract class GradientBasedOptimizerBase<T, TInput, TOutput> : OptimizerBase<T, TInput, TOutput>, IGradientBasedOptimizer<T, TInput, TOutput>, IFunctionOptimizer<T>,
    ISavedScheduleReceiver
{
    /// <summary>
    /// Whether <paramref name="backing"/> holds all <paramref name="length"/> elements from <paramref name="offset"/>.
    /// The writable host accessor does not materialize a streamed weight, so a parameter that weight streaming has
    /// paged out exposes storage shorter than its logical length (often empty). A fused host step must leave that
    /// one to the tensor-op path, which rehydrates it; writing through the short array throws or drops the update.
    /// </summary>
    private protected static bool CoversHostRange<TElement>(
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] TElement[]? backing, int offset, int length)
        => backing is not null && offset >= 0 && backing.Length - offset >= length;

    /// <summary>
    /// Options specific to gradient-based optimization algorithms.
    /// </summary>
    protected GradientBasedOptimizerOptions<T, TInput, TOutput> GradientOptions;

    // Model snapshots the cache evicted unheld, ready to take the next evaluation's state by copy instead of a fresh
    // DeepCopy (one model's worth of new arrays per epoch). Only snapshots this optimizer issued are taken back.
    private readonly Stack<IFullModel<T, TInput, TOutput>> _recycledSnapshots = new();
    // Replaced, not kept, at each run's end: a cache the caller keeps can still hold this run's snapshots, and a later
    // run must not take one of those (the run's result may be one of them) back for reuse.
    private System.Runtime.CompilerServices.ConditionalWeakTable<IFullModel<T, TInput, TOutput>, object>
        _issuedSnapshots = new();
    private static readonly object IssuedSnapshotMarker = new();
    private const int MaxRecycledSnapshots = 2;
    private DefaultModelCache<T, TInput, TOutput>? _observedCache;

    /// <summary>
    /// A gradient-based optimizer follows one trajectory: its step data lives only in the model cache and the best
    /// slot. So a snapshot the cache evicts, that the cache never handed out and that is not the best solution, is
    /// referenced by nothing else, and its storage takes the next snapshot by copy.
    /// </summary>
    private protected override IFullModel<T, TInput, TOutput> SnapshotSolution(IFullModel<T, TInput, TOutput> solution)
    {
        ObserveCacheEvictions();
        while (_recycledSnapshots.Count > 0)
        {
            var reused = _recycledSnapshots.Pop();
            if (ReferenceEquals(reused, solution) || ReferenceEquals(reused, BestSolutionReference)) continue;
            if (TryCopyStateInto(solution, reused)) return reused;
        }

        var snapshot = base.SnapshotSolution(solution);
        _issuedSnapshots.GetValue(snapshot, static _ => IssuedSnapshotMarker);
        return snapshot;
    }

    /// <summary>
    /// Releases the run's model snapshots as an optimization run ends. The cached step data and the recycled snapshots
    /// only serve evaluations of this run: a single trajectory never returns to an earlier point once it has moved on,
    /// and kept they would hold up to a cache's worth of model copies alive for as long as the optimizer is. So a cache
    /// this optimizer created is emptied, and a later <c>Optimize</c> call starts with an empty one. A cache the caller
    /// supplied through the options keeps its contents.
    /// </summary>
    private protected override void ReleaseRunScratch()
    {
        if (OwnsModelCache) ModelCache.ClearCache();
        _recycledSnapshots.Clear();
        _issuedSnapshots = new();
        // A cache the caller keeps would otherwise hold this optimizer, its model and its state through the callback.
        DetachCacheObserver();
        base.ReleaseRunScratch();
    }

    private void ObserveCacheEvictions()
    {
        var cache = ModelCache as DefaultModelCache<T, TInput, TOutput>;
        if (ReferenceEquals(cache, _observedCache)) return;
        DetachCacheObserver();
        _recycledSnapshots.Clear();
        _observedCache = cache;
        if (cache is not null) cache.EvictedUnheld = OnCachedStepDataEvicted;
    }

    // Clears the observed cache's callback only while it is still this optimizer's: another optimizer sharing the cache
    // may have taken the single slot since.
    private void DetachCacheObserver()
    {
        var cache = _observedCache;
        _observedCache = null;
        if (cache is not null
            && Equals(cache.EvictedUnheld, (Action<OptimizationStepData<T, TInput, TOutput>>)OnCachedStepDataEvicted))
            cache.EvictedUnheld = null;
    }

    private void OnCachedStepDataEvicted(OptimizationStepData<T, TInput, TOutput> stepData)
    {
        var snapshot = stepData.Solution;
        if (snapshot is null || _recycledSnapshots.Count >= MaxRecycledSnapshots) return;
        if (!_issuedSnapshots.TryGetValue(snapshot, out _) || ReferenceEquals(snapshot, BestSolutionReference)) return;
        foreach (var queued in _recycledSnapshots)
            if (ReferenceEquals(queued, snapshot)) return;
        _recycledSnapshots.Push(snapshot);
    }

    // Copies the live solution's parameters and persistent state into an earlier snapshot of the same trajectory. Only
    // for a model on the chunk contract (which restores in place) of the same type and parameter layout, with the same
    // active features; anything else takes a fresh DeepCopy.
    private static bool TryCopyStateInto(IFullModel<T, TInput, TOutput> source, IFullModel<T, TInput, TOutput> destination)
    {
#if AIDN_LEGACY_TFM
        return false;
#else
        if (source.GetType() != destination.GetType()
            || source is not IParameterizable<T, TInput, TOutput> from
            || destination is not IParameterizable<T, TInput, TOutput> to
            || !Models.Parameters.ParameterTransfer.UsesChunkContract(from)
            || !Models.Parameters.ParameterTransfer.UsesChunkContract(to))
            return false;
        if (source is IFeatureAware sourceFeatures && destination is IFeatureAware destinationFeatures)
        {
            var a = sourceFeatures.GetActiveFeatureIndices();
            var b = destinationFeatures.GetActiveFeatureIndices();
            if (!System.Linq.Enumerable.SequenceEqual(a ?? Array.Empty<int>(), b ?? Array.Empty<int>())) return false;
        }
        else if (source is IFeatureAware || destination is IFeatureAware) return false;

        using var sourceChunks = from.GetParameterChunks().GetEnumerator();
        using var destinationChunks = to.GetParameterChunks().GetEnumerator();
        while (true)
        {
            bool more = sourceChunks.MoveNext();
            if (more != destinationChunks.MoveNext()) return false;
            if (!more) break;
            if (sourceChunks.Current.Length != destinationChunks.Current.Length) return false;
        }

        try
        {
            Models.Parameters.ParameterTransfer.Copy(from, to);
            return true;
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or NotSupportedException)
        {
            return false;
        }
#endif
    }

    /// <summary>
    /// Gradient-based optimizers ALWAYS skip <c>model.Train()</c> during the
    /// pre-epoch <c>PrepareAndEvaluateSolution</c> call. They update parameters
    /// exclusively via <see cref="UpdateSolution"/> inside the mini-batched
    /// epoch loop in <c>Optimize()</c> — the initial Train pass would push the
    /// entire <c>XTrain</c> tensor through the model in one shot, ignoring
    /// the configured <c>BatchSize</c>. For Transformer-style architectures
    /// the resulting activation footprint scales like <c>O(B · S²)</c> for
    /// attention scores (B = full-corpus batch, S = sequence length), which
    /// OOMs on any non-trivial corpus — see #1296 for the repro. Adam's
    /// <c>_m</c> / <c>_v</c> are deferred-allocated until the first
    /// <see cref="UpdateSolution"/> (#1221), so the model's initial
    /// untrained-state evaluation is correct as the optimization baseline.
    /// </summary>
    protected override bool SkipTrainingInEvaluation => true;

    /// <summary>
    /// No-op for gradient-based optimizers — <see cref="SkipTrainingInEvaluation"/>
    /// is already <c>true</c> from the very first call. Kept on the override
    /// surface so future tape-aware optimizer subclasses that DO need a
    /// one-shot warm-up Train can re-enable it via composition rather than
    /// re-implementing the flag.
    /// </summary>
    protected override void OnInitialTrainingCompleted()
    {
    }

    /// <summary>
    /// The current learning rate used in the optimization process.
    /// </summary>
    private double _currentLearningRate;

    /// <summary>
    /// The current momentum factor used in the optimization process.
    /// </summary>
    private double _currentMomentum;

    /// <summary>
    /// The gradient from the previous optimization step, used for momentum calculations.
    /// </summary>
    [Scratch]
    protected Vector<T> _previousGradient;

    /// <summary>
    /// The gradients computed during the last optimization step.
    /// </summary>
    /// <remarks>
    /// This field stores the gradients calculated in the most recent call to CalculateGradient().
    /// It enables external access to gradients for features like gradient clipping, distributed
    /// training (true DDP), debugging, and visualization.
    /// Returns Vector&lt;T&gt;.Empty() if no gradients have been computed yet.
    /// </remarks>
    [Scratch]
    protected Vector<T> _lastComputedGradients;

    private const string TapeStateExtensionMarker = "AiDotNet.GradientTapeOptimizerState.v1";

    /// <summary>
    /// The tape-state section written since moments are stored at <typeparamref name="T"/>'s native width (4 bytes for
    /// <c>float</c>, 8 for <c>double</c>, 8-byte doubles for any other type) and the tensor table is length-prefixed so it
    /// can travel outside the payload (<see cref="OutOfBandFusedPlanState"/>). Readers accept this and
    /// <see cref="TapeStateExtensionMarker"/> (8-byte doubles, always inline); earlier readers reject it as unknown.
    /// </summary>
    private const string TapeStateExtensionMarkerV2 = "AiDotNet.GradientTapeOptimizerState.v2";

    /// <summary>
    /// The v2 layout with the per-parameter step counts after the step counter. The counter of a v1 or v2 payload applies
    /// to every parameter.
    /// </summary>
    private const string TapeStateExtensionMarkerV3 = "AiDotNet.GradientTapeOptimizerState.v3";

    /// <summary>
    /// A block length written in place of the bytes when the block travels outside the payload under an explicit index,
    /// which follows as an <see cref="int"/>. Used by the v2 tape section always, and by the fused-plan section when its
    /// block is not block 0 (block 0 keeps <see cref="OutOfBandFusedPlanStateLength"/>, as earlier versions wrote it).
    /// </summary>
    private const int OutOfBandIndexedBlockLength = -3;

    /// <summary>The largest tape-tensor table written inline: the rest of the payload has to fit in the same array.</summary>
    private const long MaxInlineTapeStateBytes = int.MaxValue - 64L * 1024 * 1024;

    /// <summary>Elements converted per bulk copy when writing or reading tape tensors.</summary>
    private const int TapeTensorScratchElements = 16 * 1024;
    private const string SchedulerStateExtensionMarker = "AiDotNet.LearningRateSchedulerState.v1";
    private const string FusedPlanStateExtensionMarker = "AiDotNet.FusedPlanOptimizerState.v1";

    /// <summary>
    /// The fused-plan state length written in place of the bytes when the state travels outside the payload
    /// (<see cref="OutOfBandFusedPlanState"/>). Earlier readers reject it as an invalid length rather than misread it.
    /// </summary>
    private const int OutOfBandFusedPlanStateLength = -2;

    /// <summary>The largest fused-plan state written inline: the rest of the payload has to fit in the same array.</summary>
    private const long MaxInlineFusedPlanStateBytes = int.MaxValue - 64L * 1024 * 1024;
    private const string CounterStateExtensionMarker = "AiDotNet.OptimizerCounters.v1";
    private const string ScheduleOwnerExtensionMarker = "AiDotNet.LearningRateScheduleOwner.v1";
    private const string BatchRecipeExtensionMarker = "AiDotNet.BatchRecipe.v1";

    /// <summary>
    /// The compiled training plan currently running this optimizer's update, when training takes the fused path.
    /// A fused optimizer keeps its moments and step counter inside that plan, not in this object, so serializing
    /// only this object would record an empty state and a resumed run would restart the optimizer.
    /// </summary>
    private FusedOptimizerStateLink? _fusedStateLink;

    /// <summary>
    /// Fused-plan state read from a checkpoint and not yet installed: the next fused step imports it into its
    /// freshly configured plan. While it is pending, an eager step would silently restart the optimizer, so the
    /// eager path refuses to run instead.
    /// </summary>
    private FusedPlanStateBuffer? _pendingFusedPlanState;

    /// <summary>
    /// Set when a checkpoint restored optimizer moments for the EAGER path (a tape step counter or tape tensor
    /// state) but no fused-plan state. A fused plan cannot use the eager moments, so the first fused step refuses
    /// instead of silently restarting the optimizer; the first eager step clears it.
    /// </summary>
    private bool _restoredEagerStateAwaitingEagerPath;

    /// <summary>How the compiled plan running this optimizer exports its state and is released.</summary>
    internal sealed class FusedOptimizerStateLink
    {
        internal FusedOptimizerStateLink(Func<FusedPlanStateBuffer?> export, Action release)
        {
            Export = export ?? throw new ArgumentNullException(nameof(export));
            Release = release ?? throw new ArgumentNullException(nameof(release));
        }

        /// <summary>The plan's optimizer state, or <c>null</c> when that plan is no longer the live one.</summary>
        internal Func<FusedPlanStateBuffer?> Export { get; }

        /// <summary>Drops the plan so the next fused step configures (and imports into) a fresh one.</summary>
        internal Action Release { get; }
    }

    /// <summary>Records the compiled plan that now runs this optimizer's update.</summary>
    internal void AttachFusedOptimizerState(FusedOptimizerStateLink link)
        => _fusedStateLink = link ?? throw new ArgumentNullException(nameof(link));

    /// <summary>
    /// Hands the live fused plan's state (moments, step count, schedule position) to the next plan: it becomes the
    /// pending state the next configured plan imports, exactly as a restored checkpoint's is. For a caller about to drop
    /// the plan for a re-trace that must keep the optimizer, such as a distillation batch whose labels change layout
    /// (an on-policy rollout batch has none); dropping it without this restarted Adam from zero moments.
    /// </summary>
    internal void CarryLiveFusedStateToNextPlan()
    {
        if (_fusedStateLink?.Export() is not { } live) return;
        _pendingFusedPlanState = live;
        _fusedStateLink = null;
    }

    /// <summary>The fused-plan state restored from a checkpoint and not yet installed, if any.</summary>
    internal FusedPlanStateBuffer? PeekPendingFusedOptimizerState() => _pendingFusedPlanState;

    /// <summary>
    /// Records that the pending fused-plan state is now installed in a plan. Called only after the import
    /// succeeded, so a failed import leaves the state pending and the eager-path guard still refuses to restart.
    /// </summary>
    internal void MarkPendingFusedOptimizerStateInstalled()
    {
        _pendingFusedPlanState = null;
        if (!_eagerStateInstalledInPlan)
            return;
        // The plan now owns the moments it was given: drop the eager copy (and its step count), so the state has one
        // owner and a later checkpoint carries it once.
        _eagerStateInstalledInPlan = false;
        ClearSerializedTapeState();
        EnumerateOptimizerFields()
            .FirstOrDefault(candidate => candidate.Name == "_tapeStep" && candidate.FieldType == typeof(int))
            ?.SetValue(this, 0);
    }

    /// <summary>
    /// Throws when this optimizer holds eager-path moments from a checkpoint that a fused plan would discard.
    /// </summary>
    internal void EnsureRestoredStateUsableByFusedPlan()
    {
        if (_restoredEagerStateAwaitingEagerPath)
        {
            throw new InvalidOperationException(
                $"{GetType().Name} was restored from a checkpoint written on the eager path, whose optimizer moments " +
                "live in the optimizer itself, but training is now taking the fused compiled path, which cannot use " +
                "them. Continuing would silently restart the optimizer. Resume with the same configuration so the " +
                "eager path is taken, or restore from a checkpoint written during fused training.");
        }
    }

    private readonly ConcurrentDictionary<Tensor<T>, int> _tapeParameterIndices =
        new(TensorReferenceComparer<Tensor<T>>.Instance);

    [Scratch]
    private readonly Dictionary<string, Dictionary<int, Tensor<T>>> _pendingTapeTensorStates =
        new(StringComparer.Ordinal);

    private readonly object _tapeStateSync = new();

    // The context.Parameters.Count the tape index map was last rebuilt for, plus the identity of the
    // parameter-collection instance it was built from. Together they drive the steady-state fast paths in
    // PrepareTapeState: same collection instance + same count => skip even the verification scan. -1/null
    // = never built.
    private int _tapeIndexedParameterCount = -1;
    private object? _tapeIndexedParametersRef;

    /// <summary>
    /// A cache for storing and retrieving gradients to improve performance.
    /// </summary>
    protected IGradientCache<T> GradientCache;

    /// <summary>
    /// Applies a <see cref="CacheConfig"/> to this optimizer's caches. Extends the base (which handles
    /// the model-evaluation cache) by also replacing the gradient cache with one bounded to the
    /// configured <see cref="CacheConfig.GradientCacheCapacity"/> + <see cref="CacheConfig.OptimizerCacheEvictionPolicy"/>
    /// (or a disabled pass-through when <see cref="CacheConfig.Enabled"/> is false).
    /// </summary>
    /// <param name="config">The cache configuration to apply (must not be null).</param>
    internal override void ApplyCacheConfiguration(CacheConfig config)
    {
        base.ApplyCacheConfiguration(config);
        int capacity = config.GradientCacheCapacity > 0
            ? config.GradientCacheCapacity
            : DefaultGradientCache<T>.DefaultCapacity;
        GradientCache = new DefaultGradientCache<T>(capacity, config.OptimizerCacheEvictionPolicy, config.Enabled);
    }

    /// <summary>
    /// A method used to compare the predicted values vs the actual values.
    /// </summary>
    protected ILossFunction<T> LossFunction;

    /// <summary>
    /// The loss function currently used by the optimizer's gradient path.
    /// Internal — exposed so regression tests in <c>AiDotNetTests</c> can verify
    /// the result of the model-default auto-sync in <see cref="OnModelChanged"/>
    /// without expanding the public optimizer surface (optimizers are an
    /// implementation detail; users should interact via <c>AiModelBuilder</c>).
    /// </summary>
    internal ILossFunction<T> CurrentLossFunction => LossFunction;

    /// <summary>
    /// A method used to regularize the parameters so they don't get out of control.
    /// </summary>
    protected IRegularization<T, TInput, TOutput> Regularization;

    /// <summary>
    /// Replaces the active regularization on this optimizer at runtime.
    /// Internal because this is builder-wiring, not a user-facing API
    /// — mirrors the <see cref="EnableMixedPrecision"/> pattern at L626.
    /// </summary>
    /// <remarks>
    /// Used by <see cref="AiModelBuilder{T, TInput, TOutput}"/> when the
    /// caller invokes <c>ConfigureRegularization</c> after constructing
    /// the optimizer — without this setter the field is set on the
    /// builder but never reaches the optimizer that owns the L1/L2 /
    /// dropout / elastic-net term during gradient application.
    /// Discovered by AiDotNet#1345 Bucket7 ConfigureRegularization test.
    /// </remarks>
    /// <param name="regularization">Replacement regularization strategy.</param>
    /// <exception cref="ArgumentNullException">Thrown when
    /// <paramref name="regularization"/> is null.</exception>
    internal void SetRegularization(IRegularization<T, TInput, TOutput> regularization)
    {
        Guard.NotNull(regularization);
        Regularization = regularization;
        RegularizationExplicitlyConfigured = true;
    }

    /// <summary>
    /// True when the regularization was chosen by the caller (options or <see cref="SetRegularization"/>) rather than
    /// left at the options' default. See <c>GradientBasedOptimizerOptions.RegularizationExplicitlySet</c>.
    /// </summary>
    internal bool RegularizationExplicitlyConfigured
    {
        // The default L2 is shared with the options, so a strength a caller sets on it after construction counts too.
        get => _regularizationExplicitlyConfigured
            || (Regularization is not null
                && GradientBasedOptimizerOptions<T, TInput, TOutput>.DefaultRegularizationWasChanged(Regularization));
        private set => _regularizationExplicitlyConfigured = value;
    }

    private bool _regularizationExplicitlyConfigured;

    /// <summary>
    /// The global-norm threshold this optimizer's own tape step clips gradients to, on top of whatever the network
    /// clips: 0 when its tape step does not clip, NaN when it clips in a form a compiled plan cannot reproduce
    /// (by value). The fused path must apply the same clip, or fused and eager training take different steps.
    /// Read from the clipping options, which <see cref="Step"/> applies for every optimizer.
    /// </summary>
    internal double TapeStepGradientClipNorm =>
        !GradientOptions.EnableGradientClipping ? 0.0
        : GradientOptions.GradientClippingMethod == GradientClippingMethod.ByNorm
            ? Math.Max(GradientOptions.MaxGradientNorm, 0.0)
        : GradientOptions.GradientClippingMethod == GradientClippingMethod.ByValue ? double.NaN
        : 0.0;

    /// <summary>
    /// The per-element bound this optimizer's own tape step clamps gradients to when it clips by value (the case
    /// <see cref="TapeStepGradientClipNorm"/> reports as NaN), or 0 when it does not. Streaming training applies it
    /// gradient by gradient, since a clamp needs no global norm.
    /// </summary>
    internal double TapeStepGradientClipValue =>
        GradientOptions.EnableGradientClipping
            && GradientOptions.GradientClippingMethod == GradientClippingMethod.ByValue
            ? GradientOptions.MaxGradientValue
            : 0.0;

    /// <summary>
    /// True when <see cref="StepCore"/> applies the clipping options itself (Adam reduces the global norm once for
    /// its clip and its anomaly guard). Otherwise <see cref="Step"/> clips before calling it.
    /// </summary>
    private protected virtual bool ClipsGradientsInStepCore => false;

    /// <summary>
    /// Called whenever the eager tape moment state is cleared or replaced (a checkpoint restore, a fused-to-eager
    /// handoff, a reset), so an optimizer that caches the moment arrays for its steady-state fast path drops them
    /// and the next step reads the new state.
    /// </summary>
    private protected virtual void InvalidateTapeStateFastPathCache()
    {
    }

    /// <summary>
    /// True when the regularization goes on after the clip (<see cref="RegularizationOrder.ClipThenRegularize"/>,
    /// PyTorch's order), false when the clip covers it.
    /// </summary>
    internal bool RegularizesAfterClip =>
        GradientOptions.RegularizationOrder == RegularizationOrder.ClipThenRegularize;

    // The gradient dictionary ClipTapeGradientsAhead clipped, until the Step that consumes it.
    private Dictionary<Tensor<T>, Tensor<T>>? _gradientsClippedAhead;

    // Post-clip global squared norm computed by ClipTapeGradientsAhead when no post-clip regularizer mutates gradients.
    private double? _clippedAheadNormSq;

    // Active step's pre-computed global squared norm while StepCore executes on _gradientsClippedAhead.
    private double? _activeStepClippedAheadNormSq;

    // Pre-clip global squared norm ClipTapeGradientsAhead computed, handed to the Step that consumes its dictionary.
    private double? _clippedAheadPreClipNormSq;

    // Pre-clip global squared norm of the most recent tape Step's gradients, or null when that step computed none.
    private double? _lastStepGradientNormSq;

    // Pending GPU-side global gradient norm handle from the most recent tape clip (read lazily on demand).
    private AiDotNet.Tensors.Engines.Gpu.DeviceGradientNorm? _lastDeviceGradientNorm;

    // Whether _lastDeviceGradientNorm still describes the gradients the update consumes. A clip-ahead norm does not
    // when the caller regularizes after the clip, so the step must keep scanning those gradients for anomalies.
    private bool _lastDeviceGradientNormDescribesUpdate;

    // The gradient dictionary whose clip produced _lastDeviceGradientNorm. A step keeps a pending handle only when it
    // consumes that same dictionary: a clip-ahead that made no handle (clipping off, or by value) must not let the
    // previous step's norm stand in for its gradients.
    private object? _lastDeviceGradientNormOwner;

    /// <summary>True while a device norm handle (and the device buffers it holds) is pending on this optimizer.</summary>
    internal bool HasPendingDeviceGradientNorm => _lastDeviceGradientNorm is not null;

    /// <summary>
    /// The global L2 norm of the most recent tape <see cref="Step(TapeStepContext{T})"/>'s gradients, before any
    /// clipping, or null when that step did not compute one.
    /// </summary>
    /// <remarks>
    /// This is the value the step's global-norm clip (or Adam's anomaly guard) already reduced to a host double, so
    /// reading it costs nothing. With clipping by norm disabled no step computes it, unless
    /// <see cref="ComputeGradientNormEveryStep"/> is set. A non-finite norm is reported as is.
    /// </remarks>
    internal double? LastStepGradientNorm =>
        TryGetLastGradientNorm(allowDeviceRead: true);

    internal double? TryGetLastGradientNorm(bool allowDeviceRead)
    {
        if (_lastStepGradientNormSq is double sq)
            return Math.Sqrt(sq);
        if (allowDeviceRead && _lastDeviceGradientNorm is { } dn)
            return dn.TotalNorm;
        return null;
    }

    private void SetLastDeviceGradientNorm(
        AiDotNet.Tensors.Engines.Gpu.DeviceGradientNorm? handle, bool describesUpdate = false, object? owner = null)
    {
        if (!ReferenceEquals(_lastDeviceGradientNorm, handle))
        {
            _lastDeviceGradientNorm?.Dispose();
            _lastDeviceGradientNorm = handle;
        }
        _lastDeviceGradientNormDescribesUpdate = handle is not null && describesUpdate;
        _lastDeviceGradientNormOwner = handle is not null ? owner : null;
    }

    private protected bool TryCheckClippedDeviceNormFinite(out bool isFinite)
    {
        if (_lastDeviceGradientNorm is { } dn && _lastDeviceGradientNormDescribesUpdate)
        {
            double norm = dn.TotalNorm;
            isFinite = !double.IsNaN(norm) && !double.IsInfinity(norm);
            // Step's finally publishes this cache as the step's norm, so write it here rather than into the field it
            // overwrites.
            TapeClipNormThreadCache.LastPreClipNormSq = norm * norm;
            SetLastDeviceGradientNorm(null);
            return true;
        }
        isFinite = true;
        return false;
    }

    private protected void ApplyTapeGlobalNormGradientClippingDeferred(
        TapeStepContext<T> context, double maxNorm, bool normDescribesUpdate = true)
    {
        TapeClipNormThreadCache.LastPostClipNormSq = null;
        if (maxNorm <= 0.0 || double.IsNaN(maxNorm) || double.IsInfinity(maxNorm)) return;
        // The same clippable set ApplyTapeGlobalNormGradientClipping uses: every non-empty dense gradient plus the
        // values of each sparse embedding gradient (duplicate-row sparse gradients are materialized into the dense
        // map by the collector), so the deferred device norm and the host fallback clip the same tensors.
        CollectSparseClippableGradients(context, out var sparseValues);

        if (typeof(T) == typeof(float)
            && AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine
            && (AnyTapeGradientHasPendingGpuData(context)
                || (sparseValues is not null && AnyGradientHasPendingGpuData(sparseValues))))
        {
            var deviceGrads = new List<Tensor<float>>(context.Gradients.Count + (sparseValues?.Count ?? 0));
            foreach (var kvp in context.Gradients)
                if (kvp.Value is { Length: > 0 } g) deviceGrads.Add((Tensor<float>)(object)g);
            if (sparseValues is not null)
            {
                for (int i = 0; i < sparseValues.Count; i++)
                    deviceGrads.Add((Tensor<float>)(object)sparseValues[i]);
            }

            var deviceNorm = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryClipGradNorm(deviceGrads, maxNorm);
            if (deviceNorm is not null)
            {
                // Keep the device norm handle lazy: zero host readback and zero cuStreamSynchronize
                // unless a caller explicitly requests the norm or checks finiteness.
                SetLastDeviceGradientNorm(deviceNorm, normDescribesUpdate, context.Gradients);
                return;
            }
        }

        SetLastDeviceGradientNorm(null);
        ApplyTapeGlobalNormGradientClipping(context, maxNorm);
    }

    /// <summary>
    /// When true, a tape step whose clipping options would not reduce the global gradient norm reduces it anyway so
    /// <see cref="LastStepGradientNorm"/> is always set. That is one extra sum of squares per step and, for gradients
    /// resident on a GPU, one device reduction plus a device-to-host read of its scalar. Off by default.
    /// </summary>
    internal bool ComputeGradientNormEveryStep { get; set; }

    // Number of tape Steps run so far; lets a caller tell whether LastStepGradientNorm describes a recent step (a
    // fused compiled plan updates the weights without calling Step).
    private long _tapeStepCount;

    /// <summary>The number of tape <see cref="Step(TapeStepContext{T})"/> calls this optimizer has run.</summary>
    internal long TapeStepCount => Interlocked.Read(ref _tapeStepCount);

    /// <summary>
    /// Marks <paramref name="gradients"/> as already clipped for the upcoming <see cref="Step(TapeStepContext{T})"/>
    /// call without re-running the optimizer's own clipping pass.
    /// </summary>
    internal void MarkGradientsClippedAhead(
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        double? postClipNormSq = null,
        double? preClipNormSq = null)
    {
        _gradientsClippedAhead = gradients;
        _clippedAheadNormSq = postClipNormSq;
        _clippedAheadPreClipNormSq = preClipNormSq;
    }

    /// <summary>
    /// Whether the running step's one parameter tensor holds all of the caller's parameters joined together, so its
    /// rank says nothing about them.
    /// </summary>
    private protected bool StepsJoinedParameters { get; private set; }

    /// <summary>
    /// Whether the joined step's parameter tensor <paramref name="index"/> is a layer the caller exempts from the
    /// layer-wise learning rate.
    /// </summary>
    private protected bool IsExemptJoinedLayer(int index) =>
        StepsJoinedParameters && _exemptJoinedLayers is not null && _exemptJoinedLayers.Contains(index);

    private HashSet<int>? _exemptJoinedLayers;

    /// <summary>
    /// Returns a model that holds <paramref name="solution"/>'s parameters after one tape step on
    /// <paramref name="gradient"/>. <paramref name="solution"/> keeps its own values.
    /// </summary>
    /// <param name="solution">The model to step; one without live parameter tensors of its own.</param>
    /// <param name="gradient">The gradient of all its parameters, joined.</param>
    /// <param name="layerEnds">Where each layer ends in the joined parameters, or null for a single layer. Parameters
    /// after the last end keep their values.</param>
    /// <param name="exemptLayers">The layers that step without the layer-wise learning rate.</param>
    private protected IFullModel<T, TInput, TOutput> StepJoinedSolution(
        IFullModel<T, TInput, TOutput> solution, Vector<T> gradient, int[]? layerEnds = null, int[]? exemptLayers = null)
    {
        var parameterizable = InterfaceGuard.Parameterizable(solution);
        _exemptJoinedLayers = exemptLayers is { Length: > 0 } ? new HashSet<int>(exemptLayers) : null;
        try
        {
            return parameterizable.WithParameters(
                JoinedParameterStep<T>.Run(this, parameterizable.GetParameters(), gradient, layerEnds));
        }
        finally
        {
            _exemptJoinedLayers = null;
        }
    }

    /// <summary>
    /// Every optimization run of a model without live parameter tensors starts with fresh state.
    /// </summary>
    private protected override void OnWorkingSolutionInitializing(IFullModel<T, TInput, TOutput> model)
    {
        // Solvers with their own Optimize loop never reach Step's per-parameter rate check.
        // Reject explicit decay before resetting state and report an unsupported paper default.
        if (!SupportsLearningRatePerParameter)
            _ = LayerwiseRateFactors(model as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>);
        if (model is not AiDotNet.Interfaces.INeuralNetwork<T>) RestartJoinedState();
    }

    /// <summary>
    /// The state a checkpoint holds for its one parameter tensor under <paramref name="fieldName"/>, while no step has
    /// bound it yet; null when there is none or the checkpoint covers several tensors.
    /// </summary>
    private protected Tensor<T>? RestoredStateOfSingleParameter(string fieldName)
    {
        lock (_tapeStateSync)
        {
            return _pendingTapeTensorStates.TryGetValue(fieldName, out var entries)
                && entries.Count == 1 && entries.TryGetValue(0, out var state) ? state : null;
        }
    }

    /// <summary>Drops the state of the joined parameters, so the next joined step is a first step.</summary>
    internal virtual void RestartJoinedState()
    {
        JoinedParameterStep<T>.Forget(this);
        ClearSerializedTapeState();
        foreach (var counter in GetStepCounterFields()) counter.SetValue(this, 0);
    }

    /// <summary>
    /// Steps on one tensor that joins all of the caller's parameters. The gradient is final: it is not clipped.
    /// </summary>
    internal void StepJoinedParameters(TapeStepContext<T> context)
    {
        MarkGradientsClippedAhead(context.Gradients);
        StepsJoinedParameters = true;
        try
        {
            Step(context);
        }
        finally
        {
            StepsJoinedParameters = false;
        }
    }

    /// <summary>
    /// Gets whether this optimizer requires replacing standalone layer parameter tensors with offset-sliced views
    /// into a contiguous <c>ParameterBuffer&lt;T&gt;</c>. False for first-order optimizers so standalone parameter
    /// tensors keep <c>CoversWholeVector == true</c> (<c>_storageOffset == 0</c>) for device residency and SIMD paths.
    /// </summary>
    internal virtual bool RequiresFlatParameterBuffer => false;

    /// <summary>
    /// Gets whether this optimizer can execute incremental per-segment batches within a single logical step
    /// during two-pass checkpointed streaming without staging the full parameter list.
    /// </summary>
    internal virtual bool SupportsIncrementalStreamingStep =>
        this is not (DAdaptAdamOptimizer<T, TInput, TOutput>
            or ScheduleFreeAdamWOptimizer<T, TInput, TOutput>
            or LBFGSOptimizer<T, TInput, TOutput>
            or BFGSOptimizer<T, TInput, TOutput>
            or DFPOptimizer<T, TInput, TOutput>
            or NewtonMethodOptimizer<T, TInput, TOutput>
            or TrustRegionOptimizer<T, TInput, TOutput>
            or LevenbergMarquardtOptimizer<T, TInput, TOutput>
            or ConjugateGradientOptimizer<T, TInput, TOutput>
            or ADMMOptimizer<T, TInput, TOutput>
            or CoordinateDescentOptimizer<T, TInput, TOutput>);

    /// <summary>
    /// Whether a step must name every trained parameter, not only those with a gradient: ScaledAdam steps a parameter
    /// without a gradient too, and ScheduleFree reports the average of all parameters after a step.
    /// </summary>
    internal virtual bool StepNeedsEveryParameter => false;

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, System.Reflection.FieldInfo[]>
        s_stepCounterFieldsCache = new();

    private System.Reflection.FieldInfo[] GetStepCounterFields()
    {
        return s_stepCounterFieldsCache.GetOrAdd(GetType(), static runtimeType =>
        {
            var found = new List<System.Reflection.FieldInfo>(2);
            for (Type? t = runtimeType; t is not null && t != typeof(object); t = t.BaseType)
            {
                var fields = t.GetFields(
                    System.Reflection.BindingFlags.Instance |
                    System.Reflection.BindingFlags.NonPublic |
                    System.Reflection.BindingFlags.DeclaredOnly);
                for (int i = 0; i < fields.Length; i++)
                {
                    var f = fields[i];
                    if (f.FieldType == typeof(int) && (f.Name == "_tapeStep" || f.Name == "_step"))
                        found.Add(f);
                }
            }
            return found.ToArray();
        });
    }

    /// <summary>
    /// Whether streaming training must run this optimizer's own tape step through
    /// <see cref="CreateStreamingStepAdapter()"/> even when full precision was not requested. An optimizer whose
    /// update rule has no 8-bit streaming counterpart sets this, so streaming never swaps it for a different
    /// algorithm (the resolver's default 8-bit Adam).
    /// </summary>
    internal virtual bool RequiresNativeStreamingStep => false;

    private WeakReference<AiDotNet.NeuralNetworks.NeuralNetworkBase<T>>? _embeddingHeadNetwork;
    private int _embeddingHeadStructureVersion = -1;
    private int _embeddingHeadSurfaceEpoch = -1;
    private HashSet<Tensor<T>>? _embeddingHeadParameters;
    private HashSet<Tensor<T>>? _positionalTableParameters;

    // The trainable tensors of a layer and of every layer under it, without materializing lazy weights.
    private static void AddLayerTreeParameters(LayerBase<T> root, HashSet<Tensor<T>> into)
    {
        var pending = new Stack<LayerBase<T>>();
        var seen = new HashSet<LayerBase<T>>(ReferenceEqualityComparer<LayerBase<T>>.Instance);
        pending.Push(root);
        while (pending.Count > 0)
        {
            var layer = pending.Pop();
            if (!seen.Add(layer)) continue;
            foreach (var tensor in layer.GetTrainableParametersWithoutMaterialization()) into.Add(tensor);
            var subLayers = layer.GetSubLayers();
            if (subLayers is null) continue;
            for (int i = 0; i < subLayers.Count; i++)
                if (subLayers[i] is LayerBase<T> sub) pending.Push(sub);
        }
    }

    /// <summary>
    /// The live parameter tensors of the bound network's learned positional tables (layers whose type name contains
    /// "Positional"), compared by reference: a subset of <see cref="GetEmbeddingAndOutputHeadParameters"/>. <c>null</c>
    /// when no neural network is bound.
    /// </summary>
    internal HashSet<Tensor<T>>? GetPositionalTableParameters()
        => GetEmbeddingAndOutputHeadParameters() is null ? null : _positionalTableParameters;

    /// <summary>
    /// The live parameter tensors of the bound network's embedding layers (every layer whose type name contains
    /// "Embedding", including tied embedding heads) and of its output head (the last top-level layer that owns
    /// parameters), compared by reference. Optimizers that treat these differently from hidden matrices (for example
    /// Muon, which orthogonalizes hidden matrices only) use this; <c>null</c> when no neural network is bound.
    /// Cached per network structure version and parameter-surface epoch.
    /// </summary>
    internal HashSet<Tensor<T>>? GetEmbeddingAndOutputHeadParameters()
    {
        if (Model is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network) return null;

        int structureVersion = network.LayerStructureVersion;
        int surfaceEpoch = LayerBase<T>.ParameterSurfaceEpoch;
        if (_embeddingHeadParameters is not null
            && _embeddingHeadStructureVersion == structureVersion
            && _embeddingHeadSurfaceEpoch == surfaceEpoch
            && _embeddingHeadNetwork is not null
            && _embeddingHeadNetwork.TryGetTarget(out var cached)
            && ReferenceEquals(cached, network))
        {
            return _embeddingHeadParameters;
        }

        var result = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        var positional = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        var pending = new Stack<ILayer<T>>();
        for (int i = network.Layers.Count - 1; i >= 0; i--) pending.Push(network.Layers[i]);
        var seen = new HashSet<ILayer<T>>(ReferenceEqualityComparer<ILayer<T>>.Instance);
        while (pending.Count > 0)
        {
            var layer = pending.Pop();
            if (!seen.Add(layer) || layer is not LayerBase<T> owner) continue;
            string typeName = owner.GetType().Name;
            bool isPositional = typeName.IndexOf("Positional", StringComparison.Ordinal) >= 0;
            if (isPositional) AddLayerTreeParameters(owner, positional);
            // A composite embedding names its position-indexed tables (LayoutLM's 1-D position and 2-D box tables are
            // plain EmbeddingLayer children): identified by role, so they stay positional without excluding the token table.
            foreach (var table in owner.PositionIndexedSubLayers)
                if (table is LayerBase<T> tableLayer) AddLayerTreeParameters(tableLayer, positional);

            // A composite embedding (a learned positional table holding its own EmbeddingLayer) keeps its tables in its
            // sublayers, so the whole subtree is collected: the layer's own list alone left them to the hidden-matrix step.
            if (typeName.IndexOf("Embedding", StringComparison.Ordinal) >= 0)
            {
                AddLayerTreeParameters(owner, result);
                continue;
            }

            var subLayers = owner.GetSubLayers();
            if (subLayers is not null)
                for (int i = subLayers.Count - 1; i >= 0; i--) pending.Push(subLayers[i]);
        }

        for (int i = network.Layers.Count - 1; i >= 0; i--)
        {
            if (network.Layers[i] is LayerBase<T> head && head.ParameterCount > 0)
            {
                foreach (var tensor in head.GetTrainableParametersWithoutMaterialization()) result.Add(tensor);
                break;
            }
        }

        _embeddingHeadNetwork = new WeakReference<AiDotNet.NeuralNetworks.NeuralNetworkBase<T>>(network);
        _embeddingHeadStructureVersion = structureVersion;
        _embeddingHeadSurfaceEpoch = surfaceEpoch;
        _embeddingHeadParameters = result;
        _positionalTableParameters = positional;
        return result;
    }

    /// <summary>
    /// Creates a universal streaming step adapter over this optimizer so all 35+ gradient-based optimizers
    /// execute natively in streaming and activation-checkpointed training without falling back to 8-bit
    /// approximations, preserving GPU list steps, learning-rate schedules, parameter groups, and anomaly guards.
    /// </summary>
    internal virtual Training.IStreamingOptimizer<T> CreateStreamingStepAdapter()
        => new GradientBasedStreamingStepAdapter(this);

    internal virtual Training.IStreamingOptimizer<T> CreateStreamingStepAdapter(
        Models.Options.StreamingGradientClipMode clipMode,
        double maxGradNorm,
        HashSet<Tensor<T>>? clipSet = null)
    {
        double optClipNorm = TapeStepGradientClipNorm;
        double optClipVal = double.IsNaN(optClipNorm) ? TapeStepGradientClipValue : 0.0;
        if (double.IsNaN(optClipNorm)) optClipNorm = 0.0;
        var adapter = new GradientBasedStreamingStepAdapter(this);
        adapter.ConfigureStagedClipping(
            clipMode,
            maxGradNorm,
            optClipNorm,
            optClipVal,
            clipSet,
            postClipRegularizer: null,
            stepLoss: NumOps.Zero);
        return adapter;
    }

    private sealed class GradientBasedStreamingStepAdapter
        : Training.IStagedClippingStreamingOptimizer<T>, Training.IStreamingOptimizerLearningRate, IDisposable
    {
        private readonly GradientBasedOptimizerBase<T, TInput, TOutput> _owner;
        private readonly Training.StreamingStagedGradientBuffer<T> _staged = new();
        private readonly System.Reflection.FieldInfo[] _stepFields;
        private readonly int[] _stepFieldSnapshot;
        private long _tapeStepCountSnapshot;
        private int _incrementalBatchesInStep;
        private bool _stagedConfiguredForStep;
        private IReadOnlyList<Tensor<T>>? _stepModelParameters;

        public GradientBasedStreamingStepAdapter(GradientBasedOptimizerBase<T, TInput, TOutput> owner)
        {
            _owner = owner ?? throw new ArgumentNullException(nameof(owner));
            _stepFields = owner.GetStepCounterFields();
            _stepFieldSnapshot = new int[_stepFields.Length];
        }

        public void SetLearningRate(double learningRate)
        {
            if (learningRate >= 0.0 && !double.IsNaN(learningRate) && !double.IsInfinity(learningRate)
                && Math.Abs(_owner.GetCurrentLearningRate() - learningRate) > 1e-15)
            {
                _owner.SetLearningRate(learningRate);
            }
        }

        public void RegisterStepParameterOrder(IReadOnlyList<Tensor<T>>? modelParameters)
        {
            _stepModelParameters = modelParameters;
            if (modelParameters is { Count: > 0 })
            {
                _owner.EnsureModelTapeParameterOrder(modelParameters);
            }
        }

        public void ConfigureStagedClipping(
            Models.Options.StreamingGradientClipMode? clipMode,
            double maxGradNorm,
            double optimizerClipNorm = 0.0,
            double optimizerClipValue = 0.0,
            HashSet<Tensor<T>>? clipSet = null,
            Func<Tensor<T>, Tensor<T>, Tensor<T>>? postClipRegularizer = null,
            T? stepLoss = default)
        {
            _stagedConfiguredForStep = clipMode is Models.Options.StreamingGradientClipMode.ExactStagedGlobalNorm
                or Models.Options.StreamingGradientClipMode.ExactHostStagedGlobalNorm;

            // Whole-model optimizers (e.g. DAdaptAdam, ScheduleFreeAdamW, L-BFGS) always stage into EndStep,
            // using zero clip limits when the caller already processed gradients outside staged clipping.
            var effectiveMode = clipMode;
            if (!_owner.SupportsIncrementalStreamingStep && !_stagedConfiguredForStep)
            {
                effectiveMode = Models.Options.StreamingGradientClipMode.ExactStagedGlobalNorm;
                maxGradNorm = 0.0;
                optimizerClipNorm = 0.0;
                optimizerClipValue = 0.0;
                postClipRegularizer = null;
            }

            _staged.Configure(effectiveMode, maxGradNorm, optimizerClipNorm, optimizerClipValue, clipSet, postClipRegularizer, stepLoss);
        }

        public void BeginStep()
        {
            _staged.ResetStep();
            if (!_stagedConfiguredForStep && !_owner.SupportsIncrementalStreamingStep)
            {
                _staged.Configure(
                    Models.Options.StreamingGradientClipMode.ExactStagedGlobalNorm,
                    0.0,
                    0.0,
                    0.0,
                    null,
                    null,
                    _staged.StepLoss);
            }

            _incrementalBatchesInStep = 0;
            _tapeStepCountSnapshot = Interlocked.Read(ref _owner._tapeStepCount);
            for (int i = 0; i < _stepFields.Length; i++)
            {
                if (_stepFields[i].GetValue(_owner) is int val)
                    _stepFieldSnapshot[i] = val;
            }

            var modelParams = _stepModelParameters ?? _owner.TryGetModelTrainableParameters();
            _owner.BeginIncrementalStreamingStep(modelParams);
        }

        public void AbortStep()
        {
            _stagedConfiguredForStep = false;
            _stepModelParameters = null;
            _staged.AbortStep();
            _owner.EndIncrementalStreamingStep();
        }

        public void Apply(Tensor<T> param, Tensor<T> grad)
        {
            if (param is null) throw new ArgumentNullException(nameof(param));
            if (grad is null) throw new ArgumentNullException(nameof(grad));
            if (grad.Length != param.Length)
                throw new ArgumentException($"Gradient length ({grad.Length}) must match parameter length ({param.Length}).", nameof(grad));
            if (param.Length == 0) return;

            if (_staged.IsStagedActive)
            {
                _staged.Stage(param, grad);
                return;
            }

            ApplyIncrementalBatch(new[] { param }, new[] { grad });
        }

        public void ApplyBatch(IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<Tensor<T>> gradients)
        {
            if (parameters is null) throw new ArgumentNullException(nameof(parameters));
            if (gradients is null) throw new ArgumentNullException(nameof(gradients));
            int count = parameters.Count;
            if (gradients.Count != count)
                throw new ArgumentException("Parameters and gradients must have identical counts.", nameof(gradients));
            if (count == 0) return;

            if (_staged.IsStagedActive)
            {
                _staged.StageBatch(parameters, gradients);
                return;
            }

            ApplyIncrementalBatch(parameters, gradients);
        }

        private void ApplyIncrementalBatch(IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<Tensor<T>> gradients)
        {
            var uniqueParams = new List<Tensor<T>>(parameters.Count);
            var gradDict = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Count, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
            List<Tensor<T>>? ownedMergedBuffers = null;
            var numOps = _owner.NumOps;
            // The finally below owns every merged clone from the moment the first is made, so a later validation or
            // norm failure cannot leak one.
            try
            {
            for (int i = 0; i < parameters.Count; i++)
            {
                var p = parameters[i];
                var g = gradients[i];
                if (p is null) throw new ArgumentNullException(nameof(parameters));
                if (g is null) throw new ArgumentNullException(nameof(gradients));
                if (g.Length != p.Length)
                    throw new ArgumentException($"Gradient length ({g.Length}) must match parameter length ({p.Length}).", nameof(gradients));
                if (p.Length == 0) continue;

                if (gradDict.TryGetValue(p, out var existing))
                {
                    using var suspendScope = TensorScope.Suspend();
                    using var suspendArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
                    using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                    if (ownedMergedBuffers is null || !ownedMergedBuffers.Contains(existing))
                    {
                        var clone = existing.Clone();
                        gradDict[p] = clone;
                        (ownedMergedBuffers ??= new List<Tensor<T>>(2)).Add(clone);
                        existing = clone;
                    }
                    _owner.Engine.TensorAddInPlace(existing, g);
                }
                else
                {
                    uniqueParams.Add(p);
                    gradDict[p] = g;
                }
            }

            if (uniqueParams.Count == 0) return;

            Training.ScaledNormAccumulator normAcc = default;
            foreach (var coalescedGrad in gradDict.Values)
            {
                normAcc.IncludeTensor(coalescedGrad, numOps);
            }
            double coalescedNormSq = normAcc.NormSquaredOrPosInf;

                if (_incrementalBatchesInStep > 0)
                {
                    for (int i = 0; i < _stepFields.Length; i++)
                        _stepFields[i].SetValue(_owner, _stepFieldSnapshot[i]);
                    if (_stepFields.Length > 0) _owner._stepCounterAfterLastStep = _stepFieldSnapshot[0];
                    Interlocked.Exchange(ref _owner._tapeStepCount, _tapeStepCountSnapshot);
                }

                bool coversFullModel = _owner._activeIncrementalModelParamCount > 0
                    && gradDict.Count == _owner._activeIncrementalModelParamCount;
                double? preClipNormSq = coversFullModel && _incrementalBatchesInStep == 0
                    ? coalescedNormSq
                    : null;

                _owner.MarkGradientsClippedAhead(gradDict, postClipNormSq: coalescedNormSq, preClipNormSq: preClipNormSq);
                _owner.Step(new TapeStepContext<T>(uniqueParams, gradDict, _staged.StepLoss));
                _incrementalBatchesInStep++;

                if (_owner.Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine sg)
                {
                    for (int i = 0; i < uniqueParams.Count; i++)
                    {
                        var p = uniqueParams[i];
                        if (!p.HasPendingGpuData && !sg.IsDeviceAuthoritative(p))
                            sg.InvalidateResidentWeightBuffer(p);
                    }
                }
            }
            finally
            {
                if (ownedMergedBuffers is not null)
                {
                    for (int i = 0; i < ownedMergedBuffers.Count; i++)
                        (ownedMergedBuffers[i] as IDisposable)?.Dispose();
                }
            }
        }

        public void EndStep()
        {
            if (!_staged.IsStagedActive || _staged.Count == 0)
            {
                try
                {
                    // An optimizer that reads a missing gradient as zero also steps when no parameter has one.
                    if (_staged.IsStagedActive && _owner.StepNeedsEveryParameter
                        && (_stepModelParameters ?? _owner.TryGetModelTrainableParameters()) is { Count: > 0 } every)
                    {
                        _owner.Step(new TapeStepContext<T>(
                            Training.TapeTrainingStepper<T>.StepParameters(every),
                            new Dictionary<Tensor<T>, Tensor<T>>(Helpers.TensorReferenceComparer<Tensor<T>>.Instance),
                            _staged.StepLoss));
                    }
                }
                finally
                {
                    AbortStep();
                }

                return;
            }

            try
            {
                var (parameters, _, preClipNormSq, postClipNormSq) =
                    _staged.ClipInPlaceAndMaterialize(monitorPreClipNorm: _owner.ComputeGradientNormEveryStep);
                var gradDict = _staged.BuildGradientDictionary();
                _owner.MarkGradientsClippedAhead(gradDict, postClipNormSq: postClipNormSq, preClipNormSq: preClipNormSq);
                // Still inside the incremental step (AbortStep in the finally ends it): the flush binds each parameter
                // to the canonical index BeginStep registered, whatever order the gradients were staged in. Ending it
                // first would rebuild the index from the staged order, and a checkpoint would then store one
                // parameter's moments under another's index.
                IReadOnlyList<Tensor<T>> stepped = parameters;
                if (_owner.StepNeedsEveryParameter
                    && (_stepModelParameters ?? _owner.TryGetModelTrainableParameters()) is { Count: > 0 } modelParameters)
                {
                    stepped = Training.TapeTrainingStepper<T>.StepParameters(modelParameters.Concat(parameters).ToList());
                }

                _owner.Step(new TapeStepContext<T>(stepped, gradDict, _staged.StepLoss));

                if (_owner.Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine sg)
                {
                    for (int i = 0; i < stepped.Count; i++)
                    {
                        var p = stepped[i];
                        if (!p.HasPendingGpuData && !sg.IsDeviceAuthoritative(p))
                            sg.InvalidateResidentWeightBuffer(p);
                    }
                }
            }
            finally
            {
                AbortStep();
            }
        }

        public void Dispose()
        {
            AbortStep();
            _staged.Dispose();
        }
    }

    /// <summary>
    /// Gets whether this optimizer stores element-aligned per-parameter tape states in the base tape-state table
    /// and therefore supports cross-world-size ZeRO/FSDP shard consolidation and resharding.
    /// </summary>
    internal virtual bool SupportsShardedTapeStateConsolidation => true;

    /// <summary>
    /// True while <see cref="StepCore"/> runs on gradients <see cref="ClipTapeGradientsAhead"/> already clipped (and
    /// then regularized): the step must not clip them again, or it would scale the regularization after all.
    /// </summary>
    private protected bool GradientsClippedAhead { get; private set; }

    /// <summary>
    /// Returns the post-clip global squared norm computed by <see cref="ClipTapeGradientsAhead"/> when the caller
    /// certified no post-clip regularizer mutated the gradient dictionary before <see cref="Step(TapeStepContext{T})"/>.
    /// Non-finite values (<c>NaN</c> / <c>+Infinity</c>) are preserved verbatim so downstream anomaly guards still fire.
    /// </summary>
    private protected bool TryGetClippedAheadGradNormSq(out double normSq)
    {
        if (GradientsClippedAhead && _activeStepClippedAheadNormSq.HasValue)
        {
            normSq = _activeStepClippedAheadNormSq.Value;
            return true;
        }

        normSq = 0.0;
        return false;
    }

    /// <summary>
    /// Applies this optimizer's clipping options to <paramref name="gradients"/> now, ahead of <see cref="Step"/>, so
    /// the caller can add the regularization after the clip; the next <see cref="Step"/> on the same dictionary then
    /// skips its own clip. See <c>TapeTrainingStepper.RegularizeAndClip</c>.
    /// </summary>
    internal void ClipTapeGradientsAhead(
        IReadOnlyList<Tensor<T>> parameters,
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        bool canReuseNormInStep = false)
    {
        if (_gradientsClippedAhead is not null && ReferenceEquals(_gradientsClippedAhead, gradients))
        {
            if (GradientOptions.EnableGradientClipping && GradientOptions.GradientClippingMethod == GradientClippingMethod.ByValue)
            {
                LayerBase<T>.SnapshotPublishedGradientsBeforeInPlaceWrite(gradients.Values);
                ApplyTapeValueGradientClipping(new TapeStepContext<T>(parameters, gradients, NumOps.Zero), GradientOptions.MaxGradientValue);
            }
            return;
        }

        _clippedAheadNormSq = null;
        _clippedAheadPreClipNormSq = null;
        TapeClipNormThreadCache.LastPreClipNormSq = null;
        // The clip scales the gradients in place; a layer that published one by reference keeps the unclipped values.
        if (GradientOptions.EnableGradientClipping)
            LayerBase<T>.SnapshotPublishedGradientsBeforeInPlaceWrite(gradients.Values);
        var context = new TapeStepContext<T>(parameters, gradients, NumOps.Zero);
        // A sparse embedding's rows join the dense dictionary first, so the norm counts them (as Adam's step does).
        if (GradientOptions.EnableGradientClipping)
            SparseEmbeddingOptimizerHelpers.MaterializeSparseIntoGradientsDict(context, Engine);

        if (GradientOptions.EnableGradientClipping
            && GradientOptions.GradientClippingMethod == GradientClippingMethod.ByNorm)
        {
            TapeClipNormThreadCache.LastPostClipNormSq = null;
            try
            {
                // Without canReuseNormInStep the caller may change the gradients after this clip (regularization),
                // so the device norm cannot stand in for the step's anomaly scan.
                ApplyTapeGlobalNormGradientClippingDeferred(
                    context, GradientOptions.MaxGradientNorm, normDescribesUpdate: canReuseNormInStep);
                _clippedAheadPreClipNormSq = TapeClipNormThreadCache.LastPreClipNormSq;
                if (canReuseNormInStep)
                {
                    _clippedAheadNormSq = TapeClipNormThreadCache.LastPostClipNormSq;
                }
            }
            finally
            {
                TapeClipNormThreadCache.LastPostClipNormSq = null;
            }
        }
        else
        {
            ApplyConfiguredTapeGradientClipping(context);
        }

        _gradientsClippedAhead = gradients;
    }

    /// <summary>The configured clip over the step's gradients, for a StepCore that clips itself.</summary>
    private protected void ApplyStepGradientClipping(TapeStepContext<T> context) => ApplyConfiguredTapeGradientClipping(context);

    // The clipping options on the tape step, as the vector path's ApplyGradientClipping applies them. Every
    // optimizer's tape step used to ignore them except Adam's and AdamW's, so the same options trained clipped
    // through Optimize and unclipped through Train.
    private void ApplyConfiguredTapeGradientClipping(TapeStepContext<T> context)
    {
        if (!GradientOptions.EnableGradientClipping) return;
        switch (GradientOptions.GradientClippingMethod)
        {
            case GradientClippingMethod.ByNorm:
                ApplyTapeGlobalNormGradientClippingDeferred(context, GradientOptions.MaxGradientNorm);
                break;
            case GradientClippingMethod.ByValue:
                ApplyTapeValueGradientClipping(context, GradientOptions.MaxGradientValue);
                break;
        }
    }

    /// <summary>
    /// The active regularization applied during gradient updates. Set
    /// by <see cref="SetRegularization"/>; defaults to L2 if the
    /// constructor was not given an explicit regularization.
    /// </summary>
    /// <remarks>
    /// Promoted from a test-only internal accessor
    /// (<c>GetRegularizationForTests</c>) to a public read-only property
    /// in PR #1368 (review comment: production code should not carry
    /// test-only APIs). Production consumers can use this to introspect
    /// the configured regularization without reflection.
    /// </remarks>
    public IRegularization<T, TInput, TOutput> ActiveRegularization => Regularization;

    /// <summary>
    /// True when this optimizer applies its regularization inside its own update, as a proximal step does, rather
    /// than leaving it to be added to the gradient. A network's training step then neither adds the term to the
    /// gradient (which would apply it twice) nor refuses the fused path over it (the fused kernel applies it too).
    /// </summary>
    internal virtual bool AppliesRegularizationInStep => false;

    /// <summary>
    /// Mixed-precision training context (null if mixed-precision is disabled).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Mixed-precision training uses both 16-bit (FP16) and 32-bit (FP32) floating-point
    /// numbers during optimization. This context manages the conversion between precisions and handles
    /// loss scaling to prevent numerical issues. When enabled, this can provide:
    /// - 2-3x faster training on modern GPUs (V100, A100, RTX 3000+)
    /// - ~50% memory reduction
    /// - Maintained accuracy through careful precision management
    /// </para>
    /// </remarks>
    protected MixedPrecisionContext? _mixedPrecisionContext;

    /// <summary>
    /// The learning rate scheduler to use for adjusting learning rate during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A learning rate scheduler automatically adjusts how fast your model
    /// learns during training. Common strategies include starting high and decreasing over time,
    /// or using warmup to slowly increase the learning rate at the beginning.
    /// </para>
    /// </remarks>
    protected ILearningRateScheduler? _learningRateScheduler;

    /// <summary>
    /// Specifies when to step the learning rate scheduler.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Controls whether the scheduler updates after each batch, each epoch, or uses warmup
    /// followed by per-epoch stepping.
    /// </para>
    /// </remarks>
    protected SchedulerStepMode _schedulerStepMode;

    // The fused plan's view of a per-epoch schedule (see TryGetFusedLrSchedule). SetLearningRate keeps it at the rate
    // the host scheduler holds, and the plan reads it on every step.
    private Tensors.Engines.Compilation.ExternalLrSchedule? _epochLrSchedule;

    /// <summary>
    /// Drives the external schedule a plan restored from a checkpoint reads. <c>ImportOptimizerState</c> rebuilds the
    /// plan's schedules, so the instance this optimizer handed out no longer reaches the plan; without this, a resumed
    /// run kept its epoch-end rate changes on the host while the plan stayed at the checkpointed rate.
    /// </summary>
    internal void AdoptRestoredFusedLrSchedule(Tensors.Engines.Compilation.ExternalLrSchedule restored)
    {
        if (restored is null) throw new ArgumentNullException(nameof(restored));
        if (_epochLrSchedule is null) return;
        _epochLrSchedule = restored;
        restored.LearningRate = _currentLearningRate;
    }

    /// <summary>
    /// Puts the model into training mode at the start of an Optimize run.
    /// Mirror call: <see cref="EndOptimizeRun"/>. Lifted to base in
    /// PR #1364 so every gradient optimizer can satisfy the H2 contract
    /// (training-mode toggle around the epoch loop) with a single call
    /// without duplicating the type-check + cast across 27 subclass
    /// Optimize methods (review #1364 C4nLO).
    /// </summary>
    /// <param name="solution">The model being optimized.</param>
    /// <summary>
    /// A zero-filled optimizer-state tensor (a moment, accumulator or velocity) for a parameter of <paramref name="shape"/>.
    /// With <paramref name="onDevice"/> (a float model on a GPU engine) it is created on the device, as PyTorch creates
    /// optimizer state with <c>zeros_like(param)</c> on the parameter's device: the fused GPU step updates it in place
    /// from the first step and a host read downloads it lazily. It used to be rented through the CUDA-only offload
    /// allocator, so on every other backend the state was a host tensor: the first device step declined, the host
    /// fallback ran, and engine ops left the state bound to a device copy the next device step then read.
    /// </summary>
    private protected static Tensor<T> CreateOptimizerStateTensor(int[] shape, bool onDevice)
    {
        if (onDevice && typeof(T) == typeof(float))
            return (Tensor<T>)(object)AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.CreateStateTensor(shape);
        var state = new Tensor<T>(shape);
        state.AsWritableSpan().Clear();   // arena-rented storage is not guaranteed zero
        return state;
    }

    protected static void BeginOptimizeRun(object? solution)
    {
        (solution as AiDotNet.Interfaces.INeuralNetwork<T>)?.SetTrainingMode(true);
    }

    /// <summary>
    /// Returns the model to eval mode at the end of an Optimize run.
    /// MUST be called from a finally block so the eval-mode invariant
    /// holds even if the epoch loop throws (next Predict / evaluation
    /// call would otherwise accidentally engage dropout / batchnorm
    /// running-stats).
    /// </summary>
    /// <param name="solution">The model being optimized.</param>
    protected static void EndOptimizeRun(object? solution)
    {
        (solution as AiDotNet.Interfaces.INeuralNetwork<T>)?.SetTrainingMode(false);
    }

    /// <summary>
    /// Returns true when the per-epoch convergence signal is below
    /// <paramref name="tolerance"/>. Implements the H6/issue-#1340 fix:
    /// compares CURRENT against PREVIOUS epoch fitness (not against
    /// best, which would false-positive-converge on epoch 0 because
    /// UpdateBestSolution copies currentStepData into bestStepData on
    /// the first iteration) and SKIPS the check on epoch 0 (where
    /// previousStepData is the pre-training baseline and a small
    /// delta is meaningless — review #1364 C4nK1). Always false when
    /// <c>UseEarlyStopping</c> is off: such a run takes all its epochs.
    /// </summary>
    /// <param name="epoch">The current epoch number (0-based).</param>
    /// <param name="current">Fitness data from this epoch.</param>
    /// <param name="previous">Fitness data from the prior epoch.</param>
    /// <param name="tolerance">The convergence threshold.</param>
    /// <returns>True if the optimizer should stop; false otherwise.</returns>
    protected bool IsConvergedAgainstPreviousEpoch(
        int epoch,
        OptimizationStepData<T, TInput, TOutput> current,
        OptimizationStepData<T, TInput, TOutput> previous,
        double tolerance)
    {
        if (epoch <= 0) return false;
        // A strictly flat score (e.g. quantized accuracy or a constant plateau before patience expires)
        // is governed by EarlyStoppingPatience rather than stopping after a single flat epoch.
        if (Options.EarlyStoppingPatience > 1
            && epoch < Options.EarlyStoppingPatience
            && NumOps.Equals(previous.FitnessScore, current.FitnessScore))
            return false;
        return FitnessChangeBelow(previous.FitnessScore, current.FitnessScore, tolerance);
    }

    /// <summary>The L2 norm of a whole tensor as a scalar, one engine reduction (zero for an empty tensor).</summary>
    protected T TensorL2Norm(Tensor<T> tensor)
    {
        if (tensor.Length == 0) return NumOps.Zero;
        var norm = Engine.TensorNorm(tensor);
        return norm.Length > 0 ? norm.AsSpan()[0] : NumOps.Zero;
    }

    private static readonly int[] s_allAxesRank1 = [0];
    private static readonly int[] s_allAxesRank2 = [0, 1];
    private static readonly int[] s_allAxesRank3 = [0, 1, 2];
    private static readonly int[] s_allAxesRank4 = [0, 1, 2, 3];

    internal static int[] GetAllAxes(int rank)
    {
        return rank switch
        {
            1 => s_allAxesRank1,
            2 => s_allAxesRank2,
            3 => s_allAxesRank3,
            4 => s_allAxesRank4,
            _ => BuildAllAxes(rank)
        };
    }

    private static int[] BuildAllAxes(int rank)
    {
        var axes = new int[rank];
        for (int i = 0; i < rank; i++)
        {
            axes[i] = i;
        }
        return axes;
    }

    /// <summary>
    /// Computes the sum of squared elements of <paramref name="tensor"/> entirely on-device,
    /// returning a singleton tensor of shape <c>[1, ..., 1]</c> matching <paramref name="tensor"/>'s rank
    /// with zero host synchronization.
    /// </summary>
    internal static Tensor<T> ComputeOnDeviceSumOfSquares(IEngine engine, Tensor<T> tensor)
    {
        var squared = engine.TensorMultiply(tensor, tensor);
        if (tensor.Rank == 0)
        {
            return squared;
        }
        return engine.ReduceSum(squared, GetAllAxes(tensor.Rank), keepDims: true);
    }

    /// <summary>
    /// Computes the L2 norm of <paramref name="tensor"/> entirely on-device,
    /// returning a singleton tensor of shape <c>[1, ..., 1]</c> matching <paramref name="tensor"/>'s rank
    /// with zero host synchronization.
    /// </summary>
    internal static Tensor<T> ComputeOnDeviceL2Norm(IEngine engine, Tensor<T> tensor)
    {
        return engine.TensorSqrt(ComputeOnDeviceSumOfSquares(engine, tensor));
    }

    /// <summary>
    /// The current step (batch) number for scheduler tracking.
    /// </summary>
    protected int _currentStep = 0;

    /// <summary>
    /// The current epoch number for scheduler tracking.
    /// </summary>
    protected int _currentEpoch = 0;

    /// <summary>
    /// Gets whether mixed-precision training is enabled for this optimizer.
    /// </summary>
    public bool IsMixedPrecisionEnabled => _mixedPrecisionContext != null;

    /// <summary>
    /// Gets the current learning rate scheduler, if one is configured.
    /// </summary>
    public ILearningRateScheduler? LearningRateScheduler => _learningRateScheduler;

    /// <summary>
    /// Resolves this optimizer's attached LR scheduler (if any) into a fused-side
    /// <see cref="Tensors.Engines.Compilation.LrSchedule"/> for
    /// <see cref="Fused.IFusedOptimizerSpec"/> implementations. Shared so the
    /// per-optimizer specs don't each repeat the mapping.
    /// <para>
    /// Every scheduler runs fused. A null or constant scheduler yields <paramref name="schedule"/> = null (the spec's
    /// <c>GetCurrentLearningRate</c> supplies the rate). A per-batch scheduler maps to the plan schedule of the same
    /// formula (<see cref="FusedLrScheduleMapper"/>), bit-identical to the eager sequence. Everything else - per-epoch
    /// and warmup-then-epoch stepping, metric-driven schedules, stateful custom schedulers, a scheduler already part-way
    /// through - gets an external schedule holding the optimizer's current rate: the fused step ends with
    /// <see cref="OnBatchEnd"/>, which steps the scheduler exactly as the eager loop does, and
    /// <see cref="SetLearningRate"/> hands the new rate to the plan before its next step.
    /// </para>
    /// </summary>
    protected bool TryGetFusedLrSchedule(out Tensors.Engines.Compilation.LrSchedule? schedule)
    {
        schedule = null;
        if (_learningRateScheduler is null
            || (_learningRateScheduler.GetType() == typeof(LearningRateSchedulers.ConstantLRScheduler)))
            return true;

        if (_schedulerStepMode == SchedulerStepMode.StepPerBatch
            && LearningRateSchedulers.FusedLrScheduleMapper.TryMap(_learningRateScheduler, out schedule))
            return true;

        schedule = _epochLrSchedule ??= Tensors.Engines.Compilation.LrSchedule.External(GetCurrentLearningRate());
        return true;
    }

    /// <summary>
    /// Gets the current scheduler step mode.
    /// </summary>
    public SchedulerStepMode SchedulerStepMode => _schedulerStepMode;

    /// <summary>
    /// Initializes a new instance of the GradientBasedOptimizerBase class.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the gradient-based optimizer with its initial settings.
    /// It's like preparing for your hike by choosing your starting point, deciding how big your steps
    /// will be, and how much you'll consider your previous direction when choosing your next step.
    /// </para>
    /// </remarks>
    /// <param name="model">The model to optimize (can be null if set later).</param>
    /// <param name="options">Options for the gradient-based optimizer.</param>
    protected GradientBasedOptimizerBase(
        IFullModel<T, TInput, TOutput>? model,
        GradientBasedOptimizerOptions<T, TInput, TOutput> options) :
        base(model, options)
    {
        // An invalid rate or decay would turn every weight into NaN at the first step, whichever model passed it on.
        RequireFiniteNonNegative(options.InitialLearningRate, nameof(options.InitialLearningRate));
        RequireFiniteNonNegative(PaperOptimizerFactory.ReadNumber(options, "WeightDecay") ?? 0.0, "WeightDecay");

        // Publish this optimizer to the network it was built for, so a model that configures an optimizer in its
        // constructor actually trains with it. Without this the field stays private to the derived model and the
        // tape trainer silently uses the base Adam default instead — see
        // NeuralNetworkBase.AdoptConfiguredOptimizer for the scale of that defect. Adoption never overwrites an
        // optimizer the model already chose. (#1789)
        if (model is NeuralNetworkBase<T> configuredNetwork
            && this is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> tapeOptimizer)
        {
            configuredNetwork.AdoptConfiguredOptimizer(tapeOptimizer);
        }

        GradientOptions = options;
        _currentMomentum = GradientOptions.InitialMomentum;
        _previousGradient = Vector<T>.Empty();
        _lastComputedGradients = Vector<T>.Empty();
        LossFunction = options.LossFunction;
        GradientCache = options.GradientCache;
        Regularization = options.Regularization;
        RegularizationExplicitlyConfigured = options.RegularizationExplicitlySet;

        // Initialize learning rate scheduler from options.
        //
        // UseAdaptiveLearningRate is itself a schedule — shrink while improving, grow while stalled
        // — so it is expressed as one rather than as a competing rule that writes the learning rate
        // behind the scheduler's back (which is what it used to do in
        // OptimizerBase.UpdateAdaptiveParameters, silently overwriting any configured schedule every
        // step). Installing it here means there is exactly one writer, an explicitly configured
        // scheduler simply replaces it, and the flag keeps its existing behavior for callers who
        // never touched schedulers.
        _learningRateScheduler = options.LearningRateScheduler;
        if (_learningRateScheduler is null && options.UseAdaptiveLearningRate)
        {
            // Stepped per fitness observation rather than on the SchedulerStepMode cadence, because
            // that is exactly when the inline rule it replaces used to run (UpdateAdaptiveParameters,
            // which most optimizers call per iteration). Only AdamOptimizer drives OnEpochEnd, so
            // leaving this one to the epoch cadence would silently stop every other optimizer from
            // adapting at all.
            _adaptiveSchedulerStepsOnFitness = true;
            _learningRateScheduler = AdaptiveSchedule(options);
        }

        _schedulerStepMode = options.SchedulerStepMode;

        // Use scheduler's current learning rate if available, otherwise use initial rate
        // Sync both learning rate fields so derived classes using either will get the correct value
        SetLearningRate(_learningRateScheduler?.CurrentLearningRate
            ?? GradientOptions.InitialLearningRate);
    }

    /// <inheritdoc/>
    internal override Action UseFitnessCalculator(IFitnessCalculator<T, TInput, TOutput> calculator)
    {
        bool changed = !ReferenceEquals(calculator, FitnessCalculator);
        var restore = base.UseFitnessCalculator(calculator);
        if (!changed || !_adaptiveSchedulerStepsOnFitness
            || _learningRateScheduler is not LearningRateSchedulers.AdaptiveFitnessScheduler scheduler) return restore;

        var restoreDirection = scheduler.UseScoreDirection(calculator.IsHigherScoreBetter);
        double previousMetric = _lastSchedulerMetric;
        return () =>
        {
            restore();
            restoreDirection();
            if (!ReferenceEquals(_learningRateScheduler, scheduler)) return;
            _lastSchedulerMetric = previousMetric;
            SetLearningRate(scheduler.CurrentLearningRate);
        };
    }

    /// <inheritdoc/>
    private protected override ILossFunction<T> TrainingLossOf(NeuralNetworkBase<T> network)
        => GradientOptions.LossFunctionExplicitlySet ? LossFunction : base.TrainingLossOf(network);

    /// <summary>
    /// When the optimizer's model is (re-)set and the caller did NOT explicitly configure
    /// <see cref="GradientBasedOptimizerOptions{T, TInput, TOutput}.LossFunction"/>, adopt
    /// the model's <see cref="IFullModel{T, TInput, TOutput}.DefaultLossFunction"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Without this, a model configured with e.g. <c>CategoricalCrossEntropyLoss&lt;float&gt;</c>
    /// silently trains under the optimizer-options default
    /// <c>MeanSquaredErrorLoss&lt;float&gt;</c>, because
    /// <see cref="GradientBasedOptimizerBase{T, TInput, TOutput}"/> reads its loss from the
    /// optimizer options at construction time. The shape mismatch (one-hot
    /// <c>[batch, vocab]</c> target vs MSE-on-<c>[batch, vocab]</c> prediction) typically
    /// blows up downstream in <c>TensorSubtract</c>.
    /// </para>
    /// <para>
    /// The caller's explicit choice always wins: if the options' loss was set explicitly
    /// (tracked by <see cref="GradientBasedOptimizerOptions{T, TInput, TOutput}.LossFunctionExplicitlySet"/>),
    /// we don't touch it. This means a user who genuinely wants to optimize a CCE-model
    /// under MSE can still do so by setting the optimizer's loss themselves.
    /// </para>
    /// </remarks>
    protected override void OnModelChanged(
        IFullModel<T, TInput, TOutput>? oldModel,
        IFullModel<T, TInput, TOutput> newModel)
    {
        base.OnModelChanged(oldModel, newModel);

        // ADOPTION RUNS HERE TOO, not only in the constructors. SetModel is the documented "set
        // later" path and routes through this method, so an optimizer configured at construction and
        // attached to its network afterwards used to be silently replaced by the model's own default
        // -- the configured object still existed, it just never ran. Adoption never overwrites an
        // optimizer the model already chose, so running it twice is harmless.
        if (newModel is NeuralNetworkBase<T> configuredNetwork
            && this is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> tapeOptimizer)
        {
            configuredNetwork.AdoptConfiguredOptimizer(tapeOptimizer);
        }

        if (GradientOptions.LossFunctionExplicitlySet)
        {
            return;
        }

        ILossFunction<T>? modelDefault = null;
        try
        {
            modelDefault = newModel.DefaultLossFunction;
        }
        catch (InvalidOperationException)
        {
            // Some IFullModel implementations throw if accessed before configuration;
            // treat that as "no model-side default available" and keep the optimizer's
            // default (MSE).
        }

        if (modelDefault is null)
        {
            return;
        }

        LossFunction = modelDefault;
        // Mirror to the options so consumers that read GradientOptions.LossFunction
        // (e.g. AiModelBuilder facade, debug logging) see the synced value too.
        // The back-door setter does NOT flip LossFunctionExplicitlySet, so a future
        // SetModel call still re-syncs from the new model's default.
        GradientOptions.SetLossFunctionFromAutoSync(modelDefault);
    }

    /// <summary>
    /// Sets the current learning rate, synchronizing both the double field (_currentLearningRate)
    /// and the generic T field (CurrentLearningRate) used by derived optimizers.
    /// </summary>
    /// <param name="learningRate">The new learning rate value.</param>
    private static void RequireFiniteNonNegative(double value, string name)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value < 0.0)
            throw new ArgumentOutOfRangeException(name, value, $"The optimizer's {name} must be finite and non-negative.");
    }

    private void SetLearningRate(double learningRate)
    {
        _currentLearningRate = learningRate;
        _rateSetOverSchedule = false;
        CurrentLearningRate = NumOps.FromDouble(learningRate);
        if (_epochLrSchedule is not null) _epochLrSchedule.LearningRate = learningRate;
    }

    private LearningRateSchedulers.AdaptiveFitnessScheduler AdaptiveSchedule(
        GradientBasedOptimizerOptions<T, TInput, TOutput> options) => new(
            baseLearningRate: options.InitialLearningRate,
            decay: options.LearningRateDecay,
            minLearningRate: options.MinLearningRate,
            maxLearningRate: options.MaxLearningRate,
            // The metric fed to the scheduler is this optimizer's fitness score, whose direction
            // depends on the calculator (a loss vs R²/accuracy). Passing the direction keeps the
            // rule identical to the inline one it replaces, which compared via IsBetterFitness.
            higherIsBetter: FitnessCalculator.IsHigherScoreBetter);

    /// <summary>
    /// Trains at a constant rate, without a schedule, until the returned action puts the rate and the schedule back.
    /// </summary>
    internal Action UseConstantLearningRate(double learningRate)
    {
        var scheduler = _learningRateScheduler;
        var optionsScheduler = GradientOptions.LearningRateScheduler;
        bool stepsOnFitness = _adaptiveSchedulerStepsOnFitness;
        double initial = GradientOptions.InitialLearningRate;
        double current = _currentLearningRate;

        _learningRateScheduler = null;
        _adaptiveSchedulerStepsOnFitness = false;
        GradientOptions.LearningRateScheduler = null;
        GradientOptions.InitialLearningRate = learningRate;
        SetLearningRate(learningRate);

        return () =>
        {
            _learningRateScheduler = scheduler;
            _adaptiveSchedulerStepsOnFitness = stepsOnFitness;
            GradientOptions.LearningRateScheduler = optionsScheduler;
            GradientOptions.InitialLearningRate = initial;
            SetLearningRate(current);
        };
    }

    /// <summary>
    /// Restores the learning rate to the schedule's current rate (the initial rate when no scheduler is set), in both
    /// learning-rate fields, for an optimizer's <see cref="OptimizerBase{T, TInput, TOutput}.InitializeAdaptiveParameters"/>.
    /// </summary>
    /// <remarks>
    /// Those overrides used to assign <c>CurrentLearningRate = InitialLearningRate</c>. Called from the constructor,
    /// after this base had synced the rate to the scheduler, that put a warmup schedule's first step at the full rate
    /// instead of its starting rate (0 for WSD and linear warmup), and left <c>CurrentLearningRate</c> (the eager step)
    /// disagreeing with <see cref="GetCurrentLearningRate"/> (the fused step).
    /// </remarks>
    private protected void ResetLearningRateToSchedule()
        => SetLearningRate(_learningRateScheduler?.CurrentLearningRate ?? GradientOptions.InitialLearningRate);

    /// <summary>
    /// The optimizer's step position: its batch counter, learning rate, last schedule metric and the schedule's own
    /// state. A fused step advances these (<see cref="OnBatchEnd"/>) without touching the eager moments, so restoring
    /// them puts the optimizer back where it was before the fused steps, for the fused session to redo them eagerly.
    /// </summary>
    internal object CaptureStepPosition()
        => new StepPosition(_currentStep, _currentLearningRate, _lastSchedulerMetric,
            _learningRateScheduler?.GetState() is { } state ? new Dictionary<string, object>(state) : null);

    /// <summary>Restores a position <see cref="CaptureStepPosition"/> returned.</summary>
    internal void RestoreStepPosition(object position)
    {
        var p = (StepPosition)position;
        _currentStep = p.Step;
        _lastSchedulerMetric = p.SchedulerMetric;
        if (p.SchedulerState is not null) _learningRateScheduler?.LoadState(new Dictionary<string, object>(p.SchedulerState));
        SetLearningRate(p.LearningRate);
    }

    private sealed record StepPosition(int Step, double LearningRate, double SchedulerMetric,
        Dictionary<string, object>? SchedulerState);

    #region DataLoader Integration

    // The row count of the training set the latest batcher was built over; null before any.
    private int? _fitTrainingSetExamples;
    // Identity of the training set the current fit runs over. Held weakly: the optimizer outlives its fits, and a
    // strong reference would keep the last training set (XTrain, YTrain and the rest) alive with it.
    private WeakReference<object>? _fitInputData;
    private object? _fitToken;

    // The current fit's training inputs (weakly held: the caller owns the data), handed to the model with the
    // training-set size so an objective defined over the whole training set can read it.
    private WeakReference<object>? _fitTrainingInput;

    private object? FitTrainingInput => _fitTrainingInput is not null && _fitTrainingInput.TryGetTarget(out var input) ? input : null;

    /// <summary>
    /// Creates a data batcher for the given optimization input data using configured sampling options.
    /// </summary>
    /// <param name="inputData">The optimization input data to batch.</param>
    /// <param name="batchSize">The batch size for training.</param>
    /// <returns>An OptimizationDataBatcher configured with the optimizer's sampling options.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a helper that splits your training data
    /// into smaller batches for efficient training. The batching behavior is controlled by:
    /// - DataSampler (if set): Advanced sampling strategies like weighted/curriculum learning
    /// - ShuffleData: Whether to randomize the order each epoch
    /// - DropLastBatch: Whether to discard incomplete final batches
    /// - RandomSeed: For reproducible randomization
    ///
    /// **Example usage:**
    /// <code>
    /// var batcher = CreateBatcher(inputData, batchSize: 32);
    /// foreach (var (xBatch, yBatch, indices) in batcher.GetBatches())
    /// {
    ///     var gradient = CalculateGradient(model, xBatch, yBatch);
    ///     model = UpdateSolution(model, gradient);
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    protected OptimizationDataBatcher<T, TInput, TOutput> CreateBatcher(
        OptimizationInputData<T, TInput, TOutput> inputData,
        int batchSize,
        int epoch = 0)
    {
        AnnounceVarianceReductionEpoch(inputData, batchSize, epoch);
        var batcher = NewBatcher(inputData, batchSize, GradientOptions.DataSampler, epoch);
        // The training set the batches come from, for a model whose objective spreads a per-dataset term over it. A new
        // training set starts a new fit, so a data-parallel total derived from it is computed again once.
        object? previousInputData = null;
        _fitInputData?.TryGetTarget(out previousInputData);
        if (!ReferenceEquals(inputData, previousInputData) || _fitTrainingSetExamples != batcher.DataSize)
        {
            _fitInputData = new WeakReference<object>(inputData);
            _fitToken = new object();
        }

        _fitTrainingSetExamples = batcher.DataSize;
        _fitTrainingInput = inputData.XTrain is { } xTrain ? new WeakReference<object>(xTrain) : null;
        if (epoch == 0) BeginTrainingRun((long)batcher.NumBatches * GradientOptions.MaxIterations, GradientOptions.MaxIterations);
        return batcher;
    }

    /// <summary>
    /// Creates a data batcher with a custom sampler, overriding the configured options.
    /// </summary>
    /// <param name="inputData">The optimization input data to batch.</param>
    /// <param name="batchSize">The batch size for training.</param>
    /// <param name="sampler">The custom sampler to use for advanced sampling strategies.</param>
    /// <returns>An OptimizationDataBatcher with the custom sampler.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this when you want to try a different sampling strategy
    /// without changing the optimizer's default configuration.
    ///
    /// **Example:**
    /// <code>
    /// // Create a curriculum learning sampler
    /// var sampler = Samplers.Curriculum(difficulties, totalEpochs: 100);
    /// var batcher = CreateBatcher(inputData, batchSize: 32, sampler: sampler);
    ///
    /// // Use balanced sampling for class imbalance
    /// var sampler2 = Samplers.Balanced(labels, numClasses: 10);
    /// var batcher2 = CreateBatcher(inputData, batchSize: 32, sampler2: sampler2);
    /// </code>
    /// </para>
    /// </remarks>
    protected OptimizationDataBatcher<T, TInput, TOutput> CreateBatcher(
        OptimizationInputData<T, TInput, TOutput> inputData,
        int batchSize,
        IDataSampler sampler,
        int epoch = 0)
    {
        AnnounceVarianceReductionEpoch(inputData, batchSize, epoch);
        return NewBatcher(inputData, batchSize, sampler, epoch);
    }

    // Several processes walk the same batches: each holds its share of a batch that is larger by the number of processes.
    private OptimizationDataBatcher<T, TInput, TOutput> NewBatcher(
        OptimizationInputData<T, TInput, TOutput> inputData, int batchSize, IDataSampler? sampler, int epoch)
    {
        bool dropLast = GradientOptions.DropLastBatch;
        if (inputData.YTrain is Tensor<T> target && OneSampleOf(inputData.XTrain) is { } sample)
        {
            // One sequence is one batch: taking its steps apart would train on pieces of it in random order.
            inputData = new OptimizationInputData<T, TInput, TOutput>
            {
                XTrain = WithSampleAxis<TInput>(sample),
                YTrain = target.Rank > 0 && target.Shape[0] == 1 && sample.Shape[0] != 1 ? inputData.YTrain : WithSampleAxis<TOutput>(target),
            };
            sampler = null;
            dropLast = false;
        }

        return new(
            inputData,
            DataParallel?.GlobalBatchSize(batchSize, InputHelper<T, TInput>.GetBatchSize(inputData.XTrain), dropLast) ?? batchSize,
            shuffle: GradientOptions.ShuffleData,
            dropLast: dropLast,
            seed: DataParallel?.ShuffleSeed ?? GradientOptions.Seed ?? UsedSeed,
            sampler: DataParallel is { } processes ? processes.ShareOrder(sampler) : sampler,
            epoch: epoch)
        {
            // Processes that train together must all take the same number of batches.
            StopToken = DataParallel is null ? BuildCancellation.Token : CancellationToken.None,
        };
    }

    private protected override int? ShuffleSeed => GradientOptions.Seed ?? UsedSeed;

    /// <summary>
    /// Notifies the sampler that a new epoch has started (for epoch-aware samplers).
    /// </summary>
    /// <param name="currentEpoch">The current epoch number (0-based).</param>
    /// <remarks>
    /// <para>Call this at the beginning of each training epoch when using adaptive samplers
    /// like curriculum learning or self-paced learning that adjust their behavior over time.</para>
    /// </remarks>
    protected void NotifyEpochStart(int currentEpoch)
    {
        // All ranks must leave together, before any peer enters the first gradient reduction.
        var cancellation = BuildCancellation.Token;
        if (DataParallel is { } group)
        {
            if (group.Any(cancellation.IsCancellationRequested))
                throw new OperationCanceledException(cancellation);
        }
        else
        {
            cancellation.ThrowIfCancellationRequested();
        }
        // Crossing into epoch N means epoch N-1 just ended. Raising the epoch-end event here is
        // what gives EVERY optimizer an epoch cadence, rather than the one that happened to call
        // OnEpochEnd itself.
        //
        // All 28 gradient optimizers call NotifyEpochStart at the top of their epoch loop, but
        // only AdamOptimizer called OnEpochEnd at the bottom of its own. So for the other 27, a
        // user-configured StepPerEpoch or WarmupThenEpoch schedule never advanced: the learning
        // rate stayed at its initial value for the entire run no matter what schedule was
        // attached. That is a configured-but-inert mechanism, and silent -- the schedule is
        // accepted, stored, and simply never consulted.
        //
        // Ticking on entry rather than on exit means the final epoch raises no end event. Nothing
        // observes it: a schedule only affects steps that come after it, and there are none.
        if (currentEpoch > 0)
        {
            OnEpochEnd();
        }

        GradientOptions.DataSampler?.OnEpochStart(currentEpoch);
    }

    #endregion

    /// <inheritdoc/>
    public virtual Vector<T> LastComputedGradients => _lastComputedGradients;

    /// <summary>
    /// Enables mixed-precision training for this optimizer.
    /// </summary>
    /// <param name="config">Configuration for mixed-precision training (optional, uses defaults if null).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Mixed-precision training uses a mix of 16-bit (FP16) and 32-bit (FP32) floating-point
    /// numbers during optimization to achieve faster training while maintaining accuracy.
    ///
    /// Benefits:
    /// - **2-3x faster** on modern GPUs with Tensor Cores (V100, A100, RTX 3000+)
    /// - **~50% memory reduction** allows larger batches or models
    /// - **Maintained accuracy** through FP32 master weights and loss scaling
    ///
    /// When to use:
    /// - ✅ Training large models with gradient-based optimizers
    /// - ✅ Using modern GPUs with Tensor Core support
    /// - ✅ Memory-constrained scenarios
    /// - ❌ CPU-only training (minimal benefit)
    /// - ❌ Non-gradient optimizers (genetic algorithms, etc.)
    ///
    /// Note: Only works with float (FP32) as the base type T.
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var features = new Matrix&lt;float&gt;(new float[,] { { 1.0f, 2.0f }, { 3.0f, 4.0f } });
    /// var labels = new Vector&lt;float&gt;(new float[] { 0.0f, 1.0f });
    ///
    /// // Mixed precision is enabled through the builder, which turns it on for the
    /// // gradient-based optimizer it configures.
    /// var result = new AiModelBuilder&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;()
    ///     .ConfigureModel(new SimpleRegression&lt;float&gt;())
    ///     .ConfigureMixedPrecision(AiDotNet.MixedPrecision.MixedPrecisionConfig.Conservative())
    ///     .Build(features, labels);
    /// </code>
    /// </example>
    /// <exception cref="NotSupportedException">Thrown when T is not float.</exception>
    /// <exception cref="InvalidOperationException">Thrown when mixed-precision is already enabled.</exception>
    internal virtual void EnableMixedPrecision(LocalMixedPrecisionConfig? config = null)
    {
        // Check that T is float
        if (typeof(T) != typeof(float))
        {
            throw new NotSupportedException(
                $"Mixed-precision training is only supported for optimizers with type parameter float. " +
                $"Current type: {typeof(T).Name}. " +
                $"Use Optimizer<float, ...> to enable mixed-precision training.");
        }

        if (_mixedPrecisionContext != null)
        {
            throw new InvalidOperationException(
                "Mixed-precision training is already enabled. Call DisableMixedPrecision() first if you want to change the configuration.");
        }

        _mixedPrecisionContext = new MixedPrecisionContext(config);
    }

    /// <summary>
    /// Disables mixed-precision training and releases associated resources.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This turns off mixed-precision training and returns the optimizer to
    /// standard FP32 operation. Useful for debugging or comparing performance.
    /// </para>
    /// </remarks>
    internal virtual void DisableMixedPrecision()
    {
        if (_mixedPrecisionContext != null)
        {
            _mixedPrecisionContext.Dispose();
            _mixedPrecisionContext = null;
        }
    }

    /// <summary>
    /// Gets the mixed-precision training context (if enabled).
    /// </summary>
    /// <returns>The mixed-precision context, or null if mixed-precision is disabled.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This provides access to the mixed-precision training internals,
    /// such as the current loss scale and overflow statistics. Useful for monitoring and debugging.
    /// </para>
    /// </remarks>
    internal virtual MixedPrecisionContext? GetMixedPrecisionContext()
    {
        return _mixedPrecisionContext;
    }

    /// <summary>
    /// Creates a regularization technique based on the provided options.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method sets up a way to prevent the model from becoming too complex.
    /// It's like adding rules to your hiking strategy to avoid taking unnecessarily complicated paths.
    /// </para>
    /// </remarks>
    /// <param name="options">The options specifying the regularization technique to use.</param>
    /// <returns>An instance of the specified regularization technique.</returns>
    protected IRegularization<T, TInput, TOutput> CreateRegularization(GradientDescentOptimizerOptions<T, TInput, TOutput> options)
    {
        return RegularizationFactory.CreateRegularization<T, TInput, TOutput>(options.RegularizationOptions);
    }

    /// <summary>
    /// Calculates the gradient for the given model and input data.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method calculates how steep the hill is and in which direction.
    /// It helps determine which way the optimizer should step to improve the model.
    /// </para>
    /// </remarks>
    /// <param name="model">The current model.</param>
    /// <param name="X">The input features.</param>
    /// <param name="y">The target values.</param>
    /// <returns>The calculated gradient.</returns>
    /// <summary>
    /// Calculates the gradient for the given solution and input data.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method calculates how steep the hill is and in which direction.
    /// It helps determine which way the optimizer should step to improve the model.
    /// This implementation uses the loss function's derivative for efficient gradient calculation.
    /// </para>
    /// <para><b>Production Enhancement:</b>
    /// If the model implements IGradientComputable, this method automatically uses efficient
    /// backpropagation-based gradient computation. Otherwise, it falls back to the traditional
    /// approach using loss function derivatives.
    /// </para>
    /// </remarks>
    /// <param name="solution">The current solution.</param>
    /// <param name="X">The input features.</param>
    /// <param name="y">The target values.</param>
    /// <returns>The calculated gradient.</returns>
    protected virtual Vector<T> CalculateGradient(
        IFullModel<T, TInput, TOutput> solution,
        TInput X,
        TOutput y)
    {
        RequireObjectiveIsTrained(solution, X, y);
        using var __trainingSet = NeuralNetworks.NeuralNetworkBase<T>.ScopeTrainingSetExamples(_fitTrainingSetExamples, _fitToken, FitTrainingInput);
        bool applyRegularization = AppliesRegularizationTo(solution);
        // The cached gradient is the regularized one, so the key carries the regularization that went into it: two
        // optimizers sharing a cache (copied options) must not hand an unregularized gradient to one that regularizes,
        // nor one regularized at another strength.
        // Several processes exchange every gradient: one that found its gradient in the cache would leave the others waiting.
        string? cacheKey = DataParallel is null
            ? GenerateGradientCacheKey(solution, X, y) + RegularizationCacheKeySuffix(applyRegularization)
            : null;
        var cachedGradient = cacheKey is null ? null : GradientCache.GetCachedGradient(cacheKey);
        if (cachedGradient != null)
        {
            // CRITICAL: Clone the cached gradient to prevent external modifications from corrupting the cache.
            // If we return the cached vector directly, callers could modify it (e.g., during AllReduce operations),
            // which would corrupt the cache for future calls with the same key.
            var clonedGradient = new Vector<T>(cachedGradient.Parameters.ToArray());

            _lastComputedGradients = clonedGradient;
            return clonedGradient;
        }

        long recordedLosses = RecordedLosses(solution);
        Vector<T> gradient = DataParallel is { } processes
            ? processes.AverageGradient(solution, X, y, LossFunction, (rows, targets) => MeanGradient(solution, rows, targets))
            : MeanGradient(solution, X, y);
        ObserveBatchLoss(solution, recordedLosses);

        // Apply regularization to the gradient. The previous code called the
        // 1-arg Regularize(Vector<T>) overload on the parameters, then ADDED
        // its return value to the gradient — but that overload is defined as
        // "return the regularized COEFFICIENTS" (e.g. L2 returns (1-λ)·params),
        // not "return the regularization gradient contribution". For default
        // L2 (strength=0.01) this added 0.99·params to every gradient on
        // every step, which alone collapsed every weight toward zero and was
        // the root cause of the residual mode collapse left by PR #1351.
        //
        // Correct semantics: the regularization gradient contribution is
        // d/dθ(R(θ)). For L2 R(θ)=½λ‖θ‖² that's λ·θ; for L1 R(θ)=λ‖θ‖₁ that
        // is λ·sign(θ). Both can be derived from the 1-arg overload via
        // `params - Regularize(params)` (= λ·θ for L2; = soft-thresholding
        // shift for L1), so the gradient contribution is the DIFFERENCE
        // between params and the regularizer's coefficient transform — the
        // exact opposite of what the previous code computed.
        // Use the regularizer's gradient-aware Regularize overload
        // (Regularize(gradient, coefficients)) which adds the proper
        // gradient contribution: 2*lambda*p for L2, sign(p)*lambda for
        // L1 (the SOFT-THRESHOLD identity `params - Regularize(params)`
        // is WRONG for L1 — it only holds on the convex envelope, not
        // on individual entries that crossed zero). Each regularizer
        // already implements its own gradient math via this overload
        // (see RegularizationBase.Regularize(TOutput, TOutput)) — the
        // optimizer should ALWAYS go through it instead of
        // reconstructing the gradient from the prox transform
        // (review #1364 C4nKJ).
        var parameters = InterfaceGuard.Parameterizable(solution).GetParameters();

        // `gradient` and the model's flat `parameters` are both
        // Vector<T> here. Route through the Vector-direct overload on
        // RegularizationBase when available — bypasses the TOutput
        // surface entirely and avoids the per-batch
        // Tensor<T>.ToVector() copy the generic
        // Regularize(TOutput, TOutput) round-trip would cost when
        // TOutput is Tensor<T> (the canonical NN optimizer
        // parameterization). The Vector-direct method is on the base
        // CLASS — NOT the interface — so external IRegularization
        // implementers stay binary-compatible. For non-base
        // implementations we wrap via Tensor<T>.FromVector and call
        // the TOutput overload (slower but correct).
        //
        // Pre-PR-#1381 this site called
        // `(TOutput)(object)gradient` which threw InvalidCastException
        // for TOutput = Tensor<T> (Vector<T> doesn't derive from
        // Tensor<T>) — that exception was the root cause of #1380's
        // "BuildAsync produces uniform output" symptom (model never
        // got past its first batch step).
        Vector<T> Regularize(Vector<T> g) => applyRegularization ? AddRegularizationGradient(g, parameters) : g;

        // Clip if enabled, on the configured side of the regularization (GradientBasedOptimizerOptions.RegularizationOrder).
        if (!RegularizesAfterClip) gradient = Regularize(gradient);
        gradient = ApplyGradientClipping(gradient);
        if (RegularizesAfterClip) gradient = Regularize(gradient);

        if (cacheKey is not null) GradientCache.CacheGradient(cacheKey, new GradientModel<T>(gradient));

        // Store for external access (enables gradient clipping, true DDP, debugging, etc.)
        _lastComputedGradients = gradient;

        return gradient;
    }

    /// <summary>The mean gradient of the loss over the given rows, before regularization and clipping.</summary>
    private Vector<T> MeanGradient(IFullModel<T, TInput, TOutput> solution, TInput X, TOutput y)
    {
        Vector<T> gradient;

        // Track whether the gradient came from the IGradientComputable fast-path
        // (which back-propagates through a tape-built scalar loss whose
        // ComputeTapeLoss already averages over the batch via ReduceMean) or
        // the loss-derivative fallback (which returns the per-element loss
        // derivative summed over the batch). The fast-path gradient is
        // ALREADY the mean-batch gradient — dividing again by the batch size
        // below produces a 1/N² scale and reduces effective step magnitude
        // proportionally, which mode-collapses Transformer training under
        // BuildAsync's batched Optimize loop (Adam.UpdateSolution at
        // BatchSize=8 sees gradients 8× too small for any meaningful step).
        // Fixes the residual mode collapse left by PR #1351.
        bool gradientIsAlreadyMeanScaled;

        // Try to use explicit gradient computation if available (more efficient and accurate)
        if (solution is IGradientComputable<T, TInput, TOutput> gradientComputable)
        {
            using (RecordEagerNetworkGradient(solution))
                gradient = gradientComputable.ComputeGradients(X, y, LossFunction);
            gradientIsAlreadyMeanScaled = true;
        }
        else
        {
            // Fallback to traditional gradient computation via loss function derivative
            TOutput predictions = solution.Predict(X);
            gradientIsAlreadyMeanScaled = false;

            if (predictions is Tensor<T> tensorPredictions && y is Tensor<T> tensorY)
            {
                // When prediction and target have different shapes (e.g.,
                // Transformer output [B, S, V] vs target [B, S] integer
                // indices), one-hot encode the target to match before
                // flattening to vectors. Without this, ToVector() produces
                // different-length vectors and CalculateDerivative throws.
                // Fixes #1115 — affects ALL gradient-based optimizers.
                //
                // Only one-hot encode when target rank is exactly 1 less than
                // predicted rank (classification shape contract). For singleton
                // dimension mismatches (e.g., [B] vs [B,1]), reshape instead.
                if (tensorPredictions.Shape.Length > tensorY.Shape.Length)
                {
                    int numClasses = tensorPredictions.Shape[tensorPredictions.Shape.Length - 1];

                    if (numClasses > 1 && tensorY.Shape.Length == tensorPredictions.Shape.Length - 1)
                    {
                        // Validate shape prefix matches
                        for (int d = 0; d < tensorY.Shape.Length; d++)
                        {
                            if (tensorY.Shape[d] != tensorPredictions.Shape[d])
                            {
                                throw new ArgumentException(
                                    $"Target shape dimension {d} ({tensorY.Shape[d]}) does not match " +
                                    $"predicted shape dimension {d} ({tensorPredictions.Shape[d]}).");
                            }
                        }

                        var numOps = MathHelper.GetNumericOperations<T>();
                        var oneHot = new Tensor<T>(tensorPredictions.Shape.ToArray());
                        var oneHotSpan = oneHot.AsWritableSpan();
                        var contiguousY = tensorY.IsContiguous ? tensorY : tensorY.Contiguous();
                        double[] rawVals = ConversionsHelper.ToDoubles<T>(contiguousY.AsSpan());
                        int batchElements = rawVals.Length;
                        for (int i = 0; i < batchElements; i++)
                        {
                            double rawVal = rawVals[i];
                            int classIdx = (int)rawVal;
                            if (rawVal != classIdx)
                            {
                                throw new ArgumentException(
                                    $"Target value {rawVal} at position {i} is not an integer class index.");
                            }
                            if (classIdx < 0 || classIdx >= numClasses)
                            {
                                throw new ArgumentOutOfRangeException(nameof(y),
                                    $"Class index {classIdx} at position {i} is out of range [0, {numClasses}).");
                            }
                            oneHotSpan[i * numClasses + classIdx] = numOps.One;
                        }
                        oneHot.MarkModified();
                        tensorY = oneHot;
                    }
                    else if (tensorY.Length == tensorPredictions.Length)
                    {
                        // Singleton dimension alignment (e.g., [B] → [B,1])
                        tensorY = tensorY.Reshape(tensorPredictions.Shape.ToArray());
                    }
                }
                gradient = LossFunction.ComputeGradient(tensorPredictions.ToVector(), tensorY.ToVector());
            }
            else if (predictions is Vector<T> vectorPredictions && y is Vector<T> vectorY)
            {
                gradient = LossFunction.ComputeGradient(vectorPredictions, vectorY);
            }
            else
            {
                throw new ArgumentException("Unsupported prediction or target type");
            }
        }

        // Scale the gradient by the batch size ONLY for the loss-derivative
        // fallback path. The IGradientComputable fast-path returns a gradient
        // that the loss function's ComputeTapeLoss already averaged over the
        // batch (and over any sequence/spatial axes) — dividing by batchSize
        // a second time would compound to 1/N² and collapse Transformer
        // training under BuildAsync's batched Optimize loop.
        //
        // CRITICAL: this divide must run BEFORE the regularization
        // contribution is added — otherwise non-IGradientComputable
        // models optimize `mean(loss) + R(θ)/N` while
        // IGradientComputable models optimize `mean(loss) + R(θ)`, and
        // the effective regularization strength becomes batch-size
        // dependent and inconsistent across paths. (PR #1364 review.)
        if (!gradientIsAlreadyMeanScaled)
        {
            int batchSize = InputHelper<T, TInput>.GetBatchSize(X);
            gradient = gradient.Divide(NumOps.FromDouble(batchSize));
        }

        return gradient;
    }

    /// <summary>Whether this optimizer's gradient of <paramref name="solution"/> includes the regularizer's.</summary>
    /// <remarks>
    /// A neural network trains with only the regularization its caller chose, on every path: its own step, the fused
    /// step and the streaming loop never apply the options' implicit L2 default, so this path does not either.
    /// </remarks>
    private bool AppliesRegularizationTo(IFullModel<T, TInput, TOutput> solution) =>
        RegularizationExplicitlyConfigured || solution is not NeuralNetworks.NeuralNetworkBase<T>;

    /// <summary>Adds the regularizer's gradient at <paramref name="parameters"/> to <paramref name="gradient"/>.</summary>
    private Vector<T> AddRegularizationGradient(Vector<T> gradient, Vector<T> parameters)
    {
        if (Regularization is RegularizationNs.RegularizationBase<T, TInput, TOutput> regBase)
            return regBase.Regularize(gradient, parameters);
        // External IRegularization implementations: route through the
        // shared Vector↔TOutput bridge so the wrap/unwrap logic stays
        // in one place. RegularizationBase's Vector-direct fallback
        // uses the same bridge — adding a new TOutput shape only
        // requires updating RegularizationVectorBridge.
        return RegularizationNs.RegularizationVectorBridge<T, TInput, TOutput>
            .Invoke(Regularization, gradient, parameters);
    }

    /// <summary>
    /// Adds the regularizer's curvature at <paramref name="parameters"/> to the loss's <paramref name="hessian"/>, so a
    /// second-order step uses the curvature of the objective whose gradient it follows. Without it, a direction in which
    /// the loss is flatter than the penalty overshoots by their ratio and the iteration diverges.
    /// </summary>
    private Matrix<T> AddRegularizationCurvature(
        IFullModel<T, TInput, TOutput> model, Matrix<T> hessian, Vector<T> parameters)
    {
        if (!AppliesRegularizationTo(model) || Regularization is null
            || Regularization is RegularizationNs.NoRegularization<T, TInput, TOutput>)
        {
            return hessian;
        }

        // Each parameter's two points lie away from zero on its own side, so the kink of an L1 penalty (whose curvature
        // is zero on both sides) is never between them.
        int n = parameters.Length;
        var none = new Vector<T>(n);
        var side = (Vector<T>)Engine.Sign((Vector<T>)Engine.Add(
            (Vector<T>)Engine.Sign(parameters), Engine.Fill(n, NumOps.FromDouble(0.5))));
        var steps = Matrix<T>.CreateDiagonal((Vector<T>)Engine.Multiply(side, NumOps.FromDouble(1e-3)));
        var curvature = new Matrix<T>(n, n);
        for (int i = 0; i < n; i++)
        {
            var step = steps.GetRow(i);
            var near = (Vector<T>)Engine.Add(parameters, step);
            var far = (Vector<T>)Engine.Add(near, step);
            var change = (Vector<T>)Engine.Subtract(
                AddRegularizationGradient(none, far), AddRegularizationGradient(none, near));
            change.AsSpan().CopyTo(curvature.GetRowSpan(i));
        }

        // Row i was measured over step i; dividing by the signed step also undoes its direction.
        var perStep = Matrix<T>.CreateDiagonal((Vector<T>)Engine.Multiply(side, NumOps.FromDouble(1e3)));
        return Engine.MatrixAdd(hessian, Engine.MatrixTranspose(Engine.MatrixMultiply(perStep, curvature)));
    }

    /// <summary>
    /// Applies gradient clipping based on the configured options.
    /// </summary>
    /// <param name="gradient">The gradient to clip.</param>
    /// <returns>The clipped gradient.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Gradient clipping prevents training instability by limiting
    /// how large gradients can become. This is especially important for deep networks and RNNs
    /// where gradients can "explode" (become extremely large) during backpropagation.
    /// </para>
    /// </remarks>
    protected virtual Vector<T> ApplyGradientClipping(Vector<T> gradient)
    {
        if (!GradientOptions.EnableGradientClipping)
        {
            return gradient;
        }

        return GradientOptions.GradientClippingMethod switch
        {
            // PyTorch's coefficient, as the tape step and the fused plan apply it (see ClipByNormPyTorchCoefficient).
            GradientClippingMethod.ByNorm => GradientClippingHelper.ClipByNormPyTorchCoefficient(gradient, GradientOptions.MaxGradientNorm),
            GradientClippingMethod.ByValue => GradientClippingHelper.ClipByValue(gradient, GradientOptions.MaxGradientValue) ?? gradient,
            _ => gradient
        };
    }

    /// <summary>
    /// Checks if the current gradients are exhibiting exploding gradient behavior.
    /// </summary>
    /// <param name="threshold">The threshold above which gradients are considered exploding. Default is 1000.</param>
    /// <returns>True if gradients are exploding, false otherwise.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method helps detect when training is becoming unstable.
    /// If gradients become too large, it usually indicates a problem with the learning rate
    /// or model architecture that needs to be addressed.
    /// </para>
    /// </remarks>
    public bool AreGradientsExploding(double threshold = 1000.0)
    {
        if (_lastComputedGradients == null || _lastComputedGradients.Length == 0)
        {
            return false;
        }

        return GradientClippingHelper.AreGradientsExploding(_lastComputedGradients, threshold);
    }

    /// <summary>
    /// Checks if the current gradients are exhibiting vanishing gradient behavior.
    /// </summary>
    /// <param name="threshold">The threshold below which gradients are considered vanishing. Default is 1e-7.</param>
    /// <returns>True if gradients are vanishing, false otherwise.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Vanishing gradients occur when gradients become so small that
    /// learning effectively stops. This is common in deep networks and can indicate the need
    /// for techniques like residual connections, batch normalization, or different activation functions.
    /// </para>
    /// </remarks>
    public bool AreGradientsVanishing(double threshold = 1e-7)
    {
        if (_lastComputedGradients == null || _lastComputedGradients.Length == 0)
        {
            return false;
        }

        return GradientClippingHelper.AreGradientsVanishing(_lastComputedGradients, threshold);
    }

    /// <summary>
    /// Gets the L2 norm of the last computed gradients.
    /// </summary>
    /// <returns>The gradient norm, or 0 if no gradients have been computed.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The gradient norm is a measure of how "strong" the overall
    /// gradient is. Monitoring this value during training can help diagnose issues with
    /// exploding or vanishing gradients.
    /// </para>
    /// </remarks>
    public T GetGradientNorm()
    {
        if (_lastComputedGradients == null || _lastComputedGradients.Length == 0)
        {
            return NumOps.Zero;
        }

        return GradientClippingHelper.ComputeNorm(_lastComputedGradients);
    }

    /// <summary>
    /// Computes the Hessian matrix (second derivatives) of the objective <see cref="CalculateGradient(IFullModel{T, TInput, TOutput}, TInput, TOutput)"/>
    /// differentiates, the regularizer included, more efficiently when the model supports explicit gradient computation.
    /// </summary>
    /// <param name="model">The model to compute Hessian for.</param>
    /// <param name="inputData">The input data for optimization.</param>
    /// <returns>The Hessian matrix.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The Hessian tells us how the gradient changes - it's the "curvature" of the loss landscape.
    /// This is crucial for second-order optimization methods like Newton's method.
    /// </para>
    /// <para><b>Production Enhancement:</b>
    /// If the model implements IGradientComputable, this method computes the Hessian by taking gradients
    /// of the gradient (using finite differences on the gradient function), which is much more efficient
    /// than the traditional double finite differences approach. This is O(n) gradient evaluations instead
    /// of O(n²) loss evaluations.
    /// </para>
    /// <para><b>Note:</b>
    /// For models implementing IGradientComputable with ComputeSecondOrderGradients support,
    /// true Hessian-vector products could be computed even more efficiently. This is currently
    /// a middle ground that works with any model implementing ComputeGradients.
    /// </para>
    /// </remarks>
    protected virtual Matrix<T> ComputeHessianEfficiently(
        IFullModel<T, TInput, TOutput> model,
        OptimizationInputData<T, TInput, TOutput> inputData)
    {
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        int n = parameters.Length;
        var hessian = new Matrix<T>(n, n);
        var epsilon = NumOps.FromDouble(1e-5);

        // Check if model supports explicit gradient computation
        if (model is IGradientComputable<T, TInput, TOutput> gradientComputable)
        {
            // Efficient approach: Compute gradients at perturbed points
            // This is O(n) gradient computations instead of O(n²) loss computations
            var baseGradient = gradientComputable.ComputeGradients(
                inputData.XTrain,
                inputData.YTrain,
                LossFunction);

            var steps = ScaledBasis(n, epsilon);
            var columns = new Matrix<T>(n, n);

            for (int i = 0; i < n; i++)
            {
                // Perturb parameter i
                var perturbedParams = (Vector<T>)Engine.Add(parameters, steps[i]);

                var perturbedModel = InterfaceGuard.Parameterizable(model).WithParameters(perturbedParams);

                if (perturbedModel is not IGradientComputable<T, TInput, TOutput> perturbedGradientModel)
                {
                    // Fallback to finite differences when perturbed model loses IGradientComputable
                    return AddRegularizationCurvature(model, ComputeHessianFiniteDifferences(model, inputData), parameters);
                }

                var perturbedGradient = perturbedGradientModel.ComputeGradients(
                    inputData.XTrain,
                    inputData.YTrain,
                    LossFunction);

                // Hessian column i = (∇f(x + εe_i) - ∇f(x)) / ε, stored as row i and transposed below.
                var column = (Vector<T>)Engine.Divide(Engine.Subtract(perturbedGradient, baseGradient), epsilon);
                column.AsSpan().Slice(0, n).CopyTo(columns.GetRowSpan(i));
            }

            hessian = Engine.MatrixTranspose(columns);
        }
        else
        {
            // Fallback: Traditional finite differences (slower but works for all models)
            hessian = ComputeHessianFiniteDifferences(model, inputData);
        }

        return AddRegularizationCurvature(model, hessian, parameters);
    }

    /// <summary>
    /// Computes the Hessian matrix using traditional finite differences (fallback method).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the slower but more universally applicable method.
    /// It approximates the curvature by testing small changes in parameters.
    /// </para>
    /// </remarks>
    protected virtual Matrix<T> ComputeHessianFiniteDifferences(
        IFullModel<T, TInput, TOutput> model,
        OptimizationInputData<T, TInput, TOutput> inputData)
    {
        var parameterizable = InterfaceGuard.Parameterizable(model);
        return CentralDifferenceHessian(
            parameterizable.GetParameters(),
            NumOps.FromDouble(1e-5),
            point => CalculateLoss(parameterizable.WithParameters(point), inputData));
    }

    /// <summary>
    /// Symmetric Hessian of <paramref name="objective"/> at <paramref name="parameters"/> by central differences:
    /// ∂²f/∂xi∂xj ≈ [f(x+h·ei+h·ej) - f(x+h·ei-h·ej) - f(x-h·ei+h·ej) + f(x-h·ei-h·ej)] / (4h²).
    /// </summary>
    /// <remarks>
    /// The upper triangle (diagonal included) is evaluated one row at a time, as whole vectors of objective
    /// values, and mirrored at the end.
    /// </remarks>
    private protected Matrix<T> CentralDifferenceHessian(Vector<T> parameters, T epsilon, Func<Vector<T>, T> objective)
    {
        int n = parameters.Length;
        var steps = ScaledBasis(n, epsilon);
        var denominator = NumOps.Multiply(NumOps.Multiply(NumOps.FromDouble(4.0), epsilon), epsilon);

        var upper = new Matrix<T>(n, n);
        for (int i = 0; i < n; i++)
        {
            var step = steps[i];
            var lossPP = ObjectiveRow(objective, parameters, i, n, j => Engine.Add(step, steps[j]));
            var lossPM = ObjectiveRow(objective, parameters, i, n, j => Engine.Subtract(step, steps[j]));
            var lossMP = ObjectiveRow(objective, parameters, i, n, j => Engine.Subtract(steps[j], step));
            var lossMM = ObjectiveRow(objective, parameters, i, n, j => Engine.Negate(Engine.Add(step, steps[j])));

            var numerator = Engine.Add(Engine.Subtract(lossPP, lossPM), Engine.Subtract(lossMM, lossMP));
            var row = (Vector<T>)Engine.Divide(numerator, denominator);
            row.AsSpan().CopyTo(upper.GetRowSpan(i).Slice(i));
        }

        // Mirror the upper triangle: U + U' counts the diagonal twice, so take it off once.
        return Engine.MatrixSubtract(
            Engine.MatrixAdd(upper, Engine.MatrixTranspose(upper)),
            Matrix<T>.CreateDiagonal(upper.Diagonal()));
    }

    /// <summary>
    /// Returns epsilon * e_k for every coordinate k: the finite-difference steps along each parameter axis.
    /// </summary>
    private Vector<T>[] ScaledBasis(int n, T epsilon)
    {
        var scaledIdentity = Engine.MatrixMultiplyScalar(Matrix<T>.CreateIdentity(n), epsilon);
        return Enumerable.Range(0, n).Select(k => scaledIdentity.GetRow(k)).ToArray();
    }

    /// <summary>
    /// Evaluates the objective at parameters + perturbation(j) for j = start .. n-1.
    /// </summary>
    private Vector<T> ObjectiveRow(
        Func<Vector<T>, T> objective,
        Vector<T> parameters,
        int start,
        int n,
        Func<int, Vector<T>> perturbation)
    {
        return Vector<T>.FromList(Enumerable.Range(start, n - start)
            .Select(j => objective((Vector<T>)Engine.Add(parameters, perturbation(j))))
            .ToList());
    }

    /// <summary>
    /// Performs a line search to find an appropriate step size.
    /// </summary>
    /// <param name="currentSolution">The current solution.</param>
    /// <param name="direction">The search direction.</param>
    /// <param name="gradient">The current gradient.</param>
    /// <param name="inputData">The input data for the optimization process.</param>
    /// <returns>The step size to use.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method determines how big of a step to take in the chosen direction.
    /// It tries to find a step size that sufficiently decreases the function value while not being too small.
    /// </para>
    /// </remarks>
    protected T LineSearch(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> direction, Vector<T> gradient, OptimizationInputData<T, TInput, TOutput> inputData)
    {
        var alpha = NumOps.FromDouble(1.0);
        var c1 = NumOps.FromDouble(1e-4);
        var c2 = NumOps.FromDouble(0.9);
        var xTrain = inputData.XTrain;
        var yTrain = inputData.YTrain;

        var minimumAlpha = NumOps.FromDouble(1e-10);

        var initialValue = CalculateLoss(currentSolution, inputData);
        var initialSlope = gradient.DotProduct(direction);

        while (true)
        {
            var newCoefficients = InterfaceGuard.Parameterizable(currentSolution).GetParameters().Add(direction.Multiply(alpha));
            var newSolution = InterfaceGuard.Parameterizable(currentSolution).WithParameters(newCoefficients);
            var newValue = CalculateLoss(newSolution, inputData);

            if (SatisfiesArmijo(newValue, initialValue, c1, alpha, initialSlope))
            {
                using var trial = Training.EagerTrainingLog.Trial();
                Vector<T> newGradient;
                // A step that is only tried trains on no batch, so its loss is not one of the epoch's.
                _triesStep = true;
                try { newGradient = CalculateGradient(newSolution, xTrain, yTrain); }
                finally { _triesStep = false; }
                var newSlope = newGradient.DotProduct(direction);

                if (SatisfiesCurvature(newSlope, initialSlope, c2))
                {
                    return alpha;
                }
            }

            if (!HalveStep(ref alpha, minimumAlpha))
            {
                return minimumAlpha;
            }
        }
    }

    /// <summary>
    /// Armijo sufficient decrease: f(x + t·d) ≤ f(x) + c₁·t·slope.
    /// </summary>
    private bool SatisfiesArmijo(T trialValue, T initialValue, T c1, T step, T slope)
        => NumOps.LessThanOrEquals(trialValue, NumOps.Add(initialValue, NumOps.Multiply(NumOps.Multiply(c1, step), slope)));

    /// <summary>
    /// The (absolute) curvature test used by <see cref="LineSearch"/>: |slope(t)| ≥ c₂·|slope(0)|.
    /// </summary>
    private bool SatisfiesCurvature(T trialSlope, T initialSlope, T c2)
        => NumOps.GreaterThanOrEquals(NumOps.Abs(trialSlope), NumOps.Multiply(c2, NumOps.Abs(initialSlope)));

    /// <summary>
    /// Halves <paramref name="step"/> in place and reports whether it is still at least <paramref name="minimum"/>.
    /// </summary>
    private bool HalveStep(ref T step, T minimum)
    {
        step = NumOps.Multiply(step, NumOps.FromDouble(0.5));
        return !NumOps.LessThan(step, minimum);
    }

    /// <summary>
    /// Backtracking line search on the tape path: shrinks an already-applied step until it gives sufficient
    /// decrease, and restores the original parameters if none does.
    /// </summary>
    /// <param name="context">The tape step context, whose parameters currently hold the proposed step.</param>
    /// <param name="originalParameters">The parameters before the step (a copy, not a live view).</param>
    /// <param name="proposedParameters">The full step that was proposed.</param>
    /// <param name="gradient">The gradient at <paramref name="originalParameters"/>.</param>
    /// <param name="maxBacktracks">How many halvings to try before giving up and rejecting the step.</param>
    /// <returns><c>true</c> if a step was accepted; <c>false</c> if the original parameters were restored.</returns>
    /// <remarks>
    /// <para>
    /// This is Nocedal &amp; Wright, <i>Numerical Optimization</i>, Algorithm 3.1 — backtracking with the
    /// Armijo sufficient-decrease condition <c>f(x + t·Δ) ≤ f(x) + c₁·t·∇f(x)ᵀΔ</c>, with c₁ = 1e-4 and a
    /// halving factor of 0.5. It is what makes a quasi-Newton method's convergence argument work: the
    /// direction is only guaranteed to be a descent direction, not the full step along it.
    /// </para>
    /// <para>
    /// <b>What this replaces.</b> L-BFGS, BFGS, Newton and TrustRegion each carried the same copy-pasted
    /// block that, when the loss got WORSE, computed and applied a second full step from the new (worse)
    /// point — under comments claiming it was a line search or a trust-region radius adjustment. It was
    /// neither. Taking another step away from a point you have just established is worse does not
    /// correspond to any published method and has no descent argument; on a bad direction it compounds.
    /// Backtracking does the opposite: it keeps the direction and shortens the step, and rejects it
    /// outright rather than moving somewhere known to be worse.
    /// </para>
    /// <para>
    /// Requires <see cref="TapeStepContext{T}.SupportsReevaluation"/>; callers check that first, since
    /// without a loss to evaluate there is nothing to search over and the full step stands.
    /// </para>
    /// </remarks>
    protected bool ApplyBacktrackingLineSearch(
        TapeStepContext<T> context,
        Vector<T> originalParameters,
        Vector<T> proposedParameters,
        Vector<T> gradient,
        int maxBacktracks)
    {
        T originalLoss = context.Loss;
        T c1 = NumOps.FromDouble(1e-4);

        // Δ = proposed - original over the original parameter count, and slope = ∇f(x)ᵀΔ for the FULL step
        // (over the components both vectors have). Armijo scales it by t, so this is computed once.
        var proposed = proposedParameters.Length == originalParameters.Length
            ? proposedParameters
            : Vector<T>.FromSpan(proposedParameters.AsSpan().Slice(0, originalParameters.Length));
        var fullStep = (Vector<T>)Engine.Subtract(proposed, originalParameters);
        int slopeLength = Math.Min(gradient.Length, fullStep.Length);
        T slope = slopeLength == 0
            ? NumOps.Zero
            : Engine.DotProduct(
                Vector<T>.FromSpan(gradient.AsSpan().Slice(0, slopeLength)),
                Vector<T>.FromSpan(fullStep.AsSpan().Slice(0, slopeLength)));

        T t = NumOps.One;
        T loss = ReevaluateWithGradients(context);

        for (int attempt = 0; attempt < maxBacktracks; attempt++)
        {
            if (SatisfiesArmijo(loss, originalLoss, c1, t, slope))
            {
                return true;
            }

            // trial = original + t·Δ. Halving cannot fall below a minimum here, so the bound is zero.
            HalveStep(ref t, NumOps.Zero);
            context.SetFlatParameters((Vector<T>)Engine.Add(originalParameters, Engine.Multiply(fullStep, t)));
            loss = ReevaluateWithGradients(context);
        }

        // A step that still fails Armijo after every halving is worse than not stepping, so don't.
        if (NumOps.GreaterThanOrEquals(loss, originalLoss))
        {
            context.SetFlatParameters(originalParameters);
            return false;
        }

        return true;
    }


    /// <summary>
    /// Calculates the gradient for a given solution using a batch of training data.
    /// </summary>
    /// <param name="solution">The current solution (model).</param>
    /// <param name="xTrain">The training input data.</param>
    /// <param name="yTrain">The training target data.</param>
    /// <param name="batchIndices">The indices to use for the current batch.</param>
    /// <returns>A vector representing the gradient of the loss function with respect to the model parameters.</returns>
    /// <remarks>
    /// <para>
    /// This overload historically shipped a fallback that computed
    /// <c>gradient[j] += loss × input_feature[j]</c>. That formula is algebraically wrong for
    /// every model class — <c>error</c> is <see cref="ILossFunction{T}.CalculateLoss"/>, a scalar
    /// mean-squared-error, NOT the per-element residual <c>(pred − target)</c>. Even for linear
    /// regression (the case it was likely intended for), the correct formula is
    /// <c>(pred − target) × x_j</c>. For any neural network the correct gradient requires
    /// backprop through the chain rule. On top of that, the inner loop indexed the input
    /// feature vector by <c>j &lt; parameters.Length</c> — for models with more parameters than
    /// input dimensions (every non-trivial model), <c>GetFeatureValue(input, j)</c> either
    /// threw or returned garbage past the input dimension.
    /// </para>
    /// <para>
    /// The fallback was unreachable in the shipped model set because
    /// <see cref="NeuralNetworks.NeuralNetworkBase{T}"/> implements
    /// <see cref="IGradientComputable{T, TInput, TOutput}"/> and the 3-argument
    /// <see cref="CalculateGradient(IFullModel{T, TInput, TOutput}, TInput, TOutput)"/>
    /// overload dispatches through that interface. But it was a landmine — any subclass that
    /// overrode this virtual "to extend the base," or any future model class that skipped
    /// <c>IGradientComputable</c>, silently trained with algebraic garbage.
    /// </para>
    /// <para>
    /// The fix removes the wrong-formula body and routes callers to the correct path via
    /// <see cref="InterfaceGuard.GradientComputable{T, TInput, TOutput}"/> — matching PyTorch,
    /// Keras, and JAX's fail-fast convention when a model can't compute gradients. Closes #1837.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// Thrown when <paramref name="solution"/> does not implement
    /// <see cref="IGradientComputable{T, TInput, TOutput}"/> — gradient-based optimizers require
    /// a model that supports backprop. Inherit from <see cref="NeuralNetworks.NeuralNetworkBase{T}"/>
    /// (which implements the interface) or implement <c>IGradientComputable&lt;T, TInput, TOutput&gt;</c>
    /// directly.
    /// </exception>
    protected virtual Vector<T> CalculateGradient(
        IFullModel<T, TInput, TOutput> solution,
        TInput xTrain,
        TOutput yTrain,
        int[] batchIndices)
    {
        // Route through the proper gradient path. InterfaceGuard.GradientComputable throws
        // with a clear message if the model doesn't implement IGradientComputable — the same
        // fail-fast convention PyTorch/Keras/JAX use when a model can't backprop.
        var gradientComputable = InterfaceGuard.GradientComputable(solution);
        var xBatch = InputHelper<T, TInput>.GetBatch(xTrain, batchIndices);
        var yBatch = InputHelper<T, TOutput>.GetBatch(yTrain, batchIndices);

        RequireObjectiveIsTrained(solution, xBatch, yBatch);
        using var eagerStep = RecordEagerNetworkGradient(solution);
        long recordedLosses = RecordedLosses(solution);
        var gradient = gradientComputable.ComputeGradients(xBatch, yBatch, LossFunction);
        ObserveBatchLoss(solution, recordedLosses);
        _lastComputedGradients = gradient;
        return gradient;
    }

    // A network's ComputeGradients always runs on the eager tape. Models without a compiled form have nothing to report.
    private static Training.EagerTrainingLog.StepScope RecordEagerNetworkGradient(object solution)
        => solution is NeuralNetworks.NeuralNetworkBase<T>
            ? Training.EagerTrainingLog.Step(AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation
                ? "the optimizer takes the network's gradients from the eager tape"
                : Training.EagerTrainingLog.CompilationTurnedOff)
            : default;

    /// <summary>
    /// Updates the current solution based on the calculated gradient.
    /// </summary>
    /// <param name="currentSolution">The current solution being optimized.</param>
    /// <param name="gradient">The calculated gradient.</param>
    /// <returns>A new solution with updated parameters.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method moves the model's parameters in the direction
    /// indicated by the gradient, hopefully improving the model's performance.
    /// </para>
    /// </remarks>
    /// <summary>
    /// True for optimizers whose facade batch loop has been verified to be equivalent under
    /// <see cref="TryModelOwnStep"/>: nothing between CalculateGradient and UpdateSolution reads the flat gradient,
    /// and nothing after UpdateSolution except taking the (unchanged) solution. Opt-in per optimizer.
    /// </summary>
    protected virtual bool SupportsModelOwnStep => false;

    /// <summary>
    /// Whether this optimizer's batch loop calls <see cref="TryModelOwnStep"/> and its <see cref="Step"/> is its whole update,
    /// so a network can train its own objective with it. Weaker than <see cref="SupportsModelOwnStep"/>, which also promises
    /// that a compiled plan may stand in for <see cref="Step"/>.
    /// </summary>
    private protected virtual bool CanStepOwnObjective => SupportsModelOwnStep || TrainingLoopMomentum != 0.0;

    /// <summary>
    /// Whether every update has to run <see cref="Step"/>, because it keeps state a compiled plan does not hand back.
    /// </summary>
    internal virtual bool RequiresEagerStep => false;

    private int _suppressModelBatchEnd;

    /// <summary>
    /// The momentum this optimizer's training loop adds to the flat gradient (<see cref="ApplyMomentum"/>), 0 for a loop
    /// that adds none. The model step applies the same recurrence, v = momentum * v + gradient, to every parameter.
    /// </summary>
    private protected virtual double TrainingLoopMomentum => 0.0;

    /// <summary>
    /// <see cref="TrainingLoopMomentum"/> while a training loop's batch runs as the network's own step, otherwise 0:
    /// the optimizer's plain <see cref="Step"/> has no momentum of its own.
    /// </summary>
    internal double ActiveLoopMomentum { get; private set; }

    /// <summary>
    /// One batch of a training loop: the network's own step when possible, otherwise the flat gradient, the loop's
    /// momentum and <see cref="UpdateSolution"/>. The two train to the same parameters, so a loop that takes its batches
    /// here needs no <see cref="SupportsModelOwnStep"/> of its own.
    /// </summary>
    private protected IFullModel<T, TInput, TOutput> TrainBatch(IFullModel<T, TInput, TOutput> solution, TInput x, TOutput y)
    {
        if (TryRunModelStep(solution, x, y)) return solution;
        var gradient = CalculateGradient(solution, x, y);
        if (TrainingLoopMomentum != 0.0) gradient = ApplyMomentum(gradient);
        return UpdateSolution(solution, gradient);
    }

    /// <summary>The fused form of plain gradient descent, with the training loop's momentum while one is active.</summary>
    private protected bool TryGetGradientDescentFusedConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (GradientOptions.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            ActiveLoopMomentum != 0.0
                ? Tensors.Engines.Compilation.OptimizerType.SGDMomentum
                : Tensors.Engines.Compilation.OptimizerType.SGD,
            GetCurrentLearningRate(),
            ActiveLoopMomentum,   // Beta1 carries the momentum coefficient
            0f, 0f, 0f, schedule);
        return true;
    }

    // The training loop's velocity on the eager tape, per parameter. The compiled plan holds it as the first moment.
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeLoopVelocity = new(TensorReferenceComparer<Tensor<T>>.Instance);

    // Replaces each gradient with the loop's velocity, after clipping, as ApplyMomentum does to the flat gradient.
    private TapeStepContext<T> WithLoopMomentum(TapeStepContext<T> context)
    {
        PrepareTapeState(context);
        var velocities = new Dictionary<Tensor<T>, Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        T momentum = NumOps.FromDouble(ActiveLoopMomentum);
        foreach (var param in context.Parameters)
        {
            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad)) continue;
            // Kept in storage of its own: a tensor the step computes belongs to the step and is reused by the next one.
            var velocity = GetOrCreateShapedOptimizerStateTensor(_tapeLoopVelocity, param, Engine.SupportsGpu);
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(velocity, momentum), grad), velocity);
            velocities[param] = velocity;
        }
        return new TapeStepContext<T>(context.Parameters, velocities, context.Loss);
    }

    /// <summary>How many facade batches ran as the network's own step (diagnostics and tests).</summary>
    internal int ModelOwnStepCount { get; private set; }

    /// <summary>
    /// Set by a wrapper that reads <see cref="LastComputedGradients"/> after each optimize (the sharded / DDP
    /// optimizers synchronize those gradients across replicas).
    /// </summary>
    /// <remarks>
    /// The model step does not produce that vector: the flat path stores the regularized, clipped gradient, while the
    /// network publishes its raw tape gradient. Republishing one as the other would synchronize a different quantity,
    /// and publishing nothing let the wrapper skip synchronization silently, so the model step is declined instead.
    /// </remarks>
    internal bool FlatGradientsConsumed { get; set; }

    /// <summary>Why the most recent facade batch did not run as the network's own step, or null if it did.</summary>
    internal string? LastModelStepDeclineReason { get; private set; }

    /// <summary>
    /// The flat gradient minimizes <see cref="LossFunction"/> between the prediction and the target. Stops before the first
    /// such step for a network that has a training objective of its own, unless the caller chose the loss.
    /// </summary>
    private void RequireObjectiveIsTrained(IFullModel<T, TInput, TOutput> solution, TInput x, TOutput y)
    {
        if (x is not Tensor<T> input || y is not Tensor<T> target) return;
        if (UnwrapNetwork(solution) is not { } network) return;

        string setting = GetType().Name + (LastModelStepDeclineReason is { } reason ? ": " + reason : " does not take the model's own step");
        bool chosenLoss = CallerChoseModelLoss
            || (GradientOptions.LossFunctionExplicitlySet && !ReferenceEquals(LossFunction, network.DefaultLossFunction));
        if (chosenLoss && _reportedChosenLoss) return;
        if (network.DescribeIgnoredObjective(input, target, setting) is not { } refusal) return;
        if (!chosenLoss) throw new NotSupportedException(refusal);

        _reportedChosenLoss = true;
        System.Diagnostics.Trace.TraceWarning(
            $"{network.GetType().Name} has a training objective of its own. It is trained on {LossFunction.GetType().Name} "
            + "instead, the loss you chose. Choose none to train the model's own objective.");
    }

    /// <summary>
    /// Set by the builder when its caller configured a loss. The model and this optimizer then both hold that loss, so
    /// comparing the two does not show that it was chosen over a network's own objective.
    /// </summary>
    internal bool CallerChoseModelLoss { get; set; }

    private bool _reportedChosenLoss;

    private static NeuralNetworks.NeuralNetworkBase<T>? UnwrapNetwork(IFullModel<T, TInput, TOutput> model)
    {
        while (model is DistributedTraining.IShardedModel<T, TInput, TOutput> sharded) model = sharded.WrappedModel;
        return model as NeuralNetworks.NeuralNetworkBase<T>;
    }

    private bool Decline(string reason)
    {
        LastModelStepDeclineReason = reason;
        return false;
    }

    /// <summary>
    /// Runs one facade batch as the NETWORK'S OWN training step with this optimizer - the compiled fused step (device
    /// optimizer, CUDA-graph capture) when eligible, otherwise the tape plus <c>Step</c> on the parameter tensors -
    /// instead of the flat round trip (tape gradients scattered into a host vector, clipped on the host, copied back
    /// into host tensors, updated, re-uploaded). Returns false, changing nothing, whenever that could change the result.
    /// </summary>
    /// <remarks>
    /// Measured (1024-3x1024-10 MLP, batch 256, GPU): the flat path read back ~35 MB per step and ran 150-300x slower
    /// than PyTorch on the same network. The network already adopts this optimizer (SetModel ->
    /// AdoptConfiguredOptimizer), and <c>UpdateSolution</c> already applies the SAME <c>Step</c> to network solutions
    /// ("one update implementation per optimizer"), so this only removes the host round trip around it.
    /// Declines for: optimizers not verified (<see cref="SupportsModelOwnStep"/>), non-network solutions, non-tensor
    /// batches, a flat-vector regularization, mixed-precision loss scaling, and an explicitly configured loss that is
    /// not the network's own. <c>AIDOTNET_FACADE_MODEL_STEP=0</c> turns it off.
    /// </remarks>
    protected bool TryModelOwnStep(IFullModel<T, TInput, TOutput> solution, TInput x, TOutput y)
    {
        // The flat path only knows the plain prediction error, so a network that may train on anything else needs less.
        if (solution is NeuralNetworks.NeuralNetworkBase<T> network
            && !(network.MayTrainOwnObjective ? CanStepOwnObjective : SupportsModelOwnStep))
            return Decline("optimizer not verified for the model step");
        return TryRunModelStep(solution, x, y);
    }

    private bool TryRunModelStep(IFullModel<T, TInput, TOutput> solution, TInput x, TOutput y)
    {
        if (solution is not NeuralNetworks.NeuralNetworkBase<T> network) return Decline("solution is not a NeuralNetworkBase");
        // The flat path only knows the plain prediction error. A network that may train on anything else takes its own step
        // with every setting that step applies, including those a standard network still sends down the flat path.
        bool ownObjective = network.MayTrainOwnObjective;
        if (x is not Tensor<T> xTensor || y is not Tensor<T> yTensor) return Decline("batch is not tensors");
        if (this is not IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> self) return Decline("optimizer is not a tensor optimizer");
        // L2 is applied identically by the network's step (before clipping, fused or eager); other regularizers keep the
        // flat path for now.
        if (!ownObjective && Regularization is not null && Regularization is not RegularizationNs.NoRegularization<T, TInput, TOutput>
            && Regularization is not RegularizationNs.L2Regularization<T, TInput, TOutput>)
            return Decline("regularization " + Regularization.GetType().Name + " has no model-step form yet");
        if (_mixedPrecisionContext is not null) return Decline("mixed-precision loss scaling");
        if (FlatGradientsConsumed) return Decline("a wrapper synchronizes LastComputedGradients, which only the flat path produces");
        if (GradientOptions.LossFunctionExplicitlySet && !ReferenceEquals(LossFunction, network.DefaultLossFunction)) return Decline("explicit loss differs from the network's");
        if (ownObjective && CallerChoseModelLoss) return Decline("the configured loss replaces the network's own objective");
        double optimizerClip = !GradientOptions.EnableGradientClipping ? 0.0
            : GradientOptions.GradientClippingMethod == GradientClippingMethod.ByNorm ? GradientOptions.MaxGradientNorm
            : double.NaN;
        bool clipsByValue = double.IsNaN(optimizerClip);
        if (clipsByValue && !ownObjective) return Decline("by-value gradient clipping");
        if (Environment.GetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP") == "0") return Decline("AIDOTNET_FACADE_MODEL_STEP=0");

        // The optimizer's clip is the one public clip setting: the network's step runs with it (0 = no clipping).
        double effectiveClip = clipsByValue ? 0.0 : optimizerClip;
        long recordedLosses = RecordedLosses(solution);

        bool savedOptEnableClip = GradientOptions.EnableGradientClipping;
        double savedOptMaxNorm = GradientOptions.MaxGradientNorm;
        _suppressModelBatchEnd++;
        using var __netClipScope = network.ScopeMaxGradNormOverride(effectiveClip);
        try
        {
            // Clipping by value is applied by this optimizer's own Step, from its options as they are.
            GradientOptions.EnableGradientClipping = clipsByValue || effectiveClip > 0.0;
            if (effectiveClip > 0.0) GradientOptions.MaxGradientNorm = effectiveClip;
            ActiveLoopMomentum = TrainingLoopMomentum;
            using var __trainingSet = NeuralNetworks.NeuralNetworkBase<T>.ScopeTrainingSetExamples(_fitTrainingSetExamples, _fitToken, FitTrainingInput);
            if (DataParallel is { } processes)
                processes.NetworkStep(network, xTensor, yTensor, self);
            else
                network.TrainStepWithOptimizer(xTensor, yTensor, self);
        }
        finally
        {
            ActiveLoopMomentum = 0.0;
            GradientOptions.EnableGradientClipping = savedOptEnableClip;
            GradientOptions.MaxGradientNorm = savedOptMaxNorm;
            _suppressModelBatchEnd--;
        }
        ObserveBatchLoss(solution, recordedLosses);
        ModelOwnStepCount++;
        LastModelStepDeclineReason = null;
        return true;
    }

    protected virtual IFullModel<T, TInput, TOutput> UpdateSolution(
        IFullModel<T, TInput, TOutput> currentSolution,
        Vector<T> gradient)
    {
        // #1380 / #1413 CONSOLIDATION: when the solution is an
        // INeuralNetwork<T>, synthesize a TapeStepContext from the flat
        // gradient and delegate to Step(TapeStepContext). This collapses the
        // historical two-Adam-implementations split (Step vs UpdateSolution)
        // that caused BuildAsync's batched Optimize loop to diverge while the
        // per-sample nn.Train bypass converged on identical hyperparameters.
        // ONE update implementation per optimizer (matches PyTorch /
        // TensorFlow / JAX-Optax single-method optimizer contract).
        // Subclasses that need different flat-path semantics can still
        // override; default path is now safe-by-construction.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T> nn)
        {
            var ctx = SynthesizeTapeStepContext(nn, gradient);
            if (ctx is not null)
            {
                // The vector already carries this optimizer's clip: CalculateGradient clipped it on the configured
                // side of the regularization. Step must not clip it again - under ClipThenRegularize a second clip
                // rescaled the L2 term the first had added after it, and the flat path drifted from the model step
                // (3e-4 after nine Adam steps) once the clip engaged. The legacy UpdateParameters path never clipped.
                if (ctx.Gradients is Dictionary<Tensor<T>, Tensor<T>> alreadyClipped)
                {
                    _gradientsClippedAhead = alreadyClipped;
                    _clippedAheadNormSq = null;
                }
                Step(ctx);
                // Step mutates the parameter tensors in place via tape semantics;
                // since we passed the live parameter-chunk refs, the model is
                // already updated. No SetParameters call needed.
                //
                // GPU-cache coherency: Step writes the new weights straight into each parameter
                // tensor's backing storage (via GetLiveBackingArrayOrNull()/AsWritableSpan()) WITHOUT
                // going through a Tensor API that bumps the version. A GPU engine caches an uploaded
                // copy of each weight tensor keyed by that backing array; without an explicit
                // invalidation the version gate ('_gpuBufferVersion == Version') still matches and the
                // NEXT forward reads the STALE device weights from step 0, so the model appears to
                // train on the host (GetParameters changes) while the GPU forward never sees the
                // update — GPU-engine training then diverges from the CPU engine. Tell the engine each
                // updated parameter changed so it re-uploads on the next use. On the CPU engine this is
                // a no-op. (The legacy SetParameters path below already refreshes device state.)
                var updatedParams = ctx.Parameters;
                var residentEngine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current
                    as AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
                for (int pi = 0; pi < updatedParams.Count; pi++)
                {
                    var updated = updatedParams[pi];
                    if (updated is null) continue;
                    // Skip a parameter whose DEVICE copy the step just made authoritative (GpuOptimizer): the version
                    // bump below would mark that buffer stale and the invalidation would drop it with its pending host
                    // download, losing the update (see NeuralNetworkBase's eager tape step).
                    if (updated.HasPendingGpuData) continue;
                    // Bump the version so a GPU engine's version gate re-uploads the mutated weights
                    // from the host backing store on the next forward.
                    updated.IncrementVersion();
                    // GPU-cache coherency (the ACTUAL fix): IncrementVersion alone is INSUFFICIENT.
                    // The GPU forward's upload fast-path returns the cached per-tensor device buffer
                    // WITHOUT re-checking Version when a resident scope is active, and the activation
                    // cache (keyed by the weight's backing array) also holds the stale device buffer.
                    // Observed: after the in-place Adam update the HOST weight is correct (GetParameters
                    // matches the CPU engine bit-for-bit) but the next forward's prediction diverges from
                    // CPU — the device buffer is STALE — so GPU training silently trains against frozen
                    // device weights (held-out accuracy pinned at chance while CPU learns). Fully
                    // invalidate the resident device buffer + activation-cache entries so the next forward
                    // re-uploads the current host weights. No-op on the CPU engine.
                    residentEngine?.InvalidateResidentWeightBuffer(updated);
                }
                return currentSolution;
            }
            // Fall through to legacy path if synthesis declined (e.g. no chunks).
        }
        var parameterizable = InterfaceGuard.Parameterizable(currentSolution);
        var newParameters = JoinedParameterStep<T>.Run(this, parameterizable.GetParameters(), gradient);

        // In-place update: SetParameters modifies the existing model directly,
        // avoiding the Clone+Serialize+Deserialize overhead of WithParameters.
        // WithParameters was called 1600+ times per optimization run, each time
        // doing a full serialization roundtrip — the dominant training bottleneck.
        parameterizable.SetParameters(newParameters);
        return currentSolution;
    }

    /// <summary>
    /// #1413 helper: build a <see cref="TapeStepContext{T}"/> from a model's
    /// live parameter chunks plus a flat gradient vector. Each parameter
    /// chunk's gradient is sliced from the flat vector at the corresponding
    /// offset, matching the alignment that <c>GetParameters</c> +
    /// <c>GetParameterChunks</c> guarantee.
    /// </summary>
    /// <param name="nn">The neural-network solution to bind context to.</param>
    /// <param name="flatGradient">Concatenated parameter gradients from CalculateGradient.</param>
    /// <returns>A synthesized first-order TapeStepContext, or <c>null</c> if no
    /// trainable parameters are present (caller falls back to legacy path).</returns>
    protected virtual TapeStepContext<T>? SynthesizeTapeStepContext(
        AiDotNet.Interfaces.INeuralNetwork<T> nn,
        Vector<T> flatGradient)
    {
        // Collect live parameter-chunk references. These ARE the model's
        // backing storage — mutating them via Step's Adam math updates the
        // model in place. GetParameterChunks is on NeuralNetworkBase; cast
        // to access it, return null if the model isn't a NeuralNetworkBase
        // subclass (caller takes the legacy path).
        if (nn is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nnBase) return null;
        var chunks = new List<Tensor<T>>();
        var gradients = new Dictionary<Tensor<T>, Tensor<T>>();
        int offset = 0;
        foreach (var stateChunk in nnBase.GetParameterStateChunks())
        {
            var c = stateChunk.Tensor;
            if (c is null || c.Length == 0) continue;
            int len = c.Length;
            if (offset + len > flatGradient.Length) return null;

            if (stateChunk.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable)
            {
                chunks.Add(c);
                var gradTensor = new Tensor<T>(c.Shape.ToArray());
                var gradSpan = gradTensor.AsWritableSpan();
                flatGradient.AsSpan().Slice(offset, len).CopyTo(gradSpan);
                gradients[c] = gradTensor;
            }
            offset += len;
        }
        if (chunks.Count == 0 || offset != flatGradient.Length) return null;

        // Slice the flat gradient into per-chunk gradient tensors. Fail
        // fast (return null) if the flat gradient is short of what the
        // chunks need — silently breaking out of the loop would produce
        // a TapeStepContext that covers only a prefix of parameters, and
        // Step(...) would then mutate the prefix while leaving the rest
        // un-updated. That partial step is worse than skipping the tape
        // path entirely: the caller's fallback (legacy flat-vector
        // UpdateSolution) updates everything, which is at least
        // self-consistent. Likewise demand exact length at the end —
        // any leftover bytes in flatGradient mean the chunk list is
        // out of sync with what produced the gradient, so we'd be
        // operating on a different model than the gradient describes.
        if (gradients.Count == 0 || offset != flatGradient.Length) return null;
        return new TapeStepContext<T>(chunks, gradients, NumOps.Zero);
    }

    /// <summary>
    /// Generates a unique key for caching gradients.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a unique identifier for each gradient calculation.
    /// It's like labeling each spot on the hill so you can remember what the gradient was there.
    /// </para>
    /// <para>
    /// Issue #1340: the previous implementation keyed only by
    /// <c>(modelType, batchSize, inputSize, optionsType)</c>, which made every
    /// mini-batch within a training run produce the SAME cache key.
    /// <c>AdamOptimizer.Optimize</c> calls <see cref="CalculateGradient"/> once
    /// per batch; the FIRST batch's gradient was cached and every subsequent
    /// call returned that stale cached gradient regardless of which batch was
    /// actually fed in. The optimizer therefore replayed the same step over
    /// and over and the model's parameters never drifted away from their
    /// initial Xavier weights — the bug surfaced as
    /// <c>AiModelBuilder.BuildAsync(...)</c> producing uniform predictions
    /// despite a model that trains fine via per-sample <c>model.Train(x, y)</c>.
    /// </para>
    /// <para>
    /// The fix is to also key by the runtime identity of the model, the batch
    /// inputs, and the batch targets, plus a parameter-state fingerprint that
    /// changes whenever <see cref="UpdateSolution"/> writes back new
    /// parameters. <c>OptimizationDataBatcher.ExtractBatch</c> allocates fresh
    /// <c>Tensor&lt;T&gt;</c> / <c>Matrix&lt;T&gt;</c> instances per iteration,
    /// so reference identity alone differentiates batches even when shuffle is
    /// off; the parameter fingerprint additionally guards against (1) legitimate
    /// re-evaluation of the same (X, y) pair after a parameter update
    /// (e.g. trust-region accept/reject cycles, line search) and (2) the
    /// existing-mode case where the user calls <c>CalculateGradient</c> twice
    /// in a row with the same arguments (cache should hit). The legitimate
    /// caching scenarios still work because identity-based keys only collide
    /// when the caller actually reuses the same tensor instances.
    /// </para>
    /// </remarks>
    /// <param name="model">The current model.</param>
    /// <param name="X">The input features.</param>
    /// <param name="y">The target values.</param>
    /// <returns>A string key for caching the gradient.</returns>
    protected virtual string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        int modelIdentity = System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(model);
        int xIdentity = X is null ? 0 : System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(X);
        int yIdentity = y is null ? 0 : System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(y);
        long paramFingerprint = ComputeParameterFingerprint(model);

        return $"{model.GetType().Name}_{InputHelper<T, TInput>.GetBatchSize(X)}_{InputHelper<T, TInput>.GetInputSize(X)}"
            + $"_{GradientOptions.GetType().Name}_{modelIdentity:X8}_{xIdentity:X8}_{yIdentity:X8}_{paramFingerprint:X16}";
    }

    /// <summary>The part of the gradient-cache key that names the regularization a cached gradient carries.</summary>
    private string RegularizationCacheKeySuffix(bool applyRegularization)
    {
        if (!applyRegularization || Regularization is null) return "_reg-none";
        int identity = System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(Regularization);
        if (Regularization is RegularizationNs.RegularizationBase<T, TInput, TOutput> regBase)
        {
            var options = regBase.GetOptions();
            return FormattableString.Invariant(
                $"_reg-{Regularization.GetType().Name}-{identity:X8}-{options.Type}-{options.Strength:R}-{options.L1Ratio:R}");
        }

        return $"_reg-{Regularization.GetType().Name}-{identity:X8}";
    }

    /// <summary>
    /// Computes a fast fingerprint of the model's current parameter state for
    /// gradient cache invalidation. Returns 0 for non-parameterizable models
    /// (the cache key still differentiates via reference identity for those).
    /// </summary>
    /// <remarks>
    /// Uses a strided XOR of bit-cast parameter values so a single weight
    /// changing flips the fingerprint, but the scan is O(min(N, 256)) — cheap
    /// even for foundation-class models. Stride is chosen so 256 samples span
    /// the full parameter vector. For tiny vectors (&lt; 256 params) every
    /// parameter contributes.
    /// </remarks>
    private static long ComputeParameterFingerprint(IFullModel<T, TInput, TOutput> model)
    {
        if (model is not IParameterizable<T, TInput, TOutput> parameterizable
            || !parameterizable.SupportsParameterInitialization)
        {
            return 0L;
        }

        // Stream over GetParameterChunks (the per-layer parameter tensors)
        // and feed a strided sample of bit patterns into a 64-bit FNV-1a
        // hash. Zero-allocation hot path — replaces the previous
        // GetParameters() call that materialized a full flat Vector<T>
        // per batch on every gradient-cache lookup. For foundation
        // models (hundreds of millions of params) this was a real
        // allocator + GC hit (review #1364 C4nJL).
        //
        // FNV-1a chosen over System.HashCode because the latter is
        // unstable across process restarts (uses a random seed), which
        // would break gradient-cache-hit semantics if the cache ever
        // persists. FNV-1a is deterministic across runs and works on
        // both net10 and net471 without conditional compilation.
        const long Fnv1aOffset = unchecked((long)14695981039346656037UL);
        const long Fnv1aPrime = 1099511628211L;
        const int MaxSamples = 256;

        IEnumerable<Tensor<T>> chunks;
        try
        {
            chunks = ResolveParameterChunks(parameterizable);
        }
        catch (InvalidOperationException)
        {
            // Lazy-init models throw InvalidOperationException when chunks
            // are requested before the first forward has resolved their
            // shapes. Fingerprint of 0 is safe here — the model identity
            // in the cache key already differentiates models, and a
            // not-yet-built model can't have stale cached gradients to
            // invalidate. Narrowed from a bare `catch` (PR #1364 review).
            return 0L;
        }
        catch (NotSupportedException)
        {
            return 0L;
        }

        // First pass: total parameter count + index of the next sample
        // we want to read. We don't want to enumerate twice (would
        // double-cost on IEnumerable backings) — keep state inline.
        long hash = Fnv1aOffset;
        long globalIndex = 0;
        long nextSample = 0;
        long totalLength = -1; // resolved by first-of-second-pass below

        // Two-pass design over a materializing IEnumerable: first
        // get the length to compute the stride, then walk again to
        // sample. For non-buffered IEnumerable this would re-execute
        // the producer — but GetParameterChunks returns the SAME
        // tensor references on each call (they're the layer's own
        // parameter tensors), so re-enumeration is cheap.
        long count = 0;
        foreach (var chunk in chunks)
        {
            if (chunk is not null) count += chunk.Length;
        }
        totalLength = count;
        if (totalLength <= 0)
        {
            return 0L;
        }
        // Seed with length so size changes flip the fingerprint.
        hash = unchecked((hash ^ totalLength) * Fnv1aPrime);

        long stride = System.Math.Max(1L, totalLength / MaxSamples);
        nextSample = 0;
        foreach (var chunk in ResolveParameterChunks(parameterizable))
        {
            if (chunk is null || chunk.Length == 0) continue;
            // Walk the chunk's storage and pick samples at the global
            // stride. globalIndex is the running absolute index across
            // all chunks; nextSample is the next absolute index we want.
            int chunkLen = chunk.Length;
            // Skip whole chunks that don't contain any sample positions.
            if (nextSample >= globalIndex + chunkLen)
            {
                globalIndex += chunkLen;
                continue;
            }
            // Use the chunk's Span<T> view to avoid per-element generic
            // box-and-unbox if the chunk type is float / double.
            var span = chunk.Data.Span;
            while (nextSample < globalIndex + chunkLen)
            {
                int localIdx = (int)(nextSample - globalIndex);
                long bits = ParameterBitsToLong(span[localIdx]);
                hash = unchecked((hash ^ bits) * Fnv1aPrime);
                // Mix the absolute index too so identical values at
                // different positions produce different contributions.
                hash = unchecked((hash ^ nextSample) * Fnv1aPrime);
                nextSample += stride;
            }
            globalIndex += chunkLen;
        }
        return hash;
    }

    /// <summary>
    /// Resolves the per-layer parameter chunks for an arbitrary
    /// <see cref="IParameterizable{T, TInput, TOutput}"/>. On net6+ the
    /// IParameterizable default-interface-method is callable directly;
    /// on net471 default interface methods aren't supported by the
    /// runtime, so we have to reach the override through the concrete
    /// type (<see cref="NeuralNetworks.NeuralNetworkBase{T}"/> defines
    /// the override). Falls back to a single chunk built from
    /// <see cref="IParameterizable{T, TInput, TOutput}.GetParameters"/>
    /// when the concrete type isn't recognized — that path preserves
    /// correctness (the fingerprint still flips on parameter changes)
    /// at the cost of paying the flat-Vector allocation on that one
    /// path (review #1364 C4nJL).
    /// </summary>
    private static IEnumerable<Tensor<T>> ResolveParameterChunks(IParameterizable<T, TInput, TOutput> parameterizable)
    {
#if !AIDN_LEGACY_TFM
        return parameterizable.GetParameterChunks();
#else
        if (parameterizable is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn)
        {
            return nn.GetParameterChunks();
        }
        return ParameterChunksFlatFallback(parameterizable);
#endif
    }

#if AIDN_LEGACY_TFM
    private static IEnumerable<Tensor<T>> ParameterChunksFlatFallback(IParameterizable<T, TInput, TOutput> parameterizable)
    {
        var flat = parameterizable.GetParameters();
        if (flat is null || flat.Length == 0) yield break;
        var single = new Tensor<T>(new[] { flat.Length });
        for (int i = 0; i < flat.Length; i++) single[i] = flat[i];
        yield return single;
    }
#endif

    /// <summary>
    /// Converts a numeric parameter value into a stable 64-bit bit pattern for
    /// fingerprint mixing. Float/double get IEEE-754 bit reinterpretation;
    /// other numeric types fall back to <c>Convert.ToDouble</c> then bit-cast.
    /// </summary>
    private static long ParameterBitsToLong(T value)
    {
        if (value is float f)
        {
            // BitConverter.SingleToInt32Bits is .NET Core 2.1+ — net471 needs
            // the BitConverterHelper shim that wraps an unsafe-union fallback.
            return AiDotNet.MixedPrecision.BitConverterHelper.SingleToInt32Bits(f);
        }
        if (value is double d)
        {
            return BitConverter.DoubleToInt64Bits(d);
        }
        try
        {
            return BitConverter.DoubleToInt64Bits(Convert.ToDouble(value, System.Globalization.CultureInfo.InvariantCulture));
        }
        catch (InvalidCastException)
        {
            return 0L;
        }
        catch (FormatException)
        {
            return 0L;
        }
        catch (OverflowException)
        {
            return 0L;
        }
    }

    /// <summary>
    /// Resets the optimizer to its initial state.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method clears all the remembered information and starts fresh.
    /// It's like wiping your map clean and starting your hike from the beginning.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        base.Reset();
        GradientCache.ClearCache();
        ClearSerializedTapeState();
        // The moments and the step count of their bias correction start over together.
        foreach (var counter in GetStepCounterFields()) counter.SetValue(this, 0);
        ModelOwnStepCount = 0;
        DisposeCachedGpuGradBuffers();
        SetLastDeviceGradientNorm(null);
        _lastStepGradientNormSq = null;
        _currentMomentum = GradientOptions.InitialMomentum;
        _previousGradient = Vector<T>.Empty();

        // Fused training keeps this optimizer's moments inside the compiled plan, and a restored checkpoint may still
        // be waiting to be imported into the next plan. A reset must clear both: release the live plan so the next
        // fused step configures a fresh one, and drop the pending and eager-restore state so that plan starts from
        // zero instead of importing the checkpoint the caller just reset away.
        _fusedStateLink?.Release();
        _fusedStateLink = null;
        _pendingFusedPlanState = null;
        _restoredEagerStateAwaitingEagerPath = false;

        // The variance-reduction anchor and epoch announcement belong to the run being reset: the next run announces its
        // own epoch and refreshes its own anchor, as a fresh optimizer does.
        ResetVarianceReduction();

        // A schedule made from the options starts again from their present values; one that the caller configured keeps its own.
        if (_adaptiveSchedulerStepsOnFitness) _learningRateScheduler = AdaptiveSchedule(GradientOptions);
        else _learningRateScheduler?.Reset();
        _currentStep = 0;
        _currentEpoch = 0;

        // Restore initial learning rate (synced to both fields)
        SetLearningRate(_learningRateScheduler?.CurrentLearningRate
            ?? GradientOptions.InitialLearningRate);
    }

    /// <summary>
    /// Sets the learning rate the next step uses, for a caller that runs its own schedule (the self-supervised
    /// methods' warmup and cosine decay).
    /// </summary>
    /// <param name="learningRate">A finite, non-negative learning rate.</param>
    internal void SetScheduledLearningRate(double learningRate)
    {
        if (double.IsNaN(learningRate) || double.IsInfinity(learningRate) || learningRate < 0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), learningRate, "The learning rate must be finite and non-negative.");
        SetLearningRate(learningRate);
        _rateSetOverSchedule = _learningRateScheduler is not null;
    }

    private bool _rateSetOverSchedule;

    /// <summary>
    /// The rate a trainer set in place of the schedule's, until the schedule steps again; null when the schedule's rate
    /// holds. A compiled plan that evaluates the schedule itself cannot see it in the schedule.
    /// </summary>
    internal double? RateSetOverSchedule => _rateSetOverSchedule ? _currentLearningRate : null;

    /// <summary>
    /// Installs (or clears) the learning-rate scheduler on an already-constructed optimizer.
    /// </summary>
    /// <param name="scheduler">The scheduler to drive the learning rate, or <c>null</c> to remove it.</param>
    /// <remarks>
    /// <para>
    /// The scheduler is otherwise read only once, from <see cref="GradientBasedOptimizerOptions{T, TInput, TOutput}.LearningRateScheduler"/>
    /// when the optimizer is constructed, so assigning the option afterwards has no effect on training. This is
    /// the supported way to change it later (for example <c>AiModelBuilder.ConfigureLearningRateScheduler</c>, or
    /// replacing a restored schedule when extending a resumed run). An explicitly installed scheduler replaces the
    /// adaptive-learning-rate schedule.
    /// </para>
    /// <para><b>For Beginners:</b> Use this to change how the learning rate evolves after the optimizer exists.</para>
    /// </remarks>
    /// <param name="isRecipes">Whether it is the paper recipe's schedule, which a later run fits to its length.</param>
    internal void SetLearningRateScheduler(ILearningRateScheduler? scheduler, bool isRecipes = false)
    {
        _learningRateScheduler = scheduler;
        _recipeSchedule = isRecipes ? scheduler : null;
        _adaptiveSchedulerStepsOnFitness = false;
        GradientOptions.LearningRateScheduler = scheduler;
        SetLearningRate(scheduler?.CurrentLearningRate ?? GradientOptions.InitialLearningRate);
        RefreshPendingFusedPlanSchedules();
    }

    /// <summary>
    /// The paper recipe's schedule for a run of a given length, in the unit the schedule steps in (batches, or epochs when
    /// it steps per epoch); null when the schedule is the caller's own.
    /// </summary>
    internal Func<int, ILearningRateScheduler?>? ScheduleForRun
    {
        get => _scheduleForRun;
        set
        {
            _scheduleForRun = value;
            _recipeSchedule = value is null ? null : _learningRateScheduler;
        }
    }

    private Func<int, ILearningRateScheduler?>? _scheduleForRun;

    /// <summary>
    /// The paper recipe's rate and schedule for a batch size, set when the recipe states the batch its rate was tuned at
    /// and nobody configured a rate or a batch. Null otherwise, and after <see cref="FitRecipeRateToBatch"/>.
    /// </summary>
    internal Func<int, (double Rate, Func<int, ILearningRateScheduler?>? ScheduleForRun, ILearningRateScheduler? Schedule)>? RecipeForBatch
    {
        get => _batchRecipeConsumed ? null : _recipeForBatch;
        set
        {
            _recipeForBatch = value;
            _batchRecipeConsumed = false;
            _unfittedSchedule = _learningRateScheduler;
            _unfittedRate = GetCurrentLearningRate();
            _unfittedScheduleForRun = _scheduleForRun;
        }
    }

    private Func<int, (double Rate, Func<int, ILearningRateScheduler?>? ScheduleForRun, ILearningRateScheduler? Schedule)>? _recipeForBatch;
    private bool _batchRecipeConsumed;
    private Func<int, ILearningRateScheduler?>? _unfittedScheduleForRun;
    internal int RecipeReferenceBatch { get; set; }
    private ILearningRateScheduler? _unfittedSchedule;
    private double _unfittedRate;

    /// <summary>
    /// Fits the paper recipe's rate to the batch the first training step turns out to have (the linear scaling rule), when
    /// it still has the paper's rate. Call it before the first step.
    /// </summary>
    /// <remarks>
    /// A rate the caller set, a schedule the caller installed and an optimizer that has already stepped, here or in the file
    /// it was loaded from, stay as they are.
    /// </remarks>
    internal void FitRecipeRateToBatch(int batchSize)
    {
        if (RecipeForBatch is not { } recipeForBatch || batchSize <= 0) return;
        // Keep the factory available to rebuild the recipe on checkpoint restore.
        _batchRecipeConsumed = true;
        // BeginTrainingRun fits the same schedule to a known length first, which keeps its starting rate.
        bool untouched = GetCurrentLearningRate() == _unfittedRate
            && (ReferenceEquals(_learningRateScheduler, _unfittedSchedule) || ScheduleIsRecipes)
            && _learningRateScheduler is not LearningRateSchedulerBase { CurrentStep: > 0 };
        if (!untouched) return;

        var (rate, scheduleForRun, schedule) = recipeForBatch(batchSize);
        _rateForBatch = batch => recipeForBatch(batch).Rate / rate;
        _fittedBatch = batchSize;
        _fittedSchedule = _learningRateScheduler;
        if (rate == GradientOptions.InitialLearningRate) return;
        GradientOptions.InitialLearningRate = rate;
        if (scheduleForRun is not null && _runLength > 0) schedule = scheduleForRun(_runLength) ?? schedule;
        SetLearningRateScheduler(schedule);
        ScheduleForRun = scheduleForRun;
        _fittedSchedule = _learningRateScheduler;
    }

    private Func<int, double>? _rateForBatch;
    private int _fittedBatch;
    private ILearningRateScheduler? _fittedSchedule;

    /// <summary>
    /// Gives the next step the rate of its own batch size, when <see cref="FitRecipeRateToBatch"/> fitted the recipe to
    /// another one, until the returned action puts the rate back.
    /// </summary>
    /// <remarks>
    /// The rows left over at the end of an epoch make a small batch with a noisy gradient. At the full batches' rate, 3 rows
    /// after 42 batches of 32 kept MobileNetV2 at 79% of the digits, against 97% without them.
    /// </remarks>
    /// <returns>The action, or null when the rate stays.</returns>
    internal Action? UseRateForBatch(int batchSize)
    {
        if (_rateForBatch is null || batchSize <= 0 || batchSize == _fittedBatch) return null;
        // A schedule installed since is the caller's, and so is its rate.
        if (!ReferenceEquals(_learningRateScheduler, _fittedSchedule) && !ScheduleIsRecipes) return null;
        double full = GetCurrentLearningRate(), own = full * _rateForBatch(batchSize);
        if (own == full) return null;
        bool priorOverride = _rateSetOverSchedule;
        var schedule = _learningRateScheduler;
        SetScheduledLearningRate(own);
        return () =>
        {
            // A schedule step clears the override even when it advances to the same rate.
            if (!ReferenceEquals(_learningRateScheduler, schedule)
                || (schedule is not null && !_rateSetOverSchedule)
                || GetCurrentLearningRate() != own) return;
            SetLearningRate(full);
            _rateSetOverSchedule = priorOverride;
        };
    }

    // The length BeginTrainingRun last fitted the schedule to, in the unit the schedule steps in; 0 when it is not known.
    private int _runLength;

    // The scheduler a recipe made, here or in the optimizer a loaded state came from. Any other one in use is the caller's.
    private ILearningRateScheduler? _recipeSchedule;

    /// <summary>Whether the schedule in use is a paper recipe's and not one the caller configured.</summary>
    internal bool ScheduleIsRecipes => _recipeSchedule is not null && ReferenceEquals(_recipeSchedule, _learningRateScheduler);

    // Whether a loaded schedule whose owner the file does not name is of a type this optimizer's recipe makes.
    private bool CouldBeRecipes(ILearningRateScheduler loaded) => ScheduleIsRecipes
        && (loaded.GetType() == _learningRateScheduler?.GetType()
            || ScheduleForRun?.Invoke(int.MaxValue)?.GetType() == loaded.GetType()
            || ScheduleForRun?.Invoke(0)?.GetType() == loaded.GetType());

    void ISavedScheduleReceiver.AdoptRecipeOf(object source)
    {
        if (source is not GradientBasedOptimizerBase<T, TInput, TOutput> from || ReferenceEquals(from, this)) return;
        // The factories are built from the recipe alone, so the two optimizers can share them. Every schedule the
        // source marks is its own object; the copy marks the same role on the schedule it holds.
        ILearningRateScheduler? Own(ILearningRateScheduler? theirs)
            => theirs is null ? null : ReferenceEquals(theirs, from._learningRateScheduler) ? _learningRateScheduler : theirs;
        _scheduleForRun = from._scheduleForRun;
        _recipeSchedule = from.ScheduleIsRecipes ? _learningRateScheduler : null;
        _recipeForBatch = from._recipeForBatch;
        _batchRecipeConsumed = from._batchRecipeConsumed;
        _unfittedScheduleForRun = from._unfittedScheduleForRun;
        _unfittedSchedule = Own(from._unfittedSchedule);
        _unfittedRate = from._unfittedRate;
        RecipeReferenceBatch = from.RecipeReferenceBatch;
        _rateForBatch = from._rateForBatch;
        _fittedBatch = from._fittedBatch;
        _fittedSchedule = Own(from._fittedSchedule);
        _runLength = from._runLength;
    }

    void ISavedScheduleReceiver.ReceiveSavedSchedule(ILearningRateScheduler? saved, Action<Action> onUndo)
    {
        var (replaced, replacedIsRecipes, stepsOnFitness) = (_learningRateScheduler, ScheduleIsRecipes, _adaptiveSchedulerStepsOnFitness);
        onUndo(() =>
        {
            SetLearningRateScheduler(replaced, replacedIsRecipes);
            _adaptiveSchedulerStepsOnFitness = stepsOnFitness;
        });
        SetLearningRateScheduler(saved, saved is not null && CouldBeRecipes(saved));
    }

    /// <summary>
    /// Restores serialized scheduler state in-place into the existing <see cref="_learningRateScheduler"/> when its
    /// runtime type matches (preserving non-serializable delegates such as <see cref="LambdaLRScheduler"/> and recipe hooks).
    /// </summary>
    internal bool TryRestoreScheduleStateInPlace(string typeName, Dictionary<string, object> stateDict, Action<Action> onUndo)
    {
        if (_learningRateScheduler is not { } existing)
            return false;

        string existingName = existing.GetType().FullName ?? existing.GetType().Name;
        if (!string.Equals(existingName, typeName, StringComparison.Ordinal))
            return false;

        var previousState = existing.GetState();
        var previousCurrentLr = _currentLearningRate;
        var previousRateSetOverSchedule = _rateSetOverSchedule;
        double? previousEpochLr = _epochLrSchedule?.LearningRate;
        onUndo(() =>
        {
            existing.LoadState(previousState);
            SetLearningRate(previousCurrentLr);
            _rateSetOverSchedule = previousRateSetOverSchedule;
            if (_epochLrSchedule is not null && previousEpochLr.HasValue)
                _epochLrSchedule.LearningRate = previousEpochLr.Value;
            RefreshPendingFusedPlanSchedules();
        });

        existing.LoadState(stateDict);
        SetLearningRate(existing.CurrentLearningRate);
        RefreshPendingFusedPlanSchedules();
        return true;
    }

    /// <summary>
    /// Fits the paper recipe's schedule to a training run, before its first step: warmup and decay span the steps already
    /// taken and the ones this run adds.
    /// </summary>
    /// <param name="steps">The optimizer steps the run will take, or 0 when that is not known.</param>
    /// <param name="epochs">The epochs the run will take.</param>
    /// <remarks>
    /// A resumed run passes the steps it has left, so it continues the schedule it was started with. Training a model
    /// again continues at the step it had reached, on the longer schedule. A run of unknown length warms up and then holds
    /// the peak rate, also after an earlier run of a known length. A schedule the caller configured stays as it is.
    /// </remarks>
    internal void BeginTrainingRun(long steps, long epochs)
    {
        if (ScheduleForRun is null || !ScheduleIsRecipes || _learningRateScheduler is not LearningRateSchedulerBase current) return;
        long added = _schedulerStepMode == SchedulerStepMode.StepPerEpoch ? epochs : steps;
        int position = current.CurrentStep;
        _runLength = added <= 0 ? 0 : (int)Math.Min(int.MaxValue, position + added);
        if (ScheduleForRun(added <= 0 ? 0 : (int)Math.Min(int.MaxValue, position + added)) is not { } fitted) return;
        for (int step = 0; step < position; step++) fitted.Step();
        if (fitted.GetType() == current.GetType()
            && JsonConvert.SerializeObject(fitted.GetState()) == JsonConvert.SerializeObject(current.GetState()))
            return;

        ReplaceRecipeSchedule(fitted);
    }

    /// <summary>
    /// For a run whose number of updates turned out not to be known: keeps the rate it has reached once the recipe's
    /// schedule would fall towards an end that is no longer the run's. A warmup still goes on to its peak, and a rate that
    /// has fallen never rises again. Before the first update it is a run of unknown length from its start.
    /// </summary>
    /// <returns>True when the rate is settled; false when the schedule still rises, so ask again before the next update.</returns>
    /// <remarks>A schedule that steps per epoch, and one that falls the same way at any run length, stay as they are.</remarks>
    internal bool HoldRateInsteadOfDecaying()
    {
        if (ScheduleForRun is null || !ScheduleIsRecipes || _schedulerStepMode == SchedulerStepMode.StepPerEpoch
            || _learningRateScheduler is not LearningRateSchedulerBase current || current is ConstantLRScheduler)
            return true;

        int position = current.CurrentStep;
        if (position == 0)
        {
            BeginTrainingRun(steps: 0, epochs: 0);
            return true;
        }

        double reached = current.CurrentLearningRate;
        double next = LearningRateSchedulerBase.IndependentCopy(current).Step();
        if (next >= reached) return false;

        if (ScheduleForRun(0) is { } anyLength)
        {
            for (int step = 0; step < position; step++) anyLength.Step();
            if (anyLength.CurrentLearningRate == reached && anyLength.Step() == next) return true;
        }

        var held = new ConstantLRScheduler(reached);
        for (int step = 0; step < position; step++) held.Step();
        ReplaceRecipeSchedule(held);
        return true;
    }

    private void ReplaceRecipeSchedule(ILearningRateScheduler fitted)
    {
        // A compiled plan holds the schedule it was made with. Its moments and step count go to the next one.
        if (_fusedStateLink is { } link)
        {
            CarryLiveFusedStateToNextPlan();
            link.Release();
            _fusedStateLink = null;
        }

        SetLearningRateScheduler(fitted, isRecipes: true);
    }

    private const int FusedOptimizerStateMagic = 0x54504F41;
    private const int FusedOptimizerStateEnrollmentVersion = 6;
    private const int FusedOptimizerStateVersion = 8;
    private const int FusedOptimizerStateDoublePlanVersion = 9;

    private void RefreshPendingFusedPlanSchedules()
    {
        if (_pendingFusedPlanState is not { Length: > 8 })
            return;

        using var input = _pendingFusedPlanState.OpenRead();
        using var reader = new BinaryReader(input, System.Text.Encoding.UTF8, leaveOpen: true);
        if (reader.ReadInt32() != FusedOptimizerStateMagic)
            return;
        int version = reader.ReadInt32();
        if (version < 3 || version > FusedOptimizerStateDoublePlanVersion)
            return;

        var checkpoint = AiDotNet.Tensors.Engines.Compilation.Serialization.FusedOptimizerCheckpointSerializer.Read(
            reader,
            doubleHyperparameters: version >= 4,
            hasVelocityIncludesLearningRate: version >= 5,
            hasEnrollmentMetadata: version >= FusedOptimizerStateEnrollmentVersion,
            hasRmspropAndGradValueClip: version >= FusedOptimizerStateVersion);
        if (checkpoint is null || checkpoint.Schedules.Length == 0)
            return;

        AiDotNet.Tensors.Engines.Compilation.LrSchedule? freshSchedule = null;
        bool hasFreshSchedule = false;
        if (_learningRateScheduler is null
            || _learningRateScheduler.GetType() == typeof(LearningRateSchedulers.ConstantLRScheduler))
        {
            hasFreshSchedule = true;
        }
        else if (_schedulerStepMode == SchedulerStepMode.StepPerBatch
            && LearningRateSchedulers.FusedLrScheduleMapper.TryMapAtStep(
                _learningRateScheduler, checkpoint.OptimizerStep, out var resumedSchedule))
        {
            freshSchedule = resumedSchedule;
            hasFreshSchedule = true;
        }
        else if (TryGetFusedLrSchedule(out var mappedSchedule))
        {
            freshSchedule = mappedSchedule;
            hasFreshSchedule = true;
        }

        if (!hasFreshSchedule)
            return;

        AiDotNet.Tensors.Engines.Compilation.FusedLrScheduleCheckpoint? freshCheckpoint = freshSchedule is null
            ? new AiDotNet.Tensors.Engines.Compilation.FusedLrScheduleCheckpoint(
                AiDotNet.Tensors.Engines.Compilation.FusedLrScheduleKind.Constant,
                new[] { GetCurrentLearningRate() },
                Array.Empty<int>())
            : freshSchedule.TryCaptureCheckpoint();
        if (freshCheckpoint is null)
            return;

        for (int i = 0; i < checkpoint.Schedules.Length; i++)
            checkpoint.Schedules[i] = freshCheckpoint;

        _pendingFusedPlanState = WritePendingFusedPlanState(checkpoint);
    }

    /// <summary>
    /// Moves a restored fused-plan state (moments and step count) into this optimizer's eager tape state, so an eager
    /// step continues the checkpointed trajectory instead of restarting the optimizer.
    /// </summary>
    /// <param name="planParameters">The parameter order of the plan that wrote the state (its canonical order).</param>
    /// <param name="eagerParameters">The order the eager step indexes its state by; <c>null</c> when it is the same.</param>
    /// <exception cref="InvalidOperationException">The state has no exact eager representation: moments stored in
    /// reduced precision, a trained parameter the eager step does not have, or a parameter whose update count differs
    /// from the optimizer step when this optimizer counts steps once for all parameters.</exception>
    internal void MaterializePendingFusedOptimizerStateToEager(
        IReadOnlyList<Tensor<T>> planParameters,
        IReadOnlyList<Tensor<T>>? eagerParameters = null)
    {
        if (planParameters is null) return;
        AlignPendingFusedVelocityForm();
        if (_pendingFusedPlanState is not { Length: > 8 })
            return;
        eagerParameters ??= planParameters;

        var expectedLengths = new int[planParameters.Count];
        for (int i = 0; i < planParameters.Count; i++)
            expectedLengths[i] = planParameters[i].Length;

        using var input = _pendingFusedPlanState.OpenRead();
        using var reader = new BinaryReader(input, System.Text.Encoding.UTF8, leaveOpen: true);
        if (reader.ReadInt32() != FusedOptimizerStateMagic)
            return;
        int version = reader.ReadInt32();
        if (version < 3 || version > FusedOptimizerStateDoublePlanVersion)
            return;

        var checkpoint = AiDotNet.Tensors.Engines.Compilation.Serialization.FusedOptimizerCheckpointSerializer.Read(
            reader,
            doubleHyperparameters: version >= 4,
            hasVelocityIncludesLearningRate: version >= 5,
            hasEnrollmentMetadata: version >= FusedOptimizerStateEnrollmentVersion,
            hasRmspropAndGradValueClip: version >= FusedOptimizerStateVersion,
            expectedParameterLengths: expectedLengths);
        if (checkpoint is null || checkpoint.Parameters.Length != planParameters.Count)
            return;

        var eagerIndex = new Dictionary<Tensor<T>, int>(TensorReferenceComparer<Tensor<T>>.Instance);
        for (int i = 0; i < eagerParameters.Count; i++)
        {
            if (eagerParameters[i] is { } parameter && !eagerIndex.ContainsKey(parameter))
                eagerIndex[parameter] = i;
        }

        // Validate everything before changing any state, so a refusal leaves the fused state pending (and the eager
        // step refusing) rather than half-moved.
        var carried = new bool[planParameters.Count];
        for (int p = 0; p < planParameters.Count; p++)
        {
            var state = checkpoint.Parameters[p];
            if (state.MBFloat16 is not null || state.VBFloat16 is not null || state.MScales is not null || state.VScales is not null)
            {
                throw new InvalidOperationException(
                    $"{GetType().Name} was restored from a compiled-plan checkpoint whose moments are stored in reduced " +
                    "precision, but this step runs on the eager path, which keeps full-precision moments. Resume on the " +
                    "compiled path, or restore from a checkpoint written with full-precision moments.");
            }
            if (state.AcceptedUpdates == 0)
                continue;
            if (state.AcceptedUpdates != checkpoint.OptimizerStep && !CountsStepsPerParameter)
            {
                throw new InvalidOperationException(
                    $"{GetType().Name} was restored from a compiled-plan checkpoint in which parameter {p} was updated " +
                    $"{state.AcceptedUpdates} times but the optimizer took {checkpoint.OptimizerStep} steps. On the eager " +
                    "path this optimizer counts steps once for all parameters, so it cannot continue this state exactly. " +
                    "Resume on the compiled path.");
            }
            if (!eagerIndex.ContainsKey(planParameters[p]))
            {
                throw new InvalidOperationException(
                    $"{GetType().Name} was restored from a compiled-plan checkpoint that trains parameter {p}, which the " +
                    "eager step does not train, so its moments have nowhere to go. Resume on the compiled path.");
            }
            carried[p] = true;
        }

        var stepField = EnumerateOptimizerFields()
            .FirstOrDefault(candidate => candidate.Name == "_tapeStep" && candidate.FieldType == typeof(int));
        stepField?.SetValue(this, checkpoint.OptimizerStep);

        var stateFields = EnumerateTapeTensorStateFields().ToList();
        FieldInfo? firstMomentField = FirstMomentField(stateFields);
        FieldInfo? secondMomentField = stateFields.FirstOrDefault(f =>
            f.Name is "_tapeV" or "_tapeMeanSquare" or "_tapeSquaredGrad");
        FieldInfo? maxSecondMomentField = stateFields.FirstOrDefault(f =>
            f.Name is "_tapeVMax");

        Dictionary<int, Tensor<T>> Moments(
            Func<AiDotNet.Tensors.Engines.Compilation.FusedOptimizerParameterCheckpoint, float[]?> single,
            Func<AiDotNet.Tensors.Engines.Compilation.FusedOptimizerParameterCheckpoint, double[]?> wide)
        {
            var map = new Dictionary<int, Tensor<T>>(planParameters.Count);
            for (int p = 0; p < planParameters.Count; p++)
            {
                if (!carried[p]) continue;
                var target = planParameters[p];
                int index = eagerIndex[target];
                var pCkpt = checkpoint.Parameters[p];
                if (single(pCkpt) is { } f)
                    map[index] = new Tensor<float>(target._shape, new Vector<float>((float[])f.Clone())).Cast<T>();
                else if (wide(pCkpt) is { } d)
                    map[index] = new Tensor<double>(target._shape, new Vector<double>((double[])d.Clone())).Cast<T>();
            }
            return map;
        }

        var missedByIndex = new Dictionary<int, int>(planParameters.Count);
        for (int p = 0; p < planParameters.Count; p++)
        {
            if (eagerIndex.TryGetValue(planParameters[p], out int index))
                missedByIndex[index] = checked((int)(checkpoint.OptimizerStep - checkpoint.Parameters[p].AcceptedUpdates));
        }

        lock (_tapeStateSync)
        {
            RestoreStepCounts(missedByIndex, checkpoint.OptimizerStep);
            if (firstMomentField is not null && Moments(s => s.MFloat, s => s.MDouble) is { Count: > 0 } mMap)
                _pendingTapeTensorStates[firstMomentField.Name] = mMap;
            if (secondMomentField is not null && Moments(s => s.VFloat, s => s.VDouble) is { Count: > 0 } vMap)
                _pendingTapeTensorStates[secondMomentField.Name] = vMap;
            if (maxSecondMomentField is not null && Moments(s => s.VMaxFloat, s => s.VMaxDouble) is { Count: > 0 } vmaxMap)
                _pendingTapeTensorStates[maxSecondMomentField.Name] = vmaxMap;
        }

        _pendingFusedPlanState = null;
        _restoredEagerStateAwaitingEagerPath = true;
    }

    /// <summary>
    /// Binds eager moments restored from a checkpoint (held by parameter index until a step names the parameters) to
    /// <paramref name="eagerParameters"/>, the order the eager step indexes them by, without consuming them. A compiled
    /// step calls this first so <see cref="TryInstallEagerStateIntoPlan"/> can find each parameter's moments.
    /// </summary>
    /// <summary>
    /// True while eager moments restored from a checkpoint still wait for <see cref="BindPendingTapeState"/>: a caller
    /// checks this before it builds the parameter list, so a step with nothing to bind skips that walk.
    /// </summary>
    internal bool HasPendingTapeState
    {
        get
        {
            lock (_tapeStateSync) return _pendingTapeTensorStates.Count > 0 || HasPendingMissedSteps;
        }
    }

    internal void BindPendingTapeState(IReadOnlyList<Tensor<T>> eagerParameters)
    {
        Guard.NotNull(eagerParameters);
        ConvertPendingRateScaledVelocity();
        lock (_tapeStateSync)
        {
            if (_pendingTapeTensorStates.Count == 0 && !HasPendingMissedSteps)
                return;
            RebuildTapeParameterIndex(eagerParameters);
        }
    }

    // The eager state the plan keeps as its first moment. An optimizer has either its own or the training loop's velocity.
    private FieldInfo? FirstMomentField(IReadOnlyList<FieldInfo> stateFields)
        => stateFields.FirstOrDefault(f => f.Name is "_tapeM" or "_tapeVelocity" or "_tapeMomentum")
            ?? (TrainingLoopMomentum != 0.0 ? stateFields.FirstOrDefault(f => f.Name == nameof(_tapeLoopVelocity)) : null);

    /// <summary>Set when eager moments were installed into a plan; cleared (and the eager copy dropped) once that
    /// plan's first step succeeded.</summary>
    private bool _eagerStateInstalledInPlan;

    /// <summary>
    /// Installs this optimizer's eager state (step count and moments) into a freshly configured compiled plan, so the
    /// plan continues the eager trajectory: an eager-written checkpoint resumed on the compiled path, or eager steps
    /// that ran before the compiled path engaged. PyTorch keeps one optimizer state whichever way the step runs.
    /// </summary>
    /// <returns><c>false</c> when there is no eager state to carry.</returns>
    /// <exception cref="InvalidOperationException">The eager state cannot be carried exactly.</exception>
    internal bool TryInstallEagerStateIntoPlan(AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan<T> plan)
    {
        Guard.NotNull(plan);
        var stepField = EnumerateOptimizerFields()
            .FirstOrDefault(candidate => candidate.Name == "_tapeStep" && candidate.FieldType == typeof(int));
        int step = stepField?.GetValue(this) is int s ? s : 0;
        var stateFields = EnumerateTapeTensorStateFields().ToList();

        lock (_tapeStateSync)
        {
            bool anyLive = stateFields.Any(f => f.GetValue(this) is ConcurrentDictionary<Tensor<T>, Tensor<T>> { IsEmpty: false });
            // A restored field with no entries (e.g. an unused AMSGrad max) leaves an empty pending map behind.
            bool anyUnbound = _pendingTapeTensorStates.Values.Any(entries => entries.Count > 0);
            if (step == 0 && !anyLive && !anyUnbound)
                return false;

            string Refusal(string why) =>
                $"{GetType().Name} holds eager optimizer state (step {step}) that the compiled plan cannot continue exactly: " +
                why + ". Continuing would silently restart the optimizer. Train on the eager path instead.";

            if (anyUnbound)
                throw new InvalidOperationException(Refusal("its restored moments are not bound to this model's parameters"));
            foreach (var field in stateFields)
            {
                if (TransientTapeTensorStates(field.Name).Any())
                    throw new InvalidOperationException(Refusal($"its '{field.Name}' state is held in a compressed form"));
            }

            FieldInfo? first = FirstMomentField(stateFields);
            FieldInfo? second = stateFields.FirstOrDefault(f => f.Name is "_tapeV" or "_tapeMeanSquare" or "_tapeSquaredGrad");
            FieldInfo? max = stateFields.FirstOrDefault(f => f.Name is "_tapeVMax");
            foreach (var field in stateFields)
            {
                if (field != first && field != second && field != max
                    && field.GetValue(this) is ConcurrentDictionary<Tensor<T>, Tensor<T>> { IsEmpty: false })
                    throw new InvalidOperationException(Refusal($"its '{field.Name}' state has no compiled-plan counterpart"));
            }

            var checkpoint = plan.CaptureFusedOptimizerCheckpoint()
                ?? throw new InvalidOperationException(Refusal("the plan has no configured optimizer"));
            if (checkpoint.MomentStorageMode != AiDotNet.Tensors.Engines.Compilation.FusedMomentStorageMode.Float32)
                throw new InvalidOperationException(Refusal($"the plan stores its moments as {checkpoint.MomentStorageMode}"));

            ConcurrentDictionary<Tensor<T>, Tensor<T>>? Live(FieldInfo? field)
                => field?.GetValue(this) as ConcurrentDictionary<Tensor<T>, Tensor<T>>;
            var m = Live(first);
            var v = Live(second);
            var vmax = Live(max);
            var parameters = plan.Parameters;
            var planSet = new HashSet<Tensor<T>>(parameters, TensorReferenceComparer<Tensor<T>>.Instance);
            foreach (var live in new[] { m, v, vmax })
            {
                if (live is not null && live.Keys.Any(parameter => !planSet.Contains(parameter)))
                    throw new InvalidOperationException(Refusal("it holds moments for a parameter the plan does not train"));
            }

            bool isFloat = typeof(T) == typeof(float);
            if (!isFloat && typeof(T) != typeof(double))
                throw new InvalidOperationException(Refusal($"the numeric type {typeof(T).Name} has no plan moment layout"));

            checkpoint.OptimizerStep = step;
            for (int p = 0; p < parameters.Length; p++)
            {
                var state = checkpoint.Parameters[p];
                var parameter = parameters[p];
                state.AcceptedUpdates = UpdatesOf(parameter, step);
                if (m is not null && m.TryGetValue(parameter, out var mp))
                {
                    if (isFloat) state.MFloat = (float[])(object)mp.AsSpan().ToArray();
                    else state.MDouble = (double[])(object)mp.AsSpan().ToArray();
                }
                if (v is not null && v.TryGetValue(parameter, out var vp))
                {
                    if (isFloat) state.VFloat = (float[])(object)vp.AsSpan().ToArray();
                    else state.VDouble = (double[])(object)vp.AsSpan().ToArray();
                }
                if (vmax is not null && vmax.TryGetValue(parameter, out var vmp))
                {
                    if (isFloat) state.VMaxFloat = (float[])(object)vmp.AsSpan().ToArray();
                    else state.VMaxDouble = (double[])(object)vmp.AsSpan().ToArray();
                }
            }

            plan.RestoreFusedOptimizerCheckpoint(checkpoint, plan.LearningRateSchedules.ToArray());
        }

        _eagerStateInstalledInPlan = true;
        _restoredEagerStateAwaitingEagerPath = false;
        return true;
    }

    /// <summary>
    /// Steps the learning rate scheduler and updates the current learning rate.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method advances the scheduler by one step and synchronizes the optimizer's
    /// learning rate with the scheduler's current value.
    /// </para>
    /// <para><b>For Beginners:</b> Call this method to update the learning rate according
    /// to the scheduler's policy. The scheduler will automatically adjust the learning rate
    /// based on how many steps have been taken.
    /// </para>
    /// </remarks>
    /// <returns>The new learning rate after stepping.</returns>
    public double StepScheduler()
    {
        if (_learningRateScheduler != null)
        {
            // Always step WITH the metric. Metric-driven schedules (adaptive, reduce-on-plateau)
            // cannot react without one, and stepping them through the metric-less overload would
            // leave them silently inert — a plateau schedule that never plateaus. Step-driven
            // schedules ignore the argument, so this is uniformly correct.
            SetLearningRate(_learningRateScheduler.Step(_lastSchedulerMetric));
        }

        return _currentLearningRate;
    }

    /// <summary>
    /// The most recent fitness score, fed to the learning-rate schedule.
    /// </summary>
    /// <remarks>
    /// Starts non-finite so that a schedule stepped before any fitness has been observed treats the
    /// epoch as non-improving rather than acting on a fabricated value.
    /// </remarks>
    private double _lastSchedulerMetric = double.NaN;

    /// <summary>
    /// Whether the schedule is the one auto-installed for <c>UseAdaptiveLearningRate</c>, and so
    /// must step on every fitness observation to preserve that flag's original cadence.
    /// </summary>
    private bool _adaptiveSchedulerStepsOnFitness;

    /// <inheritdoc />
    /// <remarks>
    /// Captures the fitness so <see cref="StepScheduler"/> can hand it to a metric-driven schedule,
    /// and drives the auto-installed adaptive schedule here so that <c>UseAdaptiveLearningRate</c>
    /// keeps adapting at the same points it always did — every optimizer that calls
    /// <c>UpdateAdaptiveParameters</c>, not merely the one that happens to raise epoch events.
    /// </remarks>
    protected override void OnFitnessObserved(T fitness)
    {
        base.OnFitnessObserved(fitness);
        _lastSchedulerMetric = Convert.ToDouble(fitness);

        if (_adaptiveSchedulerStepsOnFitness && _learningRateScheduler is not null)
        {
            SetLearningRate(_learningRateScheduler.Step(_lastSchedulerMetric));
        }
    }

    /// <summary>
    /// Ends an epoch on a monitored metric, such as the validation loss: the metric becomes the one a metric-driven
    /// schedule (reduce-on-plateau) steps on, then <see cref="OnEpochEnd"/> runs.
    /// </summary>
    /// <param name="metric">The epoch's monitored value.</param>
    internal void OnEpochEnd(double metric)
    {
        _lastSchedulerMetric = metric;
        OnEpochEnd();
    }

    /// <summary>
    /// Called at the end of each training epoch to update scheduler state if applicable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>When to call this method:</b> This method must be called at the end of each epoch if you are using
    /// <see cref="SchedulerStepMode.StepPerEpoch"/> or <see cref="SchedulerStepMode.WarmupThenEpoch"/>.
    /// Failure to call this method will prevent the learning rate scheduler from advancing, resulting
    /// in a constant learning rate throughout training.
    /// </para>
    /// <para><b>For Beginners:</b> An epoch is one complete pass through all your training data.
    /// Many learning rate schedules (like step decay or cosine annealing) work on an epoch basis,
    /// reducing the learning rate after each complete pass through the data.
    /// </para>
    /// </remarks>
    public virtual void OnEpochEnd()
    {
        _currentEpoch++;

        if (_learningRateScheduler != null)
        {
            bool shouldStep = _schedulerStepMode switch
            {
                SchedulerStepMode.StepPerEpoch => true,
                SchedulerStepMode.WarmupThenEpoch => !IsInWarmupPhase(),
                _ => false
            };

            // The auto-installed adaptive schedule already steps on every fitness observation, which
            // is the cadence of the inline rule it replaces. Stepping it again here would adapt it
            // twice per epoch for the one optimizer that raises epoch events, and once for the rest.
            if (shouldStep && !_adaptiveSchedulerStepsOnFitness)
            {
                StepScheduler();
            }
        }
    }

    /// <summary>
    /// Called at the end of each training batch to update scheduler state if applicable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>When to call this method:</b> This method must be called after each batch if you are using
    /// <see cref="SchedulerStepMode.StepPerBatch"/>, or during the warmup phase when using
    /// <see cref="SchedulerStepMode.WarmupThenEpoch"/>. Failure to call this method will prevent
    /// the learning rate scheduler from advancing on a per-batch basis.
    /// </para>
    /// <para><b>For Beginners:</b> A batch is a small subset of your training data processed at once.
    /// Some schedulers (like warmup or cyclical learning rates) need to update after every batch
    /// for smooth, fine-grained control of the learning rate.
    /// </para>
    /// </remarks>
    public virtual void OnBatchEnd()
    {
        // The model's own training step (TryModelOwnStep) ends by calling OnBatchEnd itself; the facade loop decides
        // whether a batch end is counted, exactly as it did before the model step existed, so that call is ignored.
        if (_suppressModelBatchEnd > 0) return;
        _currentStep++;

        if (_learningRateScheduler != null)
        {
            bool shouldStep = _schedulerStepMode switch
            {
                SchedulerStepMode.StepPerBatch => true,
                SchedulerStepMode.WarmupThenEpoch => IsInWarmupPhase(),
                _ => false
            };

            if (shouldStep)
            {
                StepScheduler();
            }
        }
    }

    /// <summary>
    /// Determines whether the scheduler is currently in the warmup phase.
    /// </summary>
    /// <returns>True if in warmup phase, false otherwise.</returns>
    /// <remarks>
    /// <para>
    /// Warmup is a technique where the learning rate starts very low and gradually increases
    /// to the base learning rate over a specified number of steps. This helps stabilize
    /// training in the early phases.
    /// </para>
    /// <para>
    /// <b>Detection Logic:</b> For <see cref="LinearWarmupScheduler"/>, this method uses the
    /// explicit warmup step count for accurate detection. For other schedulers, warmup detection
    /// is not supported and this method returns false. The heuristic of comparing current LR to
    /// base LR was removed because it incorrectly identifies decay phases (e.g., cosine annealing)
    /// as warmup when the learning rate drops below the base learning rate.
    /// </para>
    /// </remarks>
    protected virtual bool IsInWarmupPhase()
    {
        if (_learningRateScheduler == null)
        {
            return false;
        }

        // Check if the scheduler is a LinearWarmupScheduler with explicit warmup steps
        if (_learningRateScheduler is LinearWarmupScheduler warmupScheduler)
        {
            // Use the scheduler's explicit warmup step count for accurate detection
            return _learningRateScheduler.CurrentStep < warmupScheduler.WarmupSteps;
        }

        // For other schedulers, we cannot reliably detect warmup
        // The heuristic currentLr < baseLr is flawed as it triggers during decay phases
        // Return false to avoid incorrect behavior with WarmupThenEpoch mode
        return false;
    }

    /// <summary>
    /// Gets the current learning rate being used by this optimizer.
    /// </summary>
    /// <returns>The current learning rate.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The learning rate controls how big each update step is.
    /// This value may change during training if a learning rate scheduler is configured.
    /// </para>
    /// </remarks>
    public double GetCurrentLearningRate()
    {
        return _currentLearningRate;
    }

    /// <summary>
    /// Gets the current training step (batch count).
    /// </summary>
    public int CurrentStep => _currentStep;

    /// <summary>
    /// Gets the current training epoch.
    /// </summary>
    public int CurrentEpoch => _currentEpoch;

    /// <summary>
    /// Applies momentum to the gradient calculation.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method considers the direction you were moving in previously
    /// when deciding which way to go next. It's like considering your momentum when hiking -
    /// you might keep going in roughly the same direction rather than abruptly changing course.
    /// </para>
    /// </remarks>
    /// <param name="gradient">The current gradient.</param>
    /// <returns>The gradient adjusted for momentum.</returns>
    /// <remarks>
    /// <para>
    /// Implements classical momentum, <c>v ← μ·v + g</c>, matching PyTorch's <c>SGD(momentum=…)</c> and
    /// the fused <c>SGDMomentum</c> kernel so the eager and compiled paths agree.
    /// </para>
    /// <para>
    /// This previously computed <c>v ← v + μ·g</c> (#2008), putting the coefficient on the wrong term.
    /// Nothing decayed <c>v</c>, so it was an unbounded running sum: at the default μ=0.9 a constant
    /// gradient drove the velocity to <c>0.9·n·g</c>, growing linearly with the step count instead of
    /// converging to <c>g/(1−μ)</c>. The effective step size therefore grew the longer training ran,
    /// which is the opposite of what momentum is for.
    /// </para>
    /// </remarks>
    protected virtual Vector<T> ApplyMomentum(Vector<T> gradient)
    {
        if (_previousGradient == null || _previousGradient.Length == 0 || _previousGradient.Length != gradient.Length)
        {
            _previousGradient = gradient;
            return gradient;
        }

        // v <- mu*v + g. The coefficient decays the accumulated velocity, NOT the incoming gradient.
        var momentumGradient = _previousGradient.Multiply(NumOps.FromDouble(_currentMomentum)).Add(gradient);
        _previousGradient = momentumGradient;
        return momentumGradient;
    }

    /// <summary>
    /// Gets the current learning rate as the generic type T.
    /// Useful for models that need to pass the optimizer's LR to per-layer updates.
    /// </summary>
    internal T GetCurrentLearningRateAsT()
    {
        return NumOps.FromDouble(_currentLearningRate);
    }

    /// <summary>
    /// Rebinds optimizer tape state loaded from a checkpoint to the current
    /// parameter tensors and records the current parameter order for future
    /// serialization.
    /// </summary>
    private bool _inIncrementalStreamingStep;
    private int _activeIncrementalModelParamCount;

    internal IReadOnlyList<Tensor<T>>? TryGetModelTrainableParameters()
    {
        if (Model is NeuralNetworks.NeuralNetworkBase<T> network)
        {
            return network.CollectModelTrainableTensors();
        }
        return null;
    }

    internal void EnsureModelTapeParameterOrder(IReadOnlyList<Tensor<T>> modelParameters)
    {
        if (modelParameters is null || modelParameters.Count == 0) return;

        lock (_tapeStateSync)
        {
            EnsureTapeParameterIndexLocked(modelParameters);
        }
    }

    internal void BeginIncrementalStreamingStep(IReadOnlyList<Tensor<T>>? modelParameters)
    {
        lock (_tapeStateSync)
        {
            _inIncrementalStreamingStep = true;
            BeginStreamingStepCounts();
            if (modelParameters is { Count: > 0 })
            {
                _activeIncrementalModelParamCount = modelParameters.Count;
                EnsureTapeParameterIndexLocked(modelParameters);
            }
            else
            {
                _activeIncrementalModelParamCount = 0;
            }
        }
    }

    internal void EndIncrementalStreamingStep()
    {
        lock (_tapeStateSync)
        {
            if (_inIncrementalStreamingStep) EndStreamingStepCounts();
            _inIncrementalStreamingStep = false;
            _activeIncrementalModelParamCount = 0;
        }
    }

    /// <summary>
    /// Prepares this optimizer's per-step tape state for <paramref name="context"/>: maps each of the step's parameters
    /// to its slot in the optimizer state (adding slots for parameters first seen in a streaming step), and refuses to
    /// run eagerly on state restored from fused compiled training.
    /// </summary>
    /// <param name="context">The tape step whose parameters this optimizer will update.</param>
    /// <exception cref="InvalidOperationException">The optimizer was restored from a checkpoint whose state lives in a
    /// fused compiled plan, and this step runs on the eager path.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Called by a derived optimizer at the start of each training step so every weight
    /// finds its own momentum and similar running values; it does no updating itself.</para>
    /// </remarks>
    protected void PrepareTapeState(TapeStepContext<T> context)
    {
        Guard.NotNull(context);
        // The whole step was prepared before it was split; indexing a group would drop the other parameters.
        if (_steppingParameterGroup) return;
        if (_pendingFusedPlanState is not null)
        {
            throw new InvalidOperationException(
                $"{GetType().Name} was restored from a checkpoint written during fused compiled training, whose " +
                "optimizer state lives in the compiled plan, but this step is running on the eager path, which " +
                "cannot use it. Continuing would silently restart the optimizer. Resume with the same model, " +
                "optimizer and device so the fused path engages, or restore from a checkpoint written on the eager path.");
        }

        // The eager path is consuming the restored eager moments, which is exactly what they are for.
        _restoredEagerStateAwaitingEagerPath = false;
        ConvertPendingRateScaledVelocity();

        // A rank stepping the whole parameters it owns keeps the index of all parameters, set before the step.
        if (WholeShard is not null) return;

        lock (_tapeStateSync)
        {
            var parameters = context.Parameters;
            if (_inIncrementalStreamingStep)
            {
                for (int i = 0; i < parameters.Count; i++)
                {
                    var parameter = parameters[i];
                    if (parameter is null) continue;
                    if (_tapeParameterIndices.ContainsKey(parameter)) continue;

                    int nextIndex = _tapeParameterIndices.Count;
                    while (IsTapeParameterIndexInUseLocked(nextIndex))
                    {
                        nextIndex++;
                    }
                    _tapeParameterIndices[parameter] = nextIndex;
                    RestorePendingTapeTensorStates(nextIndex, parameter);
                }
                return;
            }

            EnsureTapeParameterIndexLocked(parameters);
        }
    }

    private bool IsTapeParameterIndexInUseLocked(int candidateIndex)
    {
        foreach (var existing in _tapeParameterIndices.Values)
        {
            if (existing == candidateIndex) return true;
        }
        return false;
    }

    private void EnsureTapeParameterIndexLocked(IReadOnlyList<Tensor<T>> parameters)
    {
        int count = parameters.Count;
        bool nothingPending = _pendingTapeTensorStates.Count == 0 && !HasPendingMissedSteps;
        if (nothingPending
            && count == _tapeIndexedParameterCount
            && ReferenceEquals(parameters, _tapeIndexedParametersRef))
        {
            return;
        }

        if (nothingPending && count == _tapeIndexedParameterCount && count > 0)
        {
            int nonNullParameterCount = 0;
            bool mapMatchesCurrentParameters = true;
            for (int parameterIndex = 0; parameterIndex < count; parameterIndex++)
            {
                var parameter = parameters[parameterIndex];
                if (parameter is null) continue;

                nonNullParameterCount++;
                if (!_tapeParameterIndices.TryGetValue(parameter, out int indexedParameter)
                    || indexedParameter != parameterIndex)
                {
                    mapMatchesCurrentParameters = false;
                    break;
                }
            }

            if (mapMatchesCurrentParameters && _tapeParameterIndices.Count == nonNullParameterCount)
            {
                _tapeIndexedParametersRef = parameters;
                return;
            }
        }

        RebuildTapeParameterIndex(parameters);
    }

    /// <summary>Indexes <paramref name="parameters"/> by position and binds pending restored state to them. Caller
    /// holds <c>_tapeStateSync</c>.</summary>
    private void RebuildTapeParameterIndex(IReadOnlyList<Tensor<T>> parameters)
    {
        int count = parameters.Count;
        _tapeParameterIndices.Clear();
        for (int parameterIndex = 0; parameterIndex < count; parameterIndex++)
        {
            var parameter = parameters[parameterIndex];
            if (parameter is null) continue;

            _tapeParameterIndices[parameter] = parameterIndex;
            RestorePendingTapeTensorStates(parameterIndex, parameter);
        }
        _tapeIndexedParameterCount = count;
        _tapeIndexedParametersRef = parameters;
    }

    /// <summary>
    /// Gets the stable parameter-order index recorded from the latest tape step.
    /// </summary>
    protected bool TryGetTapeParameterIndex(Tensor<T> parameter, out int parameterIndex)
    {
        return _tapeParameterIndices.TryGetValue(parameter, out parameterIndex);
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// This is the general-function entry point: it minimizes an arbitrary scalar objective over
    /// a parameter vector, with no model, dataset, or training pipeline involved. It is the
    /// counterpart of SciPy's <c>scipy.optimize.minimize</c>, and it reuses each optimizer's own
    /// <see cref="Step(TapeStepContext{T})"/> update rule rather than reimplementing it — so
    /// Adam-the-function-minimizer and Adam-the-model-trainer are the same code path and cannot
    /// drift apart.
    /// </para>
    /// <para>
    /// Each call is independent: <see cref="Reset"/> is invoked first, so accumulated state
    /// (momentum buffers, adaptive moments, step counters used for bias correction) does not leak
    /// from a previous minimization into this one. Two successive calls with the same arguments
    /// therefore produce the same result.
    /// </para>
    /// <para>
    /// Convergence is declared when the infinity norm of the gradient falls below
    /// <paramref name="tolerance"/>, matching the criterion used by
    /// <see cref="LBFGSOptimizer{T, TInput, TOutput}"/>.
    /// </para>
    /// <para><b>For Beginners:</b> Most of this library optimizes a model against training data.
    /// Sometimes you instead have a plain mathematical function and you want the input that makes
    /// it smallest — fitting a curve to measurements, calibrating a simulation, or finding the
    /// cheapest configuration of something. This method does exactly that: you hand it a starting
    /// guess and a function that reports both the value and the slope at any point, and it walks
    /// downhill using whichever optimizer you created.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="initialParameters"/> or <paramref name="objectiveAndGradient"/>
    /// is null.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="initialParameters"/> is empty, when
    /// <paramref name="maxIterations"/> is not positive, or when the supplied gradient length does
    /// not match the parameter length.
    /// </exception>
    public virtual Vector<T> Minimize(
        Vector<T> initialParameters,
        Func<Vector<T>, (T objective, Vector<T> gradient)> objectiveAndGradient,
        int maxIterations,
        T tolerance)
    {
        return Minimize(initialParameters, objectiveAndGradient, maxIterations, tolerance, projection: null);
    }

    /// <summary>
    /// Minimizes a function subject to a feasible set, by projecting each iterate back onto that
    /// set after every step.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is projected gradient descent. It is the standard way to impose simple constraints on
    /// a smooth objective — a box (bounds on each variable), a norm ball, the probability simplex,
    /// or a positivity requirement — without switching to a full constrained solver. It plays the
    /// role that the <c>bounds=</c> argument plays in <c>scipy.optimize.minimize</c>, but is more
    /// general: any set you can project onto is supported, not just a box.
    /// </para>
    /// <para>
    /// The projection is applied after each parameter update, so every iterate the objective ever
    /// sees is feasible. Convergence is still tested on the raw gradient, which is the correct
    /// criterion for an interior optimum; at a constrained optimum the search will instead exhaust
    /// <paramref name="maxIterations"/> while pinned to the boundary.
    /// </para>
    /// <para><b>For Beginners:</b> Sometimes an answer only makes sense inside a certain range — a
    /// variance cannot be negative, a probability has to stay between 0 and 1, a physical length
    /// has to stay positive. Left alone, the optimizer will happily step outside that range. A
    /// projection is a rule that says "if you stepped outside, here is the nearest legal point" —
    /// applied after every step, so the search stays where it is allowed to be.
    /// </para>
    /// </remarks>
    /// <param name="initialParameters">Starting point for optimization.</param>
    /// <param name="objectiveAndGradient">
    /// Function that computes both the objective value and gradient at a given point.
    /// </param>
    /// <param name="maxIterations">Maximum number of optimization iterations.</param>
    /// <param name="tolerance">Convergence tolerance on the infinity norm of the gradient.</param>
    /// <param name="projection">
    /// Maps any point to the nearest point of the feasible set, applied after each update. Pass
    /// <c>null</c> for unconstrained minimization.
    /// </param>
    /// <returns>The optimized parameter vector.</returns>
    public virtual Vector<T> Minimize(
        Vector<T> initialParameters,
        Func<Vector<T>, (T objective, Vector<T> gradient)> objectiveAndGradient,
        int maxIterations,
        T tolerance,
        Func<Vector<T>, Vector<T>>? projection)
    {
        Guard.NotNull(initialParameters);
        Guard.NotNull(objectiveAndGradient);

        int parameterCount = initialParameters.Length;
        if (parameterCount == 0)
        {
            throw new ArgumentException(
                "Initial parameters must contain at least one element.",
                nameof(initialParameters));
        }

        if (maxIterations <= 0)
        {
            throw new ArgumentException(
                $"Maximum iterations must be positive, got {maxIterations}.",
                nameof(maxIterations));
        }

        // A fresh minimization must not inherit momentum/moment state from a previous run.
        Reset();

        // Own the storage: FromVector wraps the caller's vector rather than copying it, so clone
        // first to keep initialParameters unmodified while Step mutates the tensor in place.
        var startingPoint = initialParameters.Clone();
        if (projection is not null)
        {
            // The caller's starting guess is not required to be feasible; make it so before the
            // objective ever sees it.
            startingPoint = projection(startingPoint);
            Guard.NotNull(startingPoint);
            if (startingPoint.Length != parameterCount)
            {
                throw new ArgumentException(
                    $"Projection returned a vector of length {startingPoint.Length}, " +
                    $"but the parameter vector has length {parameterCount}.",
                    nameof(projection));
            }
        }

        var parameterTensor = Tensor<T>.FromVector(startingPoint);
        var gradientTensor = new Tensor<T>([parameterCount]);

        // Both collections are allocated once and reused across iterations: PrepareTapeState
        // keys its O(1) fast path on the reference identity of the parameter list, and
        // per-parameter optimizer state (Adam moments, momentum buffers) is keyed on the
        // parameter tensor reference. Reallocating either would reset that state every step.
        var parameters = new List<Tensor<T>>(1) { parameterTensor };
        var gradients = new Dictionary<Tensor<T>, Tensor<T>> { [parameterTensor] = gradientTensor };


        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            var (objective, gradient) = objectiveAndGradient(parameterTensor.ToVector());

            Guard.NotNull(gradient);
            if (gradient.Length != parameterCount)
            {
                throw new ArgumentException(
                    $"Gradient length ({gradient.Length}) must match parameter length ({parameterCount}).",
                    nameof(objectiveAndGradient));
            }

            Engine.TensorCopy(Tensor<T>.FromVector(gradient), gradientTensor);

            var stepContext = new TapeStepContext<T>(parameters, gradients, objective);
            if (IsNonFiniteObjective(objective) || HasAnomalousTapeGradients(stepContext))
            {
                throw new ArithmeticException(
                    $"Objective or gradient became non-finite at function-optimization iteration {iteration}.");
            }

            // Convergence on the infinity norm of the gradient.
            if (GradientWithinTolerance(gradient, tolerance))
            {
                break;
            }

            Step(stepContext);

            if (projection is not null)
            {
                // Step mutated the parameter tensor in place; project it back onto the feasible
                // set and write the result into the same tensor so per-parameter optimizer state
                // (keyed on the tensor reference) is preserved.
                var projected = projection(parameterTensor.ToVector());
                Guard.NotNull(projected);
                if (projected.Length != parameterCount)
                {
                    throw new ArgumentException(
                        $"Projection returned a vector of length {projected.Length}, " +
                        $"but the parameter vector has length {parameterCount}.",
                        nameof(projection));
                }

                Engine.TensorCopy(Tensor<T>.FromVector(projected), parameterTensor);
            }
        }

        return parameterTensor.ToVector();
    }

    // One stable dense view per sparse parameter, so optimizer state keyed by the parameter tensor (moments,
    // velocities) persists across steps.
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<Tensor<T>, Tensor<T>> _sparseValueViews = new();

    /// <summary>
    /// Presents each sparse parameter to the optimizer as a dense 1-D tensor over its stored non-zeros, with its
    /// gradient gathered at the same pattern positions.
    /// </summary>
    /// <remarks>
    /// A sparse parameter (SparseLinearLayer's weights) trains only its pattern's values, which are exactly what
    /// the parameter buffer stores for it. Every optimizer updates a parameter through a contiguous span, which a
    /// SparseTensor cannot give, so each one failed on sparse models. The view writes straight into the
    /// parameter's values (it shares their memory), so every optimizer handles sparse parameters without
    /// per-optimizer code. Dense parameters pass through unchanged, and a context with no sparse parameter is
    /// returned as is.
    /// </remarks>
    private TapeStepContext<T> WithSparseLeavesAsValueViews(TapeStepContext<T> context)
    {
        var parameters = context.Parameters;
        bool anySparse = false;
        for (int i = 0; i < parameters.Count && !anySparse; i++) anySparse = parameters[i] is SparseTensor<T>;
        if (!anySparse) return context;

        var mapped = new Tensor<T>[parameters.Count];
        var gradients = new Dictionary<Tensor<T>, Tensor<T>>(
            context.Gradients.Count, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        for (int i = 0; i < parameters.Count; i++)
        {
            var parameter = parameters[i];
            if (parameter is not SparseTensor<T> sparse)
            {
                mapped[i] = parameter;
                if (context.Gradients.TryGetValue(parameter, out var denseGradient)) gradients[parameter] = denseGradient;
                continue;
            }

            var values = _sparseValueViews.GetValue(sparse, key =>
            {
                var leaf = (SparseTensor<T>)key;
                return new Tensor<T>(leaf.DataVector, new[] { leaf.NonZeroCount }, new[] { 1 }, leaf._storageOffset);
            });
            mapped[i] = values;
            if (context.Gradients.TryGetValue(sparse, out var gradient))
                gradients[values] = GatherSparseGradient(sparse, gradient);
        }
        return new TapeStepContext<T>(mapped, gradients, context.Loss);
    }

    /// <summary>The gradient of a sparse parameter at its pattern's positions, in the order its values are stored.</summary>
    private static Tensor<T> GatherSparseGradient(SparseTensor<T> parameter, Tensor<T> gradient)
    {
        var pattern = parameter.Format == SparseStorageFormat.Coo ? parameter : parameter.ToCoo();
        int count = pattern.NonZeroCount;
        var gathered = new T[count];
        if (gradient is SparseTensor<T> sparseGradient)
        {
            var coo = sparseGradient.Format == SparseStorageFormat.Coo ? sparseGradient : sparseGradient.ToCoo();
            if (coo.NonZeroCount == count
                && coo.RowIndices.AsSpan().SequenceEqual(pattern.RowIndices)
                && coo.ColumnIndices.AsSpan().SequenceEqual(pattern.ColumnIndices))
            {
                coo.DataVector.AsSpan().Slice(coo._storageOffset, count).CopyTo(gathered);
                return new Tensor<T>(gathered, new[] { count });
            }
            gradient = sparseGradient.ToDense();
        }

        var dense = gradient.IsContiguous ? gradient : gradient.Contiguous();
        var source = dense.DataVector.AsSpan().Slice(dense._storageOffset, dense.Length);
        int columns = pattern.Columns;
        var rows = pattern.RowIndices;
        var cols = pattern.ColumnIndices;
        for (int k = 0; k < count; k++) gathered[k] = source[rows[k] * columns + cols[k]];
        return new Tensor<T>(gathered, new[] { count });
    }

    /// <inheritdoc />
    /// <remarks>
    /// The update runs with gradient recording suppressed, as PyTorch's <c>optimizer.step()</c> runs under
    /// <c>torch.no_grad()</c>. Callers step while the tape they differentiated is still live, so an update
    /// written with engine tensor ops (RMSProp's momentum-free path among others) was recorded onto that tape
    /// as if it were part of the model's forward pass (#2155). A re-evaluation inside the step records again;
    /// see <see cref="ReevaluateWithGradients"/>.
    /// </remarks>
    public void Step(TapeStepContext<T> context)
    {
        // An active variance-reduction epoch requires the correction on exactly these gradients, applied before any clip.
        ConsumeVarianceReductionCorrection(context.Gradients);
        // Only the dictionary ClipTapeGradientsAhead clipped counts, so a clip-ahead whose step never ran cannot leave
        // a later step unclipped.
        bool matchedClippedAhead = _gradientsClippedAhead is not null && ReferenceEquals(_gradientsClippedAhead, context.Gradients);
        GradientsClippedAhead = matchedClippedAhead;
        _activeStepClippedAheadNormSq = matchedClippedAhead ? _clippedAheadNormSq : null;
        TapeClipNormThreadCache.LastPreClipNormSq = matchedClippedAhead ? _clippedAheadPreClipNormSq : null;
        _gradientsClippedAhead = null;
        _clippedAheadNormSq = null;
        _clippedAheadPreClipNormSq = null;
        _lastStepGradientNormSq = null;
        // A previous step's unread device norm must not be reported for, or vouch for, this step's gradients: keep it
        // only when the clip-ahead of this very dictionary produced it.
        if (!matchedClippedAhead || !ReferenceEquals(_lastDeviceGradientNormOwner, context.Gradients))
            SetLastDeviceGradientNorm(null);
        var parameterRates = ResolveParameterGroups(context);
        var sourceParameters = context.Parameters;
        context = WithSparseLeavesAsValueViews(context);
        if (parameterRates is not null || _decayExemptParameters is not null)
            MapParameterGroups(sourceParameters, context.Parameters, ref parameterRates);
        if (RequiresLayerStatistics) AttachLayerStatistics(context);
        // A sharded step updates segments, so its rates all come from the parameter factors.
        var learningRateGroups = _segmentParameters is null ? CaptureLearningRateGroups(context) : null;
        _stepLearningRateGroups = learningRateGroups;
        _stepParameterRates = parameterRates;
        _stepNoGrad = new NoGradScope<T>();
        // GPU setup (batch scope, scalar upload) runs inside the protected region: if it throws, the finally still
        // disposes the step's no-grad scope, so later training work is not left running without gradient recording.
        GradientBasedOptimizerGpuStepBatch.Scope gpuStepBatch = default;
        try
        {
            try
            {
                var activeGpuEngine = typeof(T) == typeof(float)
                    ? AiDotNetEngine.Current as AiDotNet.Tensors.Engines.DirectGpuTensorEngine
                    : null;
                gpuStepBatch = GradientBasedOptimizerGpuStepBatch.Begin(activeGpuEngine);
                if (activeGpuEngine is not null
                    && Configuration.CompilationRuntimeSettings.GpuResidentOptimizerScalarsEnabled
                    && activeGpuEngine.GetBackend() is { } scalarBackend)
                {
                    float clipScalar = TapeStepGradientClipNorm > 0.0
                        ? (float)TapeStepGradientClipNorm
                        : 0f;
                    float wdScalar = 0f;
                    float b1Scalar = 0f;
                    float b2Scalar = 0f;
                    float epsScalar = 1e-8f;
                    if (this is Fused.IFusedOptimizerSpec fusedSpec && fusedSpec.TryGetFusedOptimizerConfig(out var fCfg))
                    {
                        wdScalar = (float)fCfg.WeightDecay;
                        b1Scalar = (float)fCfg.Beta1;
                        b2Scalar = (float)fCfg.Beta2;
                        epsScalar = (float)fCfg.Epsilon;
                    }
                    _gpuScalarBuffer.EnsureUpdated(
                        scalarBackend,
                        (float)GetCurrentLearningRate(),
                        Volatile.Read(ref _tapeStepCount) + 1,
                        wdScalar,
                        b1Scalar,
                        b2Scalar,
                        epsScalar,
                        clipScalar,
                        isStreamCapturing: AiDotNet.NeuralNetworks.GraphCaptureCompatibility.IsActive);
                }
                // The clip (here or in StepCore) scales the gradients in place; a layer that published one by reference
                // keeps the unclipped values first.
                if (!GradientsClippedAhead && GradientOptions.EnableGradientClipping)
                    LayerBase<T>.SnapshotPublishedGradientsBeforeInPlaceWrite(context.Gradients.Values);
                // Opt-in monitoring: reduce the norm now, before a by-value clip changes the gradients, when no clip by
                // norm will reduce it during the step.
                if (ComputeGradientNormEveryStep && !GradientsClippedAhead && !(TapeStepGradientClipNorm > 0.0))
                    TapeClipNormThreadCache.LastPreClipNormSq = MonitoringGlobalGradientSquaredNorm(context);
                if (!ClipsGradientsInStepCore && !GradientsClippedAhead) ApplyConfiguredTapeGradientClipping(context);
                if (ActiveLoopMomentum != 0.0) context = WithLoopMomentum(context);
                var scaledParameters = SnapshotScaledParameters(context, parameterRates);
                StepWithParameterCounts(context);
                RescaleParameterChanges(scaledParameters);
                ApplyLearningRateGroups(learningRateGroups);
                gpuStepBatch.Commit();
            }
            finally
            {
                _lastStepGradientNormSq = TapeClipNormThreadCache.LastPreClipNormSq;
                TapeClipNormThreadCache.LastPreClipNormSq = null;
                Interlocked.Increment(ref _tapeStepCount);
                AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.NoteMutatedMany(context.Parameters);
                GradientsClippedAhead = false;
                _decayExemptParameters = null;
                _stepNoGrad?.Dispose();
                _stepNoGrad = null;
                _stepLearningRateGroups = null;
                _stepParameterRates = null;
                if (_layerStatistics is not null)
                {
                    // Close this step's capture and open the next one (fresh row samples, per-step requests).
                    _layerStatistics.EndStep();
                    _layerStatistics.BeginStep();
                    OnLayerStatisticsStepBegin(_layerStatistics);
                }
            }
        }
        finally
        {
            gpuStepBatch.Dispose();
        }
    }

    /// <summary>
    /// Whether this optimizer's change of a parameter is proportional to its learning rate, so a parameter can train at its
    /// own rate. False for an optimizer whose update is not (a proximal step, a line search, one step size estimated over
    /// all parameters, a running average of the parameters).
    /// </summary>
    internal virtual bool SupportsLearningRatePerParameter => true;

    /// <summary>Whether the options leave biases and normalization parameters out of weight decay.</summary>
    internal bool ExcludesBiasAndNormFromWeightDecay => GradientOptions.EffectiveExcludeBiasAndNormFromWeightDecay;

    /// <summary>The layer-wise learning-rate decay in force; 1 when there is none.</summary>
    internal double LayerwiseLearningRateDecay => GradientOptions.EffectiveLayerwiseLearningRateDecay;

    // The parameters of the step that is running which take no weight decay, or null.
    private HashSet<Tensor<T>>? _decayExemptParameters;

    // Of a sharded step: the whole parameter each stepped segment belongs to.
    private Dictionary<Tensor<T>, Tensor<T>>? _segmentParameters;

    /// <summary>The whole parameter <paramref name="tensor"/> is a segment of, or the tensor itself.</summary>
    internal Tensor<T> WholeParameterOf(Tensor<T> tensor)
        => _segmentParameters is not null && _segmentParameters.TryGetValue(tensor, out var whole) ? whole : tensor;

    /// <summary>
    /// Says which parameter each segment of a sharded step belongs to, so that per-parameter rates and decay exemptions
    /// reach it, until the returned scope is disposed.
    /// </summary>
    internal IDisposable UseSegmentParameters(Dictionary<Tensor<T>, Tensor<T>> segmentParameters)
    {
        _segmentParameters = segmentParameters;
        return new SegmentScope(this);
    }

    private sealed class SegmentScope(GradientBasedOptimizerBase<T, TInput, TOutput> optimizer) : IDisposable
    {
        public void Dispose() => optimizer._segmentParameters = null;
    }

    /// <summary>The weight decay of <paramref name="parameter"/>: 0 when the options exempt it.</summary>
    private protected double WeightDecayOf(Tensor<T> parameter, double weightDecay)
        => _decayExemptParameters is not null && _decayExemptParameters.Contains(parameter) ? 0.0 : weightDecay;

    /// <summary>The network whose parameters this optimizer steps, when it knows it.</summary>
    internal AiDotNet.NeuralNetworks.NeuralNetworkBase<T>? SteppedNetwork
        => _steppingNetwork is not null && _steppingNetwork.TryGetTarget(out var stepping)
            ? stepping
            : Model as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>;

    private bool _layerwiseDecayNoticeTraced;

    private string OptimizedModelName => Model?.GetType().Name.Split('`')[0] ?? "the model";

    /// <summary>
    /// The rate factor of each parameter in one of <paramref name="network"/>'s depth groups under the layer-wise decay, or
    /// null when none applies.
    /// </summary>
    /// <exception cref="InvalidOperationException">The user set a decay that cannot be applied to this model or optimizer. A
    /// decay the paper states is reported as a trace warning instead.</exception>
    internal Dictionary<Tensor<T>, double>? LayerwiseRateFactors(AiDotNet.NeuralNetworks.NeuralNetworkBase<T>? network)
    {
        double decay = GradientOptions.EffectiveLayerwiseLearningRateDecay;
        if (network is not null) network.LayerwiseDecayNotice = null;
        if (decay == 1.0) return null;

        string reason;
        if (!SupportsLearningRatePerParameter)
        {
            reason = $"{GetType().Name.Split('`')[0]} has no learning rate per parameter";
        }
        else if (network is null)
        {
            reason = $"{OptimizedModelName} does not train its parameters as separate layers";
        }
        else if (network.LearningRateDepthFactors(decay) is { } factors)
        {
            return factors;
        }
        else
        {
            reason = $"{network.GetType().Name.Split('`')[0]} does not say which parameters are at which depth (it does not "
                + "override GetLearningRateDepthGroups)";
        }

        if (GradientOptions.LayerwiseLearningRateDecay is not null)
            throw new InvalidOperationException(
                $"The layer-wise learning-rate decay of {decay:G6} cannot be applied: {reason}. Remove "
                + "LayerwiseLearningRateDecay from the optimizer's options, or set it to 1.");
        string notice = $"The paper's layer-wise learning-rate decay of {decay:G6} was not applied: {reason}.";
        if (network is not null) network.LayerwiseDecayNotice = notice;
        if (!_layerwiseDecayNoticeTraced)
        {
            _layerwiseDecayNoticeTraced = true;
            System.Diagnostics.Trace.TraceWarning(notice);
        }
        return null;
    }

    // The rate factors of the step's parameters, and (in _decayExemptParameters) those without weight decay. The rates are
    // keyed by whole parameters, the exemptions by the caller's tensors.
    private Dictionary<Tensor<T>, double>? ResolveParameterGroups(TapeStepContext<T> context)
    {
        _decayExemptParameters = null;
        bool exempts = ExcludesBiasAndNormFromWeightDecay;
        if (GradientOptions.EffectiveLayerwiseLearningRateDecay == 1.0 && !exempts && _segmentParameters is null) return null;

        // Joined parameters are one vector of a model without a parameter list, so neither depth nor rank is known.
        var network = StepsJoinedParameters ? null : SteppedNetwork;

        var rates = LayerwiseRateFactors(network);
        if (_segmentParameters is not null) network?.IncludeLayerLearningRateScales(ref rates);
        if (!exempts) return rates;
        if (StepsJoinedParameters)
        {
            if (GradientOptions.ExcludeBiasAndNormFromWeightDecay is not null)
                throw new InvalidOperationException(
                    $"ExcludeBiasAndNormFromWeightDecay cannot be applied: {OptimizedModelName} trains all its parameters as "
                    + "one vector, so its biases are not known. Remove it from the optimizer's options.");
            return rates;
        }

        var excluded = network?.DecayExcludedParameters(this);
        var exempt = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        foreach (var parameter in context.Parameters)
        {
            var whole = WholeParameterOf(parameter);
            if (whole.Rank <= 1 || excluded?.Contains(whole) == true) exempt.Add(parameter);
        }

        if (exempt.Count > 0) _decayExemptParameters = exempt;
        return rates;
    }

    // Re-keys the step's groups to the tensors it updates: a segment takes its parameter's rate, and a sparse leaf is
    // stepped through a view of its values.
    private void MapParameterGroups(
        IReadOnlyList<Tensor<T>> source, IReadOnlyList<Tensor<T>> stepped, ref Dictionary<Tensor<T>, double>? rates)
    {
        Dictionary<Tensor<T>, double>? mapped = null;
        for (int i = 0; i < source.Count; i++)
        {
            if (rates is not null && rates.TryGetValue(WholeParameterOf(source[i]), out double factor) && factor != 1.0)
                (mapped ??= new Dictionary<Tensor<T>, double>(TensorReferenceComparer<Tensor<T>>.Instance))[stepped[i]] = factor;
            if (_decayExemptParameters is not null && !ReferenceEquals(source[i], stepped[i]) && _decayExemptParameters.Contains(source[i]))
                _decayExemptParameters.Add(stepped[i]);
        }

        rates = mapped;
    }

    // Copies of the parameters that train at another rate than the optimizer's, before the step changes them.
    private List<(Tensor<T> Parameter, Tensor<T> Before, double Factor)>? SnapshotScaledParameters(
        TapeStepContext<T> context, Dictionary<Tensor<T>, double>? rates)
    {
        if (rates is null) return null;
        var copies = new List<(Tensor<T> Parameter, Tensor<T> Before, double Factor)>(rates.Count);
        foreach (var entry in rates)
        {
            var parameter = entry.Key;
            if (parameter.Length == 0) continue;
            bool changes = (context.Gradients.TryGetValue(parameter, out var gradient) && gradient is not null)
                || SparseEmbeddingOptimizerHelpers.HasSparseEmbeddingGrad(parameter);
            if (changes) copies.Add((parameter, Engine.TensorMultiplyScalar(parameter, NumOps.One), entry.Value));
        }

        return copies;
    }

    // before + factor * (after - before): the update is proportional to the rate, so this is the step at the
    // parameter's own rate (see CaptureLearningRateGroups).
    [AiDotNet.Attributes.ScalarKernel("Convert one learning rate factor per parameter tensor. The engine handles all element-wise operations.")]
    private void RescaleParameterChanges(List<(Tensor<T> Parameter, Tensor<T> Before, double Factor)>? scaled)
    {
        if (scaled is null) return;
        foreach (var (parameter, before, factor) in scaled)
            RescaleParameterChange(parameter, before, factor);
    }

    private void RescaleParameterChange(Tensor<T> parameter, Tensor<T> before, double factor)
    {
        var change = Engine.TensorSubtract(parameter, before);
        Engine.TensorCopy(Engine.TensorAdd(before, Engine.TensorMultiplyScalar(change, NumOps.FromDouble(factor))), parameter);
    }

    #region Variance reduction (SVRG; Johnson & Zhang, 2013)

    // The optimizer owns the anchor parameters, the full-training-set gradient at them and whether the current epoch is
    // active; the network computes the gradients (the full gradient at a refresh, each step's anchor gradient) because
    // only it can run the forward pass at the anchor weights (NeuralNetworkBase.BeginVarianceReductionRefresh and
    // ApplyVarianceReductionStepCorrection). Training loops announce epochs through BeginVarianceReductionEpoch. The
    // correction g + g_full - g_anchor is applied to the step's gradient dictionary before any clipping, which records
    // the dictionary as corrected; Step refuses an active step whose gradients carry no correction, so a training path
    // that cannot compute the anchor gradient fails loudly instead of silently training without it.
    // Anchor parameter values, keyed by the live parameter tensor.
    private Dictionary<Tensor<T>, Tensor<T>>? _varianceReductionAnchor;

    // Full-training-set mean gradient at the anchor, keyed by the live parameter tensor.
    private Dictionary<Tensor<T>, Tensor<T>>? _varianceReductionFullGradient;

    // The gradient dictionary the correction was last applied to, until the step that consumes it.
    private Dictionary<Tensor<T>, Tensor<T>>? _varianceReductionCorrected;

    // Whether a training loop has announced an epoch (the correction cannot engage without one).
    private bool _varianceReductionEpochAnnounced;

    // The last epoch announced.
    private int _varianceReductionLastEpoch = -1;

    /// <summary>Whether <see cref="GradientBasedOptimizerOptions{T, TInput, TOutput}.VarianceReduction"/> is set.</summary>
    internal bool VarianceReductionConfigured => GradientOptions.VarianceReduction is not null;

    /// <summary>Whether the current epoch applies the correction (the epoch is at or past the start epoch).</summary>
    internal bool VarianceReductionActive { get; private set; }

    /// <summary>Whether an anchor and its full gradient are in place.</summary>
    internal bool HasVarianceReductionAnchor => _varianceReductionAnchor is not null && _varianceReductionFullGradient is not null;

    /// <summary>
    /// Announces the start of training epoch <paramref name="epoch"/> (zero-based) and returns whether the caller must
    /// refresh the anchor before the epoch's first step.
    /// </summary>
    /// <remarks>
    /// The first active epoch hands a live compiled plan's optimizer state (moments, step count) to the eager step: an
    /// active step needs the anchor gradient of its batch, which only the eager tape computes, and dropping the plan's
    /// state would restart the optimizer.
    /// </remarks>
    internal bool BeginVarianceReductionEpoch(int epoch)
    {
        var settings = GradientOptions.VarianceReduction;
        if (settings is null)
        {
            VarianceReductionActive = false;
            return false;
        }

        settings.Validate();
        // An epoch at or before the last one announced starts a new run: its anchor and activity are not this run's.
        if (_varianceReductionEpochAnnounced && epoch <= _varianceReductionLastEpoch) ResetVarianceReduction();
        _varianceReductionEpochAnnounced = true;
        _varianceReductionLastEpoch = epoch;
        bool active = epoch >= settings.StartEpoch;
        bool wasActive = VarianceReductionActive;
        VarianceReductionActive = active;
        if (!active) return false;
        if (!wasActive) CarryLiveFusedStateToNextPlan();
        return !HasVarianceReductionAnchor || (epoch - settings.StartEpoch) % settings.RefreshEveryEpochs == 0;
    }

    /// <summary>Installs a new anchor and the full-training-set mean gradient at it.</summary>
    /// <param name="parameters">The live parameter tensors.</param>
    /// <param name="anchorWeights">Independent copies of <paramref name="parameters"/>' values, in the same order.</param>
    /// <param name="fullGradient">The mean gradient at the anchor, in the same order (zeros for a parameter with none).</param>
    internal void SetVarianceReductionAnchor(
        IReadOnlyList<Tensor<T>> parameters,
        IReadOnlyList<Tensor<T>> anchorWeights,
        IReadOnlyList<Tensor<T>> fullGradient)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (anchorWeights is null) throw new ArgumentNullException(nameof(anchorWeights));
        if (fullGradient is null) throw new ArgumentNullException(nameof(fullGradient));
        if (anchorWeights.Count != parameters.Count || fullGradient.Count != parameters.Count)
            throw new ArgumentException("The anchor, its full gradient and the parameters must have the same count.");

        var anchor = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
        var full = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
        for (int i = 0; i < parameters.Count; i++)
        {
            if (anchorWeights[i].Length != parameters[i].Length || fullGradient[i].Length != parameters[i].Length)
                throw new ArgumentException($"Anchor entry {i} does not match its parameter's length.");
            anchor[parameters[i]] = anchorWeights[i];
            full[parameters[i]] = fullGradient[i];
        }

        _varianceReductionAnchor = anchor;
        _varianceReductionFullGradient = full;
        _varianceReductionCorrected = null;
    }

    /// <summary>The anchor values of <paramref name="parameters"/>, in their order.</summary>
    /// <exception cref="InvalidOperationException">No anchor is in place, or a parameter is not part of it (the
    /// model's parameter set changed after the refresh).</exception>
    internal Tensor<T>[] VarianceReductionAnchorWeights(IReadOnlyList<Tensor<T>> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        var anchor = _varianceReductionAnchor ?? throw new InvalidOperationException(
            "Variance reduction is active but no anchor has been computed; the training loop must refresh it at the "
            + "start of the first active epoch.");
        var weights = new Tensor<T>[parameters.Count];
        for (int i = 0; i < parameters.Count; i++)
        {
            if (!anchor.TryGetValue(parameters[i], out var w))
                throw new InvalidOperationException(
                    $"Parameter {i} of the training step is not part of the variance-reduction anchor; the model's "
                    + "parameter set changed after the anchor was taken.");
            weights[i] = w;
        }

        return weights;
    }

    /// <summary>
    /// Replaces each gradient <c>g</c> in <paramref name="gradients"/> by <c>g + g_full - g_anchor</c> and marks the
    /// dictionary as corrected for the next <see cref="Step(TapeStepContext{T})"/>.
    /// </summary>
    /// <param name="gradients">The step's mini-batch gradients, keyed by parameter; rewritten in place (new tensors, the
    /// originals are not mutated).</param>
    /// <param name="anchorGradients">The gradients of the same batch's loss at the anchor parameters; a parameter missing
    /// here had no gradient at the anchor and contributes zero.</param>
    internal void ApplyVarianceReductionCorrection(
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        IReadOnlyDictionary<Tensor<T>, Tensor<T>> anchorGradients)
    {
        if (gradients is null) throw new ArgumentNullException(nameof(gradients));
        if (anchorGradients is null) throw new ArgumentNullException(nameof(anchorGradients));
        var full = _varianceReductionFullGradient ?? throw new InvalidOperationException(
            "Variance reduction has no full gradient; the training loop must refresh the anchor first.");

        using var noGrad = new NoGradScope<T>();
        var keys = new List<Tensor<T>>(gradients.Keys);
        foreach (var parameter in keys)
        {
            var g = gradients[parameter];
            if (g is null) continue;
            if (!full.TryGetValue(parameter, out var gFull))
                throw new InvalidOperationException(
                    "A gradient of the training step belongs to a parameter that is not part of the variance-reduction "
                    + "anchor; the model's parameter set changed after the anchor was taken.");
            var drift = anchorGradients.TryGetValue(parameter, out var gAnchor) && gAnchor is not null
                ? Engine.TensorSubtract(gFull, ShapedLike(gAnchor, gFull))
                : gFull;
            gradients[parameter] = Engine.TensorAdd(g, ShapedLike(drift, g));
        }

        _varianceReductionCorrected = gradients;
    }

    /// <summary>Drops the anchor, its full gradient and the epoch state (a fresh run starts without them).</summary>
    internal void ResetVarianceReduction()
    {
        _varianceReductionAnchor = null;
        _varianceReductionFullGradient = null;
        _varianceReductionCorrected = null;
        _varianceReductionEpochAnnounced = false;
        VarianceReductionActive = false;
    }

    /// <summary>
    /// Called at the top of <see cref="Step(TapeStepContext{T})"/>: an active step must carry the correction, applied
    /// to exactly this gradient dictionary before any clipping.
    /// </summary>
    private void ConsumeVarianceReductionCorrection(Dictionary<Tensor<T>, Tensor<T>> gradients)
    {
        if (GradientOptions.VarianceReduction is null) return;
        RequireVarianceReductionEpochAnnounced();
        if (!VarianceReductionActive) return;
        if (ReferenceEquals(_varianceReductionCorrected, gradients))
        {
            _varianceReductionCorrected = null;
            return;
        }

        _varianceReductionCorrected = null;
        throw new NotSupportedException(
            $"Variance reduction is active, but this {GetType().Name} step's gradients carry no correction: the training "
            + "path that produced them cannot compute the anchor gradient (supported: the network's eager tape step, "
            + "without gradient accumulation, data parallelism, the flat in-memory optimizer path, or a non-backprop "
            + "credit rule).");
    }

    /// <summary>
    /// Throws when variance reduction is configured but no training loop has announced an epoch, so a step that cannot
    /// apply it (any training outside the builder's loops, including a compiled step that never reaches
    /// <see cref="Step(TapeStepContext{T})"/>) fails instead of silently training without it.
    /// </summary>
    internal void RequireVarianceReductionEpochAnnounced()
    {
        if (GradientOptions.VarianceReduction is null) return;
        if (!_varianceReductionEpochAnnounced)
            throw new NotSupportedException(
                $"{GetType().Name} has VarianceReduction configured, but no training loop announced epochs to it. "
                + "Variance reduction runs through AiModelBuilder training (a streaming data loader, or in-memory tensor "
                + "data with an optimizer that trains through the network's own step).");
    }

    /// <summary>
    /// The in-memory epoch hook (every batched <c>Optimize</c> loop builds its epoch's batcher through
    /// <c>CreateBatcher</c>): announces the epoch and, at a refresh epoch, computes the full gradient with one unshuffled
    /// pass over the training data at the configured batch size.
    /// </summary>
    private void AnnounceVarianceReductionEpoch(OptimizationInputData<T, TInput, TOutput> inputData, int batchSize, int epoch)
    {
        if (GradientOptions.VarianceReduction is null) return;
        if (!BeginVarianceReductionEpoch(epoch)) return;
        if (Model is not NeuralNetworks.NeuralNetworkBase<T> network
            || (object)this is not GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> tensorOptimizer)
            throw new NotSupportedException(
                "Variance reduction needs a neural network (NeuralNetworkBase) trained on Tensor inputs and targets.");

        var batcher = new OptimizationDataBatcher<T, TInput, TOutput>(
            inputData, batchSize, shuffle: false, dropLast: false, seed: null, sampler: null, epoch: 0);
        using var refresh = network.BeginVarianceReductionRefresh(tensorOptimizer);
        foreach (var (xBatch, yBatch, indices) in batcher.GetBatches())
        {
            if (xBatch is not Tensor<T> input || yBatch is not Tensor<T> target)
                throw new NotSupportedException("Variance reduction needs Tensor inputs and targets.");
            refresh.Accumulate(input, target, indices.Length);
        }

        refresh.Complete();
    }

    private Tensor<T> ShapedLike(Tensor<T> source, Tensor<T> like)
        => source.Rank == like.Rank && source._shape.AsSpan().SequenceEqual(like._shape)
            ? source
            : Engine.Reshape(source, like._shape);

    #endregion

    private LayerStatisticsCapture<T>? _layerStatistics;
    private readonly HashSet<Tensor<T>> _layerStatisticsCandidates = new(TensorReferenceComparer<Tensor<T>>.Instance);
    // Weights another optimizer's capture held when this one tried to watch them: warned about once, and retried on every
    // step so the weight is watched as soon as the other capture releases it.
    private readonly HashSet<Tensor<T>> _layerStatisticsConflicts = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <summary>
    /// Advances whenever the layer-statistics capture is discarded (a reset, or restored options with different capture
    /// settings). A compiled plan built while the previous capture watched its weights is stale after that.
    /// </summary>
    internal long LayerStatisticsGeneration { get; private set; }

    /// <summary>
    /// Whether this optimizer reads per-layer statistics (sampled layer inputs, pre-activations and pre-activation
    /// gradients of every linear map) from <see cref="TapeStepContext{T}.LayerStatistics"/>. Off by default: when false
    /// nothing is captured and backward pays a single counter check per linear op.
    /// </summary>
    /// <remarks>
    /// The capture is attached in <see cref="Step(TapeStepContext{T})"/>, the one entry point of the in-memory, streaming,
    /// accumulation and distributed training loops, so every loop delivers statistics without wiring of its own. The
    /// statistics describe the backward that produced the step's gradients; the first step, which runs before any weight
    /// is watched, has none.
    /// </remarks>
    protected virtual bool RequiresLayerStatistics => false;

    /// <summary>
    /// Whether this optimizer's update reads per-layer statistics of the local backward. Such an update is not determined
    /// by the reduced gradient alone, so data-parallel training (each rank capturing its own shard's statistics) would
    /// let the replicas drift apart; the training loops refuse that combination.
    /// </summary>
    internal bool UsesLayerStatistics => RequiresLayerStatistics;

    /// <summary>Creates the capture used when <see cref="RequiresLayerStatistics"/> is true (called once).</summary>
    protected virtual LayerStatisticsCapture<T> CreateLayerStatisticsCapture() => new(0.125, 1, 12345);

    /// <summary>
    /// Called after each step once the capture for the next step is open: request per-step extras here, such as
    /// <see cref="LayerStatisticsCapture{T}.RequestOutputGram"/>.
    /// </summary>
    /// <param name="capture">The capture that will record the next step.</param>
    protected virtual void OnLayerStatisticsStepBegin(LayerStatisticsCapture<T> capture)
    {
    }

    private void AttachLayerStatistics(TapeStepContext<T> context)
    {
        var capture = _layerStatistics ??= CreateLayerStatisticsCapture();
        WatchLayerStatisticsCandidates(capture, context.Parameters);
        context.LayerStatistics ??= capture;
    }

    /// <summary>Whether this optimizer needs layer statistics for the matrix parameter <paramref name="weight"/>. A weight it
    /// declines is never captured (no capture cost) and takes the optimizer's fallback step.</summary>
    private protected virtual bool WantsLayerStatistics(Tensor<T> weight) => true;

    private void WatchLayerStatisticsCandidates(LayerStatisticsCapture<T> capture, IReadOnlyList<Tensor<T>> parameters)
    {
        foreach (var p in parameters)
        {
            // Matrix parameters are the candidate linear-map weights; one no linear op consumes is simply never captured.
            if (p.Rank != 2 || !WantsLayerStatistics(p) || _layerStatisticsCandidates.Contains(p)) continue;
            // Another optimizer's capture can own the weight (two optimizers over shared weights): that one keeps it,
            // and this optimizer steps the weight without statistics until it is released. Only a successful watch is
            // remembered, so the watch is retried on later steps.
            if (capture.TryWatch(p))
            {
                _layerStatisticsCandidates.Add(p);
                _layerStatisticsConflicts.Remove(p);
            }
            else if (_layerStatisticsConflicts.Add(p))
                System.Diagnostics.Trace.TraceWarning(
                    $"{GetType().Name}: a [{p.Shape[0]}, {p.Shape[1]}] weight is already watched by another optimizer's " +
                    "layer-statistics capture, so this optimizer takes its fallback step for it.");
        }
    }

    /// <summary>
    /// Watches <paramref name="parameters"/> before a compiled training plan is built over them. A plan compiled while a
    /// capture watches its weights keeps the backward functions that feed the capture; one compiled without it bypasses
    /// them for its whole life. Opens the first step's capture when it creates it. No-op unless
    /// <see cref="RequiresLayerStatistics"/>.
    /// </summary>
    internal void PrepareLayerStatistics(IReadOnlyList<Tensor<T>> parameters)
    {
        if (!RequiresLayerStatistics) return;
        bool created = _layerStatistics is null;
        var capture = _layerStatistics ??= CreateLayerStatisticsCapture();
        WatchLayerStatisticsCandidates(capture, parameters);
        if (created)
        {
            capture.BeginStep();
            OnLayerStatisticsStepBegin(capture);
        }
    }

    /// <summary>Stops capturing layer statistics and forgets the watched weights.</summary>
    protected void ResetLayerStatistics()
    {
        _layerStatistics?.Dispose();
        _layerStatistics = null;
        _layerStatisticsCandidates.Clear();
        _layerStatisticsConflicts.Clear();
        LayerStatisticsGeneration++;
    }

    /// <summary>Whether this optimizer explicitly reports every accepted or rejected native update for output handoffs.</summary>
    protected virtual bool ReportsRetainedOutputUpdateOutcome => false;
    internal virtual bool HasRetainedOutputOutcomeReporting => ReportsRetainedOutputUpdateOutcome;

    /// <summary>Reports successful completion of a native update to an active retained-output handoff.</summary>
    protected void ReportRetainedOutputUpdateAccepted()
        => AiDotNet.Tensors.Engines.Autodiff.RetainedOutputCapture<T>.MarkUpdateAccepted();

    /// <summary>Reports that a native guard rejected the current update without changing parameters.</summary>
    protected void ReportRetainedOutputUpdateRejected()
        => AiDotNet.Tensors.Engines.Autodiff.RetainedOutputCapture<T>.MarkUpdateRejected();

    /// <summary>
    /// Snapshots the parameters whose layer declares its own learning rate (a scale or a cap), before the step.
    /// </summary>
    /// <remarks>
    /// Per-parameter-group learning rates without touching every optimizer: a first-order update is linear
    /// in the learning rate - SGD, momentum, Adam, AdamW (decoupled decay included, as PyTorch scales it by the
    /// group's lr) and LAMB all multiply their step by it - so running the step at the base rate and rescaling
    /// the resulting change by <c>groupRate / baseRate</c> is the step each group would have taken at its own
    /// rate. Optimizer state (moments, trust ratios) is rate-independent and is left untouched. Only tensors of
    /// layers that declare a policy are snapshotted, so a model without one pays nothing.
    /// </remarks>
    private WeakReference<AiDotNet.NeuralNetworks.NeuralNetworkBase<T>>? _lrGroupCheckedNetwork;
    private int _lrGroupStructureVersion = -1;
    private int _lrGroupSurfaceEpoch = -1;
    private long _lrGroupPolicyEpoch = -1;
    private bool _lrGroupHasAnyPolicy;

    private WeakReference<AiDotNet.NeuralNetworks.NeuralNetworkBase<T>>? _steppingNetwork;

    /// <summary>
    /// Records the network about to be stepped. A network that trains with an optimizer it was handed directly
    /// (constructed with no model) calls this, so its layers' learning-rate policies are found; otherwise they are
    /// looked up on <see cref="OptimizerBase{T, TInput, TOutput}.Model"/>.
    /// </summary>
    internal void NoteSteppingNetwork(AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network)
    {
        if (_steppingNetwork is not null && _steppingNetwork.TryGetTarget(out var current) && ReferenceEquals(current, network))
            return;
        _steppingNetwork = new WeakReference<AiDotNet.NeuralNetworks.NeuralNetworkBase<T>>(network);
    }

    private List<(LayerBase<T> Layer, Vector<T> Before, double Factor, IReadOnlyList<(int Offset, int Length, double Factor)>? Segments)>? CaptureLearningRateGroups(TapeStepContext<T> context)
    {
        AiDotNet.NeuralNetworks.NeuralNetworkBase<T>? network = null;
        if (_steppingNetwork is not null && _steppingNetwork.TryGetTarget(out var stepping)) network = stepping;
        network ??= Model as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>;
        if (network is null) return null;

        long policyEpoch = LayerBase<T>.LearningRatePolicyEpoch;
        if (policyEpoch == 0)
        {
            return null;
        }

        int structureVersion = network.LayerStructureVersion;
        int surfaceEpoch = LayerBase<T>.ParameterSurfaceEpoch;
        if (!_lrGroupHasAnyPolicy
            && _lrGroupStructureVersion == structureVersion
            && _lrGroupSurfaceEpoch == surfaceEpoch
            && _lrGroupPolicyEpoch == policyEpoch
            && _lrGroupCheckedNetwork is not null
            && _lrGroupCheckedNetwork.TryGetTarget(out var cachedNet)
            && ReferenceEquals(cachedNet, network))
        {
            return null;
        }

        double baseRate = GetCurrentLearningRate();
        List<(LayerBase<T>, Vector<T>, double, IReadOnlyList<(int Offset, int Length, double Factor)>?)>? groups = null;
        bool foundAnyDeclaringLayer = false;
        // Each entry carries the factor already applied by its nearest declaring ancestor, so a nested
        // declaration is applied relative to it and the nearest declaration wins.
        var pending = new Stack<(ILayer<T> Layer, double Inherited)>();
        for (int i = network.Layers.Count - 1; i >= 0; i--) pending.Push((network.Layers[i], 1.0));
        var seen = new HashSet<ILayer<T>>(ReferenceEqualityComparer<ILayer<T>>.Instance);
        while (pending.Count > 0)
        {
            var (layer, inherited) = pending.Pop();
            if (!seen.Add(layer) || layer is not LayerBase<T> owner) continue;

            double effective = inherited;
            var segments = owner.OwnParameterLearningRateSegments;
            var segmentCaps = owner.OwnParameterMaxLearningRates;
            bool hasSegments = segments is { Count: > 0 } || segmentCaps is { Count: > 0 };
            if (owner.LearningRateScale != 1.0 || owner.MaxLearningRate.HasValue || hasSegments)
            {
                foundAnyDeclaringLayer = true;
                if (owner.LearningRateScale != 1.0 || owner.MaxLearningRate.HasValue)
                {
                    effective = owner.LearningRateScale;
                    if (owner.MaxLearningRate is { } cap && baseRate > 0)
                        effective = Math.Min(effective, cap / baseRate);
                }

                double relative = effective / inherited;
                if ((relative != 1.0 || hasSegments) && owner.ParameterCount > 0)
                {
                    // Through the layer's own parameter surface rather than tensor identity: the trainer may
                    // hand the optimizer views over a flat parameter buffer, which are different objects from
                    // the layer's tensors but the same storage. GetParameters/SetParameters read and write
                    // that live storage whichever way it is represented.
                    groups ??= new List<(LayerBase<T>, Vector<T>, double, IReadOnlyList<(int Offset, int Length, double Factor)>?)>();
                    groups.Add((owner, owner.GetParameters(), relative,
                        hasSegments ? CapSegments(WithSegmentCaps(segments, segmentCaps, effective, baseRate), effective, owner.MaxLearningRate, baseRate) : null));
                }
            }

            var subLayers = owner.GetSubLayers();
            if (subLayers is not null)
                for (int i = subLayers.Count - 1; i >= 0; i--) pending.Push((subLayers[i], effective));
        }

        _lrGroupCheckedNetwork = new WeakReference<AiDotNet.NeuralNetworks.NeuralNetworkBase<T>>(network);
        _lrGroupStructureVersion = structureVersion;
        _lrGroupSurfaceEpoch = surfaceEpoch;
        _lrGroupPolicyEpoch = policyEpoch;
        _lrGroupHasAnyPolicy = foundAnyDeclaringLayer;
        return groups;
    }

    /// <summary>
    /// Appends a segment for each of the layer's <see cref="LayerBase{T}.OwnParameterMaxLearningRates"/> caps whose
    /// factor keeps that slice's final rate (<c>baseRate * effective * factor</c>) at or below its cap.
    /// </summary>
    private static IReadOnlyList<(int Offset, int Length, double Factor)> WithSegmentCaps(
        IReadOnlyList<(int Offset, int Length, double Factor)>? segments,
        IReadOnlyList<(int Offset, int Length, double MaxLearningRate)>? caps, double effective, double baseRate)
    {
        var combined = new List<(int Offset, int Length, double Factor)>();
        if (segments is not null) combined.AddRange(segments);
        if (caps is null || baseRate <= 0 || effective <= 0) return combined;
        foreach (var (offset, length, cap) in caps)
            combined.Add((offset, length, Math.Min(1.0, cap / (baseRate * effective))));
        return combined;
    }

    /// <summary>
    /// Applies the layer's <see cref="LayerBase{T}.MaxLearningRate"/> to each segment's final rate
    /// (<c>baseRate * effective * segmentFactor</c>), so a segment multiplier (LoRA+'s B factor) cannot lift a
    /// parameter past the cap that covers every trainable parameter of the layer. Uncapped segments keep their ratio.
    /// </summary>
    private static IReadOnlyList<(int Offset, int Length, double Factor)> CapSegments(
        IReadOnlyList<(int Offset, int Length, double Factor)> segments, double effective, double? maxLearningRate, double baseRate)
    {
        if (maxLearningRate is not { } cap || baseRate <= 0 || effective <= 0) return segments;
        double capFactor = cap / baseRate;
        var capped = new (int Offset, int Length, double Factor)[segments.Count];
        for (int i = 0; i < capped.Length; i++)
        {
            var (offset, length, factor) = segments[i];
            capped[i] = (offset, length, Math.Min(effective * factor, capFactor) / effective);
        }

        return capped;
    }

    /// <summary>The learning-rate groups of the step in progress; null outside a step or when no layer declares a policy.</summary>
    private List<(LayerBase<T> Layer, Vector<T> Before, double Factor, IReadOnlyList<(int Offset, int Length, double Factor)>? Segments)>? _stepLearningRateGroups;

    // The running step's rate factors by parameter (layer-wise decay), or null.
    private Dictionary<Tensor<T>, double>? _stepParameterRates;

    /// <summary>
    /// The factor the step's layer learning-rate policies will apply to <paramref name="parameter"/>'s change after
    /// <see cref="StepCore"/> returns: the product of the relative factors of every group whose layer (or a sub-layer of
    /// it) owns the tensor, and of its layer-wise decay. 1 outside a step or when no policy covers it.
    /// </summary>
    /// <remarks>
    /// An optimizer that bounds the size of the change it writes (a trust region) divides its bound by this factor, so
    /// the bound holds for the change the step finally applies.
    /// </remarks>
    /// <exception cref="NotSupportedException">A layer owning the tensor declares per-segment learning-rate factors,
    /// which vary within one parameter vector.</exception>
    private protected double LayerLearningRateFactor(Tensor<T> parameter)
    {
        double factor = _stepParameterRates is not null && _stepParameterRates.TryGetValue(parameter, out double own) ? own : 1.0;
        var groups = _stepLearningRateGroups;
        if (groups is null) return factor;
        foreach (var (layer, _, groupFactor, segments) in groups)
        {
            if (!LayerOwnsTensor(layer, parameter)) continue;
            if (segments is not null)
                throw new NotSupportedException(
                    $"Layer {layer.GetType().Name} declares per-segment learning-rate factors; {GetType().Name} bounds each " +
                    "weight's change as a whole and needs a single learning-rate factor per weight.");
            factor *= groupFactor;
        }
        return factor;
    }

    private static bool LayerOwnsTensor(LayerBase<T> root, Tensor<T> parameter)
    {
        var pending = new Stack<ILayer<T>>();
        var seen = new HashSet<ILayer<T>>(ReferenceEqualityComparer<ILayer<T>>.Instance);
        pending.Push(root);
        while (pending.Count > 0)
        {
            var layer = pending.Pop();
            if (!seen.Add(layer) || layer is not LayerBase<T> owner) continue;
            foreach (var t in owner.GetTrainableParameters())
                if (ReferenceEquals(t, parameter)) return true;
            foreach (var sub in owner.GetSubLayers()) pending.Push(sub);
        }
        return false;
    }

    /// <summary>Rescales each group's change from the base-rate step to its own rate, outermost first.</summary>
    private void ApplyLearningRateGroups(List<(LayerBase<T> Layer, Vector<T> Before, double Factor, IReadOnlyList<(int Offset, int Length, double Factor)>? Segments)>? groups)
    {
        if (groups is null) return;
        foreach (var (layer, before, factor, segments) in groups)
        {
            var after = layer.GetParameters();
            layer.SetParameters(segments is null
                ? RescaleChange(before, after, factor)
                : RescaleChange(before, after, factor, segments));
        }
    }

    /// <summary>
    /// Returns before + f * (after - before) with f = factor, multiplied by each segment's own factor inside it.
    /// </summary>
    private Vector<T> RescaleChange(Vector<T> before, Vector<T> after, double factor,
        IReadOnlyList<(int Offset, int Length, double Factor)> segments)
    {
        var factors = new double[after.Length];
        for (int i = 0; i < factors.Length; i++)
            factors[i] = factor;
        foreach (var (offset, length, segmentFactor) in segments)
        {
            int end = Math.Min(factors.Length, offset + length);
            for (int i = Math.Max(0, offset); i < end; i++)
                factors[i] = factor * segmentFactor;
        }

        var factorTensor = new Tensor<double>(new[] { factors.Length }, new Vector<double>(factors)).Cast<T>();
        var change = Engine.TensorSubtract(after.AsTensor(), before.AsTensor());
        return Engine.TensorAdd(before.AsTensor(), Engine.TensorMultiply(change, factorTensor)).ToVector();
    }

    /// <summary>Returns before + factor * (after - before).</summary>
    private Vector<T> RescaleChange(Vector<T> before, Vector<T> after, double factor)
    {
        var scale = NumOps.FromDouble(factor);
        return (Vector<T>)Engine.Add(before, Engine.Multiply(Engine.Subtract(after, before), scale));
    }
    /// <summary>The no-grad scope of the step in progress; released while the step re-evaluates.</summary>
    private NoGradScope<T>? _stepNoGrad;

    /// <summary>
    /// Re-evaluates the loss, and its gradient, at the parameters the step has just written, with gradient
    /// recording on.
    /// </summary>
    /// <param name="context">The step's context.</param>
    /// <returns>The loss at the current parameters.</returns>
    /// <remarks>
    /// The step runs under no-grad, but a line search or a trust-region ratio test scores its trial point by
    /// re-running the forward pass on a fresh tape, and that tape must record: with the step's scope still
    /// open it recorded nothing and the re-evaluation threw. The scope is released for the re-evaluation and
    /// restored after it. A caller's own no-grad scope still applies.
    /// </remarks>
    protected T ReevaluateWithGradients(TapeStepContext<T> context)
    {
        var scope = _stepNoGrad;
        if (scope is null)
        {
            return context.Reevaluate();
        }

        scope.Dispose();
        _stepNoGrad = null;
        try
        {
            return context.Reevaluate();
        }
        finally
        {
            _stepNoGrad = new NoGradScope<T>();
        }
    }

    /// <summary>Applies one update from the tape gradients in <paramref name="context"/>.</summary>
    /// <param name="context">The step's parameters, their gradients and its loss.</param>
    /// <remarks>Runs with gradient recording suppressed; see <see cref="Step(TapeStepContext{T})"/>.</remarks>
    protected abstract void StepCore(TapeStepContext<T> context);

    /// <inheritdoc />
    private protected override void SerializeExtensionData(BinaryWriter writer)
    {
        writer.Write(TapeStateExtensionMarkerV3);

        var tapeStepFields = EnumerateOptimizerFields()
            .Where(field => field.Name == "_tapeStep" && field.FieldType == typeof(int))
            .ToList();

        // Guard against field shadowing: if a derived optimizer also declared `_tapeStep`, the hierarchy
        // walk yields multiple same-named fields. DeserializeExtensionData resolves by name only, so it
        // would repeatedly bind the first match and silently restore the WRONG step counter. No optimizer
        // shadows it today (all derive directly from this base); fail fast with a clear message if one
        // ever does, rather than corrupt the restored state. This keeps the on-wire count <= 1, which in
        // turn makes the name-only resolve on the deserialize side unambiguous.
        if (tapeStepFields.Count > 1)
        {
            throw new InvalidOperationException(
                $"{GetType().Name} declares multiple '_tapeStep' fields across its type hierarchy " +
                $"({string.Join(", ", tapeStepFields.Select(f => f.DeclaringType?.Name))}). Tape-state " +
                $"serialization requires a single '_tapeStep'; rename the shadowing field.");
        }

        writer.Write(tapeStepFields.Count);
        foreach (var field in tapeStepFields)
        {
            writer.Write(field.Name);
            writer.Write((int)(field.GetValue(this) ?? 0));
        }
        WriteStepCounts(writer);

        // The moment tensors, at T's native width, as one length-prefixed table. Written to a chunked buffer first: for a
        // few hundred million parameters the table passes what one array (and so the MemoryStream behind this writer)
        // can hold, and then it goes beside the payload instead of inside it.
        int elementWidth = TapeTensorElementWidth;
        writer.Write(elementWidth);
        var tensorStateFields = EnumerateTapeTensorStateFields().ToList();
        var tensorTable = FusedPlanStateBuffer.Capture(stream =>
        {
            using var tableWriter = new BinaryWriter(stream, new UTF8Encoding(false, true), leaveOpen: true);
            tableWriter.Write(tensorStateFields.Count);
            foreach (var field in tensorStateFields)
            {
                // A restored velocity no step has converted yet is saved again as it was read.
                tableWriter.Write(_pendingVelocityIsRateScaled
                    && RateScaledVelocityOfEarlierVersions is { } names && names.Field == field.Name
                        ? names.SavedAs
                        : field.Name);
                WriteTapeTensorStateDictionary(tableWriter, field, elementWidth);
            }
            tableWriter.Flush();
            return true;
        }) ?? throw new InvalidOperationException("The tape-state table capture produced no buffer.");
        if (OutOfBandFusedPlanState.TryDivert(tensorTable, out int tensorTableBlock))
        {
            writer.Write(OutOfBandIndexedBlockLength);
            writer.Write(tensorTableBlock);
        }
        else
        {
            if (tensorTable.Length > MaxInlineTapeStateBytes)
            {
                throw new InvalidOperationException(
                    $"The moment state of {GetType().Name} is {tensorTable.Length:N0} bytes, more than one serialized " +
                    "optimizer payload can hold. Save it through a CheckpointManager, which stores state this large in " +
                    "its own file.");
            }
            writer.Write((int)tensorTable.Length);
            writer.Flush();
            tensorTable.CopyTo(writer.BaseStream);
        }
        writer.Write(SchedulerStateExtensionMarker);
        writer.Write(_learningRateScheduler is not null);
        if (_learningRateScheduler is not null)
        {
            writer.Write(_learningRateScheduler.GetType().AssemblyQualifiedName ?? string.Empty);
            writer.Write(JsonConvert.SerializeObject(
                LearningRateSchedulerCheckpointFactory.CaptureState(_learningRateScheduler)));
        }
        writer.Write((int)_schedulerStepMode);

        // The fused plan's own state (moments, step counter, schedule position). A checkpoint restored but not yet
        // installed is carried forward unchanged, so saving again before the first resumed step loses nothing.
        FusedPlanStateBuffer? liveFusedState = _fusedStateLink?.Export();
        if (_fusedStateLink is not null && liveFusedState is null)
        {
            // The linked plan is no longer live (invalidated, or dropped after a fused-path failure, from which the
            // eager path took over with its own state). Detach it so this optimizer no longer claims a live plan.
            _fusedStateLink = null;
        }

        FusedPlanStateBuffer? fusedState = liveFusedState ?? _pendingFusedPlanState;
        writer.Write(FusedPlanStateExtensionMarker);
        writer.Write(fusedState is not null);
        if (fusedState is not null)
        {
            if (OutOfBandFusedPlanState.TryDivert(fusedState, out int fusedBlock))
            {
                // Too large for this byte[] payload: the checkpoint carries it beside the payload. Block 0 keeps the
                // marker earlier versions wrote; a later block (the tape table went first) names its index.
                if (fusedBlock == 0)
                {
                    writer.Write(OutOfBandFusedPlanStateLength);
                }
                else
                {
                    writer.Write(OutOfBandIndexedBlockLength);
                    writer.Write(fusedBlock);
                }
            }
            else
            {
                if (fusedState.Length > MaxInlineFusedPlanStateBytes)
                {
                    throw new InvalidOperationException(
                        $"The fused-plan optimizer state of {GetType().Name} is {fusedState.Length:N0} bytes, more than " +
                        "one serialized optimizer payload can hold. Save it through a CheckpointManager, which stores a " +
                        "state this large in its own file.");
                }
                writer.Write((int)fusedState.Length);
                writer.Flush();
                fusedState.CopyTo(writer.BaseStream);
            }
        }

        // The batch and epoch counters (CurrentStep / CurrentEpoch). Without them a restored optimizer reported step 0
        // while its scheduler, moments and the data cursor were at the checkpoint's step.
        writer.Write(CounterStateExtensionMarker);
        writer.Write(_currentStep);
        writer.Write(_currentEpoch);

        // Whether the schedule is a paper recipe's, which a later run fits to its length, or the caller's, which it keeps.
        if (_learningRateScheduler is not null)
        {
            writer.Write(ScheduleOwnerExtensionMarker);
            writer.Write(ScheduleIsRecipes);
        }

        if (_fittedBatch > 0 && (ReferenceEquals(_learningRateScheduler, _fittedSchedule) || ScheduleIsRecipes))
        {
            writer.Write(BatchRecipeExtensionMarker);
            writer.Write(_fittedBatch);
            writer.Write(RecipeReferenceBatch);
        }
    }

    /// <inheritdoc />
    private protected override Action StageExtensionData(BinaryReader reader, out bool hasFallibleCommit)
    {
        hasFallibleCommit = false;
        if (reader.BaseStream.Position >= reader.BaseStream.Length)
        {
            // Written before the tape state was saved: it starts over rather than keeping what this instance held.
            return () => CommitExtensionPayload(new ParsedExtensionPayload { Counters = (0, 0) });
        }

        // Transactional: the whole extension payload is parsed and validated into locals first, and live state is
        // changed only after all of it has been read. An invalid marker, count or length, or a truncated payload,
        // used to throw after tape fields, pending moments, the scheduler or the fused link had already changed,
        // leaving the optimizer half-restored with its previous state gone.
        //
        // Checkpoints can be untrusted or partially written; a truncated payload makes ReadString/ReadInt32 throw a
        // low-level EndOfStream/IO exception mid-parse. Translate those into a deterministic "corrupt optimizer
        // checkpoint" error. (The InvalidOperationExceptions below are NOT IO exceptions, so the filter lets them
        // propagate unchanged.)
        ParsedExtensionPayload parsed;
        try
        {
            parsed = ParseExtensionPayload(reader);
        }
        catch (Exception ex) when (ex is System.IO.EndOfStreamException or System.IO.IOException)
        {
            throw new InvalidOperationException(
                "Optimizer tape-state extension payload is truncated or corrupted (unexpected end of the " +
                "checkpoint stream while reading optimizer state).", ex);
        }

        // A same-typed custom scheduler cannot be rebuilt from an untrusted type name, so its state is loaded into the
        // configured instance at commit, which can throw. Everything else commits by assignment.
        hasFallibleCommit = parsed.Scheduler?.PendingState is not null;
        return () => CommitExtensionPayload(parsed);
    }

    /// <summary>Everything the extension payload restores, read and validated but not yet applied.</summary>
    private sealed class ParsedExtensionPayload
    {
        public (string Name, int Value)? TapeStep;
        public (Dictionary<int, int> MissedByIndex, int MissedByUnseen)? StepCounts;
        public readonly List<(string FieldName, Dictionary<int, Tensor<T>> Entries)> TensorStates = new();
        public bool HasSchedulerSection;
        public PreparedScheduler? Scheduler;
        public SchedulerStepMode? StepMode;
        public bool? ScheduleIsRecipes;
        public int FittedBatch;
        public int ReferenceBatch;
        public Func<int, double>? BatchScale;
        public Func<int, ILearningRateScheduler?>? FittedScheduleForRun;
        public FusedPlanStateBuffer? FusedPlanState;
        public (int Step, int Epoch)? Counters;
        public bool RestoredEagerMoments;
    }

    /// <summary>
    /// Reads the next length-prefixed string and consumes it only when it equals <paramref name="marker"/>; otherwise
    /// (a different marker, too few bytes for one, or no bytes left) the stream position is restored and false returned.
    /// </summary>
    private static bool TryConsumeMarker(BinaryReader reader, string marker)
    {
        var stream = reader.BaseStream;
        if (!stream.CanSeek || stream.Position >= stream.Length)
        {
            return false;
        }

        long start = stream.Position;
        try
        {
            if (string.Equals(reader.ReadString(), marker, StringComparison.Ordinal))
            {
                return true;
            }
        }
        catch (Exception ex) when (ex is System.IO.EndOfStreamException or System.IO.IOException or FormatException)
        {
            // Not a complete string: not our section.
        }

        stream.Position = start;
        return false;
    }

    private ParsedExtensionPayload ParseExtensionPayload(BinaryReader reader)
    {
        var parsed = new ParsedExtensionPayload();
        string marker = reader.ReadString();
        bool perParameterCounts = string.Equals(marker, TapeStateExtensionMarkerV3, StringComparison.Ordinal);
        bool nativeWidthTable = perParameterCounts || string.Equals(marker, TapeStateExtensionMarkerV2, StringComparison.Ordinal);
        if (!nativeWidthTable && !string.Equals(marker, TapeStateExtensionMarker, StringComparison.Ordinal))
        {
            throw new InvalidOperationException($"Unknown optimizer extension payload '{marker}'.");
        }

        // Validate the declared table sizes against what the writer can legally emit BEFORE looping/allocating, so
        // a truncated or hostile checkpoint is rejected up front rather than driving a huge/negative loop count or a
        // bad allocation. The writer emits at most one '_tapeStep' field (it throws on field shadowing), and a
        // non-negative number of tensor-state fields.
        int tapeStepFieldCount = reader.ReadInt32();
        if (tapeStepFieldCount < 0 || tapeStepFieldCount > 1)
        {
            throw new InvalidOperationException(
                $"Optimizer checkpoint declares an invalid tape-step field count {tapeStepFieldCount} " +
                "(expected 0 or 1).");
        }
        for (int i = 0; i < tapeStepFieldCount; i++)
        {
            string fieldName = reader.ReadString();
            int value = reader.ReadInt32();
            parsed.RestoredEagerMoments |= value > 0;
            parsed.TapeStep = (fieldName, value);
        }
        if (perParameterCounts) parsed.StepCounts = ReadStepCounts(reader, Math.Max(0, parsed.TapeStep?.Value ?? 0));

        if (!nativeWidthTable)
        {
            // v1: the table follows inline, every element an 8-byte double.
            ReadTapeTensorTable(reader, sizeof(double), parsed);
        }
        else
        {
            int elementWidth = reader.ReadInt32();
            if (elementWidth != sizeof(float) && elementWidth != sizeof(double))
            {
                throw new InvalidOperationException(
                    $"Optimizer checkpoint declares an invalid tape-tensor element width {elementWidth} (expected 4 or 8).");
            }

            int tableLength = reader.ReadInt32();
            if (tableLength == OutOfBandIndexedBlockLength)
            {
                int block = reader.ReadInt32();
                var table = OutOfBandFusedPlanState.TakeSupplied(block)
                    ?? throw new InvalidOperationException(
                        $"Optimizer checkpoint keeps its moment state outside this payload (block {block}), and none was " +
                        "supplied. Restore it through the Checkpoint it was saved with.");
                using var tableStream = table.OpenRead();
                using var tableReader = new BinaryReader(tableStream, new UTF8Encoding(false, true), leaveOpen: true);
                ReadTapeTensorTable(tableReader, elementWidth, parsed);
                if (tableStream.Position != tableStream.Length)
                {
                    throw new InvalidOperationException(
                        $"Optimizer checkpoint moment state block {block} has {tableStream.Length - tableStream.Position} " +
                        "bytes after its last tensor.");
                }
            }
            else
            {
                long remaining = reader.BaseStream.Length - reader.BaseStream.Position;
                if (tableLength < 0 || tableLength > remaining)
                {
                    throw new InvalidOperationException(
                        $"Optimizer checkpoint declares a moment table of {tableLength} bytes but only {remaining} remain.");
                }

                long tableEnd = reader.BaseStream.Position + tableLength;
                ReadTapeTensorTable(reader, elementWidth, parsed);
                if (reader.BaseStream.Position != tableEnd)
                {
                    throw new InvalidOperationException(
                        $"Optimizer checkpoint moment table ends at byte {reader.BaseStream.Position}, not at its declared " +
                        $"end {tableEnd}.");
                }
            }
        }

        if (reader.BaseStream.Position < reader.BaseStream.Length)
        {
            string schedulerMarker = reader.ReadString();
            if (!string.Equals(schedulerMarker, SchedulerStateExtensionMarker, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"Unknown learning-rate scheduler extension payload '{schedulerMarker}'.");
            }

            parsed.HasSchedulerSection = true;
            if (reader.ReadBoolean())
            {
                string schedulerTypeName = reader.ReadString();
                string schedulerStateJson = reader.ReadString();
                parsed.Scheduler = PrepareLearningRateScheduler(schedulerTypeName, schedulerStateJson);
            }

            // Older v1 payloads ended after the scheduler state. Preserve that compatibility, while new checkpoints
            // also retain whether the restored schedule advances per batch or per epoch. The mode lives on the
            // optimizer, not in scheduler.GetState().
            if (reader.BaseStream.Position < reader.BaseStream.Length)
            {
                int serializedStepMode = reader.ReadInt32();
                if (!Enum.IsDefined(typeof(SchedulerStepMode), serializedStepMode))
                {
                    throw new InvalidOperationException(
                        $"Optimizer checkpoint has invalid scheduler step mode {serializedStepMode}.");
                }
                parsed.StepMode = (SchedulerStepMode)serializedStepMode;
            }
        }

        if (reader.BaseStream.Position < reader.BaseStream.Length)
        {
            string fusedMarker = reader.ReadString();
            if (!string.Equals(fusedMarker, FusedPlanStateExtensionMarker, StringComparison.Ordinal))
            {
                throw new InvalidOperationException($"Unknown optimizer extension payload '{fusedMarker}'.");
            }

            if (reader.ReadBoolean())
            {
                int length = reader.ReadInt32();
                if (length == OutOfBandFusedPlanStateLength || length == OutOfBandIndexedBlockLength)
                {
                    int block = length == OutOfBandFusedPlanStateLength ? 0 : reader.ReadInt32();
                    parsed.FusedPlanState = OutOfBandFusedPlanState.TakeSupplied(block)
                        ?? throw new InvalidOperationException(
                            "Optimizer checkpoint keeps its fused-plan state outside this payload, and none was supplied. " +
                            "Restore it through the Checkpoint it was saved with.");
                }
                else
                {
                    long remaining = reader.BaseStream.Length - reader.BaseStream.Position;
                    if (length <= 0 || length > remaining)
                    {
                        throw new InvalidOperationException(
                            $"Optimizer checkpoint declares a fused-plan state of {length} bytes but only {remaining} remain.");
                    }

                    parsed.FusedPlanState = FusedPlanStateBuffer.ReadFrom(reader.BaseStream, length);
                }
            }
        }

        // Checkpoints written before the counter section carry no counters. Their base payload ends here, but a derived
        // optimizer's own extension (e.g. AdamW's "AdamWMomentFormat" header) may follow, so "bytes remain" does not
        // mean a counter section follows: peek the marker and rewind when it is not ours.
        if (TryConsumeMarker(reader, CounterStateExtensionMarker))
        {
            int step = reader.ReadInt32();
            int epoch = reader.ReadInt32();
            if (step < 0 || epoch < 0)
            {
                throw new InvalidOperationException(
                    $"Optimizer checkpoint has negative counters (step {step}, epoch {epoch}).");
            }
            parsed.Counters = (step, epoch);
        }

        if (TryConsumeMarker(reader, ScheduleOwnerExtensionMarker)) parsed.ScheduleIsRecipes = reader.ReadBoolean();
        if (TryConsumeMarker(reader, BatchRecipeExtensionMarker))
        {
            int batch = reader.ReadInt32();
            int reference = reader.ReadInt32();
            if (batch <= 0 || reference < 0)
                throw new InvalidOperationException("Invalid optimizer batch recipe in checkpoint.");
            parsed.FittedBatch = batch;
            parsed.ReferenceBatch = reference;
            if (_recipeForBatch is { } recipe)
            {
                // Stage the factories before mutating any live optimizer state. The serialized
                // scheduler owns its position and current rate, so do not install a new one.
                var (rate, scheduleForRun, _) = recipe(batch);
                if (!(rate > 0) || double.IsInfinity(rate))
                    throw new InvalidOperationException("Invalid fitted learning rate in checkpoint.");
                parsed.BatchScale = size => recipe(size).Rate / rate;
                parsed.FittedScheduleForRun = scheduleForRun;
            }
            else if (reference > 0)
            {
                // A standalone optimizer can lack the model's recipe factory. Preserve the
                // paper's linear scaling and ceiling while continuing its saved scheduler.
                parsed.BatchScale = size => (double)Math.Min(size, reference) / Math.Min(batch, reference);
            }
        }
        return parsed;
    }

    private void CommitExtensionPayload(ParsedExtensionPayload parsed)
    {
        // The scheduler goes first: loading a same-typed custom scheduler's state into the configured instance is the
        // one step that can still fail, and nothing else has changed yet if it does.
        if (parsed.HasSchedulerSection)
        {
            if (parsed.Scheduler is { } prepared)
            {
                // Earlier versions did not record whose schedule it is; there only one of a type this optimizer's recipe
                // makes can be the recipe's.
                bool recipes = parsed.ScheduleIsRecipes ?? CouldBeRecipes(prepared.Scheduler);
                ApplyLearningRateScheduler(prepared);
                _recipeSchedule = recipes ? _learningRateScheduler : null;
            }
            else
            {
                _learningRateScheduler = null;
                GradientOptions.LearningRateScheduler = null;
            }

            if (parsed.StepMode is { } mode)
            {
                _schedulerStepMode = mode;
                GradientOptions.SchedulerStepMode = mode;
            }
        }

        _fittedBatch = parsed.FittedBatch;
        _rateForBatch = parsed.BatchScale;
        _fittedSchedule = _fittedBatch > 0 ? _learningRateScheduler : null;
        if (_fittedBatch > 0)
        {
            _batchRecipeConsumed = true;
            RecipeReferenceBatch = parsed.ReferenceBatch;
            _scheduleForRun = parsed.FittedScheduleForRun;
        }
        else if (_batchRecipeConsumed)
        {
            // A checkpoint from before fitting must not inherit this instance's previous fit.
            _batchRecipeConsumed = false;
            _scheduleForRun = _unfittedScheduleForRun;
        }

        ClearSerializedTapeState();
        // The tensors joined steps ran on belong to the state replaced here. Kept, a joined step of another length would
        // take the restored state for theirs and start over.
        JoinedParameterStep<T>.Forget(this);
        if (parsed.TapeStep is { } tapeStep)
        {
            var field = EnumerateOptimizerFields()
                .FirstOrDefault(candidate => candidate.Name == tapeStep.Name && candidate.FieldType == typeof(int));
            field?.SetValue(this, tapeStep.Value);
        }
        else
        {
            // Written by a version whose optimizer did not save its count (nor its state): both start over together.
            EnumerateOptimizerFields()
                .FirstOrDefault(candidate => candidate.Name == "_tapeStep" && candidate.FieldType == typeof(int))
                ?.SetValue(this, 0);
        }
        lock (_tapeStateSync)
        {
            foreach (var (fieldName, entries) in parsed.TensorStates)
            {
                if (RateScaledVelocityOfEarlierVersions is { } names && fieldName == names.SavedAs)
                {
                    _pendingTapeTensorStates[names.Field] = entries;
                    _pendingVelocityIsRateScaled = entries.Count > 0 && !VelocityCarriesLearningRate;
                }
                else
                {
                    _pendingTapeTensorStates[fieldName] = entries;
                }
            }
            if (parsed.StepCounts is { } counts) RestoreStepCounts(counts.MissedByIndex, counts.MissedByUnseen);
        }

        // Whatever plan was running this optimizer is now out of date: release it, so the next fused step configures
        // a fresh plan and installs the restored state into it.
        _fusedStateLink?.Release();
        _fusedStateLink = null;
        _pendingFusedPlanState = parsed.FusedPlanState;

        _restoredEagerStateAwaitingEagerPath = parsed.RestoredEagerMoments && _pendingFusedPlanState is null;

        if (parsed.Counters is { } counters)
        {
            _currentStep = counters.Step;
            _currentEpoch = counters.Epoch;
        }
    }
    /// <summary>
    /// A scheduler restored from a checkpoint but not yet installed. A built-in scheduler is fully rebuilt with its
    /// state loaded; a same-typed custom scheduler cannot be rebuilt from an untrusted type name, so its state is loaded
    /// into the configured instance at install time.
    /// </summary>
    private sealed class PreparedScheduler
    {
        public PreparedScheduler(ILearningRateScheduler scheduler, Dictionary<string, object>? pendingState)
        {
            Scheduler = scheduler;
            PendingState = pendingState;
        }

        public ILearningRateScheduler Scheduler { get; }
        public Dictionary<string, object>? PendingState { get; }
    }

    private PreparedScheduler PrepareLearningRateScheduler(string schedulerTypeName, string stateJson)
    {
        var state = JsonConvert.DeserializeObject<Dictionary<string, object>>(stateJson)
            ?? throw new InvalidOperationException("Learning-rate scheduler state is missing or invalid.");

        // The checkpoint is untrusted input. The assembly-qualified name is used only as a stable
        // discriminator; do not ask the runtime to resolve or load an arbitrary named assembly.
        string serializedTypeName = schedulerTypeName.Split(',')[0].Trim();

        if (LearningRateSchedulerCheckpointFactory.TryCreateBuiltInScheduler(
            serializedTypeName, state, out var builtInScheduler))
        {
            // Always reconstruct built-ins from their serialized recipe. Reusing a same-typed
            // target is insufficient because LoadState restores progress, not immutable settings.
            // A fresh instance, so loading its state here changes nothing live.
            builtInScheduler.LoadState(state);
            return new PreparedScheduler(builtInScheduler, pendingState: null);
        }

        if (_learningRateScheduler is not null
            && string.Equals(_learningRateScheduler.GetType().FullName, serializedTypeName, StringComparison.Ordinal))
        {
            // Custom schedulers (including LambdaLR delegates) cannot be instantiated safely from
            // untrusted type names. They remain restorable when the caller explicitly configures
            // an instance of the same type on the target optimizer.
            return new PreparedScheduler(_learningRateScheduler, state);
        }

        throw new InvalidOperationException(
            $"Cannot reconstruct learning-rate scheduler type '{serializedTypeName}'. " +
            "Restore into an optimizer configured with the same scheduler type, or use a built-in " +
            "scheduler with a serializable construction recipe.");
    }

    private void ApplyLearningRateScheduler(PreparedScheduler prepared)
    {
        var scheduler = prepared.Scheduler;
        if (prepared.PendingState is { } state) scheduler.LoadState(state);
        _learningRateScheduler = scheduler;
        // The per-fitness cadence belongs to the auto-installed adaptive scheduler only. A target built with
        // UseAdaptiveLearningRate that restores any other scheduler must step it on its SchedulerStepMode cadence,
        // not skip OnEpochEnd and advance it per fitness observation.
        _adaptiveSchedulerStepsOnFitness &= scheduler is LearningRateSchedulers.AdaptiveFitnessScheduler;
        GradientOptions.LearningRateScheduler = scheduler;
        SetLearningRate(scheduler.CurrentLearningRate);
    }
    /// <summary>Supplies temporary checkpoint tensors one at a time; the writer disposes each after writing it.</summary>
    private protected virtual IEnumerable<(Tensor<T> Parameter, Func<Tensor<T>> Create)> TransientTapeTensorStates(string fieldName)
        => Enumerable.Empty<(Tensor<T>, Func<Tensor<T>>)>();

    private void WriteTapeTensorStateDictionary(BinaryWriter writer, FieldInfo field, int elementWidth)
    {
        var entries = new SortedDictionary<int, (Tensor<T>? Existing, Func<Tensor<T>>? Create)>();
        lock (_tapeStateSync)
        {
            if (_pendingTapeTensorStates.TryGetValue(field.Name, out var pendingEntries))
                foreach (var entry in pendingEntries)
                    entries[entry.Key] = (entry.Value, null);
            if (field.GetValue(this) is ConcurrentDictionary<Tensor<T>, Tensor<T>> activeEntries)
                foreach (var entry in activeEntries)
                    if (_tapeParameterIndices.TryGetValue(entry.Key, out int parameterIndex))
                        entries[parameterIndex] = (entry.Value, null);
            foreach (var transient in TransientTapeTensorStates(field.Name))
                if (_tapeParameterIndices.TryGetValue(transient.Parameter, out int index))
                    entries[index] = (null, transient.Create);
        }

        writer.Write(entries.Count);
        foreach (var entry in entries)
        {
            writer.Write(entry.Key);
            if (entry.Value.Create is { } create)
            {
                using var temporary = create();
                WriteTapeTensor(writer, temporary, elementWidth);
            }
            else if (entry.Value.Existing is { } existing)
            {
                WriteTapeTensor(writer, existing, elementWidth);
            }
        }
    }

    internal string[] GetSortedTapeStateKeyNames()
    {
        var fields = EnumerateTapeTensorStateFields().ToList();
        fields.Sort(static (a, b) =>
        {
            int typeCmp = string.CompareOrdinal(
                a.DeclaringType?.FullName ?? string.Empty,
                b.DeclaringType?.FullName ?? string.Empty);
            return typeCmp != 0 ? typeCmp : string.CompareOrdinal(a.Name, b.Name);
        });

        var names = new string[fields.Count];
        for (int i = 0; i < fields.Count; i++)
        {
            names[i] = fields[i].Name;
        }

        return names;
    }

    internal Tensor<T>? TryExtractShardTapeStateTensor(
        string stateKey,
        Tensor<T> ownedParamShard,
        int shardIndex,
        int expectedShardLength,
        out bool disposeReturnedTensor)
    {
        disposeReturnedTensor = false;
        if (expectedShardLength <= 0)
        {
            return null;
        }

        lock (_tapeStateSync)
        {
            foreach (var candidate in EnumerateTapeTensorStateFields())
            {
                if (!string.Equals(candidate.Name, stateKey, StringComparison.Ordinal))
                {
                    continue;
                }

                if (candidate.GetValue(this) is ConcurrentDictionary<Tensor<T>, Tensor<T>> activeDict)
                {
                    if (activeDict.TryGetValue(ownedParamShard, out var shardTensor))
                    {
                        return shardTensor;
                    }
                }

                break;
            }

            if (_pendingTapeTensorStates.TryGetValue(stateKey, out var pendingByIndex) &&
                pendingByIndex.TryGetValue(shardIndex, out var pendingShard) &&
                pendingShard.Length == expectedShardLength)
            {
                return pendingShard;
            }

            foreach (var item in TransientTapeTensorStates(stateKey))
            {
                if (ReferenceEquals(item.Parameter, ownedParamShard))
                {
                    disposeReturnedTensor = true;
                    return item.Create();
                }
            }
        }

        return null;
    }

    internal byte[] SerializeWithConsolidatedTapeStates(
        IReadOnlyDictionary<string, Dictionary<int, Tensor<T>>>? consolidatedStates,
        Dictionary<int, int>? consolidatedMissedSteps = null)
    {
        lock (_tapeStateSync)
        {
            var savedPendingMissedSteps = _pendingMissedSteps;
            int savedMissedByUnseen = _missedByUnseenParameter;
            var savedIndices = new List<KeyValuePair<Tensor<T>, int>>(_tapeParameterIndices);
            var savedPending = new Dictionary<string, Dictionary<int, Tensor<T>>>(_pendingTapeTensorStates, StringComparer.Ordinal);
            int savedIndexedCount = _tapeIndexedParameterCount;
            var savedIndexedRef = _tapeIndexedParametersRef;

            try
            {
                _tapeParameterIndices.Clear();
                _tapeIndexedParameterCount = -1;
                _tapeIndexedParametersRef = null;
                _pendingTapeTensorStates.Clear();
                // Without counts for the canonical parameters, each one has taken every step.
                _pendingMissedSteps = consolidatedMissedSteps;
                if (consolidatedMissedSteps is null) _missedByUnseenParameter = 0;

                if (consolidatedStates is not null)
                {
                    foreach (var kvp in consolidatedStates)
                    {
                        _pendingTapeTensorStates[kvp.Key] = kvp.Value;
                    }
                }

                return Serialize();
            }
            finally
            {
                _pendingMissedSteps = savedPendingMissedSteps;
                _missedByUnseenParameter = savedMissedByUnseen;
                _pendingTapeTensorStates.Clear();
                foreach (var kvp in savedPending)
                {
                    _pendingTapeTensorStates[kvp.Key] = kvp.Value;
                }

                _tapeParameterIndices.Clear();
                for (int i = 0; i < savedIndices.Count; i++)
                {
                    var kvp = savedIndices[i];
                    _tapeParameterIndices[kvp.Key] = kvp.Value;
                }

                _tapeIndexedParameterCount = savedIndexedCount;
                _tapeIndexedParametersRef = savedIndexedRef;
            }
        }
    }

    /// <summary>
    /// Re-indexes restored state from canonical parameters to the segments of them that one rank owns:
    /// <paramref name="segments"/> names, in the order the rank steps them, each segment's parameter, its offset in that
    /// parameter and its length.
    /// </summary>
    internal void ReshardPendingTapeStates(
        IReadOnlyList<Tensor<T>> uniqueParams,
        IReadOnlyList<(int ParameterIndex, int ParameterOffset, int Length)> segments)
    {
        lock (_tapeStateSync)
        {
            if (_pendingMissedSteps is { } missedByParameter)
            {
                var missedBySegment = new Dictionary<int, int>(segments.Count);
                for (int s = 0; s < segments.Count; s++)
                {
                    if (missedByParameter.TryGetValue(segments[s].ParameterIndex, out int missed)) missedBySegment[s] = missed;
                }

                _pendingMissedSteps = missedBySegment;
            }

            int shardLength = 0;
            for (int s = 0; s < segments.Count; s++) shardLength += segments[s].Length;

            foreach (string fieldName in new List<string>(_pendingTapeTensorStates.Keys))
            {
                var perParamEntries = _pendingTapeTensorStates[fieldName];
                _pendingTapeTensorStates.Remove(fieldName);
                if (perParamEntries.Count == 0 || segments.Count == 0) continue;

                // A payload one rank wrote for itself before states were kept per segment holds its flat shard.
                var flatShard = uniqueParams.Count > 1 &&
                    perParamEntries.Count == 1 &&
                    perParamEntries.TryGetValue(0, out var singleEntry) &&
                    singleEntry.Length == shardLength &&
                    singleEntry.Length != uniqueParams[0].Length
                    ? singleEntry
                    : null;

                var perSegment = new Dictionary<int, Tensor<T>>(segments.Count);
                int shardOffset = 0;
                for (int s = 0; s < segments.Count; s++)
                {
                    var (parameterIndex, parameterOffset, length) = segments[s];
                    var source = flatShard;
                    int sourceOffset = shardOffset;
                    shardOffset += length;
                    if (source is null)
                    {
                        if (!perParamEntries.TryGetValue(parameterIndex, out source) || source is null) continue;
                        sourceOffset = parameterOffset;
                        if (source.Length != uniqueParams[parameterIndex].Length)
                        {
                            throw new InvalidOperationException(
                                $"Consolidated optimizer state for '{fieldName}[{parameterIndex}]' has length {source.Length}, " +
                                $"expected parameter length {uniqueParams[parameterIndex].Length}.");
                        }
                    }

                    var state = new Tensor<T>(new[] { length });
                    source.AsSpan().Slice(sourceOffset, length).CopyTo(state.AsWritableSpan());
                    perSegment[s] = state;
                }

                if (perSegment.Count > 0) _pendingTapeTensorStates[fieldName] = perSegment;
            }
        }
    }

    private Dictionary<int, Tensor<T>> ReadTapeTensorStateDictionary(BinaryReader reader, int elementWidth)
    {
        int count = reader.ReadInt32();
        if (count < 0)
        {
            throw new InvalidOperationException(
                $"Optimizer checkpoint declares a negative tape-tensor entry count {count}.");
        }

        // Reject a count that cannot possibly fit in the remaining stream before
        // pre-sizing the dictionary: every entry writes at least a parameter index
        // (4B) plus the tensor's rank (4B) and element count (4B) = 12B, so a count
        // larger than remaining/12 can only come from a corrupt/hostile checkpoint
        // and would otherwise reserve a huge dictionary capacity from a bad length.
        if (reader.BaseStream.CanSeek)
        {
            long remaining = reader.BaseStream.Length - reader.BaseStream.Position;
            if ((long)count * 12L > remaining)
            {
                throw new InvalidOperationException(
                    $"Optimizer checkpoint declares {count} tape-tensor entries, which exceeds the " +
                    $"{remaining} bytes remaining in the stream.");
            }
        }

        var entries = new Dictionary<int, Tensor<T>>(count);
        for (int i = 0; i < count; i++)
        {
            int parameterIndex = reader.ReadInt32();
            if (parameterIndex < 0)
            {
                throw new InvalidOperationException(
                    $"Optimizer checkpoint contains a negative tape-tensor parameter index {parameterIndex}.");
            }
            if (entries.ContainsKey(parameterIndex))
            {
                throw new InvalidOperationException(
                    $"Optimizer checkpoint contains a duplicate tape-tensor parameter index {parameterIndex}.");
            }
            entries[parameterIndex] = ReadTapeTensor(reader, elementWidth);
        }

        return entries;
    }

    /// <summary>
    /// The width, in bytes, each tape-tensor element is written at: <typeparamref name="T"/>'s own width for <c>float</c>
    /// and <c>double</c>, and an 8-byte double for every other type (as all elements were before).
    /// </summary>
    private static int TapeTensorElementWidth => typeof(T) == typeof(float) ? sizeof(float) : sizeof(double);

    /// <summary>Reads a tape-tensor table (field count, then each field's name and entries) into <paramref name="parsed"/>.</summary>
    private void ReadTapeTensorTable(BinaryReader reader, int elementWidth, ParsedExtensionPayload parsed)
    {
        int tensorStateFieldCount = reader.ReadInt32();
        if (tensorStateFieldCount < 0)
        {
            throw new InvalidOperationException(
                $"Optimizer checkpoint declares a negative tensor-state field count {tensorStateFieldCount}.");
        }
        for (int i = 0; i < tensorStateFieldCount; i++)
        {
            string fieldName = reader.ReadString();
            var entries = ReadTapeTensorStateDictionary(reader, elementWidth);
            parsed.RestoredEagerMoments |= entries.Count > 0;
            parsed.TensorStates.Add((fieldName, entries));
        }
    }

    private void WriteTapeTensor(BinaryWriter writer, Tensor<T> tensor, int elementWidth)
    {
        writer.Write(tensor._shape.Length);
        foreach (int dimension in tensor._shape)
        {
            writer.Write(dimension);
        }

        ReadOnlySpan<T> span = tensor.AsSpan();
        writer.Write(span.Length);
        if (!IsNativeTapeTensorWidth(elementWidth))
        {
            WriteConvertedTapeTensorElements(writer, span, elementWidth);
            return;
        }

        // T is float or double at its own width on a little-endian host, which is BinaryWriter's byte order: the
        // elements' bytes are the wire bytes, copied a block at a time.
        int batch = Math.Min(span.Length, TapeTensorScratchElements);
        var elements = new T[batch];
        var bytes = new byte[batch * elementWidth];
        for (int start = 0; start < span.Length; start += batch)
        {
            int count = Math.Min(batch, span.Length - start);
            span.Slice(start, count).CopyTo(elements);
            Buffer.BlockCopy(elements, 0, bytes, 0, count * elementWidth);
            writer.Write(bytes, 0, count * elementWidth);
        }
    }

    /// <summary>
    /// Whether <paramref name="elementWidth"/> is <typeparamref name="T"/>'s own width (float at 4 bytes, double at 8)
    /// on a little-endian host, so elements move between tensor and wire as raw bytes.
    /// </summary>
    private static bool IsNativeTapeTensorWidth(int elementWidth)
        => BitConverter.IsLittleEndian
           && ((typeof(T) == typeof(float) && elementWidth == sizeof(float))
               || (typeof(T) == typeof(double) && elementWidth == sizeof(double)));

    /// <summary>Writes each element converted to a 4-byte float or 8-byte double, for a width that is not T's own.</summary>
    [AiDotNet.Attributes.ScalarKernel("checkpoint serialization of a type with no raw wire form (or a big-endian host): " +
        "one conversion per element into the BinaryWriter, I/O-bound and off the training path")]
    private void WriteConvertedTapeTensorElements(BinaryWriter writer, ReadOnlySpan<T> span, int elementWidth)
    {
        for (int i = 0; i < span.Length; i++)
        {
            if (elementWidth == sizeof(float)) writer.Write(NumOps.ToFloat(span[i]));
            else writer.Write(NumOps.ToDouble(span[i]));
        }
    }

    /// <summary>Reads each element from a 4-byte float or 8-byte double, for a width that is not T's own.</summary>
    [AiDotNet.Attributes.ScalarKernel("checkpoint restore of a payload whose element width is not T's own (an earlier " +
        "8-byte format, another element type, or a big-endian host): one conversion per element, off the training path")]
    private void ReadConvertedTapeTensorElements(BinaryReader reader, Span<T> span, int elementWidth)
    {
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = elementWidth == sizeof(float)
                ? NumOps.FromFloat(reader.ReadSingle())
                : NumOps.FromDouble(reader.ReadDouble());
        }
    }

    private Tensor<T> ReadTapeTensor(BinaryReader reader, int elementWidth)
    {
        var stream = reader.BaseStream;
        long Remaining() => stream.CanSeek ? stream.Length - stream.Position : long.MaxValue;

        int rank = reader.ReadInt32();
        // Each rank dimension is a 4-byte int on the wire; reject a negative/absurd rank against the
        // bytes physically remaining before allocating the shape array (untrusted checkpoint data).
        if (rank < 0 || (long)rank * sizeof(int) > Remaining())
        {
            throw new InvalidOperationException($"Invalid optimizer tensor rank {rank}.");
        }

        var shape = new int[rank];
        long declaredElements = rank == 0 ? 0 : 1;
        for (int i = 0; i < rank; i++)
        {
            shape[i] = reader.ReadInt32();
            if (shape[i] < 0)
            {
                throw new InvalidOperationException($"Invalid optimizer tensor dimension {shape[i]} at axis {i}.");
            }
            // checked: an unchecked long product can silently overflow/wrap for a malicious shape,
            // yielding a small (or negative) count that slips past the byte-remaining guard below and
            // triggers an oversized allocation. Overflow => corrupt/hostile checkpoint => fail fast.
            try
            {
                declaredElements = checked(declaredElements * shape[i]);
            }
            catch (OverflowException)
            {
                throw new InvalidOperationException(
                    $"Optimizer tensor shape overflows its element count at axis {i}. Checkpoint is corrupted or malicious.");
            }
        }

        // A single in-memory tensor cannot exceed int.MaxValue elements (Tensor.Length is Int32); reject
        // an out-of-range count here so a wrapped/absurd shape can't slip past the byte-bound check.
        if (declaredElements > int.MaxValue)
        {
            throw new InvalidOperationException(
                $"Optimizer tensor shape declares {declaredElements} elements, exceeding the maximum supported tensor size.");
        }

        // Bound the element count (elementWidth bytes each on the wire) against the remaining bytes BEFORE
        // allocating the tensor, so a malformed shape can't force a huge allocation / OOM on restore.
        if (elementWidth != sizeof(float) && elementWidth != sizeof(double))
        {
            throw new InvalidOperationException($"Invalid optimizer tensor element width {elementWidth}.");
        }
        if (declaredElements * elementWidth > Remaining())
        {
            throw new InvalidOperationException(
                $"Optimizer tensor shape declares {declaredElements} elements but only {Remaining()} bytes remain in the checkpoint stream.");
        }

        int length = reader.ReadInt32();
        var tensor = new Tensor<T>(shape);
        if (tensor.Length != length)
        {
            throw new InvalidOperationException(
                $"Serialized optimizer tensor length {length} does not match shape length {tensor.Length}.");
        }

        var span = tensor.AsWritableSpan();
        if (!IsNativeTapeTensorWidth(elementWidth))
        {
            ReadConvertedTapeTensorElements(reader, span, elementWidth);
            return tensor;
        }

        int batch = Math.Min(length, TapeTensorScratchElements);
        var elements = new T[batch];
        var bytes = new byte[batch * elementWidth];
        for (int start = 0; start < length; start += batch)
        {
            int count = Math.Min(batch, length - start);
            int byteCount = count * elementWidth;
            for (int read = 0; read < byteCount;)
            {
                int got = reader.Read(bytes, read, byteCount - read);
                if (got <= 0)
                {
                    throw new EndOfStreamException("The optimizer checkpoint ends inside a moment tensor.");
                }
                read += got;
            }

            Buffer.BlockCopy(bytes, 0, elements, 0, byteCount);
            elements.AsSpan(0, count).CopyTo(span.Slice(start, count));
        }

        return tensor;
    }

    private void RestorePendingTapeTensorStates(int parameterIndex, Tensor<T> parameter)
    {
        BindPendingMissedSteps(parameterIndex, parameter);

        // Fast path: pending tape-tensor state only exists transiently after a checkpoint Deserialize
        // and is consumed as parameters are rebound. In steady-state training the dictionary is empty,
        // so bail before the EnumerateTapeTensorStateFields() reflection walk (Type.GetFields over the
        // hierarchy) that would otherwise run once per parameter on every Step().
        if (_pendingTapeTensorStates.Count == 0)
        {
            return;
        }

        foreach (var field in EnumerateTapeTensorStateFields())
        {
            if (!_pendingTapeTensorStates.TryGetValue(field.Name, out var pendingEntries) ||
                !pendingEntries.TryGetValue(parameterIndex, out var restoredState))
            {
                continue;
            }

            int[] stateShape = TapeStateShape(field.Name, parameter);
            int stateLength = ReferenceEquals(stateShape, parameter._shape)
                ? parameter.Length
                : stateShape.Aggregate(1, (product, dimension) => product * dimension);
            if (restoredState.Length != stateLength)
            {
                throw new InvalidOperationException(
                    $"Checkpoint optimizer state for {GetType().Name}.{field.Name}[{parameterIndex}] has length " +
                    $"{restoredState.Length}, but the current parameter has length {parameter.Length}" +
                    (stateLength == parameter.Length ? "." : $" (state length {stateLength})."));
            }

            if (!restoredState._shape.SequenceEqual(stateShape))
            {
                var reshapedState = new Tensor<T>(stateShape);
                restoredState.AsSpan().CopyTo(reshapedState.AsWritableSpan());
                restoredState = reshapedState;
            }

            if (field.GetValue(this) is ConcurrentDictionary<Tensor<T>, Tensor<T>> activeState)
            {
                activeState[parameter] = restoredState;
                InvalidateTapeStateFastPathCache();
            }

            pendingEntries.Remove(parameterIndex);
            if (pendingEntries.Count == 0)
            {
                _pendingTapeTensorStates.Remove(field.Name);
            }
        }
    }

    /// <summary>
    /// The velocity up to 0.236.1 saved with the learning rate inside it (v = μ·v + η·g) and the field that holds it now,
    /// or null for an optimizer whose velocity never carried the rate.
    /// </summary>
    private protected virtual (string SavedAs, string Field)? RateScaledVelocityOfEarlierVersions => null;

    /// <summary>Whether this optimizer's velocity carries the learning rate (v = μ·v + η·g; θ = θ − v).</summary>
    private protected virtual bool VelocityCarriesLearningRate => false;

    /// <summary>
    /// True while a velocity restored from an earlier version still carries the learning rate that this optimizer applies
    /// at the parameter write.
    /// </summary>
    private bool _pendingVelocityIsRateScaled;

    /// <summary>
    /// Divides a velocity restored from an earlier version by the learning rate of the step about to run, so that step is
    /// exactly the one the earlier version would have taken: η·(μ·v/η + g) = μ·v + η·g. It waits for the step because a
    /// rate set from outside (a warmup the caller runs) is not in the file.
    /// </summary>
    private void ConvertPendingRateScaledVelocity()
    {
        if (!_pendingVelocityIsRateScaled) return;
        lock (_tapeStateSync)
        {
            if (!_pendingVelocityIsRateScaled) return;
            if (RateScaledVelocityOfEarlierVersions is { } names
                && _pendingTapeTensorStates.TryGetValue(names.Field, out var entries))
            {
                var scaled = new Dictionary<int, Tensor<T>>(entries.Count);
                foreach (var entry in entries)
                    scaled[entry.Key] = Engine.TensorMultiplyScalar(
                        entry.Value, NumOps.FromDouble(VelocityRateFactor(toRateInVelocity: false, HasNonZero(entry.Value))));
                _pendingTapeTensorStates[names.Field] = scaled;
            }

            _pendingVelocityIsRateScaled = false;
        }
    }

    private bool HasNonZero(Tensor<T> velocity) => NumOps.ToDouble(Engine.TensorMaxValue(Engine.TensorAbs(velocity))) != 0.0;

    /// <summary>The factor that moves a velocity between its two forms at the current learning rate.</summary>
    private double VelocityRateFactor(bool toRateInVelocity, bool velocityIsNonZero)
    {
        double rate = NumOps.ToDouble(CurrentLearningRate);
        if (toRateInVelocity) return rate;
        if (rate > 0.0) return 1.0 / rate;
        if (!velocityIsNonZero) return 1.0;
        throw new InvalidOperationException(
            $"{GetType().Name} was restored from a checkpoint whose velocity carries the learning rate, and the rate is now " +
            "zero, so the velocity cannot be separated from it. Resume at a step whose learning rate is above zero, or set " +
            "VelocityIncludesLearningRate to keep the velocity as it was saved.");
    }

    /// <summary>
    /// Brings the velocity of a compiled-plan state that is waiting to be installed into the form this optimizer uses. Up
    /// to 0.236.1 a plan with a learning-rate schedule kept the rate inside the velocity.
    /// </summary>
    internal void AlignPendingFusedVelocityForm()
    {
        if (RateScaledVelocityOfEarlierVersions is null || _pendingFusedPlanState is not { Length: > 8 }) return;

        AiDotNet.Tensors.Engines.Compilation.FusedOptimizerCheckpoint? checkpoint;
        using (var input = _pendingFusedPlanState.OpenRead())
        using (var reader = new BinaryReader(input, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            if (reader.ReadInt32() != FusedOptimizerStateMagic) return;
            int version = reader.ReadInt32();
            if (version < 3 || version > FusedOptimizerStateDoublePlanVersion) return;
            checkpoint = AiDotNet.Tensors.Engines.Compilation.Serialization.FusedOptimizerCheckpointSerializer.Read(
                reader,
                doubleHyperparameters: version >= 4,
                hasVelocityIncludesLearningRate: version >= 5,
                hasEnrollmentMetadata: version >= FusedOptimizerStateEnrollmentVersion,
                hasRmspropAndGradValueClip: version >= FusedOptimizerStateVersion);
        }

        bool carriesRate = VelocityCarriesLearningRate;
        if (checkpoint is null
            || checkpoint.OptimizerType != AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGDMomentum
            || checkpoint.Extras.VelocityIncludesLearningRate == carriesRate)
            return;
        if (checkpoint.IsGrouped)
        {
            throw new InvalidOperationException(
                $"{GetType().Name} was restored from a checkpoint with per-group learning rates whose velocity " +
                (carriesRate ? "does not carry" : "carries") + " the learning rate. Resume it with VelocityIncludesLearningRate = " +
                (carriesRate ? "false." : "true."));
        }

        bool nonZero = checkpoint.Parameters.Any(state =>
            state.MFloat is { } single && single.Any(value => value != 0f)
            || state.MDouble is { } wide && wide.Any(value => value != 0.0));
        double factor = VelocityRateFactor(carriesRate, nonZero);
        foreach (var state in checkpoint.Parameters)
        {
            if (state.MFloat is { } single)
                state.MFloat = Engine.TensorMultiplyScalar(
                    new Tensor<float>(new[] { single.Length }, new Vector<float>(single)), (float)factor).AsSpan().ToArray();
            if (state.MDouble is { } wide)
                state.MDouble = Engine.TensorMultiplyScalar(
                    new Tensor<double>(new[] { wide.Length }, new Vector<double>(wide)), factor).AsSpan().ToArray();
        }

        checkpoint.Extras = new AiDotNet.Tensors.Engines.Compilation.FusedOptimizerExtras
        {
            VelocityIncludesLearningRate = carriesRate,
        };
        _pendingFusedPlanState = WritePendingFusedPlanState(checkpoint);
    }

    private static FusedPlanStateBuffer? WritePendingFusedPlanState(
        AiDotNet.Tensors.Engines.Compilation.FusedOptimizerCheckpoint checkpoint)
        => FusedPlanStateBuffer.Capture(output =>
        {
            using var writer = new BinaryWriter(output, System.Text.Encoding.UTF8, leaveOpen: true);
            writer.Write(FusedOptimizerStateMagic);
            writer.Write(checkpoint.DoublePlan is not null ? FusedOptimizerStateDoublePlanVersion : FusedOptimizerStateVersion);
            AiDotNet.Tensors.Engines.Compilation.Serialization.FusedOptimizerCheckpointSerializer.Write(writer, checkpoint);
            return true;
        });

    private void ClearSerializedTapeState()
    {
        lock (_tapeStateSync)
        {
            _pendingVelocityIsRateScaled = false;
            _tapeParameterIndices.Clear();
            _tapeIndexedParameterCount = -1;
            _tapeIndexedParametersRef = null;
            _pendingTapeTensorStates.Clear();
            ClearStepCounts();

            foreach (var field in EnumerateTapeTensorStateFields())
            {
                if (field.GetValue(this) is ConcurrentDictionary<Tensor<T>, Tensor<T>> activeState)
                {
                    activeState.Clear();
                }
            }
        }

        InvalidateTapeStateFastPathCache();
        DisposeCachedGpuGradBuffers();
    }

    private IEnumerable<FieldInfo> EnumerateTapeTensorStateFields()
    {
        return EnumerateOptimizerFields()
            .Where(field => field.Name.StartsWith("_tape", StringComparison.Ordinal) &&
                            field.FieldType == typeof(ConcurrentDictionary<Tensor<T>, Tensor<T>>));
    }

    private IEnumerable<FieldInfo> EnumerateOptimizerFields()
    {
        for (var type = GetType(); type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                yield return field;
            }
        }
    }

    /// <summary>
    /// Applies PyTorch-style global-norm gradient clipping across every gradient
    /// in the tape step's <see cref="TapeStepContext{T}.Gradients"/> dictionary.
    /// Mirrors <c>torch.nn.utils.clip_grad_norm_(params, max_norm)</c>:
    /// computes <c>sqrt(Σ_p ‖grad_p‖²)</c>; if it exceeds <paramref name="maxNorm"/>,
    /// scales every gradient by <c>maxNorm / (globalNorm + 1e-6)</c> (PyTorch clip_grad_norm_) in place so the
    /// post-clip global norm is <paramref name="maxNorm"/> to within that 1e-6. Without
    /// clipping, randomly-initialised classifiers paired with CrossEntropyLoss
    /// and non-distribution targets diverge in a few iterations (ODISE: initial
    /// MSE 0.24 → final 184.69, 770× explosion). Pre-clipping every tape-path
    /// optimizer that opts in keeps that loss-explosion contained at the
    /// canonical PyTorch transformer default <c>MaxGradientNorm = 1.0</c>.
    /// </summary>
    /// <summary>
    /// The step's gradients as float tensors when the current engine is a GPU engine and T is float (the device
    /// clip and finiteness paths); null otherwise.
    /// </summary>
    private static List<Tensor<float>>? DeviceTapeGradients(TapeStepContext<T> context)
    {
        if (typeof(T) != typeof(float) || AiDotNetEngine.Current is not AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
            return null;
        var list = new List<Tensor<float>>(context.Gradients.Count);
        foreach (var kvp in context.Gradients)
            if (kvp.Value is { Length: > 0 } grad) list.Add((Tensor<float>)(object)grad);
        return list;
    }

    private static bool AnyGradientHasPendingGpuData(IReadOnlyList<Tensor<T>> grads)
    {
        for (int i = 0; i < grads.Count; i++)
        {
            if (grads[i] is { HasPendingGpuData: true })
                return true;
        }
        return false;
    }

    private static bool AnyTapeGradientHasPendingGpuData(TapeStepContext<T> context)
    {
        foreach (var kvp in context.Gradients)
        {
            if (kvp.Value is { HasPendingGpuData: true })
                return true;
        }
        return false;
    }

    /// <summary>
    /// The tensors a clip must cover: every dense gradient, and the value rows of each sparse embedding gradient the
    /// step has not yet densified. Rows that occur once are exactly the dense gradient's non-zero entries, so they
    /// are clipped in place and the optimizer's sparse step still runs (a dense [vocab, dim] table is never built).
    /// A parameter whose sparse rows repeat is densified first, since its gradient row is their sum.
    /// </summary>
    private static void CollectSparseClippableGradients(
        TapeStepContext<T> context,
        out List<Tensor<T>>? sparseValues)
    {
        List<Tensor<T>>? duplicated = null;
        sparseValues = null;
        var parameters = context.Parameters;
        for (int i = 0; i < parameters.Count; i++)
        {
            var param = parameters[i];
            if (!SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param)) continue;
            var sparse = DifferentiableOps.GetSparseEmbeddingGradsFor(param);
            if (sparse is null) continue;
            if (SparseEmbeddingOptimizerHelpers.HasDuplicateRows(sparse))
            {
                (duplicated ??= new List<Tensor<T>>()).Add(param);
                continue;
            }

            for (int j = 0; j < sparse.Count; j++)
            {
                var contribution = sparse[j];
                if (contribution.NumIndices > 0 && contribution.Values is { Length: > 0 } values)
                    (sparseValues ??= new List<Tensor<T>>()).Add(values);
            }
        }

        if (duplicated is not null)
            SparseEmbeddingOptimizerHelpers.MaterializeSparseGradients(duplicated, context.Gradients, AiDotNetEngine.Current);
    }
    /// <summary>
    /// The configured clip by norm (or, without a clip, the finiteness check alone) over every gradient of the step in
    /// one device reduction, read back once: the step's only device-to-host read. The anomaly guard and the clip
    /// otherwise read the device once each, and a subclass that runs AdamW on part of its parameters a third and fourth
    /// time; every read drains the device and stalls the host behind the step. False when the gradients are not all on
    /// a GPU engine (or a value clip is configured, or a graph capture is active): the caller then clips and checks as
    /// before. A non-finite gradient leaves every gradient unscaled.
    /// </summary>
    /// <param name="context">The step.</param>
    /// <param name="anomalous">True when an element of a gradient is NaN or infinite.</param>
    /// <param name="postClipNormSq">The squared global norm after the clip.</param>
    private protected bool TryClipAndCheckTapeGradientsOnDevice(TapeStepContext<T> context, out bool anomalous,
        out double postClipNormSq)
    {
        anomalous = false;
        postClipNormSq = 0.0;
        if (typeof(T) != typeof(float) || IsGraphCaptureActive
            || AiDotNetEngine.Current is not AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
            return false;
        bool clips = GradientOptions.EnableGradientClipping && !GradientsClippedAhead;
        if (clips && GradientOptions.GradientClippingMethod != GradientClippingMethod.ByNorm) return false;
        double maxNorm = GradientOptions.MaxGradientNorm;
        if (clips && (!(maxNorm > 0.0) || maxNorm > float.MaxValue)) return false;
        // The clippable set ApplyTapeGlobalNormGradientClipping uses, for the clip and the finiteness check alike:
        // every non-empty dense gradient plus each sparse embedding gradient's values (the step consumes those rows
        // too). Collected first, because a duplicated-row contribution is materialized into context.Gradients.
        CollectSparseClippableGradients(context, out var sparseValues);
        var grads = context.Gradients.Values.Where(g => g is { Length: > 0 }).ToList();
        if (sparseValues is not null) grads.AddRange(sparseValues);
        if (grads.Count == 0 || !AnyGradientHasPendingGpuData(grads)) return false;
        var deviceGrads = grads.ConvertAll(g => (Tensor<float>)(object)g);
        using var norm = clips
            ? AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryClipGradNorm(deviceGrads, maxNorm)
            : AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryGradientSumOfSquares(deviceGrads);
        if (norm is null) return false;
        // The norm is exact (integer accumulation), so it is non-finite exactly when an element is.
        double normSq = norm.TotalNormSquared;
        anomalous = double.IsNaN(normSq) || double.IsInfinity(normSq);
        postClipNormSq = normSq;
        if (clips)
        {
            TapeClipNormThreadCache.LastPreClipNormSq = normSq;
            double n = Math.Sqrt(normSq);
            if (!anomalous && n > maxNorm)
            {
                double scale = maxNorm / (n + 1e-6);
                postClipNormSq = normSq * scale * scale;
            }
        }
        return true;
    }

    /// <summary>
    /// Runs <paramref name="stepCore"/> (a base StepCore over part of the parameters) with this step's gradients marked
    /// as already clipped and checked, with <paramref name="postClipNormSq"/> as their global norm: it neither clips
    /// again nor reads the device to check them.
    /// </summary>
    private protected void RunWithGradientsCheckedAhead(double postClipNormSq, Action stepCore)
    {
        bool clippedAhead = GradientsClippedAhead;
        var normSq = _activeStepClippedAheadNormSq;
        GradientsClippedAhead = true;
        _activeStepClippedAheadNormSq = postClipNormSq;
        try
        {
            stepCore();
        }
        finally
        {
            GradientsClippedAhead = clippedAhead;
            _activeStepClippedAheadNormSq = normSq;
        }
    }

    protected static void ApplyTapeGlobalNormGradientClipping(
        TapeStepContext<T> context, double maxNorm)
    {
        TapeClipNormThreadCache.LastPostClipNormSq = null;

        // Reject NaN/Inf maxNorm before computing scale — otherwise `scale =
        // maxNorm / globalNorm` becomes NaN and the for-loop below silently
        // overwrites every gradient element with NaN, distorting the next
        // optimizer step instead of being a no-op.
        if (maxNorm <= 0.0 || double.IsNaN(maxNorm) || double.IsInfinity(maxNorm)) return;
        CollectSparseClippableGradients(context, out var sparseValues);

        // GPU engine: when any gradient is pending on device, run clip_grad_norm_ on the device with no host read.
        // When every gradient is already host-current (!HasPendingGpuData, e.g. CPU engine or post-AllReduce host
        // unpack), compute the norm in single-thread SIMD on host without launching a GPU reduction, blocking on D2H
        // sync, or waking PersistentParallelExecutor worker threads.
        if (typeof(T) == typeof(float)
            && AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine
            && (AnyTapeGradientHasPendingGpuData(context)
                || (sparseValues is not null && AnyGradientHasPendingGpuData(sparseValues))))
        {
            var deviceGrads = new List<Tensor<float>>(context.Gradients.Count + (sparseValues?.Count ?? 0));
            foreach (var kvp in context.Gradients)
                if (kvp.Value is { Length: > 0 } g) deviceGrads.Add((Tensor<float>)(object)g);
            if (sparseValues is not null)
            {
                for (int i = 0; i < sparseValues.Count; i++)
                    deviceGrads.Add((Tensor<float>)(object)sparseValues[i]);
            }
            using var deviceNorm = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryClipGradNorm(deviceGrads, maxNorm);
            if (deviceNorm is not null)
            {
                if (deviceNorm.IsFinite)
                {
                    double devSq = deviceNorm.TotalNormSquared;
                    TapeClipNormThreadCache.LastPreClipNormSq = devSq;
                    double devNorm = Math.Sqrt(devSq);
                    if (devNorm > maxNorm && devNorm > 0.0)
                    {
                        double devScale = maxNorm / (devNorm + 1e-6);
                        TapeClipNormThreadCache.LastPostClipNormSq = devSq * devScale * devScale;
                    }
                    else
                    {
                        TapeClipNormThreadCache.LastPostClipNormSq = devSq;
                    }
                }
                else
                {
                    // TryClipGradNorm already left gradients unscaled on device; do not download all gradients to CPU.
                    TapeClipNormThreadCache.LastPreClipNormSq = double.PositiveInfinity;
                    TapeClipNormThreadCache.LastPostClipNormSq = double.PositiveInfinity;
                }
                return;
            }
        }
        var numOps = MathHelper.GetNumericOperations<T>();

        Training.ScaledNormAccumulator normAcc = default;
        foreach (var kvp in context.Gradients)
        {
            if (kvp.Value is { Length: > 0 } grad)
                normAcc.IncludeTensor(grad, numOps);
        }
        if (sparseValues is not null)
        {
            for (int i = 0; i < sparseValues.Count; i++)
                normAcc.IncludeTensor(sparseValues[i], numOps);
        }
        double globalNormSq = normAcc.NormSquaredOrPosInf;
        TapeClipNormThreadCache.LastPreClipNormSq = globalNormSq;
        if (normAcc.IsNonFinite)
        {
            TapeClipNormThreadCache.LastPostClipNormSq = globalNormSq;
            return;
        }

        if (!normAcc.TryComputeClipScale(maxNorm, out double scale))
        {
            TapeClipNormThreadCache.LastPostClipNormSq = globalNormSq;
            return;
        }
        AiDotNet.Tensors.Engines.DirectGpuTensorEngine? gpuEngine =
            typeof(T) == typeof(float) ? AiDotNetEngine.Current as AiDotNet.Tensors.Engines.DirectGpuTensorEngine : null;
        IDirectGpuBackend? gpuBackend = gpuEngine?.GetBackend();
        List<Tensor<float>>? syncedGpuGrads = null;
        int totalGradCount = context.Gradients.Count + (sparseValues?.Count ?? 0);

        void ScaleSingleGradient(Tensor<T> grad)
        {
            if (!grad.HasPendingGpuData && TryScaleHostSimd(grad, scale))
            {
                if (gpuEngine is not null && gpuBackend is not null)
                {
                    var gf = (Tensor<float>)(object)grad;
                    if (gf._gpuBuffer is { } syncedGpuBuf
                        && syncedGpuBuf.Handle != IntPtr.Zero
                        && (gf._gpuBackend is null || ReferenceEquals(gf._gpuBackend, gpuBackend))
                        && syncedGpuBuf.Size >= gf.Length
                        && gf._gpuBufferVersion == gf.GpuCacheVersion)
                    {
                        (syncedGpuGrads ??= new List<Tensor<float>>(totalGradCount)).Add(gf);
                    }
                }
                return;
            }
            // Multiply in wide (double) precision before converting back to T so tiny clipping scales
            // (e.g. 1e-8 for Half) never underflow to 0 and erase gradients; handle non-contiguous views safely.
            const int chunkSize = 4096;
            if (grad.IsContiguous)
            {
                var gradSpan = grad.AsWritableSpan();
                var buffer = new double[Math.Min(gradSpan.Length, chunkSize)];
                for (int offset = 0; offset < gradSpan.Length; offset += chunkSize)
                {
                    int count = Math.Min(chunkSize, gradSpan.Length - offset);
                    var slice = gradSpan.Slice(offset, count);
                    ConversionsHelper.ToDoubles<T>(slice, buffer.AsSpan(0, count));
                    for (int i = 0; i < count; i++)
                        buffer[i] *= scale;
                    ConversionsHelper.FromDoubles<T>(buffer.AsSpan(0, count), slice);
                }
                grad.MarkModified();
            }
            else
            {
                var allDoubles = ConversionsHelper.ToDoubles<T>(grad.Contiguous().AsSpan());
                for (int i = 0; i < allDoubles.Length; i++)
                    allDoubles[i] *= scale;
                grad.CopyFromArray(ConversionsHelper.FromDoubles<T>(allDoubles));
            }
        }

        foreach (var kvp in context.Gradients)
        {
            if (kvp.Value is { Length: > 0 } grad)
                ScaleSingleGradient(grad);
        }
        if (sparseValues is not null)
        {
            for (int i = 0; i < sparseValues.Count; i++)
                ScaleSingleGradient(sparseValues[i]);
        }

        if (syncedGpuGrads is { Count: > 0 } && gpuEngine is not null && gpuBackend is not null)
        {
            float scaleF = (float)scale;
            if (Training.GpuMultiTensorAdamBridge.TryScaleGradientsMultiTensor is not { } multiScale
                || !multiScale(syncedGpuGrads, scaleF))
            {
                using var __gpuOp = gpuEngine.EnterGpuOp();
                foreach (var gf in syncedGpuGrads)
                {
                    if (gf._gpuBuffer is { } syncedGpuBuf)
                    {
                        gpuBackend.Scale(syncedGpuBuf, syncedGpuBuf, scaleF, gf.Length);
                        gf._gpuBufferVersion = gf.GpuCacheVersion;
                    }
                }
            }
        }

        TapeClipNormThreadCache.LastPostClipNormSq = normAcc.ScaledBy(scale).NormSquaredOrPosInf;
    }

    internal static bool TrySumOfSquaresHostSimd(Tensor<T> tensor, out double sumOfSquares)
    {
        if (tensor.HasPendingGpuData || !tensor.IsContiguous)
        {
            sumOfSquares = 0.0;
            return false;
        }

        if ((object)tensor is Tensor<float> tf)
        {
            ReadOnlySpan<float> span = tf.AsSpan();
            if (span.Length == 0)
            {
                sumOfSquares = 0.0;
                return true;
            }
#if !AIDN_LEGACY_TFM
            float sumF = System.Numerics.Tensors.TensorPrimitives.SumOfSquares(span);
            if (!float.IsInfinity(sumF))
            {
                sumOfSquares = sumF;
                return true;
            }
#endif
            sumOfSquares = ComputeSumOfSquaresFloatWideSimd(span);
            return true;
        }

        if ((object)tensor is Tensor<double> td)
        {
            ReadOnlySpan<double> span = td.AsSpan();
            if (span.Length == 0)
            {
                sumOfSquares = 0.0;
                return true;
            }
#if !AIDN_LEGACY_TFM
            sumOfSquares = System.Numerics.Tensors.TensorPrimitives.SumOfSquares(span);
#else
            sumOfSquares = ComputeSumOfSquaresDoubleSimdLegacy(span);
#endif
            return true;
        }

        sumOfSquares = 0.0;
        return false;
    }

    internal static bool TryScaleHostSimd(Tensor<T> tensor, double scale)
    {
        if (tensor.HasPendingGpuData || !tensor.IsContiguous)
        {
            return false;
        }

        if ((object)tensor is Tensor<float> tf)
        {
            if (tf.Length == 0)
            {
                return true;
            }

            Span<float> span = tf.AsWritableSpan();
            ScaleFloatWideSimd(span, scale);
            tf.IncrementVersion();
            return true;
        }

        if ((object)tensor is Tensor<double> td)
        {
            if (td.Length == 0)
            {
                return true;
            }

            Span<double> span = td.AsWritableSpan();
#if !AIDN_LEGACY_TFM
            System.Numerics.Tensors.TensorPrimitives.Multiply(span, scale, span);
#else
            ScaleDoubleSimdLegacy(span, scale);
#endif
            td.IncrementVersion();
            return true;
        }

        return false;
    }

    private static double ComputeSumOfSquaresFloatWideSimd(ReadOnlySpan<float> span)
    {
        int length = span.Length;
        int i = 0;
        double sum = 0.0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
        {
            int width = System.Numerics.Vector<float>.Count;
            int simdLen = length - (length % width);
            var vecs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(span.Slice(0, simdLen));
            var accLo = System.Numerics.Vector<double>.Zero;
            var accHi = System.Numerics.Vector<double>.Zero;
            for (int v = 0; v < vecs.Length; v++)
            {
                System.Numerics.Vector.Widen(vecs[v], out var lo, out var hi);
                accLo += lo * lo;
                accHi += hi * hi;
            }

            var totalVec = accLo + accHi;
            sum += System.Numerics.Vector.Dot(totalVec, System.Numerics.Vector<double>.One);
            i = simdLen;
        }

        for (; i < length; i++)
        {
            double val = span[i];
            sum += val * val;
        }

        return sum;
    }

    private static void ScaleFloatWideSimd(Span<float> span, double scale)
    {
        int length = span.Length;
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
        {
            int width = System.Numerics.Vector<float>.Count;
            int simdLen = length - (length % width);
            var vecs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(span.Slice(0, simdLen));
            var factor = new System.Numerics.Vector<double>(scale);
            for (int v = 0; v < vecs.Length; v++)
            {
                System.Numerics.Vector.Widen(vecs[v], out var lo, out var hi);
                vecs[v] = System.Numerics.Vector.Narrow(lo * factor, hi * factor);
            }

            i = simdLen;
        }

        for (; i < length; i++)
        {
            span[i] = (float)(span[i] * scale);
        }
    }

#if AIDN_LEGACY_TFM
    private static double ComputeSumOfSquaresDoubleSimdLegacy(ReadOnlySpan<double> span)
    {
        int length = span.Length;
        int i = 0;
        double sum = 0.0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
        {
            int width = System.Numerics.Vector<double>.Count;
            int simdLen = length - (length % width);
            var vecs = System.Runtime.InteropServices.MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(span.Slice(0, simdLen));
            var acc = System.Numerics.Vector<double>.Zero;
            for (int v = 0; v < vecs.Length; v++)
            {
                var dv = vecs[v];
                acc += dv * dv;
            }

            sum += System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
            i = simdLen;
        }

        for (; i < length; i++)
        {
            double val = span[i];
            sum += val * val;
        }

        return sum;
    }

    private static void ScaleDoubleSimdLegacy(Span<double> span, double scale)
    {
        int length = span.Length;
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
        {
            int width = System.Numerics.Vector<double>.Count;
            int simdLen = length - (length % width);
            var vecs = System.Runtime.InteropServices.MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(span.Slice(0, simdLen));
            var factor = new System.Numerics.Vector<double>(scale);
            for (int v = 0; v < vecs.Length; v++)
            {
                vecs[v] *= factor;
            }

            i = simdLen;
        }

        for (; i < length; i++)
        {
            span[i] *= scale;
        }
    }
#endif

    internal static bool TryClampHostSimd(Tensor<T> tensor, double minValue, double maxValue)
    {
        if (tensor.HasPendingGpuData || !tensor.IsContiguous)
        {
            return false;
        }

        if ((object)tensor is Tensor<float> tf)
        {
            if (tf.Length == 0)
            {
                return true;
            }

            Span<float> span = tf.AsWritableSpan();
            ClampFloatSimd(span, (float)minValue, (float)maxValue);
            tf.IncrementVersion();
            return true;
        }

        if ((object)tensor is Tensor<double> td)
        {
            if (td.Length == 0)
            {
                return true;
            }

            Span<double> span = td.AsWritableSpan();
            ClampDoubleSimd(span, minValue, maxValue);
            td.IncrementVersion();
            return true;
        }

        return false;
    }

    private static void ClampFloatSimd(Span<float> span, float minVal, float maxVal)
    {
        int length = span.Length;
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
        {
            int width = System.Numerics.Vector<float>.Count;
            int simdLen = length - (length % width);
            var vecs = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(span.Slice(0, simdLen));
            var vMin = new System.Numerics.Vector<float>(minVal);
            var vMax = new System.Numerics.Vector<float>(maxVal);
            for (int v = 0; v < vecs.Length; v++)
            {
                var cur = vecs[v];
                var clamped = System.Numerics.Vector.Min(System.Numerics.Vector.Max(cur, vMin), vMax);
                vecs[v] = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.Equals(cur, cur), clamped, cur);
            }

            i = simdLen;
        }

        for (; i < length; i++)
        {
            float val = span[i];
            if (val < minVal) span[i] = minVal;
            else if (val > maxVal) span[i] = maxVal;
        }
    }

    private static void ClampDoubleSimd(Span<double> span, double minVal, double maxVal)
    {
        int length = span.Length;
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
        {
            int width = System.Numerics.Vector<double>.Count;
            int simdLen = length - (length % width);
            var vecs = System.Runtime.InteropServices.MemoryMarshal.Cast<double, System.Numerics.Vector<double>>(span.Slice(0, simdLen));
            var vMin = new System.Numerics.Vector<double>(minVal);
            var vMax = new System.Numerics.Vector<double>(maxVal);
            for (int v = 0; v < vecs.Length; v++)
            {
                var cur = vecs[v];
                var clamped = System.Numerics.Vector.Min(System.Numerics.Vector.Max(cur, vMin), vMax);
                vecs[v] = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.Equals(cur, cur), clamped, cur);
            }

            i = simdLen;
        }

        for (; i < length; i++)
        {
            double val = span[i];
            if (val < minVal) span[i] = minVal;
            else if (val > maxVal) span[i] = maxVal;
        }
    }

    /// <summary>
    /// PyTorch <c>clip_grad_value_</c>-style element-wise clamp across
    /// every gradient in the tape step's
    /// <see cref="TapeStepContext{T}.Gradients"/> dictionary: each element
    /// is bounded to <c>[-maxValue, +maxValue]</c>. Companion to
    /// <see cref="ApplyTapeGlobalNormGradientClipping"/> — tape-path
    /// optimizers select between them via
    /// <see cref="Models.Options.GradientBasedOptimizerOptions{T,TInput,TOutput}.GradientClippingMethod"/>.
    /// </summary>
    protected static void ApplyTapeValueGradientClipping(
        TapeStepContext<T> context, double maxValue)
    {
        if (maxValue <= 0.0 || double.IsNaN(maxValue) || double.IsInfinity(maxValue)) return;
        CollectSparseClippableGradients(context, out var sparseValues);

        double minValue = -maxValue;
        IEngine? engine = null;
        INumericOperations<T>? numOps = null;
        AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>? noGrad = null;
        try
        {
            void ClampSingleGradient(Tensor<T> grad)
            {
                if (!grad.HasPendingGpuData && TryClampHostSimd(grad, minValue, maxValue))
                {
                    return;
                }

                // Device-resident, strided, or non-float/double fallback: one engine clamp per gradient,
                // written back into each gradient tensor (on the device for a GPU engine).
                if (engine is null || numOps is null)
                {
                    engine = AiDotNetEngine.Current;
                    numOps = MathHelper.GetNumericOperations<T>();
                    noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                }
                T lo = numOps.FromDouble(minValue);
                T hi = numOps.FromDouble(maxValue);
                engine.TensorCopy(engine.TensorClamp(grad, lo, hi), grad);
            }

            foreach (var kvp in context.Gradients)
            {
                if (kvp.Value is { Length: > 0 } grad)
                    ClampSingleGradient(grad);
            }
            if (sparseValues is not null)
            {
                for (int i = 0; i < sparseValues.Count; i++)
                    ClampSingleGradient(sparseValues[i]);
            }
        }
        finally
        {
            noGrad?.Dispose();
        }
    }

    /// <summary>
    /// The global squared gradient norm for <see cref="ComputeGradientNormEveryStep"/>: summed in double on the host
    /// for host-current gradients, and by one device sum of squares (whose scalar is read back) for gradients still
    /// pending on a GPU.
    /// </summary>
    private static double MonitoringGlobalGradientSquaredNorm(TapeStepContext<T> context)
        => MonitoringDenseGradientSquaredNorm(context) + MonitoringSparseEmbeddingSquaredNorm(context);

    /// <summary>
    /// The squared norm of the sparse embedding gradients the step has not densified (the second gradient form the
    /// clip also covers, see <see cref="CollectSparseClippableGradients"/>), without changing the gradients the optimizer receives.
    /// Rows that occur once contribute their value rows; a parameter whose rows repeat is coalesced (summed per row)
    /// on a local dense copy before squaring, since its gradient row is the sum of its contributions.
    /// </summary>
    private static double MonitoringSparseEmbeddingSquaredNorm(TapeStepContext<T> context)
    {
        double sum = 0.0;
        foreach (var param in context.Parameters)
        {
            // A parameter with a dense gradient already counts it there (the dense entry takes priority).
            if (!SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param)) continue;
            var sparse = DifferentiableOps.GetSparseEmbeddingGradsFor(param);
            if (sparse is null || sparse.Count == 0) continue;
            if (SparseEmbeddingOptimizerHelpers.HasDuplicateRows(sparse))
            {
                var engine = AiDotNetEngine.Current;
                var coalesced = sparse[0].ToDense(engine);
                for (int i = 1; i < sparse.Count; i++)
                    coalesced = engine.TensorAdd(coalesced, sparse[i].ToDense(engine));
                sum += SparseEmbeddingOptimizerHelpers.SumOfSquares(coalesced);
                continue;
            }

            foreach (var contribution in sparse)
                if (contribution.NumIndices > 0 && contribution.Values is { Length: > 0 } values)
                    sum += SparseEmbeddingOptimizerHelpers.SumOfSquares(values);
        }
        return sum;
    }

    [AiDotNet.Attributes.ScalarKernel("Opt-in monitoring norm: host fallback for gradients the SIMD sum of squares does not cover")]
    private static double MonitoringDenseGradientSquaredNorm(TapeStepContext<T> context)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        double sum = 0.0;
        bool devicePending = false;
        foreach (var kvp in context.Gradients)
        {
            var grad = kvp.Value;
            if (grad is null || grad.Length == 0) continue;
            if (grad.HasPendingGpuData)
            {
                devicePending = true;
                continue;
            }
            sum += HostSumOfSquares(grad, numOps);
        }

        if (!devicePending) return sum;

        if (typeof(T) == typeof(float) && AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
        {
            var deviceGrads = new List<Tensor<float>>();
            foreach (var kvp in context.Gradients)
                if (kvp.Value is { Length: > 0, HasPendingGpuData: true } pending) deviceGrads.Add((Tensor<float>)(object)pending);
            using var deviceSum = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryGradientSumOfSquares(deviceGrads);
            if (deviceSum is not null)
                return deviceSum.IsFinite ? sum + deviceSum.TotalNormSquared
                    : deviceSum.NanCount > 0 ? double.NaN : double.PositiveInfinity;
        }

        // No device reduction available: read the pending gradients back.
        foreach (var kvp in context.Gradients)
        {
            var grad = kvp.Value;
            if (grad is null || grad.Length == 0 || !grad.HasPendingGpuData) continue;
            sum += HostSumOfSquares(grad, numOps);
        }
        return sum;
    }

    [AiDotNet.Attributes.ScalarKernel("Opt-in monitoring norm: host fallback for gradients the SIMD sum of squares does not cover")]
    private static double HostSumOfSquares(Tensor<T> grad, INumericOperations<T> numOps)
    {
        if (TrySumOfSquaresHostSimd(grad, out double sq)) return sq;
        var span = (grad.IsContiguous ? grad : grad.Contiguous()).AsSpan();
        double sum = 0.0;
        for (int i = 0; i < span.Length; i++)
        {
            double v = numOps.ToDouble(span[i]);
            sum += v * v;
        }
        return sum;
    }

    /// <summary>
    /// PyTorch GradScaler-style anomaly probe across every gradient in the tape
    /// step's <see cref="TapeStepContext{T}.Gradients"/> dictionary: returns
    /// <c>true</c> if any element is NaN or ±Inf. Tape-path optimizers should
    /// SKIP the entire <see cref="Step(TapeStepContext{T})"/> when this returns
    /// <c>true</c> — Adam-family updates with NaN/Inf gradients permanently
    /// poison the m/v moment accumulators, after which every subsequent step
    /// produces NaN weights. The narrow trigger is single-sample memorization
    /// where <c>v_hat</c> collapses toward 0 after loss converges, paired with
    /// even a tiny non-zero <c>m_hat</c> producing a float-cliff NaN gradient
    /// at one specific step (HopeNetwork verified empirically — finite for
    /// the first 9 steps, then NaN at step ~10).
    /// </summary>
    protected static bool HasAnomalousTapeGradients(TapeStepContext<T> context)
    {
        // Never force a blocking device-to-host sync while capturing a static-shape CUDA Graph: during capture the
        // device reduction (and any engine-side finiteness reduction that reads a scalar back) is skipped, but
        // gradients whose host backing is already current are still checked on host, which needs no sync. Host-side
        // optimizers that materialize device gradients themselves (ScaledAdam) check what they materialize; see
        // IsGraphCaptureActive.
        bool capturing = IsGraphCaptureActive;
        // Sparse embedding rows are consumed by the step but are not in context.Gradients.
        if (HasAnomalousSparseGradients(context, capturing)) return true;
        // GPU engine: when any gradient is pending on device, run one device sum of squares over every gradient and
        // read one scalar back. When all gradients are already host-current (!HasPendingGpuData), check them in SIMD
        // on host without launching a GPU kernel or forcing a D2H sync.
        if (!capturing && AnyTapeGradientHasPendingGpuData(context) && DeviceTapeGradients(context) is { } deviceGrads)
        {
            using var deviceSum = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryGradientSumOfSquares(deviceGrads);
            if (deviceSum is not null && deviceSum.IsFinite) return false;
        }

        foreach (var kvp in context.Gradients)
        {
            var grad = kvp.Value;
            if (grad is null) continue;
            if (capturing && grad.HasPendingGpuData) continue;
            // When host backing is already current, a double sum of squares is finite whenever all elements are finite
            // (and for float, squares never overflow double so non-finite iff an element is NaN/Inf).
            if (!grad.HasPendingGpuData && TrySumOfSquaresHostSimd(grad, out double sq))
            {
                if (!double.IsNaN(sq) && !double.IsInfinity(sq)) continue;
                if (typeof(T) == typeof(float) || double.IsNaN(sq)) return true;
            }
            if (grad.Length == 0 || capturing) continue;
            using var finiteMask = AiDotNetEngine.Current.TensorIsFinite(grad);
            if (AiDotNetEngine.Current.TensorMinValue(finiteMask) == AiDotNet.Tensors.Bit.False) return true;
        }
        return false;
    }

    private static bool HasAnomalousSparseGradients(TapeStepContext<T> context, bool capturing)
    {
        CollectSparseClippableGradients(context, out var sparseValues);
        if (sparseValues is null) return false;
        foreach (var values in sparseValues)
        {
            if (capturing && values.HasPendingGpuData) continue;
            if (!values.HasPendingGpuData && TrySumOfSquaresHostSimd(values, out double sq))
            {
                if (!double.IsNaN(sq) && !double.IsInfinity(sq)) continue;
                if (typeof(T) == typeof(float) || double.IsNaN(sq)) return true;
            }
            if (values.Length == 0 || capturing) continue;
            using var finiteMask = AiDotNetEngine.Current.TensorIsFinite(values);
            if (AiDotNetEngine.Current.TensorMinValue(finiteMask) == AiDotNet.Tensors.Bit.False) return true;
        }
        return false;
    }

    /// <summary>
    /// Whether a static-shape CUDA Graph capture or compiled graph trace is active, during which
    /// <see cref="HasAnomalousTapeGradients"/> skips every check that would read a device value back.
    /// </summary>
    private protected static bool IsGraphCaptureActive
        => AiDotNet.NeuralNetworks.GraphCaptureCompatibility.IsActive
           || AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive;

    /// <summary>
    /// Updates the options for the gradient-based optimizer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method allows you to change the settings of the optimizer
    /// while it's running. It's like adjusting your hiking strategy mid-journey based on the terrain you encounter.
    /// </para>
    /// </remarks>
    /// <param name="options">The new options to apply to the optimizer.</param>
    protected override void UpdateOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        if (options is GradientBasedOptimizerOptions<T, TInput, TOutput> gradientOptions)
        {
            GradientOptions = gradientOptions;
            _schedulerStepMode = gradientOptions.SchedulerStepMode;
        }
    }

    #region GPU Optimizer Support

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Override this in derived classes that have GPU kernel implementations.
    /// The base class returns false since it has no specific GPU kernel.</para>
    /// </remarks>
    public virtual bool SupportsGpuUpdate => false;

    private readonly GpuOptimizerScalarBuffer _gpuScalarBuffer = new();

    /// <summary>Gets the fixed-address GPU scalar buffer carrying per-step optimizer hyperparameters and anomaly flags.</summary>
    internal IGpuBuffer? GpuScalarStateBuffer => _gpuScalarBuffer.DeviceBuffer;

    /// <summary>
    /// Disposes GPU-allocated optimizer state.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The base implementation frees the buffers its GPU step cached.
    /// Derived classes with multiple state buffers should override.</para>
    /// </remarks>
    public virtual void DisposeGpuState()
    {
        ReleaseStepGraphs();
        _gpuScalarBuffer.Dispose();
        DisposeCachedGpuBuffersCore();
        SetLastDeviceGradientNorm(null);
    }

    private readonly Dictionary<Tensor<T>, (IGpuBuffer Buffer, IDirectGpuBackend Backend)> _cachedGpuGradBuffers =
        new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly List<ConcurrentDictionary<Tensor<T>, Tensor<T>>> _trackedOptimizerStateTables = new();
    private readonly object _cachedGpuGradBuffersLock = new();

    private protected virtual void DisposeCachedGpuBuffersCore()
    {
        DisposeCachedGpuGradBuffers();
        DisposeTrackedOptimizerStateTables();
    }

    private void TrackOptimizerStateTable(ConcurrentDictionary<Tensor<T>, Tensor<T>> stateTable)
    {
        lock (_cachedGpuGradBuffersLock)
        {
            for (int i = 0; i < _trackedOptimizerStateTables.Count; i++)
            {
                if (ReferenceEquals(_trackedOptimizerStateTables[i], stateTable))
                {
                    return;
                }
            }

            _trackedOptimizerStateTables.Add(stateTable);
        }
    }

    private void DisposeTrackedOptimizerStateTables()
    {
        lock (_cachedGpuGradBuffersLock)
        {
            bool releasedAnyDeviceBuffer = false;
            for (int i = 0; i < _trackedOptimizerStateTables.Count; i++)
            {
                var table = _trackedOptimizerStateTables[i];
                List<(Tensor<T> Key, Tensor<T> State)>? gpuEntries = null;
                foreach (var kvp in table)
                {
                    var stateTensor = kvp.Value;
                    if (stateTensor is not null && (stateTensor.IsGpuResident || stateTensor.HasPendingGpuData))
                    {
                        (gpuEntries ??= new List<(Tensor<T>, Tensor<T>)>()).Add((kvp.Key, stateTensor));
                    }
                }

                if (gpuEntries is null) continue;

                for (int j = 0; j < gpuEntries.Count; j++)
                {
                    var (key, stateTensor) = gpuEntries[j];
                    var hostCopy = new Tensor<T>(stateTensor.ToArray(), (int[])stateTensor._shape.Clone());
                    table[key] = hostCopy;
                    stateTensor.Dispose();
                    releasedAnyDeviceBuffer = true;
                }
            }

            if (releasedAnyDeviceBuffer)
            {
                InvalidateTapeStateFastPathCache();
            }
        }
    }

    private protected void DisposeCachedGpuGradBuffers()
    {
        lock (_cachedGpuGradBuffersLock)
        {
            foreach (var entry in _cachedGpuGradBuffers.Values)
            {
                entry.Buffer?.Dispose();
            }
            _cachedGpuGradBuffers.Clear();
        }
    }

    private static float[] GetExactHostFloatArray(Tensor<float> tensor)
    {
        if (tensor.IsContiguous && tensor._storageOffset == 0)
        {
            if (tensor.HasPendingGpuData)
            {
                _ = tensor.AsSpan();
            }

            var backing = tensor.GetBackingArrayForCacheLookupUnsafe();
            if (backing is not null && backing.Length == tensor.Length)
            {
                return backing;
            }
        }

        // Exactly Length long, without the copy-on-write write guard: the caller uploads it and never writes it.
        return AiDotNet.Tensors.Helpers.ReadOnlyKernelArray.OfExact(tensor.ReadRealized());
    }

    private protected Tensor<T> GetOrCreateShapedOptimizerStateTensor(
        ConcurrentDictionary<Tensor<T>, Tensor<T>> stateTable,
        Tensor<T> param,
        bool createStateOnDevice)
    {
        TrackOptimizerStateTable(stateTable);
        if (stateTable.TryGetValue(param, out var existing))
        {
            if (existing._shape.SequenceEqual(param._shape))
            {
                return existing;
            }

            if (existing.Length == param.Length)
            {
                var reshaped = new Tensor<T>(param._shape);
                existing.AsSpan().CopyTo(reshaped.AsWritableSpan());
                if (existing._ownsGpuBuffer)
                {
                    existing._gpuBuffer?.Dispose();
                    existing._ownsGpuBuffer = false;
                }

                stateTable[param] = reshaped;
                return reshaped;
            }

            if (existing._ownsGpuBuffer)
            {
                existing._gpuBuffer?.Dispose();
                existing._ownsGpuBuffer = false;
            }
        }

        var created = CreateOptimizerStateTensor(param._shape, createStateOnDevice);
        stateTable[param] = created;
        return created;
    }

    private static void MarkGpuTensorUpdated(IDirectGpuBackend backend, Tensor<float> tensor)
        => GradientBasedOptimizerGpuStepBatch.RecordTensorUpdated(backend, tensor);

    private static void CommitGpuParameterUpdated(
        AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine,
        IDirectGpuBackend gpuBackend,
        Tensor<float> pf,
        IGpuBuffer buffer)
        => GradientBasedOptimizerGpuStepBatch.RecordParameterUpdated(gpuEngine, gpuBackend, pf, buffer);

    /// <summary>
    /// Executes a whole-parameter-list ("foreach") GPU update for all eligible parameters in <paramref name="context"/>,
    /// returning the updated parameter set so the subclass's fallback loop skips them, or <c>null</c> if unavailable.
    /// </summary>
    private protected HashSet<Tensor<T>>? TryExecuteGpuListStep(
        TapeStepContext<T> context,
        string listStepName,
        int stateCount,
        GpuListOptimizerStep<T>.StateResolver resolveStates,
        params object[] scalarArguments)
        => GpuListOptimizerStep<T>.TryApply(
            context, Engine, listStepName, stateCount, resolveStates, scalarArguments);

    private static IGpuBuffer EnsureGpuMomentResident(
        AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine,
        IDirectGpuBackend gpuBackend,
        Tensor<float> moment)
    {
        if (moment._gpuBuffer is not null
            && moment._gpuBuffer.Handle != IntPtr.Zero
            && (moment._gpuBackend is null || ReferenceEquals(moment._gpuBackend, gpuBackend))
            && moment._gpuBuffer.Size >= moment.Length
            && (moment.HasPendingGpuData || moment._gpuBufferVersion == moment.GpuCacheVersion))
        {
            var existing = moment.TryGetGpuBuffer();
            if (existing is not null)
            {
                return existing;
            }
        }
        else if (moment._gpuBuffer is null && moment.OffloadDevicePointer != IntPtr.Zero)
        {
            var offload = moment.TryGetGpuBuffer();
            if (offload is not null && offload.Size >= moment.Length)
            {
                return offload;
            }
        }

        moment.EnsureOwnedForDeviceWrite();
        float[] hostData = GetExactHostFloatArray(moment);
        var previousOwned = moment._ownsGpuBuffer ? moment._gpuBuffer : null;
        var allocated = gpuBackend.AllocateBuffer(hostData);
        moment._ownsGpuBuffer = true;
        gpuEngine.BindResidentBuffer(moment, allocated, gpuBackend);
        if (previousOwned is { } prevBuf && !ReferenceEquals(prevBuf, allocated))
        {
            prevBuf.Dispose();
        }

        return allocated;
    }

    // ---- Device step graphs -------------------------------------------------------------------------------------------
    // An optimizer whose device work is a fixed op sequence for a given set of host decisions (its plan key) records that
    // work once as a device graph and replays it as one launch: the per-op host cost (launch, allocation, bookkeeping) of
    // an unfused update is paid once per plan instead of once per step.
    private const int MaxStepGraphs = 16;
    private readonly Dictionary<string, StepGraph> _stepGraphs = new(StringComparer.Ordinal);
    private bool _stepGraphsDisabled;

    /// <summary>When false, <see cref="RunDeviceStep"/> always runs its work eagerly (tests compare the two).</summary>
    internal bool StepGraphsEnabled { get; set; } = true;

    /// <summary>Plans recorded as device graphs and graph replays so far (diagnostics).</summary>
    internal int StepGraphCount => _stepGraphs.Values.Count(g => g.Exec != IntPtr.Zero);

    /// <summary>Device step graph replays so far (diagnostics).</summary>
    internal long StepGraphReplays { get; private set; }

    private sealed class StepGraph
    {
        public IntPtr Exec;
        public int EagerRuns;
        public Tensor<T>[] Bound = Array.Empty<Tensor<T>>();
    }


    private readonly Dictionary<string, Tensor<T>> _stepStaging = new(StringComparer.Ordinal);
    private int _stepStagingCursor;

    /// <summary>Starts a step's input staging (see <see cref="StageStepInput"/>).</summary>
    private protected void BeginStepStaging() => _stepStagingCursor = 0;

    /// <summary>
    /// The tensor a step's device work should read for <paramref name="input"/> (a gradient, a captured statistic): when the
    /// work may run as a recorded device graph, a copy in a buffer the optimizer owns, refreshed on the device each step,
    /// so the graph always reads a fixed address that holds this step's value whoever produced it; otherwise the input.
    /// </summary>
    private protected Tensor<T> StageStepInput(Tensor<T> input)
    {
        if (!StepGraphsEnabled || _stepGraphsDisabled || typeof(T) != typeof(float)
            || Engine is not AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
            return input;
        // One slot per (position in the step, shape): steps of different batch sizes each keep their own fixed buffers.
        string key = (_stepStagingCursor++).ToString(System.Globalization.CultureInfo.InvariantCulture) + ":"
            + string.Join("x", input._shape);
        if (!_stepStaging.TryGetValue(key, out var slot))
        {
            // With the graph table full, a plan not recorded yet runs eagerly and needs no fixed address; a recorded plan
            // found its slots above. So no buffer is allocated (and kept) for a step that can never be replayed.
            if (_stepGraphs.Count >= MaxStepGraphs) return input;
            _stepStaging[key] = slot = CreateOptimizerStateTensor((int[])input._shape.Clone(), true);
        }
        Engine.TensorCopy(input.IsContiguous ? input : input.Contiguous(), slot);
        return slot;
    }

    /// <summary>
    /// Runs one step's device work. On a CUDA engine the work for a plan key seen before is recorded as a device graph (on
    /// a step that applies it, so the update still happens exactly once) and replayed as a single launch afterwards.
    /// </summary>
    /// <param name="planKey">Identifies the host decisions the work encodes: equal keys must issue the same op sequence.
    /// Values that change from step to step must reach the work through tensors set with <see cref="SetStepScalar"/>.</param>
    /// <param name="bound">Every input tensor the work reads (staged inputs, step scalars); a different tensor object in
    /// any slot re-records.</param>
    /// <param name="parameters">The parameters the work updates in place.</param>
    /// <param name="state">The optimizer state the work writes.</param>
    /// <param name="work">The device work: engine ops only, no host reads or host-side decisions.</param>
    private protected void RunDeviceStep(string planKey, IReadOnlyList<Tensor<T>> bound, IReadOnlyList<Tensor<T>> parameters,
        IReadOnlyList<Tensor<T>> state, Action work)
    {
        if (!StepGraphsEnabled || _stepGraphsDisabled || typeof(T) != typeof(float)
            || Engine is not AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine
            || !gpuEngine.SupportsInferenceGraphCapture || gpuEngine.GetBackend() is not { } gpuBackend)
        {
            work();
            return;
        }

        if (!_stepGraphs.TryGetValue(planKey, out var graph))
        {
            if (_stepGraphs.Count >= MaxStepGraphs)
            {
                using (GradientBasedOptimizerGpuStepBatch.Begin(gpuEngine)) work();
                return;
            }
            _stepGraphs[planKey] = graph = new StepGraph();
        }
        if (graph.Exec != IntPtr.Zero && !SameTensors(graph.Bound, bound))
            DestroyStepGraph(gpuEngine, graph);

        if (graph.Exec != IntPtr.Zero)
        {
            using (GradientBasedOptimizerGpuStepBatch.Begin(gpuEngine))
            {
                // Enqueued without the host barrier LaunchGpuGraph adds: the recorded step reads and writes only
                // buffers on the engine's stream (its own forks rejoin before the recording ends), so stream order
                // already puts it after the backward that produced its inputs and before anything that reads its
                // results, and a host read synchronizes the stream itself. The barrier made every step wait for the
                // device to drain, so the host could not queue the next step's forward while this one ran.
                if (gpuBackend is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend cudaBackend)
                    cudaBackend.EnqueueCapturedGraph(graph.Exec);
                else
                    gpuEngine.LaunchGpuGraph(graph.Exec);
                foreach (var p in parameters)
                {
                    var pf = (Tensor<float>)(object)p;
                    if (pf.TryGetGpuBuffer() is { } buffer) CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, buffer);
                }
                foreach (var t in state) MarkGpuTensorUpdated(gpuBackend, (Tensor<float>)(object)t);
            }
            StepGraphReplays++;
            return;
        }

        // First sight of a plan: lazily created state and constants settle on an ordinary eager run.
        if (graph.EagerRuns++ == 0)
        {
            using (GradientBasedOptimizerGpuStepBatch.Begin(gpuEngine)) work();
            return;
        }

        // Second sight: this step's update runs on the capture path (binding the buffers the graph will name), then the
        // same work is recorded without executing.
        gpuEngine.BeginGraphLifetime();
        IntPtr exec = IntPtr.Zero;
        bool updated = false;
        try
        {
            using (GradientBasedOptimizerGpuStepBatch.Begin(gpuEngine))
            using (gpuEngine.EnterCompiledCapturePath())
            {
                gpuEngine.BeginInferenceCapture();
                try
                {
                    work();
                    updated = true;
                    exec = gpuEngine.CaptureGpuGraph(work);
                }
                finally
                {
                    gpuEngine.EndInferenceCapture();
                }
            }
        }
        catch (Exception ex) when (updated && ex is NotSupportedException or InvalidOperationException)
        {
            // Only the recording failed: this step's update has already been applied, so the step continues eagerly.
            System.Diagnostics.Trace.TraceWarning(
                $"{GetType().Name}: recording the optimizer step as a device graph failed ({ex.GetType().Name}: {ex.Message}); " +
                "steps run eagerly from now on.");
            exec = IntPtr.Zero;
        }
        catch
        {
            // The update itself failed (or a failure the recording cannot recover from): end the graph lifetime this
            // method began and let the failure reach the caller, as an eager step's would.
            gpuEngine.EndGraphLifetime();
            throw;
        }
        if (exec == IntPtr.Zero)
        {
            // The work is not capturable on this engine: every step runs it eagerly from here.
            gpuEngine.EndGraphLifetime();
            _stepGraphsDisabled = true;
            ReleaseStepGraphs();
            return;
        }
        graph.Exec = exec;
        graph.Bound = bound.ToArray();
    }

    /// <summary>Frees every recorded device step graph (on a reset, or when the options the work bakes in change).</summary>
    private protected void ReleaseStepGraphs()
    {
        if (Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine)
            foreach (var graph in _stepGraphs.Values) DestroyStepGraph(gpuEngine, graph);
        _stepGraphs.Clear();
        // The staging buffers existed for the graphs to read at fixed addresses; with the graphs gone nothing names them.
        foreach (var staged in _stepStaging.Values)
            staged.Dispose();
        _stepStaging.Clear();
    }

    private static void DestroyStepGraph(AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine, StepGraph graph)
    {
        if (graph.Exec == IntPtr.Zero) return;
        gpuEngine.DestroyGpuGraph(graph.Exec);
        gpuEngine.EndGraphLifetime();
        graph.Exec = IntPtr.Zero;
        graph.EagerRuns = 0;
        graph.Bound = Array.Empty<Tensor<T>>();
    }

    private static bool SameTensors(Tensor<T>[] recorded, IReadOnlyList<Tensor<T>> current)
    {
        if (recorded.Length != current.Count) return false;
        for (int i = 0; i < recorded.Length; i++)
            if (!ReferenceEquals(recorded[i], current[i])) return false;
        return true;
    }

    /// <summary>
    /// Sets a per-step scalar that device ops read (a learning-rate multiplier, a step-dependent coefficient). The value lives
    /// in a tensor rather than in an op's scalar argument, and a device copy already bound is rewritten in place, so a step
    /// recorded once as a device graph reads the current value on every replay.
    /// </summary>
    private protected void SetStepScalar(Tensor<T> scalar, double value)
    {
        scalar.AsWritableSpan()[0] = NumOps.FromDouble(value);
        scalar.MarkModified();
        // Bound to a stable device buffer and rewritten in place: an upload inside a graph capture would abort it.
        if (typeof(T) == typeof(float) && Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine)
            gpuEngine.EnsureResidentInput((Tensor<float>)(object)scalar);
    }

    /// <summary>
    /// <paramref name="parameter"/> −= <paramref name="delta"/> on the device, for an optimizer whose update is a
    /// computed step rather than a fused kernel: the parameter's device buffer is written in place and its host copy
    /// marked stale, so the step result is never pulled back to the host (a stream synchronization that stalls the
    /// training step behind all queued work). False when the engine or parameter has no device buffer; the caller then
    /// updates on the host.
    /// </summary>
    private protected bool TrySubtractFromParameterOnDevice(Tensor<T> parameter, Tensor<T> delta)
    {
        if (typeof(T) != typeof(float) || parameter.Length != delta.Length
            || Engine is not AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine
            || gpuEngine.GetBackend() is not { } gpuBackend)
            return false;
        var pf = (Tensor<float>)(object)parameter;
        var df = (Tensor<float>)(object)delta;
        if (!df.IsContiguous) df = df.Contiguous();
        try
        {
            var pBuf = gpuEngine.AcquireParameterBuffer(pf, out _);
            if (pBuf is null && (pf.OffloadDevicePointer != IntPtr.Zero || pf.HasPendingGpuData || pf._gpuBufferVersion == pf.GpuCacheVersion))
                pBuf = pf.TryGetGpuBuffer();
            if (pBuf is null) return false;
            var dBuf = ResolveOrUploadGpuGradientBuffer(gpuBackend, parameter, df);
            gpuBackend.Subtract(pBuf, dBuf, pBuf, pf.Length);
            CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, pBuf);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    private protected IGpuBuffer ResolveOrUploadGpuGradientBuffer(
        IDirectGpuBackend gpuBackend,
        Tensor<T> paramKey,
        Tensor<float> gf)
    {
        if (gf._gpuBuffer is not null
            && gf._gpuBuffer.Handle != IntPtr.Zero
            && (gf._gpuBackend is null || ReferenceEquals(gf._gpuBackend, gpuBackend))
            && gf._gpuBuffer.Size >= gf.Length
            && (gf.HasPendingGpuData || gf._gpuBufferVersion == gf.GpuCacheVersion))
        {
            var existing = gf.TryGetGpuBuffer();
            if (existing is not null)
            {
                return existing;
            }
        }
        else if (gf._gpuBuffer is null && gf.OffloadDevicePointer != IntPtr.Zero)
        {
            var offload = gf.TryGetGpuBuffer();
            if (offload is not null && offload.Size >= gf.Length)
            {
                return offload;
            }
        }

        float[] gHost = GetExactHostFloatArray(gf);
        lock (_cachedGpuGradBuffersLock)
        {
            if (_cachedGpuGradBuffers.TryGetValue(paramKey, out var cached)
                && ReferenceEquals(cached.Backend, gpuBackend)
                && cached.Buffer.Handle != IntPtr.Zero
                && cached.Buffer.Size == gHost.Length)
            {
                gpuBackend.UploadBufferInPlace(gHost, cached.Buffer);
                return cached.Buffer;
            }

            cached.Buffer?.Dispose();
            var allocated = gpuBackend.AllocateBuffer(gHost);
            _cachedGpuGradBuffers[paramKey] = (allocated, gpuBackend);
            return allocated;
        }
    }

    private protected bool TryExecuteGpuAdamOrAdamWStep(
        AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine,
        IDirectGpuBackend gpuBackend,
        Tensor<T> paramKey,
        Tensor<float> pf,
        Tensor<float> gf,
        Tensor<float> mf,
        Tensor<float> vf,
        float learningRate,
        float beta1,
        float beta2,
        float epsilon,
        float weightDecay,
        int step,
        bool decoupledWeightDecay)
    {
        if (pf.Length != gf.Length || mf.Length != pf.Length || vf.Length != pf.Length || step < 1)
        {
            return false;
        }

        // The kernel works in float. A beta just below one (0.999999999 passes validation) arrives here as exactly
        // 1f, where the bias correction 1 - beta^t is 0 and the step is 0 / 0. The callers' tensor paths keep the
        // betas in double, so they take that configuration.
        if (!(beta1 < 1f) || !(beta2 < 1f))
        {
            return false;
        }

        if (pf.Length == 0)
        {
            return true;
        }

        using var __gpuOp = gpuEngine.EnterGpuOp();
        try
        {
            var mBuf = EnsureGpuMomentResident(gpuEngine, gpuBackend, mf);
            var vBuf = EnsureGpuMomentResident(gpuEngine, gpuBackend, vf);
            var gBuf = ResolveOrUploadGpuGradientBuffer(gpuBackend, paramKey, gf);

            pf.EnsureOwnedForDeviceWrite();
            if (AiDotNet.Tensors.Engines.DirectGpuTensorEngine.IsFlatParameterView(pf))
            {
                var flatViewBuf = gpuEngine.AcquireParameterBuffer(pf, out _);
                if (flatViewBuf is not null)
                {
                    if (decoupledWeightDecay)
                        gpuBackend.AdamWUpdate(flatViewBuf, gBuf, mBuf, vBuf, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
                    else
                        gpuBackend.AdamUpdate(flatViewBuf, gBuf, mBuf, vBuf, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
                    MarkGpuTensorUpdated(gpuBackend, mf);
                    MarkGpuTensorUpdated(gpuBackend, vf);
                    CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, flatViewBuf);
                    if (decoupledWeightDecay) GpuLaunchProbe.OnAdamWDispatch();
                    return true;
                }

                if (gpuEngine.TryStageFlatParameter(pf) is { } staged)
                {
                    using (staged)
                    {
                        if (decoupledWeightDecay)
                            gpuBackend.AdamWUpdate(staged.Staged, gBuf, mBuf, vBuf, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
                        else
                            gpuBackend.AdamUpdate(staged.Staged, gBuf, mBuf, vBuf, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
                        gpuBackend.Copy(staged.Staged, 0, staged.FlatBuffer, staged.Offset, pf.Length);
                    }
                    MarkGpuTensorUpdated(gpuBackend, mf);
                    MarkGpuTensorUpdated(gpuBackend, vf);
                    CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, staged.FlatBuffer);
                    if (decoupledWeightDecay) GpuLaunchProbe.OnAdamWDispatch();
                    return true;
                }

                return false;
            }

            var pBuf = gpuEngine.AcquireParameterBuffer(pf, out _);
            if (pBuf is null && (pf.OffloadDevicePointer != IntPtr.Zero || pf.HasPendingGpuData || pf._gpuBufferVersion == pf.GpuCacheVersion))
            {
                pBuf = pf.TryGetGpuBuffer();
            }

            if (pBuf is null)
            {
                return false;
            }

            if (decoupledWeightDecay)
                gpuBackend.AdamWUpdate(pBuf, gBuf, mBuf, vBuf, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
            else
                gpuBackend.AdamUpdate(pBuf, gBuf, mBuf, vBuf, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);

            MarkGpuTensorUpdated(gpuBackend, mf);
            MarkGpuTensorUpdated(gpuBackend, vf);
            CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, pBuf);
            if (decoupledWeightDecay) GpuLaunchProbe.OnAdamWDispatch();
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    /// <summary>
    /// Applies <c>param := decay * param + scale * update</c> to a parameter in place, on the device when the
    /// parameter and the update live there, and through engine operations otherwise.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For optimizers whose update direction comes from engine operations rather than one fused kernel (Muon's
    /// Newton-Schulz orthogonalization, for example). The direction is then already a device result, but a parameter
    /// is not resident in its own right, so <c>TensorSubtractInPlace(param, delta)</c> took the engine's host path:
    /// it downloaded the delta and synchronized the stream for every matrix on every step. Writing the parameter's
    /// device buffer the way the fused Adam step does keeps the whole update on the device.
    /// </para>
    /// <para>
    /// <paramref name="decay"/> carries decoupled weight decay (<c>1 - lr * wd</c>); pass 1 for none.
    /// </para>
    /// </remarks>
    /// <param name="param">The parameter tensor. The joined tensor of a model without live parameters is a scratch copy: it
    /// takes the engine path, so it never claims a persistent device buffer.</param>
    /// <param name="update">The update direction, the same length as <paramref name="param"/>.</param>
    /// <param name="decay">The factor the parameter is multiplied by before the update is added.</param>
    /// <param name="scale">The factor the update is multiplied by (negative for a descent step).</param>
    private protected void ApplyScaledParameterUpdateInPlace(
        Tensor<T> param, Tensor<T> update, double decay, double scale)
    {
        if (param.Length != update.Length)
            throw new ArgumentException(
                $"The update has {update.Length} values but the parameter has {param.Length}.", nameof(update));
        if (param.Length == 0) return;

        if (!StepsJoinedParameters && TryApplyScaledParameterUpdateOnGpu(param, update, (float)decay, (float)scale)) return;

        var engine = Engine;
        if (decay != 1.0)
            engine.TensorSubtractInPlace(param, engine.TensorMultiplyScalar(param, NumOps.FromDouble(1.0 - decay)));
        engine.TensorSubtractInPlace(param, engine.TensorMultiplyScalar(update, NumOps.FromDouble(-scale)));
    }

    private bool TryApplyScaledParameterUpdateOnGpu(Tensor<T> param, Tensor<T> update, float decay, float scale)
    {
        if (typeof(T) != typeof(float)
            || AiDotNetEngine.Current is not AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine
            || gpuEngine.GetBackend() is not { } gpuBackend
            || param is not Tensor<float> pf
            || update is not Tensor<float> uf
            || !uf.IsContiguous
            || float.IsNaN(decay) || float.IsInfinity(decay) || float.IsNaN(scale) || float.IsInfinity(scale))
        {
            return false;
        }

        using var __gpuOp = gpuEngine.EnterGpuOp();
        try
        {
            // Keyed by the parameter: a host-only update is uploaded into the per-parameter staging buffer, which
            // the gradient no longer needs once the update direction has been computed from it.
            var uBuf = ResolveOrUploadGpuGradientBuffer(gpuBackend, param, uf);

            pf.EnsureOwnedForDeviceWrite();
            if (AiDotNet.Tensors.Engines.DirectGpuTensorEngine.IsFlatParameterView(pf))
            {
                var flatViewBuf = gpuEngine.AcquireParameterBuffer(pf, out _);
                if (flatViewBuf is not null)
                {
                    gpuBackend.AddScaled(flatViewBuf, uBuf, flatViewBuf, decay, scale, pf.Length);
                    CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, flatViewBuf);
                    return true;
                }

                if (gpuEngine.TryStageFlatParameter(pf) is { } staged)
                {
                    using (staged)
                    {
                        gpuBackend.AddScaled(staged.Staged, uBuf, staged.Staged, decay, scale, pf.Length);
                        gpuBackend.Copy(staged.Staged, 0, staged.FlatBuffer, staged.Offset, pf.Length);
                    }
                    CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, staged.FlatBuffer);
                    return true;
                }

                return false;
            }

            var pBuf = gpuEngine.AcquireParameterBuffer(pf, out _);
            if (pBuf is null && (pf.OffloadDevicePointer != IntPtr.Zero || pf.HasPendingGpuData || pf._gpuBufferVersion == pf.GpuCacheVersion))
            {
                pBuf = pf.TryGetGpuBuffer();
            }

            if (pBuf is null)
            {
                return false;
            }

            gpuBackend.AddScaled(pBuf, uBuf, pBuf, decay, scale, pf.Length);
            CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, pBuf);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    private protected bool TryExecuteGpuAdamBf16Step(
        AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine,
        IDirectGpuBackend gpuBackend,
        Tensor<T> paramKey,
        Tensor<float> pf,
        Tensor<float> gf,
        IGpuBuffer? mBf16,
        IGpuBuffer? vBf16,
        float learningRate,
        float beta1,
        float beta2,
        float epsilon,
        float weightDecay,
        int step,
        bool decoupledWeightDecay)
    {
        if (mBf16 is null || vBf16 is null || pf.Length != gf.Length || step < 1)
        {
            return false;
        }

        if (pf.Length == 0)
        {
            return true;
        }

        using var __gpuOp = gpuEngine.EnterGpuOp();
        if (gpuBackend is not ICompressedMomentGpuOptimizerBackend cb)
        {
            return false;
        }

        try
        {
            var gBuf = ResolveOrUploadGpuGradientBuffer(gpuBackend, paramKey, gf);
            pf.EnsureOwnedForDeviceWrite();

            if (AiDotNet.Tensors.Engines.DirectGpuTensorEngine.IsFlatParameterView(pf))
            {
                var flatViewBuf = gpuEngine.AcquireParameterBuffer(pf, out _);
                if (flatViewBuf is not null)
                {
                    if (decoupledWeightDecay)
                        cb.AdamWUpdateBf16(flatViewBuf, gBuf, mBf16, vBf16, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
                    else
                        cb.AdamUpdateBf16(flatViewBuf, gBuf, mBf16, vBf16, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
                    CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, flatViewBuf);
                    return true;
                }

                if (gpuEngine.TryStageFlatParameter(pf) is { } staged)
                {
                    using (staged)
                    {
                        if (decoupledWeightDecay)
                            cb.AdamWUpdateBf16(staged.Staged, gBuf, mBf16, vBf16, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
                        else
                            cb.AdamUpdateBf16(staged.Staged, gBuf, mBf16, vBf16, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
                        gpuBackend.Copy(staged.Staged, 0, staged.FlatBuffer, staged.Offset, pf.Length);
                    }
                    CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, staged.FlatBuffer);
                    return true;
                }

                return false;
            }

            var pBuf = gpuEngine.AcquireParameterBuffer(pf, out _);
            if (pBuf is null && (pf.OffloadDevicePointer != IntPtr.Zero || pf.HasPendingGpuData || pf._gpuBufferVersion == pf.GpuCacheVersion))
            {
                pBuf = pf.TryGetGpuBuffer();
            }

            if (pBuf is null)
            {
                return false;
            }

            if (decoupledWeightDecay)
                cb.AdamWUpdateBf16(pBuf, gBuf, mBf16, vBf16, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);
            else
                cb.AdamUpdateBf16(pBuf, gBuf, mBf16, vBf16, learningRate, beta1, beta2, epsilon, weightDecay, step, pf.Length);

            CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, pBuf);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    private protected bool TryExecuteGpuAdam8BitStep(
        AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpuEngine,
        IDirectGpuBackend gpuBackend,
        Tensor<T> paramKey,
        Tensor<float> pf,
        Tensor<float> gf,
        IGpuBuffer? mQ,
        IGpuBuffer? vQ,
        IGpuBuffer? mScales,
        IGpuBuffer? vScales,
        float learningRate,
        float beta1,
        float beta2,
        float epsilon,
        float biasCorrection1,
        float biasCorrection2,
        int blockSize,
        float weightDecay,
        bool decoupledWeightDecay)
    {
        if (mQ is null || vQ is null || mScales is null || vScales is null
            || pf.Length != gf.Length || blockSize <= 0)
        {
            return false;
        }

        if (pf.Length == 0)
        {
            return true;
        }

        using var __gpuOp = gpuEngine.EnterGpuOp();
        var db = gpuBackend as IAdam8BitWeightDecayBackend;
        var cb = gpuBackend as ICompressedMomentGpuOptimizerBackend;
        if (db is null && (Math.Abs(weightDecay) > 0f || cb is null))
        {
            return false;
        }

        try
        {
            int nb = AiDotNet.Tensors.Engines.Gpu.HostCompressedMomentAdam.BlockCount(pf.Length, blockSize);
            var gBuf = ResolveOrUploadGpuGradientBuffer(gpuBackend, paramKey, gf);
            pf.EnsureOwnedForDeviceWrite();

            if (AiDotNet.Tensors.Engines.DirectGpuTensorEngine.IsFlatParameterView(pf))
            {
                var flatViewBuf = gpuEngine.AcquireParameterBuffer(pf, out _);
                if (flatViewBuf is not null)
                {
                    if (db is not null)
                        db.Adam8BitUpdate(flatViewBuf, gBuf, mQ, vQ, mScales, vScales, learningRate, beta1, beta2, epsilon, 1f - beta1, 1f - beta2, biasCorrection1, biasCorrection2, blockSize, pf.Length, nb, weightDecay, decoupledWeightDecay);
                    else if (cb is not null)
                        cb.Adam8BitUpdate(flatViewBuf, gBuf, mQ, vQ, mScales, vScales, learningRate, beta1, beta2, epsilon, 1f - beta1, 1f - beta2, biasCorrection1, biasCorrection2, blockSize, pf.Length, nb);
                    else
                        return false;
                    CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, flatViewBuf);
                    return true;
                }

                if (gpuEngine.TryStageFlatParameter(pf) is { } staged)
                {
                    using (staged)
                    {
                        if (db is not null)
                            db.Adam8BitUpdate(staged.Staged, gBuf, mQ, vQ, mScales, vScales, learningRate, beta1, beta2, epsilon, 1f - beta1, 1f - beta2, biasCorrection1, biasCorrection2, blockSize, pf.Length, nb, weightDecay, decoupledWeightDecay);
                        else if (cb is not null)
                            cb.Adam8BitUpdate(staged.Staged, gBuf, mQ, vQ, mScales, vScales, learningRate, beta1, beta2, epsilon, 1f - beta1, 1f - beta2, biasCorrection1, biasCorrection2, blockSize, pf.Length, nb);
                        else
                            return false;
                        gpuBackend.Copy(staged.Staged, 0, staged.FlatBuffer, staged.Offset, pf.Length);
                    }
                    CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, staged.FlatBuffer);
                    return true;
                }

                return false;
            }

            var pBuf = gpuEngine.AcquireParameterBuffer(pf, out _);
            if (pBuf is null && (pf.OffloadDevicePointer != IntPtr.Zero || pf.HasPendingGpuData || pf._gpuBufferVersion == pf.GpuCacheVersion))
            {
                pBuf = pf.TryGetGpuBuffer();
            }

            if (pBuf is null)
            {
                return false;
            }

            if (db is not null)
                db.Adam8BitUpdate(pBuf, gBuf, mQ, vQ, mScales, vScales, learningRate, beta1, beta2, epsilon, 1f - beta1, 1f - beta2, biasCorrection1, biasCorrection2, blockSize, pf.Length, nb, weightDecay, decoupledWeightDecay);
            else if (cb is not null)
                cb.Adam8BitUpdate(pBuf, gBuf, mQ, vQ, mScales, vScales, learningRate, beta1, beta2, epsilon, 1f - beta1, 1f - beta2, biasCorrection1, biasCorrection2, blockSize, pf.Length, nb);
            else
                return false;

            CommitGpuParameterUpdated(gpuEngine, gpuBackend, pf, pBuf);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    #endregion

    /// <summary>
    /// Everything a line search along one direction needs, gathered so both phases of the strong
    /// Wolfe search can share it without a dozen parameters each.
    /// </summary>
    protected sealed class LineSearchProblem
    {
        public LineSearchProblem(
            Vector<T> current,
            Vector<T> direction,
            T objectiveAtCurrent,
            Func<Vector<T>, (T objective, Vector<T> gradient)> objectiveAndGradient,
            Func<Vector<T>, Vector<T>>? projection,
            int parameterCount,
            double sufficientDecreaseConstant,
            double curvatureConstant,
            double valueAtZero,
            double slopeAtZero)
        {
            Current = current;
            Direction = direction;
            ObjectiveAtCurrent = objectiveAtCurrent;
            ObjectiveAndGradient = objectiveAndGradient;
            Projection = projection;
            ParameterCount = parameterCount;
            SufficientDecreaseConstant = sufficientDecreaseConstant;
            CurvatureConstant = curvatureConstant;
            ValueAtZero = valueAtZero;
            SlopeAtZero = slopeAtZero;
        }

        /// <summary>The point the search starts from.</summary>
        public Vector<T> Current { get; }

        /// <summary>The search direction, which must point downhill.</summary>
        public Vector<T> Direction { get; }

        /// <summary>The objective at <see cref="Current"/>.</summary>
        public T ObjectiveAtCurrent { get; }

        /// <summary>The caller's objective.</summary>
        public Func<Vector<T>, (T objective, Vector<T> gradient)> ObjectiveAndGradient { get; }

        /// <summary>Maps a trial point back into the feasible set, when there is one.</summary>
        public Func<Vector<T>, Vector<T>>? Projection { get; }

        /// <summary>How many variables the problem has.</summary>
        public int ParameterCount { get; }

        /// <summary>The constant c1 in the sufficient-decrease condition.</summary>
        public double SufficientDecreaseConstant { get; }

        /// <summary>The constant c2 in the Wolfe curvature condition.</summary>
        public double CurvatureConstant { get; }

        /// <summary>The objective where the search starts, as a plain double.</summary>
        public double ValueAtZero { get; }

        /// <summary>The slope along the direction at the start. Negative for a descent direction.</summary>
        public double SlopeAtZero { get; }

        /// <summary>Whether a trial step meets the sufficient-decrease condition.</summary>
        public bool HasSufficientDecrease(double step, double value)
            => value <= ValueAtZero + SufficientDecreaseConstant * step * SlopeAtZero;

        /// <summary>Whether a trial step meets the strong Wolfe curvature condition.</summary>
        public bool HasFlatEnoughSlope(double slope)
            => Math.Abs(slope) <= -CurvatureConstant * SlopeAtZero;
    }

    /// <summary>One point along the search direction, with everything measured there.</summary>
    protected readonly struct LineSearchTrial
    {
        public LineSearchTrial(Vector<T> point, T objective, Vector<T> gradient, double value, double slope)
        {
            Point = point;
            Objective = objective;
            Gradient = gradient;
            Value = value;
            Slope = slope;
        }

        /// <summary>The trial point.</summary>
        public Vector<T> Point { get; }

        /// <summary>The objective there.</summary>
        public T Objective { get; }

        /// <summary>The gradient there.</summary>
        public Vector<T> Gradient { get; }

        /// <summary>The objective as a plain double.</summary>
        public double Value { get; }

        /// <summary>The slope along the search direction here.</summary>
        public double Slope { get; }

        /// <summary>Whether the objective and slope here are real numbers.</summary>
        public bool IsUsable
            => !double.IsNaN(Value) && !double.IsInfinity(Value) && !double.IsNaN(Slope);
    }

    /// <summary>The step a line search settled on.</summary>
    protected readonly struct LineSearchOutcome
    {
        public LineSearchOutcome(Vector<T> point, T objective, Vector<T>? gradient, bool satisfiedWolfe)
        {
            Point = point;
            Objective = objective;
            Gradient = gradient;
            SatisfiedWolfe = satisfiedWolfe;
        }

        /// <summary>Where the step landed.</summary>
        public Vector<T> Point { get; }

        /// <summary>The objective there.</summary>
        public T Objective { get; }

        /// <summary>The gradient there, when the search happened to compute it.</summary>
        public Vector<T>? Gradient { get; }

        /// <summary>
        /// Whether the step met the strong Wolfe conditions, which is what makes the resulting
        /// correction pair sound without repair.
        /// </summary>
        public bool SatisfiedWolfe { get; }
    }

    /// <summary>Evaluates the objective a given distance along the search direction.</summary>
    /// <param name="problem">The line search being run.</param>
    /// <param name="step">How far along the direction to go.</param>
    /// <returns>The trial point and everything measured there.</returns>
    protected LineSearchTrial EvaluateAlong(LineSearchProblem problem, double step)
    {
        var point = ApplyProjection(
            problem.Projection,
            (Vector<T>)Engine.Add(
                problem.Current,
                (Vector<T>)Engine.Multiply(problem.Direction, NumOps.FromDouble(step))),
            problem.ParameterCount);

        var (objective, gradient) = problem.ObjectiveAndGradient(point);
        Guard.NotNull(gradient);

        double value = NumOps.ToDouble(objective);
        double slope = gradient.Length == problem.Direction.Length
            ? NumOps.ToDouble(gradient.DotProduct(problem.Direction))
            : double.NaN;

        return new LineSearchTrial(point, objective, gradient, value, slope);
    }

    /// <summary>
    /// Finds a step length satisfying the strong Wolfe conditions, or reports that it could not.
    /// </summary>
    /// <param name="problem">The line search being run.</param>
    /// <param name="observe">Called with every trial point, so the caller can keep the best seen.</param>
    /// <returns>The accepted step, or <c>null</c> when none was found within the budget.</returns>
    /// <remarks>
    /// <para>
    /// This is the bracketing phase of Nocedal and Wright's Algorithm 3.5: start at a unit step —
    /// the right first guess for a quasi-Newton direction — and double until a step is found to be
    /// too long, at which point <see cref="ZoomLineSearch"/> refines the bracket.
    /// </para>
    /// <para>
    /// The curvature half of the conditions is the part that matters to a quasi-Newton method. It
    /// guarantees the resulting correction pair has positive curvature, which is the property
    /// the curvature update depends on and which sufficient decrease alone does not provide.
    /// </para>
    /// </remarks>
    protected LineSearchOutcome? StrongWolfeLineSearch(
        LineSearchProblem problem, Action<Vector<T>, T> observe)
    {
        // A direction that does not point downhill has no acceptable step along it.
        if (!(problem.SlopeAtZero < 0.0)) return null;

        // The two conditions are only satisfiable together when c1 < c2 < 1.
        if (!(problem.SufficientDecreaseConstant < problem.CurvatureConstant)) return null;

        double maximumStep = GradientOptions.LineSearchMaxStep;
        if (!(maximumStep > 0.0)) return null;

        double previousStep = 0.0;
        double previousValue = problem.ValueAtZero;
        LineSearchTrial? previousTrial = null;

        double step = Math.Min(1.0, maximumStep);

        for (int attempt = 0; attempt < GradientOptions.LineSearchMaxSteps; attempt++)
        {
            var trial = EvaluateAlong(problem, step);
            observe(trial.Point, trial.Objective);

            if (!trial.IsUsable)
            {
                // Overflowed or left the domain, so any acceptable step is shorter than this one.
                step = 0.5 * (previousStep + step);
                if (!(step > previousStep)) return null;
                continue;
            }

            bool overshot = !problem.HasSufficientDecrease(step, trial.Value)
                || (previousTrial is not null && trial.Value >= previousValue);

            if (overshot)
            {
                return ZoomLineSearch(problem, previousStep, previousValue, previousTrial, step, observe);
            }

            if (problem.HasFlatEnoughSlope(trial.Slope))
            {
                return new LineSearchOutcome(trial.Point, trial.Objective, trial.Gradient, true);
            }

            if (trial.Slope >= 0.0)
            {
                // The slope has turned uphill, so the acceptable step is back towards the last one.
                return ZoomLineSearch(problem, step, trial.Value, trial, previousStep, observe);
            }

            if (step >= maximumStep)
            {
                // Still descending at the largest step allowed. Take it, and report that the
                // curvature condition was never established so the pair still gets damped.
                return new LineSearchOutcome(trial.Point, trial.Objective, trial.Gradient, false);
            }

            previousStep = step;
            previousValue = trial.Value;
            previousTrial = trial;
            step = Math.Min(2.0 * step, maximumStep);
        }

        return null;
    }

    /// <summary>
    /// Narrows a bracket known to contain a step satisfying the strong Wolfe conditions.
    /// </summary>
    /// <param name="problem">The line search being run.</param>
    /// <param name="low">The bracket end with the lower objective.</param>
    /// <param name="valueAtLow">The objective at <paramref name="low"/>.</param>
    /// <param name="trialAtLow">The measurement at <paramref name="low"/>, when there is one.</param>
    /// <param name="high">The other bracket end. It may be the smaller step of the two.</param>
    /// <param name="observe">Called with every trial point, so the caller can keep the best seen.</param>
    /// <returns>The accepted step, or <c>null</c> when the bracket produced nothing usable.</returns>
    /// <remarks>
    /// Nocedal and Wright's Algorithm 3.6, by bisection. Twenty bisections narrow the bracket by a
    /// factor of a million, which is far more than a quasi-Newton step normally needs.
    /// </remarks>
    protected LineSearchOutcome? ZoomLineSearch(
        LineSearchProblem problem,
        double low,
        double valueAtLow,
        LineSearchTrial? trialAtLow,
        double high,
        Action<Vector<T>, T> observe)
    {
        for (int attempt = 0; attempt < GradientOptions.LineSearchMaxZoomSteps; attempt++)
        {
            double step = 0.5 * (low + high);
            if (!(step > 0.0) || step == low || step == high)
            {
                break;
            }

            var trial = EvaluateAlong(problem, step);
            observe(trial.Point, trial.Objective);

            if (!trial.IsUsable)
            {
                high = step;
                continue;
            }

            if (!problem.HasSufficientDecrease(step, trial.Value) || trial.Value >= valueAtLow)
            {
                high = step;
                continue;
            }

            if (problem.HasFlatEnoughSlope(trial.Slope))
            {
                return new LineSearchOutcome(trial.Point, trial.Objective, trial.Gradient, true);
            }

            if (trial.Slope * (high - low) >= 0.0)
            {
                high = low;
            }

            low = step;
            valueAtLow = trial.Value;
            trialAtLow = trial;
        }

        // The budget ran out. The best bracketed point is still a genuine improvement, so take it,
        // reporting that the curvature condition was never established.
        return trialAtLow is not null && trialAtLow.Value.Value < problem.ValueAtZero
            ? new LineSearchOutcome(
                trialAtLow.Value.Point, trialAtLow.Value.Objective, trialAtLow.Value.Gradient, false)
            : null;
    }

    /// <summary>
    /// Backtracking search on the sufficient-decrease condition alone.
    /// </summary>
    /// <param name="problem">The line search being run.</param>
    /// <param name="observe">Called with every trial point, so the caller can keep the best seen.</param>
    /// <returns>The accepted step, or <c>null</c> when every trial was rejected.</returns>
    /// <remarks>
    /// Nocedal and Wright's Algorithm 3.1. This is what runs when
    /// <see cref="GradientBasedOptimizerOptions{T, TInput, TOutput}.UseStrongWolfeLineSearch"/> is turned
    /// off, and what catches the cases where the Wolfe search cannot bracket an acceptable step.
    /// </remarks>
    protected LineSearchOutcome? BacktrackingLineSearch(
        LineSearchProblem problem, Action<Vector<T>, T> observe)
    {
        if (!(problem.SlopeAtZero < 0.0)) return null;

        double step = 1.0;
        double contraction = GradientOptions.LineSearchContractionFactor;

        for (int attempt = 0; attempt < GradientOptions.LineSearchMaxSteps; attempt++)
        {
            var trial = EvaluateAlong(problem, step);
            observe(trial.Point, trial.Objective);

            if (!trial.IsUsable)
            {
                step *= contraction;
                continue;
            }

            if (problem.HasSufficientDecrease(step, trial.Value))
            {
                return new LineSearchOutcome(
                    trial.Point, trial.Objective, trial.Gradient,
                    satisfiedWolfe: problem.HasFlatEnoughSlope(trial.Slope));
            }

            step *= contraction;
        }

        return null;
    }

    /// <summary>
    /// Applies an optional feasible-set projection, validating that it preserves the vector length.
    /// </summary>
    protected static Vector<T> ApplyProjection(
        Func<Vector<T>, Vector<T>>? projection,
        Vector<T> point,
        int parameterCount)
    {
        if (projection is null)
        {
            return point;
        }

        var projected = projection(point);
        Guard.NotNull(projected);
        if (projected.Length != parameterCount)
        {
            throw new ArgumentException(
                $"Projection returned a vector of length {projected.Length}, " +
                $"but the parameter vector has length {parameterCount}.",
                nameof(projection));
        }

        return projected;
    }

    protected void EnsureFiniteEvaluation(T objective, Vector<T> gradient, int iteration, string methodName)
    {
        if (IsNonFiniteObjective(objective))
        {
            throw new ArithmeticException($"Objective became non-finite at {methodName} iteration {iteration}.");
        }

        if (gradient.Length == 0) return;
        using var finiteMask = Engine.TensorIsFinite(gradient.AsTensor());
        if (Engine.TensorMinValue(finiteMask) == AiDotNet.Tensors.Bit.False)
        {
            // ArgMin over the mask is the first false entry, i.e. the first non-finite component.
            int i = Engine.TensorArgMin(finiteMask, 0).AsSpan()[0];
            throw new ArithmeticException(
                $"Gradient component {i} became non-finite at {methodName} iteration {iteration}.");
        }
    }

    /// <summary>True when the objective value is NaN or infinite.</summary>
    private bool IsNonFiniteObjective(T objective)
    {
        double value = NumOps.ToDouble(objective);
        return double.IsNaN(value) || double.IsInfinity(value);
    }

    /// <summary>
    /// Returns the infinity norm (largest absolute component) of a vector.
    /// </summary>
    protected T InfinityNorm(Vector<T> vector)
    {
        var absolute = Engine.TensorAbs(Tensor<T>.FromVector(vector));
        return Engine.ReduceMax(absolute, [0], keepDims: false)[0];
    }

    /// <summary>
    /// The first-order stopping test: true when no gradient component exceeds <paramref name="tolerance"/>.
    /// </summary>
    protected bool GradientWithinTolerance(Vector<T> gradient, T tolerance)
        => !NumOps.GreaterThan(InfinityNorm(gradient), tolerance);

    /// <summary>
    /// Returns <paramref name="direction"/> and its directional derivative g'd when it is a descent direction,
    /// and otherwise steepest descent (-g, -g'g).
    /// </summary>
    protected (Vector<T> Direction, T DirectionalDerivative) EnsureDescentDirection(
        Vector<T> gradient, Vector<T> direction)
    {
        T directionalDerivative = gradient.DotProduct(direction);
        if (NumOps.LessThan(directionalDerivative, NumOps.Zero))
        {
            return (direction, directionalDerivative);
        }

        return ((Vector<T>)Engine.Negate(gradient), NumOps.Negate(gradient.DotProduct(gradient)));
    }

    /// <summary>
    /// Builds a <see cref="LineSearchProblem"/>, reading the objective and slope at the start point as doubles.
    /// </summary>
    protected LineSearchProblem CreateLineSearchProblem(
        Vector<T> current,
        Vector<T> direction,
        T objective,
        T directionalDerivative,
        Func<Vector<T>, (T objective, Vector<T> gradient)> objectiveAndGradient,
        Func<Vector<T>, Vector<T>>? projection,
        int parameterCount,
        double sufficientDecreaseConstant,
        double curvatureConstant)
        => new LineSearchProblem(
            current, direction, objective,
            objectiveAndGradient, projection, parameterCount,
            sufficientDecreaseConstant, curvatureConstant,
            NumOps.ToDouble(objective), NumOps.ToDouble(directionalDerivative));

    /// <summary>
    /// Supplies the search direction for <see cref="MinimizeWithLineSearch"/>, so the loop itself
    /// can be shared between methods that differ only in how they choose where to go.
    /// </summary>
    /// <remarks>
    /// <para>
    /// BFGS, DFP and nonlinear conjugate gradient all take the same shape: pick a direction from
    /// whatever they remember, line-search along it, then update what they remember from the step
    /// that was actually taken. Only the middle of that sentence differs, so only the middle is
    /// implemented per method.
    /// </para>
    /// </remarks>
    protected interface ISearchDirectionRule
    {
        /// <summary>Discards everything remembered from a previous minimization.</summary>
        /// <param name="parameterCount">How many variables this problem has.</param>
        void Reset(int parameterCount);

        /// <summary>The direction to search along from the current point.</summary>
        /// <param name="gradient">The gradient there.</param>
        /// <returns>A direction, which the caller checks for descent before using.</returns>
        Vector<T> ComputeDirection(Vector<T> gradient);

        /// <summary>Records the step that was taken and what it revealed about the surface.</summary>
        /// <param name="step">The change in position.</param>
        /// <param name="gradientChange">The change in gradient across it.</param>
        /// <param name="gradient">The gradient at the new point.</param>
        /// <param name="satisfiedWolfe">
        /// Whether the accepted step met the strong Wolfe conditions, which is what guarantees the
        /// pair carries positive curvature.
        /// </param>
        void Observe(
            Vector<T> step, Vector<T> gradientChange, Vector<T> gradient, bool satisfiedWolfe);
    }

    /// <summary>
    /// Minimizes a plain function by repeatedly choosing a direction and line-searching along it.
    /// </summary>
    /// <param name="initialParameters">Starting point.</param>
    /// <param name="objectiveAndGradient">Returns the value and gradient at a point.</param>
    /// <param name="maxIterations">How many directions to try before giving up.</param>
    /// <param name="tolerance">Convergence tolerance on the infinity norm of the gradient.</param>
    /// <param name="projection">Maps a point back into the feasible set, or null.</param>
    /// <param name="directions">The method's own rule for choosing where to go.</param>
    /// <param name="methodName">Used in the message when the objective goes non-finite.</param>
    /// <returns>The best point found.</returns>
    /// <remarks>
    /// <para>
    /// This is the loop <see cref="LBFGSOptimizer{T, TInput, TOutput}"/> uses, generalised so that
    /// BFGS, DFP and conjugate gradient get the same line search rather than inheriting the
    /// step-per-iteration loop, which has none at all. That difference is worth a great deal:
    /// measured on the chained Rosenbrock function to a gradient tolerance of 1e-8, BFGS without a
    /// line search needed 1911 objective evaluations at five variables where L-BFGS with one
    /// needed 84.
    /// </para>
    /// <para>
    /// The accepted point's evaluation is carried into the next iteration, so the line search's
    /// final trial is free rather than repeated.
    /// </para>
    /// </remarks>
    protected Vector<T> MinimizeWithLineSearch(
        Vector<T> initialParameters,
        Func<Vector<T>, (T objective, Vector<T> gradient)> objectiveAndGradient,
        int maxIterations,
        T tolerance,
        Func<Vector<T>, Vector<T>>? projection,
        ISearchDirectionRule directions,
        string methodName)
    {
        Guard.NotNull(initialParameters);
        Guard.NotNull(objectiveAndGradient);
        Guard.NotNull(directions);

        int parameterCount = initialParameters.Length;
        if (parameterCount == 0)
        {
            throw new ArgumentException(
                "Initial parameters must contain at least one element.",
                nameof(initialParameters));
        }

        if (maxIterations <= 0)
        {
            throw new ArgumentException(
                $"Maximum iterations must be positive, got {maxIterations}.",
                nameof(maxIterations));
        }

        Reset();
        directions.Reset(parameterCount);

        var current = ApplyProjection(projection, initialParameters.Clone(), parameterCount);
        var bestPoint = current.Clone();
        T bestObjective = NumOps.Zero;
        bool hasBestObjective = false;

        void Observe(Vector<T> point, T value)
        {
            double asDouble = NumOps.ToDouble(value);
            if (double.IsNaN(asDouble) || double.IsInfinity(asDouble))
            {
                return;
            }

            if (!hasBestObjective || NumOps.LessThan(value, bestObjective))
            {
                bestObjective = value;
                bestPoint = point.Clone();
                hasBestObjective = true;
            }
        }

        T carriedObjective = NumOps.Zero;
        Vector<T>? carriedGradient = null;
        T fallbackStep = NumOps.FromDouble(GradientOptions.LineSearchFallbackStep);

        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            T objective;
            Vector<T> gradient;

            if (carriedGradient is not null)
            {
                objective = carriedObjective;
                gradient = carriedGradient;
            }
            else
            {
                (objective, gradient) = objectiveAndGradient(current);
            }

            Guard.NotNull(gradient);
            if (gradient.Length != parameterCount)
            {
                throw new ArgumentException(
                    $"Gradient length ({gradient.Length}) must match parameter length ({parameterCount}).",
                    nameof(objectiveAndGradient));
            }

            EnsureFiniteEvaluation(objective, gradient, iteration, methodName);
            Observe(current, objective);

            if (GradientWithinTolerance(gradient, tolerance))
            {
                break;
            }

            var proposed = directions.ComputeDirection(gradient);
            Guard.NotNull(proposed);

            // A rule that has accumulated a poor picture of the surface can propose an ascent
            // direction. Steepest descent is always available and always correct.
            var (direction, directionalDerivative) = EnsureDescentDirection(gradient, proposed);

            var problem = CreateLineSearchProblem(
                current, direction, objective, directionalDerivative,
                objectiveAndGradient, projection, parameterCount,
                GradientOptions.ArmijoConstant, GradientOptions.WolfeCurvatureConstant);

            LineSearchOutcome? outcome = GradientOptions.UseStrongWolfeLineSearch
                ? StrongWolfeLineSearch(problem, Observe)
                : null;

            outcome ??= BacktrackingLineSearch(problem, Observe);

            if (outcome is null)
            {
                var fallbackPoint = ApplyProjection(
                    projection,
                    (Vector<T>)Engine.Add(
                        current,
                        (Vector<T>)Engine.Multiply(direction, fallbackStep)),
                    parameterCount);

                var (fallbackObjective, fallbackGradient) = objectiveAndGradient(fallbackPoint);
                EnsureFiniteEvaluation(fallbackObjective, fallbackGradient, iteration, methodName);
                outcome = new LineSearchOutcome(
                    fallbackPoint, fallbackObjective, fallbackGradient, satisfiedWolfe: false);
            }

            Observe(outcome.Value.Point, outcome.Value.Objective);

            var step = (Vector<T>)Engine.Subtract(outcome.Value.Point, current);

            var movedGradient = outcome.Value.Gradient;
            if (movedGradient is null)
            {
                (_, movedGradient) = objectiveAndGradient(outcome.Value.Point);
            }

            directions.Observe(
                step,
                (Vector<T>)Engine.Subtract(movedGradient, gradient),
                movedGradient,
                outcome.Value.SatisfiedWolfe);

            current = outcome.Value.Point;
            carriedObjective = outcome.Value.Objective;
            carriedGradient = movedGradient;
        }

        return bestPoint;
    }

    // torch.optim keeps state["step"] per parameter and advances it only when that parameter has a gradient, so bias
    // correction (and every other formula of the step count) sees the number of updates the parameter really took.
    // An optimizer here has one counter field. This part of the base class keeps, per parameter, how many of the
    // counted steps the parameter missed, and runs StepCore with the counter set to the parameter's own count. The
    // field itself always holds the optimizer's global step between steps.

    /// <summary>The steps one parameter missed, and the step that last updated it.</summary>
    private sealed class ParameterStepCount
    {
        public int Missed;
        public long UpdatedAt;
    }

    private readonly Dictionary<Tensor<T>, ParameterStepCount> _parameterStepCounts =
        new(TensorReferenceComparer<Tensor<T>>.Instance);

    // Missed steps restored from a checkpoint by parameter index, until a step names the parameters.
    private Dictionary<int, int>? _pendingMissedSteps;

    // The steps missed by a parameter that has not been updated yet. A fresh optimizer starts at 0 and every accepted
    // step adds one, so a parameter first seen at step n starts from count 0. A checkpoint without per-parameter counts
    // also starts at 0, which gives every parameter the saved global step.
    private int _missedByUnseenParameter;

    // The counter after the last step. Another value means the counter was reset without Reset(), so the counts are
    // stale; null means the counter was just restored and its value is taken as it is.
    private int? _stepCounterAfterLastStep;

    // Identifies the logical step that marks parameters as updated; 0 marks none.
    private long _stepStamp;

    private bool _steppingParameterGroup;
    private int _missedByActiveParameters;
    private IReadOnlyList<Tensor<T>>? _groupedStepParameters;
    private int? _streamingStepTarget;

    /// <summary>
    /// Whether this optimizer's formulas use the step count of each parameter, as torch.optim's do. An optimizer whose
    /// reference implementation counts steps once for all parameters, that keeps the counts itself, or whose counter
    /// enters no formula returns false. Optimizers without a counter field are unaffected.
    /// </summary>
    private protected virtual bool CountsStepsPerParameter => true;

    /// <summary>
    /// The optimizer's global step for <paramref name="counter"/>, the counter field read inside
    /// <see cref="StepCore"/>. Anything that follows the training schedule and not a parameter's own history uses this.
    /// </summary>
    private protected int GlobalStep(int counter) => counter + _missedByActiveParameters;

    /// <summary>
    /// All parameters of the running step. <see cref="StepCore"/> receives only some of them when they have different
    /// step counts; anything laid out over the whole list (AdamW's masks) uses this.
    /// </summary>
    private protected IReadOnlyList<Tensor<T>> AllStepParameters(TapeStepContext<T> context)
        => _groupedStepParameters ?? context.Parameters;

    /// <summary>Runs <see cref="StepCore"/> with the counter at each parameter's own step count.</summary>
    private void StepWithParameterCounts(TapeStepContext<T> context)
    {
        var fields = CountsStepsPerParameter ? GetStepCounterFields() : Array.Empty<FieldInfo>();
        if (fields.Length == 0)
        {
            StepCore(context);
            return;
        }

        var counter = fields[0];
        int step = ReadCounter(counter);
        DropStaleStepCounts(step);
        PrepareTapeState(context);
        if (!_inIncrementalStreamingStep) _stepStamp++;

        var updated = new List<(Tensor<T> Parameter, ParameterStepCount Count)>(context.Parameters.Count);
        int missed = 0;
        bool mixed = false;
        for (int i = 0; i < context.Parameters.Count; i++)
        {
            var parameter = context.Parameters[i];
            if (parameter is null || !ReceivesGradient(context, parameter)) continue;
            if (!_parameterStepCounts.TryGetValue(parameter, out var count))
                _parameterStepCounts[parameter] = count = new ParameterStepCount { Missed = _missedByUnseenParameter };
            if (updated.Count == 0) missed = count.Missed;
            else mixed |= count.Missed != missed;
            updated.Add((parameter, count));
        }

        try
        {
            if (mixed) StepParameterGroups(context, updated, counter, step);
            else RunStepCoreAt(context, counter, step, missed);
        }
        finally
        {
            int after = ReadCounter(counter);
            _stepCounterAfterLastStep = after;
            // An optimizer that rejects the step (non-finite gradients) leaves its counter, and then no count changes.
            if (after != step)
            {
                foreach (var (_, count) in updated) count.UpdatedAt = _stepStamp;
                if (_inIncrementalStreamingStep) _streamingStepTarget = after;
                else CountMissedSteps();
            }
        }
    }

    // The parameters have different step counts: one StepCore call per count. Everything a step does once over all
    // gradients is done here first; the groups share the gradient dictionary, so an anomaly guard sees every gradient
    // and rejects all groups or none.
    private void StepParameterGroups(
        TapeStepContext<T> context, List<(Tensor<T> Parameter, ParameterStepCount Count)> updated, FieldInfo counter, int step)
    {
        if (ClipsGradientsInStepCore && !GradientsClippedAhead && GradientOptions.EnableGradientClipping)
        {
            SparseEmbeddingOptimizerHelpers.MaterializeSparseIntoGradientsDict(context, Engine);
            ApplyConfiguredTapeGradientClipping(context);
        }
        GradientsClippedAhead = true;

        var groups = new SortedDictionary<int, List<Tensor<T>>>();
        foreach (var (parameter, count) in updated)
        {
            if (!groups.TryGetValue(count.Missed, out var group)) groups[count.Missed] = group = new List<Tensor<T>>();
            group.Add(parameter);
        }

        _groupedStepParameters = context.Parameters;
        _steppingParameterGroup = true;
        try
        {
            foreach (var group in groups)
            {
                if (!RunStepCoreAt(new TapeStepContext<T>(group.Value, context.Gradients, context.Loss), counter, step, group.Key))
                    break;
            }
        }
        finally
        {
            _steppingParameterGroup = false;
            _groupedStepParameters = null;
        }
    }

    // Returns whether StepCore took the step. The counter ends at the global step again, advanced as StepCore advanced it.
    private bool RunStepCoreAt(TapeStepContext<T> context, FieldInfo counter, int step, int missed)
    {
        int own = step - missed;
        if (missed != 0) counter.SetValue(this, own);
        _missedByActiveParameters = missed;
        try
        {
            StepCore(context);
            return ReadCounter(counter) != own;
        }
        finally
        {
            _missedByActiveParameters = 0;
            if (missed != 0) counter.SetValue(this, ReadCounter(counter) + missed);
        }
    }

    private int ReadCounter(FieldInfo counter) => counter.GetValue(this) is int value ? value : 0;

    private static bool ReceivesGradient(TapeStepContext<T> context, Tensor<T> parameter)
        => (context.Gradients.TryGetValue(parameter, out var gradient) && gradient is not null)
           || SparseEmbeddingOptimizerHelpers.HasSparseEmbeddingGrad(parameter);

    // Closes an accepted step: every known parameter it did not update missed it.
    private void CountMissedSteps()
    {
        _missedByUnseenParameter++;
        foreach (var count in _parameterStepCounts.Values)
            if (count.UpdatedAt != _stepStamp) count.Missed++;
    }

    private void DropStaleStepCounts(int step)
    {
        if (_stepCounterAfterLastStep is { } expected && expected != step) ClearStepCounts();
    }

    private void ClearStepCounts()
    {
        _parameterStepCounts.Clear();
        _pendingMissedSteps = null;
        _missedByUnseenParameter = 0;
        _stepCounterAfterLastStep = null;
    }

    // A logical streaming step delivers its parameters in batches, each through Step. The parameters no batch updated
    // are known only when the logical step ends.
    private void BeginStreamingStepCounts()
    {
        _stepStamp++;
        _streamingStepTarget = null;
    }

    private void EndStreamingStepCounts()
    {
        if (_streamingStepTarget is not { } target) return;
        _streamingStepTarget = null;
        CountMissedSteps();
        // A rejected last batch leaves the counter where the logical step began, although earlier batches were applied.
        var fields = GetStepCounterFields();
        if (fields.Length > 0) fields[0].SetValue(this, target);
        _stepCounterAfterLastStep = target;
    }

    private bool HasPendingMissedSteps => _pendingMissedSteps is { Count: > 0 };

    private void BindPendingMissedSteps(int parameterIndex, Tensor<T> parameter)
    {
        if (_pendingMissedSteps is null || !_pendingMissedSteps.TryGetValue(parameterIndex, out int missed)) return;
        _parameterStepCounts[parameter] = new ParameterStepCount { Missed = missed };
        _pendingMissedSteps.Remove(parameterIndex);
    }

    /// <summary>
    /// The number of the optimizer's <paramref name="step"/> steps that updated <paramref name="parameter"/>.
    /// </summary>
    private int UpdatesOf(Tensor<T> parameter, int step)
    {
        if (!CountsStepsPerParameter) return step;
        DropStaleStepCounts(step);
        return step - MissedStepsOf(parameter);
    }

    private int MissedStepsOf(Tensor<T> parameter)
        => _parameterStepCounts.TryGetValue(parameter, out var count) ? count.Missed : _missedByUnseenParameter;

    /// <summary>
    /// The steps <paramref name="parameter"/> missed, or those restored for index <paramref name="parameterIndex"/> when
    /// no step has bound them yet. A sharded run saves them per canonical parameter.
    /// </summary>
    internal int MissedStepsOf(Tensor<T> parameter, int parameterIndex)
        => _pendingMissedSteps is not null && _pendingMissedSteps.TryGetValue(parameterIndex, out int missed)
            ? missed
            : MissedStepsOf(parameter);

    // Restores counts that are known by parameter index: a checkpoint's, or a compiled plan's.
    private void RestoreStepCounts(Dictionary<int, int> missedByIndex, int missedByUnseen)
    {
        ClearStepCounts();
        _pendingMissedSteps = missedByIndex;
        _missedByUnseenParameter = missedByUnseen;
    }

    private void WriteStepCounts(System.IO.BinaryWriter writer)
    {
        var missedByIndex = new SortedDictionary<int, int>();
        int missedByUnseen = 0;
        var fields = CountsStepsPerParameter ? GetStepCounterFields() : Array.Empty<FieldInfo>();
        // Counts mean something only next to the counter they belong to, and the payload carries only "_tapeStep".
        if (fields.Length > 0 && fields[0].Name == "_tapeStep")
        {
            lock (_tapeStateSync)
            {
                DropStaleStepCounts(ReadCounter(fields[0]));
                missedByUnseen = _missedByUnseenParameter;
                if (_pendingMissedSteps is not null)
                    foreach (var entry in _pendingMissedSteps) missedByIndex[entry.Key] = entry.Value;
                foreach (var entry in _parameterStepCounts)
                    if (_tapeParameterIndices.TryGetValue(entry.Key, out int index)) missedByIndex[index] = entry.Value.Missed;
            }
        }

        writer.Write(missedByUnseen);
        writer.Write(missedByIndex.Count);
        foreach (var entry in missedByIndex)
        {
            writer.Write(entry.Key);
            writer.Write(entry.Value);
        }
    }

    private static (Dictionary<int, int> MissedByIndex, int MissedByUnseen) ReadStepCounts(System.IO.BinaryReader reader, int step)
    {
        int missedByUnseen = reader.ReadInt32();
        int entries = reader.ReadInt32();
        long remaining = reader.BaseStream.Length - reader.BaseStream.Position;
        if (missedByUnseen < 0 || missedByUnseen > step || entries < 0 || entries > remaining / (2 * sizeof(int)))
        {
            throw new InvalidOperationException(
                $"Optimizer checkpoint declares invalid per-parameter step counts ({entries} entries, default {missedByUnseen}).");
        }

        var missedByIndex = new Dictionary<int, int>(entries);
        for (int i = 0; i < entries; i++)
        {
            int index = reader.ReadInt32();
            int missed = reader.ReadInt32();
            if (index < 0 || missed < 0 || missed > step || missedByIndex.ContainsKey(index))
            {
                throw new InvalidOperationException(
                    $"Optimizer checkpoint has an invalid per-parameter step count (parameter {index}, {missed} missed steps).");
            }
            missedByIndex[index] = missed;
        }
        return (missedByIndex, missedByUnseen);
    }

    /// <summary>
    /// Whether the update of a parameter depends on the norm of the whole parameter (LAMB's and LARS's trust ratio), so
    /// a sharded step, which hands this optimizer segments of the parameters, must give it <see cref="ShardNorms"/>.
    /// </summary>
    internal virtual bool ScalesByParameterNorms => false;

    /// <summary>The whole-parameter norms of the sharded step that is running, or null outside one.</summary>
    private protected DistributedTraining.ShardedParameterNorms<T>? ShardNorms { get; private set; }

    /// <summary>Runs <see cref="Step(TapeStepContext{T})"/> over segments of the parameters.</summary>
    internal void StepSegments(TapeStepContext<T> context, DistributedTraining.ShardedParameterNorms<T> norms)
    {
        ShardNorms = norms;
        try
        {
            Step(context);
        }
        finally
        {
            ShardNorms = null;
        }
    }

    /// <summary>
    /// Whether this optimizer's update of a parameter needs the whole parameter (Muon orthogonalizes the matrix,
    /// Adafactor averages its rows and columns, ScaledAdam keeps its rms, D-Adaptation sums over all parameters). A
    /// sharded step then gives each parameter to one rank, which steps it whole, instead of cutting it into segments.
    /// </summary>
    internal virtual bool StepsWholeParameters => false;

    /// <summary>The parameters of the ranks of the sharded step that is running, or null outside one.</summary>
    private protected DistributedTraining.WholeParameterShard<T>? WholeShard { get; private set; }

    /// <summary>
    /// Runs <see cref="Step(TapeStepContext{T})"/> over the parameters this rank owns. State is indexed by the place of
    /// each parameter among all of them, so it is the same index a one-process run and any other rank count use.
    /// </summary>
    internal void StepWholeParameters(TapeStepContext<T> context, DistributedTraining.WholeParameterShard<T> shard)
    {
        lock (_tapeStateSync) EnsureTapeParameterIndexLocked(shard.Parameters);
        WholeShard = shard;
        try
        {
            Step(context);
        }
        finally
        {
            WholeShard = null;
        }
    }

    /// <summary>
    /// The sums over all parameters of all ranks of values each rank computed for its own parameters,
    /// <paramref name="width"/> per parameter, added in parameter order. Every rank must call it.
    /// </summary>
    /// <param name="shard">The running step's ranks.</param>
    /// <param name="parameters">The parameters this rank has values for.</param>
    /// <param name="values">Their values, <paramref name="width"/> each.</param>
    /// <param name="width">The values per parameter.</param>
    private protected static double[] SumOverRanks(
        DistributedTraining.WholeParameterShard<T> shard, IReadOnlyList<Tensor<T>> parameters, double[] values, int width)
    {
        var all = shard.GatherPerParameter(parameters, values, width);
        var sums = new double[width];
        for (int i = 0; i < all.Length; i++) sums[i % width] += all[i];
        return sums;
    }

    // The state kept per parameter outside the tensor dictionaries, for a sharded checkpoint.
    private interface IParameterIndexedState
    {
        bool TryWrite(Tensor<T> parameter, int index, BinaryWriter writer);
        void ReadPending(int index, BinaryReader reader);
        void RemovePending(Func<int, bool> remove);
    }

    private readonly List<IParameterIndexedState> _parameterIndexedStates = new();

    /// <summary>
    /// Writes the state of the parameters a rank owns, by their index among all parameters: the tensor states, the
    /// missed step count and every per-parameter state of the optimizer.
    /// </summary>
    internal byte[] ExportParameterStates(IReadOnlyList<(int Index, Tensor<T> Parameter)> owned)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream, new UTF8Encoding(false, true));
        int elementWidth = TapeTensorElementWidth;
        var fields = EnumerateTapeTensorStateFields().ToList();
        lock (_tapeStateSync)
        {
            writer.Write(owned.Count);
            foreach (var (index, parameter) in owned)
            {
                writer.Write(index);
                writer.Write(MissedStepsOf(parameter, index));
                var tensors = new List<(string Name, Tensor<T> State)>();
                foreach (var field in fields)
                {
                    if (field.GetValue(this) is ConcurrentDictionary<Tensor<T>, Tensor<T>> active
                        && active.TryGetValue(parameter, out var state))
                        tensors.Add((field.Name, state));
                    else if (_pendingTapeTensorStates.TryGetValue(field.Name, out var pending)
                        && pending.TryGetValue(index, out var restored))
                        tensors.Add((field.Name, restored));
                }

                writer.Write(tensors.Count);
                foreach (var (name, state) in tensors)
                {
                    writer.Write(name);
                    WriteTapeTensor(writer, state, elementWidth);
                }

                foreach (var indexed in _parameterIndexedStates)
                {
                    using var part = new MemoryStream();
                    using var partWriter = new BinaryWriter(part, new UTF8Encoding(false, true));
                    bool has = indexed.TryWrite(parameter, index, partWriter);
                    partWriter.Flush();
                    writer.Write(has);
                    if (has) writer.Write(part.ToArray());
                }
            }
        }

        writer.Flush();
        return stream.ToArray();
    }

    /// <summary>
    /// <see cref="OptimizerBase{T, TInput, TOutput}.Serialize"/> with the parameter states other ranks exported
    /// (<see cref="ExportParameterStates"/>) added, so the payload is the one a one-process run writes.
    /// </summary>
    internal byte[] SerializeWithParameterStates(IEnumerable<byte[]> exported)
    {
        lock (_tapeStateSync)
        {
            var imported = new HashSet<int>();
            try
            {
                foreach (var part in exported) ImportParameterStates(part, imported);
                return Serialize();
            }
            finally
            {
                RemovePendingParameterStates(imported.Contains);
            }
        }
    }

    private void ImportParameterStates(byte[] part, HashSet<int> imported)
    {
        if (part.Length == 0) return;
        using var reader = new BinaryReader(new MemoryStream(part), new UTF8Encoding(false, true));
        int elementWidth = TapeTensorElementWidth;
        int count = reader.ReadInt32();
        for (int k = 0; k < count; k++)
        {
            int index = reader.ReadInt32();
            if (!imported.Add(index))
                throw new InvalidOperationException($"Two ranks exported optimizer state for parameter {index}.");
            (_pendingMissedSteps ??= new Dictionary<int, int>())[index] = reader.ReadInt32();
            int tensors = reader.ReadInt32();
            for (int t = 0; t < tensors; t++)
            {
                string name = reader.ReadString();
                if (!_pendingTapeTensorStates.TryGetValue(name, out var pending))
                    _pendingTapeTensorStates[name] = pending = new Dictionary<int, Tensor<T>>();
                pending[index] = ReadTapeTensor(reader, elementWidth);
            }

            foreach (var indexed in _parameterIndexedStates)
                if (reader.ReadBoolean()) indexed.ReadPending(index, reader);
        }
    }

    /// <summary>
    /// Drops restored state of every parameter <paramref name="keep"/> rejects: a rank of a sharded run keeps only the
    /// state of the parameters it owns.
    /// </summary>
    internal void KeepPendingParameterStates(Func<int, bool> keep)
    {
        lock (_tapeStateSync) RemovePendingParameterStates(index => !keep(index));
    }

    private void RemovePendingParameterStates(Func<int, bool> remove)
    {
        foreach (string name in new List<string>(_pendingTapeTensorStates.Keys))
        {
            var pending = _pendingTapeTensorStates[name];
            foreach (int index in pending.Keys.Where(remove).ToList()) pending.Remove(index);
            if (pending.Count == 0) _pendingTapeTensorStates.Remove(name);
        }

        if (_pendingMissedSteps is { } missed)
            foreach (int index in missed.Keys.Where(remove).ToList()) missed.Remove(index);
        foreach (var indexed in _parameterIndexedStates) indexed.RemovePending(remove);
    }

    /// <summary>
    /// Per-parameter state that is not one tensor per parameter (the base class saves only <c>_tape*</c> tensor
    /// dictionaries). It is saved by the parameter's index in the step's parameter list and bound to the parameter
    /// again when it is next stepped.
    /// </summary>
    private protected sealed class IndexedTapeState<TState> : IParameterIndexedState
    {
        private readonly GradientBasedOptimizerBase<T, TInput, TOutput> _owner;
        private readonly Func<TState, int> _length;
        private readonly Action<BinaryWriter, TState> _write;
        private readonly Func<BinaryReader, TState> _read;
        private readonly ConcurrentDictionary<Tensor<T>, TState> _active = new(TensorReferenceComparer<Tensor<T>>.Instance);
        private Dictionary<int, TState> _restored = new();

        /// <param name="owner">The optimizer whose tape index names the parameters.</param>
        /// <param name="length">The elements of the parameter a state belongs to.</param>
        /// <param name="write">Writes one state.</param>
        /// <param name="read">Reads one state.</param>
        public IndexedTapeState(
            GradientBasedOptimizerBase<T, TInput, TOutput> owner, Func<TState, int> length,
            Action<BinaryWriter, TState> write, Func<BinaryReader, TState> read)
        {
            _owner = owner;
            _length = length;
            _write = write;
            _read = read;
            owner._parameterIndexedStates.Add(this);
        }

        bool IParameterIndexedState.TryWrite(Tensor<T> parameter, int index, BinaryWriter writer)
        {
            if (_active.TryGetValue(parameter, out var live)) _write(writer, live);
            else if (_restored.TryGetValue(index, out var restored)) _write(writer, restored);
            else return false;
            return true;
        }

        void IParameterIndexedState.ReadPending(int index, BinaryReader reader) => _restored[index] = _read(reader);

        void IParameterIndexedState.RemovePending(Func<int, bool> remove)
        {
            foreach (int index in _restored.Keys.Where(remove).ToList()) _restored.Remove(index);
        }

        /// <summary>The state of <paramref name="parameter"/>: live, restored for its index, or created.</summary>
        public TState GetOrAdd(Tensor<T> parameter, Func<TState> create)
        {
            if (_active.TryGetValue(parameter, out var state)) return state;
            if (_restored.Count > 0
                && _owner.TryGetTapeParameterIndex(parameter, out int index)
                && _restored.TryGetValue(index, out var restored))
            {
                if (_length(restored) != parameter.Length)
                {
                    throw new InvalidOperationException(
                        $"Checkpoint optimizer state for {_owner.GetType().Name} parameter {index} has length " +
                        $"{_length(restored)}, but the current parameter has length {parameter.Length}.");
                }

                _restored.Remove(index);
                _active[parameter] = restored;
                return restored;
            }

            return _active[parameter] = create();
        }

        public void Clear()
        {
            _active.Clear();
            _restored.Clear();
        }

        /// <summary>Replaces all state by what a checkpoint holds.</summary>
        public void Restore(Dictionary<int, TState> states)
        {
            Clear();
            _restored = states;
        }

        public void Write(BinaryWriter writer)
        {
            var byIndex = new SortedDictionary<int, TState>(_restored);
            foreach (var entry in _active)
                if (_owner.TryGetTapeParameterIndex(entry.Key, out int index)) byIndex[index] = entry.Value;
            writer.Write(byIndex.Count);
            foreach (var entry in byIndex)
            {
                writer.Write(entry.Key);
                _write(writer, entry.Value);
            }
        }

        public static Dictionary<int, TState> Read(BinaryReader reader, Func<BinaryReader, TState> readState)
        {
            int count = reader.ReadInt32();
            if (count < 0 || count > (reader.BaseStream.Length - reader.BaseStream.Position) / sizeof(int))
                throw new InvalidOperationException($"Optimizer checkpoint declares {count} parameter states.");
            var states = new Dictionary<int, TState>(count);
            for (int i = 0; i < count; i++)
            {
                int index = reader.ReadInt32();
                if (index < 0 || states.ContainsKey(index))
                    throw new InvalidOperationException($"Optimizer checkpoint has an invalid parameter index {index}.");
                states[index] = readState(reader);
            }

            return states;
        }
    }

    private protected static void WriteDoubles(BinaryWriter writer, double[] values)
    {
        writer.Write(values.Length);
        foreach (double value in values) writer.Write(value);
    }

    private protected static double[] ReadDoubles(BinaryReader reader)
    {
        int length = reader.ReadInt32();
        if (length < 0 || length > (reader.BaseStream.Length - reader.BaseStream.Position) / sizeof(double))
            throw new InvalidOperationException($"Optimizer checkpoint declares a state of {length} elements.");
        var values = new double[length];
        for (int i = 0; i < length; i++) values[i] = reader.ReadDouble();
        return values;
    }

    /// <summary>
    /// Reads the section an optimizer appends after the base payload under <paramref name="marker"/>. A checkpoint
    /// written before the optimizer saved its state has none and returns the default.
    /// </summary>
    private protected static TSection? ReadOwnSection<TSection>(
        BinaryReader reader, string marker, Func<BinaryReader, TSection> read) where TSection : class
    {
        if (!TryConsumeMarker(reader, marker)) return null;
        try
        {
            return read(reader);
        }
        catch (Exception ex) when (ex is EndOfStreamException or IOException)
        {
            throw new InvalidOperationException($"Optimizer checkpoint section '{marker}' is truncated or corrupted.", ex);
        }
    }

    /// <summary>
    /// The shape of the state kept in <paramref name="fieldName"/> for <paramref name="parameter"/>. One value per
    /// parameter element unless the optimizer keeps less (Adafactor's row and column sums).
    /// </summary>
    private protected virtual int[] TapeStateShape(string fieldName, Tensor<T> parameter) => parameter._shape;

    /// <summary>Whether tensor state restored from a checkpoint is still waiting for the parameters it belongs to.</summary>
    private protected bool HasRestoredTapeTensorState => _pendingTapeTensorStates.Count > 0;
}

internal static class TapeClipNormThreadCache
{
    [ThreadStatic]
    internal static double? LastPostClipNormSq;

    // Pre-clip global squared gradient norm the current tape step already reduced to a host double (by its clip,
    // its anomaly guard, or the opt-in monitoring reduction); null when the step computed none.
    [ThreadStatic]
    internal static double? LastPreClipNormSq;
}
