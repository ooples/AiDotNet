using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.CreditAssignment;

/// <summary>Result of one local-objective gradient computation.</summary>
internal sealed class LocalObjectiveGradients<T> : IDisposable
{
    private readonly HashSet<Tensor<T>>? _protectedTensors;
    private bool _disposed;

    public LocalObjectiveGradients(
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        Tensor<T> outputLoss,
        Tensor<T> prediction,
        int hiddenLayers,
        int localObjectives,
        HashSet<Tensor<T>>? protectedTensors = null)
    {
        Gradients = gradients;
        OutputLoss = outputLoss;
        Prediction = prediction;
        HiddenLayers = hiddenLayers;
        LocalObjectives = localObjectives;
        _protectedTensors = protectedTensors;
    }

    /// <summary>Gradient of every network parameter that received one (keyed by parameter tensor reference).</summary>
    public Dictionary<Tensor<T>, Tensor<T>> Gradients { get; }

    /// <summary>The scalar output objective (what the step reports as its loss).</summary>
    public Tensor<T> OutputLoss { get; }

    /// <summary>The readout's prediction for the step (or the pre-head hidden state when the terminal readout loss was fused).</summary>
    public Tensor<T> Prediction { get; }

    /// <summary>Hidden trainable layers offered a local objective.</summary>
    public int HiddenLayers { get; }

    /// <summary>Hidden layers whose rule actually returned a local objective.</summary>
    public int LocalObjectives { get; }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        var seen = _protectedTensors is not null
            ? new HashSet<Tensor<T>>(_protectedTensors, TensorReferenceComparer<Tensor<T>>.Instance)
            : new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);

        // Where is lazy, so a tensor that appears under two keys is skipped once the first visit has added it.
        foreach (var grad in Gradients.Values.Where(g => g is not null && !seen.Contains(g)))
        {
            seen.Add(grad);
            grad.Dispose();
        }

        if (OutputLoss is not null && seen.Add(OutputLoss))
        {
            OutputLoss.Dispose();
        }

        if (Prediction is not null && seen.Add(Prediction))
        {
            Prediction.Dispose();
        }
    }
}

/// <summary>
/// Computes one training step's gradients for an <see cref="ILocalObjectiveCreditRule{T}"/>: a single forward in which
/// the input of every trainable pre-readout layer is detached, a combined objective
/// <c>output_objective(readout(h_last)) + Σ_k local_objective_k(h_k)</c>, and one backward. Because each hidden
/// layer's output depends only on its own parameters, the gradient a hidden layer receives is exactly the gradient of
/// its own local objective; the readout layers receive the output objective plus any non-detached local objective
/// routed through them.
/// </summary>
internal static class LocalObjectiveGradientComputer<T>
{
    /// <summary>
    /// Test seam: when set on the current thread, receives each detached next-block input the sequential block path
    /// creates, so a test can check the tensor is released on every exit path. Null outside tests.
    /// </summary>
    [ThreadStatic]
    internal static Action<Tensor<T>>? BlockInputDetachedObserver;

    /// <summary>
    /// Test seam: when set on the current thread, receives each result <see cref="Compute"/> returns, so a test can
    /// check that the caller releases the gradients the result owns. Null outside tests.
    /// </summary>
    [ThreadStatic]
    internal static Action<LocalObjectiveGradients<T>>? ResultObserver;

    public static LocalObjectiveGradients<T> Compute(
        NeuralNetworkBase<T> network,
        Tensor<T> input,
        Tensor<T> target,
        ILocalObjectiveCreditRule<T> rule,
        LossFunctionBase<T> loss,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> alignTarget)
    {
        var result = ComputeCore(network, input, target, rule, loss, alignTarget);
        ResultObserver?.Invoke(result);
        return result;
    }

    /// <summary>
    /// The sequential block path's verdict that a fused readout head accepts the terminal loss, for one loss instance and
    /// one set of hidden, target and pre-head readout shapes. The path used to learn this each step by evaluating the
    /// whole fused loss on a detached copy of the hidden state and discarding the value; with the verdict cached, later
    /// steps with the same loss instance and shapes skip that evaluation.
    /// </summary>
    private sealed class FusedProbeVerdict
    {
        public readonly object Loss;
        public readonly int[] HiddenShape;
        public readonly int[] TargetShape;
        public readonly int[] ReadoutShape;

        public FusedProbeVerdict(object loss, int[] hiddenShape, int[] targetShape, int[] readoutShape)
        {
            Loss = loss;
            HiddenShape = hiddenShape;
            TargetShape = targetShape;
            ReadoutShape = readoutShape;
        }

        public bool Matches(object loss, Tensor<T> hidden, Tensor<T> target)
            => ReferenceEquals(Loss, loss) && SameDims(HiddenShape, hidden) && SameDims(TargetShape, target);

        private static bool SameDims(int[] dims, Tensor<T> tensor)
        {
            if (dims.Length != tensor.Rank) return false;
            for (int i = 0; i < dims.Length; i++)
            {
                if (dims[i] != tensor.Shape[i]) return false;
            }
            return true;
        }
    }

    private sealed class FusedProbeVerdictSlot
    {
        public volatile FusedProbeVerdict? Verdict;
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<IFusedReadoutLossLayer<T>, FusedProbeVerdictSlot>
        s_fusedProbeVerdicts = new();

    /// <summary>
    /// Test seam: when set on the current thread, called each time the sequential block path evaluates the fused loss
    /// only to learn whether the head accepts it. Null outside tests.
    /// </summary>
    [ThreadStatic]
    internal static Action? FusedProbeObserver;

    private sealed class CachedNetworkParameterTopology
    {
        public readonly object Gate = new();
        public int StructureVersion = -1;
        public int ParameterEpoch = -1;
        public int ReadoutCount = -1;
        public List<Tensor<T>>[] LayerParameters = Array.Empty<List<Tensor<T>>>();
        public List<int> HiddenIndices = new();
        public List<Tensor<T>> ModelParameterSources = new();
        public HashSet<Tensor<T>> ModelParameterSet = new(TensorReferenceComparer<Tensor<T>>.Instance);
        // True when some trainable layer (or sublayer) does not derive from LayerBase<T>. Only LayerBase<T> advances
        // ParameterSurfaceEpoch when it replaces a parameter tensor; ITrainableLayer<T>.SetTrainableParameters carries no
        // such obligation, so a topology containing such a layer is never served from the cache.
        public bool HasUnversionedTrainableLayer;
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<NeuralNetworkBase<T>, CachedNetworkParameterTopology>
        s_topologyCache = new();

    private static readonly int[][] s_axesByRank = BuildAxesTable();

    private static int[][] BuildAxesTable()
    {
        var table = new int[9][];
        for (int r = 0; r < table.Length; r++)
        {
            var axes = new int[r];
            for (int a = 0; a < r; a++) axes[a] = a;
            table[r] = axes;
        }
        return table;
    }

    private static (List<Tensor<T>>[] ParamsOf, List<int> HiddenIdx, List<Tensor<T>> ModelSources, HashSet<Tensor<T>> ModelSet)
        GetOrBuildTopology(NeuralNetworkBase<T> network, int readoutCount)
    {
        var holder = s_topologyCache.GetOrCreateValue(network);
        int structVer = network.LayerStructureVersion;
        int paramEpoch = LayerBase<T>.ParameterSurfaceEpoch;
        var layers = network.Layers;
        int readoutStart = layers.Count - readoutCount;

        lock (holder.Gate)
        {
            if (holder.StructureVersion == structVer
                && holder.ParameterEpoch == paramEpoch
                && holder.ReadoutCount == readoutCount
                && holder.LayerParameters.Length == layers.Count
                && !holder.HasUnversionedTrainableLayer)
            {
                return (holder.LayerParameters, holder.HiddenIndices, holder.ModelParameterSources, holder.ModelParameterSet);
            }

            var paramsOf = new List<Tensor<T>>[layers.Count];
            bool hasUnversioned = false;
            for (int i = 0; i < layers.Count; i++)
            {
                paramsOf[i] = CollectParameters(layers[i]);
                hasUnversioned |= ContainsUnversionedTrainableLayer(layers[i]);
            }

            var hiddenIdx = new List<int>(readoutStart);
            for (int i = 0; i < readoutStart; i++)
                if (paramsOf[i].Count > 0) hiddenIdx.Add(i);

            var modelSources = new List<Tensor<T>>();
            var modelSet = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
            for (int i = 0; i < paramsOf.Length; i++)
            {
                var ps = paramsOf[i];
                for (int j = 0; j < ps.Count; j++)
                {
                    if (modelSet.Add(ps[j])) modelSources.Add(ps[j]);
                }
            }

            holder.LayerParameters = paramsOf;
            holder.HiddenIndices = hiddenIdx;
            holder.ModelParameterSources = modelSources;
            holder.ModelParameterSet = modelSet;
            holder.StructureVersion = structVer;
            holder.ParameterEpoch = paramEpoch;
            holder.ReadoutCount = readoutCount;
            holder.HasUnversionedTrainableLayer = hasUnversioned;
            return (paramsOf, hiddenIdx, modelSources, modelSet);
        }
    }

    private static LocalObjectiveGradients<T> ComputeCore(
        NeuralNetworkBase<T> network,
        Tensor<T> input,
        Tensor<T> target,
        ILocalObjectiveCreditRule<T> rule,
        LossFunctionBase<T> loss,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> alignTarget)
    {
        var layers = network.Layers;
        int readoutCount = rule.ReadoutLayerCount;
        if (readoutCount < 1 || readoutCount >= layers.Count)
        {
            throw new InvalidOperationException(
                $"Credit rule '{rule.Name}' asked for {readoutCount} readout layers, but the network has {layers.Count} " +
                "layers; the readout must be at least one layer and leave at least one layer before it.");
        }
        int readoutStart = layers.Count - readoutCount;
        int headIndex = layers.Count - 1;
        int epochBeforeForward = LayerBase<T>.ParameterSurfaceEpoch;

        // A lazy hidden layer has no registered parameters until its first forward. If the recorded hidden pass below
        // met it uninitialized, the pass would forward it as a parameterless layer (no stop-gradient boundary, no
        // recorded activation), and the topology refresh after the forward would then list it as a hidden layer with
        // no output. Materialize such layers first, from a gradient-free inference-mode prefix forward (no tape, no
        // normalization-statistics update, no dropout draw), so the hidden pass sees the final topology. This runs
        // once, on the first step of a lazily-shaped network.
        if (AnyHiddenLayerUninitialized(layers, readoutStart))
        {
            MaterializeLazyHiddenLayers(network, layers, readoutStart, input);
            epochBeforeForward = LayerBase<T>.ParameterSurfaceEpoch;
        }

        var (paramsOf, hiddenIdx, cachedModelSources, cachedModelSet) = GetOrBuildTopology(network, readoutCount);
        if (hiddenIdx.Count == 0)
        {
            // A lazy hidden layer before first forward can have 0 registered parameters until materialized; fall back to
            // a live check only when empty.
            if (!AnyLayerUninitialized(layers))
                throw new InvalidOperationException($"Credit rule '{rule.Name}' found no trainable layer before the readout.");
        }

        // Everything that outlives the tape (detached activations) must not come from the step arena; see the
        // matching note in CreditAssignmentGradientComputer.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        bool prevTraining = network.IsTrainingMode;
        network.SetTrainingMode(true);
        try
        {
            if (rule is ISequentialBlockLocalCreditRule { StreamBlocksSequentially: true } seqRule
                && !AnyLayerUninitialized(layers))
            {
                return ComputeSequentialBlocks(
                    layers, readoutStart, headIndex, paramsOf, hiddenIdx,
                    cachedModelSources, cachedModelSet,
                    input, target, rule, seqRule, loss, alignTarget);
            }

            using var tape = new GradientTape<T>();
            IEngine engine = AiDotNetEngine.Current;

            var hiddenOut = new Tensor<T>?[layers.Count];
            var current = input;
            int hiddenCursor = 0;
            var boundaryRule = rule as ILocalBoundaryCreditRule;
            for (int i = 0; i < readoutStart; i++)
            {
                if (paramsOf[i].Count > 0)
                {
                    bool shouldDetach = i > 0 && (boundaryRule is null
                        || boundaryRule.ShouldDetachBeforeHiddenLayer(hiddenCursor, hiddenIdx.Count));
                    if (shouldDetach)
                    {
                        // stop-gradient: layer i's params see nothing from below. StopGradient is a device copy with no
                        // backward (torch's detach); the host round-trip it replaces downloaded and re-uploaded every
                        // hidden activation each step on a GPU engine.
                        current = engine.StopGradient(current);
                    }
                    current = layers[i].Forward(current);
                    hiddenOut[i] = current;
                    hiddenCursor++;
                }
                else
                {
                    current = layers[i].Forward(current);
                }
            }

            Tensor<T> PreHeadReadout(Tensor<T> h)
            {
                var r = h;
                for (int i = readoutStart; i < headIndex; i++) r = layers[i].Forward(r);
                return r;
            }

            Tensor<T> Readout(Tensor<T> h) => layers[headIndex].Forward(PreHeadReadout(h));

            Tensor<T> LossFn(Tensor<T> p, Tensor<T> t) => ReduceToScalar(engine, loss.ComputeTapeLoss(p, t));

            // Any readout whose terminal layer implements IFusedReadoutLossLayer<T> (even when preceded by RMSNorm or
            // LayerNorm, i.e. readoutCount >= 2) fuses the [rows, vocabulary] head + cross-entropy without putting a
            // [rows, vocabulary] logits tensor on the tape per layer.
            var fusedHead = layers[headIndex] is LayerBase<T> { IsInitialized: false }
                ? null
                : layers[headIndex] as IFusedReadoutLossLayer<T>;
            var detachableFusedHead = fusedHead as IDetachableFusedReadoutLossLayer<T>;

            Tensor<int>? preparedIds = null;
            int preparedVocabSize = 0;
            FusedReadoutPreparedState<T> headPreparedState = default;

            // Evaluate the terminal layer's pre-head activation once. Running PreHeadReadout(current) first also
            // initializes any lazy pre-head layer before we inspect its parameters and detach/batching capabilities.
            var preHeadFinal = PreHeadReadout(current);
            if (LayerBase<T>.ParameterSurfaceEpoch != epochBeforeForward)
            {
                (paramsOf, hiddenIdx, cachedModelSources, cachedModelSet) = GetOrBuildTopology(network, readoutCount);
                epochBeforeForward = LayerBase<T>.ParameterSurfaceEpoch;
            }
            bool preHeadAllDetachable = true;
            bool preHeadBatchIndependent = true;
            for (int i = readoutStart; i < headIndex; i++)
            {
                bool hasParamsOrLazy = paramsOf[i].Count > 0 || layers[i] is LayerBase<T> { IsInitialized: false };
                if (layers[i] is IDetachablePreHeadLayer<T> detachablePreHead)
                {
                    if (!detachablePreHead.CanForwardWithDetachedParameters && hasParamsOrLazy)
                        preHeadAllDetachable = false;
                    if (!detachablePreHead.PreservesIndependentStackedBatches(preHeadFinal.Rank))
                        preHeadBatchIndependent = false;
                }
                else
                {
                    if (hasParamsOrLazy)
                        preHeadAllDetachable = false;
                    preHeadBatchIndependent = false;
                }
            }

            var preHeadDetachedStates = preHeadAllDetachable && headIndex > readoutStart
                ? new object?[headIndex - readoutStart]
                : Array.Empty<object?>();

            Tensor<T> PreHeadReadoutDetached(Tensor<T> h)
            {
                var r = h;
                for (int i = readoutStart; i < headIndex; i++)
                {
                    if (layers[i] is IDetachablePreHeadLayer<T> { CanForwardWithDetachedParameters: true } detachable)
                    {
                        int slot = i - readoutStart;
                        r = detachable.ForwardWithDetachedParameters(r, ref preHeadDetachedStates[slot]);
                    }
                    else
                    {
                        r = layers[i].Forward(r);
                    }
                }
                return r;
            }

            // When the active credit rule does not inspect the materialized [rows, vocabulary] prediction tensor in
            // BuildOutputObjective, fuse the terminal output objective as well so zero [rows, vocabulary] tensors are
            // allocated across the entire training step.
            bool canTryFuseTerminal = fusedHead is not null
                && rule is IOutputPredictionOptionalRule { UsesOutputPrediction: false };

            Tensor<T> prediction;
            Tensor<T> alignedTarget;
            Tensor<T> defaultLoss;

            if (canTryFuseTerminal && detachableFusedHead is not null)
            {
                preparedIds = detachableFusedHead.TryPrepareClassIndexTarget(
                    target, loss, preHeadFinal.Rank, preHeadFinal.Shape.ToArray(), out preparedVocabSize);
                if (preparedIds is not null
                    && detachableFusedHead.TryComputeFusedLossPrepared(
                        preHeadFinal, preparedIds, detachParameters: false,
                        ref headPreparedState) is { } fusedOut)
                {
                    prediction = preHeadFinal;
                    alignedTarget = target;
                    defaultLoss = ReduceToScalar(engine, fusedOut);
                }
                else
                {
                    prediction = layers[headIndex].Forward(preHeadFinal);
                    alignedTarget = alignTarget(prediction, target);
                    defaultLoss = LossFn(prediction, alignedTarget);
                }
            }
            else if (fusedHead is not null && canTryFuseTerminal
                && fusedHead.TryComputeFusedLoss(preHeadFinal, target, loss) is { } genericFusedOut)
            {
                prediction = preHeadFinal;
                alignedTarget = target;
                defaultLoss = ReduceToScalar(engine, genericFusedOut);
            }
            else
            {
                prediction = layers[headIndex].Forward(preHeadFinal);
                alignedTarget = alignTarget(prediction, target);
                defaultLoss = LossFn(prediction, alignedTarget);
                if (detachableFusedHead is null && layers[headIndex] is not LayerBase<T> { IsInitialized: false })
                {
                    fusedHead = layers[headIndex] as IFusedReadoutLossLayer<T>;
                    detachableFusedHead = fusedHead as IDetachableFusedReadoutLossLayer<T>;
                }
                if (detachableFusedHead is not null)
                {
                    preparedIds = detachableFusedHead.TryPrepareClassIndexTarget(
                        alignedTarget, loss, preHeadFinal.Rank, preHeadFinal.Shape.ToArray(), out preparedVocabSize);
                }
            }
            if (LayerBase<T>.ParameterSurfaceEpoch != epochBeforeForward)
            {
                (paramsOf, hiddenIdx, cachedModelSources, cachedModelSet) = GetOrBuildTopology(network, readoutCount);
                epochBeforeForward = LayerBase<T>.ParameterSurfaceEpoch;
            }
            if (hiddenIdx.Count == 0)
                throw new InvalidOperationException($"Credit rule '{rule.Name}' found no trainable layer before the readout.");

            Tensor<T> ReadoutLossCore(Tensor<T> h, Tensor<T> t) => ReadoutLossOn(h, t, ref headPreparedState);

            // `state` caches the head's traced weight transpose, a node on whichever tape was active when it was made:
            // the step-wide state is for the outer tape only, an inner tape passes its own.
            Tensor<T> ReadoutLossOn(Tensor<T> h, Tensor<T> t, ref FusedReadoutPreparedState<T> state)
            {
                var preHead = PreHeadReadout(h);
                if (ReferenceEquals(t, alignedTarget) && preparedIds is not null && detachableFusedHead is not null
                    && detachableFusedHead.TryComputeFusedLossPrepared(
                        preHead, preparedIds, detachParameters: false,
                        ref state) is { } preparedFused)
                {
                    return ReduceToScalar(engine, preparedFused);
                }
                if (fusedHead?.TryComputeFusedLoss(preHead, t, loss) is { } fused)
                    return ReduceToScalar(engine, fused);
                return LossFn(layers[headIndex].Forward(preHead), t);
            }

            Tensor<T> ReadoutLossDetachedFn(Tensor<T> h, Tensor<T> t)
            {
                if (preHeadAllDetachable && ReferenceEquals(t, alignedTarget) && preparedIds is not null
                    && detachableFusedHead is not null)
                {
                    var preHead = PreHeadReadoutDetached(h);
                    if (detachableFusedHead.TryComputeFusedLossPrepared(
                        preHead, preparedIds, detachParameters: true,
                        ref headPreparedState) is { } detachedFused)
                    {
                        return ReduceToScalar(engine, detachedFused);
                    }
                }

                // Universal exact fallback for any arbitrary readout stack: compute d/dh[ReadoutLoss(h, t)] on an
                // isolated inner tape and attach a straight-through linear surrogate on the outer tape so outer-tape
                // readout parameters receive identically zero gradient from this hidden layer.
                var hDetached = engine.StopGradient(h);
                Tensor<T> lossVal;
                Tensor<T> gradH;
                using (var innerScope = TensorScope.Begin())
                using (var innerTape = new GradientTape<T>())
                {
                    // A transpose traced here belongs to the inner tape and dies with it; caching it in the step-wide
                    // state would hand later outer-tape losses a weight the outer tape never recorded.
                    FusedReadoutPreparedState<T> innerState = default;
                    lossVal = ReadoutLossOn(hDetached, t, ref innerState);
                    var innerGrads = innerTape.ComputeGradients(lossVal, sources: new[] { hDetached });
                    innerTape.Retain(lossVal);
                    innerScope.Keep(lossVal);
                    if (innerGrads.TryGetValue(hDetached, out var gh))
                    {
                        innerTape.Retain(gh);
                        innerScope.Keep(gh);
                        gradH = gh;
                    }
                    else
                    {
                        gradH = new Tensor<T>(h.Shape.ToArray());
                        innerScope.Keep(gradH);
                    }
                }
                var dot = ReduceToScalar(engine, engine.TensorMultiply(h, gradH));
                var dotConst = engine.StopGradient(dot);
                return engine.TensorAdd(engine.StopGradient(lossVal), engine.TensorSubtract(dot, dotConst));
            }

            // Per-step cache for sampled candidate vocabulary readout (built lazily at most once per step).
            int cachedSampleMax = -1;
            bool cachedSampleDetach = false;
            int cachedSampleSeed = 0;
            Tensor<int>? cachedRemappedIds = null;
            Tensor<T>? cachedSampledWeight = null;
            Tensor<T>? cachedSampledBias = null;

            bool TryEnsureSampledReadoutCache(int maxCandidates, bool detachParams, int stepSeed)
            {
                if (preparedIds is null || detachableFusedHead is null
                    || preparedVocabSize < 2 || maxCandidates >= preparedVocabSize)
                    return false;
                if (cachedSampledWeight is not null && cachedSampleMax == maxCandidates
                    && cachedSampleDetach == detachParams && cachedSampleSeed == stepSeed)
                    return true;
                if (!detachableFusedHead.TryGetVocabularyRowsForSampling(
                    out var vocabRows, out var headBias, out bool vocabRowsAreInputMajor))
                    return false;

                BuildSampledCandidates(preparedIds, preparedVocabSize, maxCandidates, stepSeed,
                    out var candidateIds, out var remappedIds);
                int u = candidateIds.Length;

                if (detachParams)
                {
                    using (new NoGradScope<T>())
                    {
                        if (vocabRowsAreInputMajor)
                        {
                            cachedSampledWeight = engine.StopGradient(
                                engine.TensorIndexSelect(vocabRows, candidateIds, axis: 1));
                        }
                        else
                        {
                            var pickedRows = engine.TensorEmbeddingLookup<T, int>(vocabRows, candidateIds);
                            cachedSampledWeight = engine.StopGradient(engine.TensorTranspose(pickedRows));
                        }
                        cachedSampledBias = headBias is not null
                            ? engine.StopGradient(engine.TensorIndexSelect(headBias, candidateIds, axis: 0))
                            : new Tensor<T>(new[] { u });
                    }
                }
                else
                {
                    if (vocabRowsAreInputMajor)
                    {
                        cachedSampledWeight = engine.TensorIndexSelect(vocabRows, candidateIds, axis: 1);
                    }
                    else
                    {
                        var pickedRows = engine.TensorEmbeddingLookup<T, int>(vocabRows, candidateIds);
                        cachedSampledWeight = engine.TensorTranspose(pickedRows);
                    }
                    cachedSampledBias = headBias is not null
                        ? engine.TensorIndexSelect(headBias, candidateIds, axis: 0)
                        : new Tensor<T>(new[] { u });
                }

                cachedRemappedIds = remappedIds;
                cachedSampleMax = maxCandidates;
                cachedSampleDetach = detachParams;
                cachedSampleSeed = stepSeed;
                return true;
            }

            Tensor<T>? TrySampledReadoutLossFn(Tensor<T> h, Tensor<T> t, int maxCandidates, bool detachParams, int stepSeed)
            {
                if (!ReferenceEquals(t, alignedTarget) || !TryEnsureSampledReadoutCache(maxCandidates, detachParams, stepSeed))
                    return null;

                int rows = cachedRemappedIds!.Length;
                int inputDim = cachedSampledWeight!.Shape[0];

                if (detachParams && !preHeadAllDetachable)
                {
                    // Preserve the exact sampled-vocabulary objective (without falling back to full readout) while
                    // respecting any custom/subclassed pre-head ForwardTraced override on an isolated inner tape.
                    var hDetached = engine.StopGradient(h);
                    Tensor<T>? innerLossVal = null;
                    Tensor<T>? gradH = null;
                    using (var innerTape = new GradientTape<T>())
                    {
                        var preHeadInner = PreHeadReadout(hDetached);
                        if (preHeadInner.Rank >= 2
                            && preHeadInner.Shape[preHeadInner.Rank - 1] == inputDim
                            && preHeadInner.Length == rows * inputDim)
                        {
                            var flatInner = preHeadInner.Rank == 2
                                ? preHeadInner
                                : engine.Reshape(preHeadInner, new[] { rows, inputDim });
                            DenseLayer<T>.CountFusedReadoutLoss();
                            innerLossVal = ReduceToScalar(
                                engine,
                                engine.FusedLinearCrossEntropyWithLogits(
                                    flatInner, cachedSampledWeight!, cachedSampledBias!, cachedRemappedIds!));
                            var innerGrads = innerTape.ComputeGradients(innerLossVal, sources: new[] { hDetached });
                            innerTape.Retain(innerLossVal);
                            if (innerGrads.TryGetValue(hDetached, out var gh))
                            {
                                innerTape.Retain(gh);
                                gradH = gh;
                            }
                            else
                            {
                                gradH = new Tensor<T>(h.Shape.ToArray());
                            }
                        }
                    }
                    if (innerLossVal is null || gradH is null)
                        return null;
                    var dot = ReduceToScalar(engine, engine.TensorMultiply(h, gradH));
                    var dotConst = engine.StopGradient(dot);
                    return engine.TensorAdd(engine.StopGradient(innerLossVal), engine.TensorSubtract(dot, dotConst));
                }

                var preHead = detachParams ? PreHeadReadoutDetached(h) : PreHeadReadout(h);
                if (preHead.Rank < 2 || preHead.Shape[preHead.Rank - 1] != inputDim || preHead.Length != rows * inputDim)
                    return null;

                var flatHidden = preHead.Rank == 2 ? preHead : engine.Reshape(preHead, new[] { rows, inputDim });
                DenseLayer<T>.CountFusedReadoutLoss();
                var sampledLoss = engine.FusedLinearCrossEntropyWithLogits(
                    flatHidden, cachedSampledWeight, cachedSampledBias!, cachedRemappedIds);
                return ReduceToScalar(engine, sampledLoss);
            }

            var step = new LocalObjectiveStep<T>(
                input, alignedTarget, engine, Readout, LossFn, hiddenIdx.Count,
                ReadoutLossCore, ReadoutLossDetachedFn, TrySampledReadoutLossFn);

            var outputObjective = rule.BuildOutputObjective(step, prediction, defaultLoss) ?? defaultLoss;
            var combined = outputObjective;

            int locals = 0;
            bool handledByBatchedReadout = false;

            // Depth-stacked single-GEMM readout fast path: instead of launching m separate memory-bound
            // [rows, D] x [D, V] (or [D, U]) GEMMs and allocating m separate [D, V] dWeight buffers, concatenate all
            // selected intermediate hidden states [h_k0; ...; h_k(m-1)] along axis 0 and evaluate the shared pre-head
            bool canBatchPreparedIds = preparedIds is not null && detachableFusedHead is not null;
            bool canBatchDenseLoss = !canBatchPreparedIds
                && CanBatchStandardReadoutLoss(layers[headIndex], loss, alignedTarget, current);
            if (rule is IBatchedLocalReadoutRule batchedRule
                && (canBatchPreparedIds || canBatchDenseLoss))
            {
                var mode = batchedRule.BatchedReadoutMode;
                bool detach = batchedRule.DetachReadoutOnHiddenLayers;
                bool progressive = batchedRule.UseDepthProgressiveWeight;
                double baseWeight = batchedRule.BaseLocalWeight;

                if (CanBatchReadout(mode, preHeadBatchIndependent, detach, preHeadAllDetachable, progressive))
                {
                    int lastHidden = hiddenIdx.Count - 1;
                    var selectedHidden = new List<int>(Math.Max(0, lastHidden));
                    bool allSameShape = true;
                    for (int k = 0; k < lastHidden; k++)
                    {
                        if (!batchedRule.IsSelectedIntermediateHidden(k, hiddenIdx.Count))
                            continue;
                        var hCandidate = hiddenOut[hiddenIdx[k]];
                        if (hCandidate is null || !SameShape(hCandidate, current))
                        {
                            allSameShape = false;
                            break;
                        }
                        selectedHidden.Add(k);
                    }

                    if (allSameShape)
                    {
                        int m = selectedHidden.Count;
                        if (m == 0)
                        {
                            handledByBatchedReadout = true;
                        }
                        else
                        {
                            var stackedInputs = new Tensor<T>[m];
                            int hCount = hiddenIdx.Count;
                            var scales = progressive ? ProgressiveScales(selectedHidden, m, hCount, baseWeight) : null;
                            for (int j = 0; j < m; j++)
                            {
                                int k = selectedHidden[j];
                                var hk = hiddenOut[hiddenIdx[k]]!;
                                if (scales is not null)
                                {
                                    // detach == true is guaranteed here. Rescale backward Jacobian by w_j while
                                    // preserving bit-identical forward values tilde_h == hk (zero ULP drift).
                                    if (scales[j].IsIdentity)
                                    {
                                        stackedInputs[j] = hk;
                                    }
                                    else
                                    {
                                        var scaled = engine.TensorMultiplyScalar(hk, scales[j].Value);
                                        var delta = engine.TensorSubtract(scaled, engine.StopGradient(scaled));
                                        stackedInputs[j] = engine.TensorAdd(engine.StopGradient(hk), delta);
                                    }
                                }
                                else
                                {
                                    stackedInputs[j] = hk;
                                }
                            }

                            var hStacked = m == 1
                                ? stackedInputs[0]
                                : engine.TensorConcatenate(stackedInputs, axis: 0);
                            Tensor<T>? batchedLoss = null;

                            if (mode == BatchedLocalReadoutMode.SampledVocabulary)
                            {
                                int stepSeed = batchedRule.AdvanceAndGetStepSeed(input);
                                if (preparedVocabSize >= 2
                                    && batchedRule.SampledMaxCandidates < preparedVocabSize
                                    && TryEnsureSampledReadoutCache(batchedRule.SampledMaxCandidates, detach, stepSeed))
                                {
                                    var preHeadStacked = detach ? PreHeadReadoutDetached(hStacked) : PreHeadReadout(hStacked);
                                    int singleRows = cachedRemappedIds!.Length;
                                    int totalRows = m * singleRows;
                                    int inputDim = cachedSampledWeight!.Shape[0];
                                    if (preHeadStacked.Rank >= 2
                                        && preHeadStacked.Shape[preHeadStacked.Rank - 1] == inputDim
                                        && preHeadStacked.Length == totalRows * inputDim)
                                    {
                                        var flatStacked = preHeadStacked.Rank == 2
                                            ? preHeadStacked
                                            : engine.Reshape(preHeadStacked, new[] { totalRows, inputDim });
                                        var tiledRemapped = TileIntIds(cachedRemappedIds, m);
                                        DenseLayer<T>.CountFusedReadoutLoss();
                                        batchedLoss = ReduceToScalar(
                                            engine,
                                            engine.FusedLinearCrossEntropyWithLogits(
                                                flatStacked, cachedSampledWeight, cachedSampledBias!, tiledRemapped));
                                    }
                                }
                            }

                            if (batchedLoss is null && canBatchPreparedIds && preparedIds is not null && detachableFusedHead is not null)
                            {
                                var preHeadStacked = detach ? PreHeadReadoutDetached(hStacked) : PreHeadReadout(hStacked);
                                var tiledIds = TileIntIds(preparedIds, m);
                                if (detachableFusedHead.TryComputeFusedLossPrepared(
                                    preHeadStacked, tiledIds, detachParameters: detach,
                                    ref headPreparedState) is { } fusedBatched)
                                {
                                    batchedLoss = ReduceToScalar(engine, fusedBatched);
                                }
                            }
                            else if (batchedLoss is null && canBatchDenseLoss && !detach)
                            {
                                var preHeadStacked = PreHeadReadout(hStacked);
                                var predStacked = layers[headIndex].Forward(preHeadStacked);
                                var tiledTarget = m == 1 ? alignedTarget : TileFirstAxis(engine, alignedTarget, m);
                                batchedLoss = LossFn(predStacked, tiledTarget);
                            }

                            if (batchedLoss is not null)
                            {
                                double scale = progressive ? m : m * baseWeight;
                                var scaledBatched = BitConverter.DoubleToInt64Bits(scale) == BitConverter.DoubleToInt64Bits(1.0)
                                    ? batchedLoss
                                    : engine.TensorMultiplyScalar(batchedLoss, MathHelper.GetNumericOperations<T>().FromDouble(scale));
                                combined = engine.TensorAdd(combined, scaledBatched);
                                locals = m;
                                handledByBatchedReadout = true;
                            }
                        }
                    }
                }
            }

            if (!handledByBatchedReadout)
            {
                for (int k = 0; k < hiddenIdx.Count; k++)
                {
                    int i = hiddenIdx[k];
                    var local = rule.BuildLocalObjective(new LocalObjectiveContext<T>(step, k, i, layers[i],
                        hiddenOut[i] ?? throw new InvalidOperationException($"Hidden layer {i} produced no output.")));
                    if (local is null) continue;
                    combined = engine.TensorAdd(combined, ReduceToScalar(engine, local));
                    locals++;
                }
            }

            var aux = rule.AuxiliaryParameters;
            IReadOnlyList<Tensor<T>> sources;
            HashSet<Tensor<T>> seen;
            if (aux.Count == 0)
            {
                sources = cachedModelSources;
                seen = cachedModelSet;
            }
            else
            {
                var combinedSources = new List<Tensor<T>>(cachedModelSources.Count + aux.Count);
                combinedSources.AddRange(cachedModelSources);
                seen = new HashSet<Tensor<T>>(cachedModelSet, TensorReferenceComparer<Tensor<T>>.Instance);
                foreach (var p in aux)
                    if (seen.Add(p)) combinedSources.Add(p);
                sources = combinedSources;
            }

            var all = tape.ComputeGradients(combined, sources: sources);

            var grads = new Dictionary<Tensor<T>, Tensor<T>>(all.Count, TensorReferenceComparer<Tensor<T>>.Instance);
            if (aux.Count == 0)
            {
                foreach (var kv in all)
                {
                    if (seen.Contains(kv.Key)) grads[kv.Key] = kv.Value;
                }
            }
            else
            {
                var auxGrads = new Dictionary<Tensor<T>, Tensor<T>>(aux.Count, TensorReferenceComparer<Tensor<T>>.Instance);
                var auxSet = new HashSet<Tensor<T>>(aux, TensorReferenceComparer<Tensor<T>>.Instance);
                foreach (var kv in all)
                {
                    if (auxSet.Contains(kv.Key)) auxGrads[kv.Key] = kv.Value;
                    else if (seen.Contains(kv.Key)) grads[kv.Key] = kv.Value;
                }
                rule.ApplyAuxiliaryGradients(auxGrads);
            }

            var protectedTensors = new HashSet<Tensor<T>>(seen, TensorReferenceComparer<Tensor<T>>.Instance)
            {
                input,
                target,
                alignedTarget,
            };

            // The output objective and prediction outlive this tape (the caller reads the loss value and the
            // prediction's shape). Only the loss handed to ComputeGradients is kept automatically; on a GPU engine the
            // rest are released with the tape, so reading the loss threw "GPU intermediate of a finished GradientTape".
            tape.Retain(outputObjective);
            tape.Retain(prediction);
            return new LocalObjectiveGradients<T>(grads, outputObjective, prediction, hiddenIdx.Count, locals, protectedTensors);
        }
        finally
        {
            network.SetTrainingMode(prevTraining);
        }
    }

    private static bool AnyHiddenLayerUninitialized(IList<ILayer<T>> layers, int readoutStart)
    {
        for (int i = 0; i < readoutStart; i++)
        {
            if (layers[i] is LayerBase<T> { IsInitialized: false })
                return true;
        }
        return false;
    }

    /// <summary>
    /// Resolves and initializes every uninitialized hidden layer before the recorded hidden pass, forwarding the input
    /// through the hidden prefix without gradient recording and in inference mode so the extra forward leaves no trace
    /// on the tape or in running statistics. The caller's training mode is restored afterwards.
    /// </summary>
    private static void MaterializeLazyHiddenLayers(
        NeuralNetworkBase<T> network, IList<ILayer<T>> layers, int readoutStart, Tensor<T> input)
    {
        int lastLazy = -1;
        for (int i = 0; i < readoutStart; i++)
        {
            if (layers[i] is LayerBase<T> { IsInitialized: false })
                lastLazy = i;
        }
        if (lastLazy < 0) return;

        bool prevTraining = network.IsTrainingMode;
        network.SetTrainingMode(false);
        try
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var current = input;
            for (int i = 0; i <= lastLazy; i++)
            {
                if (i == lastLazy && layers[i] is LayerBase<T> { IsInitialized: false } lazy)
                {
                    lazy.InitializeFromInputWithoutForward(current);
                    break;
                }
                current = layers[i].Forward(current);
            }
        }
        finally
        {
            network.SetTrainingMode(prevTraining);
        }
    }

    private static bool AnyLayerUninitialized(IList<ILayer<T>> layers)
    {
        for (int i = 0; i < layers.Count; i++)
        {
            if (layers[i] is LayerBase<T> { IsInitialized: false })
                return true;
        }
        return false;
    }

    private readonly struct BlockRange
    {
        public readonly int StartNet;
        public readonly int EndNet;
        public readonly int StartHiddenK;
        public readonly int EndHiddenK;

        public BlockRange(int startNet, int endNet, int startHiddenK, int endHiddenK)
        {
            StartNet = startNet;
            EndNet = endNet;
            StartHiddenK = startHiddenK;
            EndHiddenK = endHiddenK;
        }
    }

    private static LocalObjectiveGradients<T> ComputeSequentialBlocks(
        IList<ILayer<T>> layers,
        int readoutStart,
        int headIndex,
        List<Tensor<T>>[] paramsOf,
        List<int> hiddenIdx,
        List<Tensor<T>> cachedModelSources,
        HashSet<Tensor<T>> cachedModelSet,
        Tensor<T> input,
        Tensor<T> target,
        ILocalObjectiveCreditRule<T> rule,
        ISequentialBlockLocalCreditRule seqRule,
        LossFunctionBase<T> loss,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> alignTarget)
    {
        IEngine engine = AiDotNetEngine.Current;
        int hiddenCount = hiddenIdx.Count;

        var blocks = new List<BlockRange>();
        int blockStartNet = 0;
        int blockStartK = 0;
        for (int k = 1; k < hiddenCount; k++)
        {
            if (seqRule.ShouldDetachBeforeHiddenLayer(k, hiddenCount))
            {
                blocks.Add(new BlockRange(blockStartNet, hiddenIdx[k], blockStartK, k - 1));
                blockStartNet = hiddenIdx[k];
                blockStartK = k;
            }
        }
        blocks.Add(new BlockRange(blockStartNet, readoutStart, blockStartK, hiddenCount - 1));

        var fusedHead = layers[headIndex] as IFusedReadoutLossLayer<T>;
        var detachableFusedHead = fusedHead as IDetachableFusedReadoutLossLayer<T>;
        bool canTryFuseTerminal = fusedHead is not null
            && rule is IOutputPredictionOptionalRule { UsesOutputPrediction: false };

        var aux = rule.AuxiliaryParameters;
        IReadOnlyList<Tensor<T>> allSources;
        HashSet<Tensor<T>> allModelSeen;
        if (aux.Count == 0)
        {
            allSources = cachedModelSources;
            allModelSeen = cachedModelSet;
        }
        else
        {
            var combinedSources = new List<Tensor<T>>(cachedModelSources.Count + aux.Count);
            combinedSources.AddRange(cachedModelSources);
            allModelSeen = new HashSet<Tensor<T>>(cachedModelSet, TensorReferenceComparer<Tensor<T>>.Instance);
            foreach (var p in aux)
            {
                if (allModelSeen.Add(p)) combinedSources.Add(p);
            }
            allSources = combinedSources;
        }
        var auxSet = aux.Count == 0 ? null : new HashSet<Tensor<T>>(aux, TensorReferenceComparer<Tensor<T>>.Instance);
        var grads = new Dictionary<Tensor<T>, Tensor<T>>(cachedModelSources.Count, TensorReferenceComparer<Tensor<T>>.Instance);
        var auxGrads = new Dictionary<Tensor<T>, Tensor<T>>(aux.Count, TensorReferenceComparer<Tensor<T>>.Instance);

        bool targetPrepared = false;
        bool verdictFromCache = false;
        Tensor<T> alignedTarget = target;
        Tensor<int>? preparedIds = null;
        int preparedVocabSize = 0;

        int cachedCandidateMax = -1;
        int cachedCandidateSeed = 0;
        Tensor<int>? cachedCandidateIds = null;
        Tensor<int>? cachedRemappedIds = null;
        Tensor<T>? cachedDetachedSampledWeight = null;
        Tensor<T>? cachedDetachedSampledBias = null;

        void EnsureAlignedAndPrepared(Tensor<T> sampleHidden)
        {
            if (targetPrepared) return;

            // A cached verdict for this head, loss instance and shapes replaces the probe: the result matches the
            // uncached path, where an accepted probe sets the aligned target to the raw target, after the detachable
            // head has had its chance to prepare class ids (it gets the same pre-head readout shape here).
            if (fusedHead is not null && canTryFuseTerminal
                && s_fusedProbeVerdicts.TryGetValue(fusedHead, out var cachedSlot)
                && cachedSlot.Verdict is { } verdict && verdict.Matches(loss, sampleHidden, target))
            {
                if (detachableFusedHead is not null)
                {
                    preparedIds = detachableFusedHead.TryPrepareClassIndexTarget(
                        target, loss, verdict.ReadoutShape.Length, (int[])verdict.ReadoutShape.Clone(), out preparedVocabSize);
                }
                alignedTarget = target;
                targetPrepared = true;
                verdictFromCache = true;
                return;
            }

            using var suspend = TensorScope.Suspend();
            using var noGrad = new NoGradScope<T>();
            var r = engine.StopGradient(sampleHidden);
            for (int i = readoutStart; i < headIndex; i++)
                r = SegmentedBlockGraphCache<T>.ForwardDetachedBlock(layers[i], r);

            if (canTryFuseTerminal && detachableFusedHead is not null)
            {
                preparedIds = detachableFusedHead.TryPrepareClassIndexTarget(
                    target, loss, r.Rank, r.Shape.ToArray(), out preparedVocabSize);
                if (preparedIds is not null)
                {
                    alignedTarget = target;
                    targetPrepared = true;
                    return;
                }
            }

            if (fusedHead is not null && canTryFuseTerminal)
            {
                FusedProbeObserver?.Invoke();
                var slot = s_fusedProbeVerdicts.GetValue(fusedHead, _ => new FusedProbeVerdictSlot());
                if (fusedHead.TryComputeFusedLoss(r, target, loss) is not null)
                {
                    // A cached verdict hands every later step the raw target. That equals what the uncached path gives
                    // even in a step where the head would decline (it aligns the target to the head's prediction) only
                    // when aligning leaves the target unchanged, which depends on the shapes alone, all in the key.
                    // Checked once here with the head's real prediction; otherwise every step keeps probing.
                    bool alignKeepsTarget = ReferenceEquals(alignTarget(layers[headIndex].Forward(r), target), target);
                    slot.Verdict = alignKeepsTarget
                        ? new FusedProbeVerdict(loss, sampleHidden.Shape.ToArray(), target.Shape.ToArray(), r.Shape.ToArray())
                        : null;
                    alignedTarget = target;
                    targetPrepared = true;
                    return;
                }
                slot.Verdict = null;
            }

            var probePred = layers[headIndex].Forward(r);
            alignedTarget = alignTarget(probePred, target);
            if (detachableFusedHead is not null)
            {
                preparedIds = detachableFusedHead.TryPrepareClassIndexTarget(
                    alignedTarget, loss, r.Rank, r.Shape.ToArray(), out preparedVocabSize);
            }
            targetPrepared = true;
        }

        void AccumulateBlockGradients(IReadOnlyDictionary<Tensor<T>, Tensor<T>> blockAll, GradientTape<T> blockTape, TensorScope blockScope)
        {
            foreach (var kv in blockAll)
            {
                var targetMap = auxSet is not null && auxSet.Contains(kv.Key)
                    ? auxGrads
                    : (allModelSeen.Contains(kv.Key) ? grads : null);
                if (targetMap is null) continue;

                if (!targetMap.TryGetValue(kv.Key, out var existing))
                {
                    blockTape.Retain(kv.Value);
                    blockScope.Keep(kv.Value);
                    targetMap[kv.Key] = kv.Value;
                }
                else
                {
                    using var suspend = TensorScope.Suspend();
                    using var noGrad = new NoGradScope<T>();
                    engine.TensorAddInPlace(existing, kv.Value);
                }
            }
        }

        Tensor<T> blockInput = input;
        Tensor<T>? ownedBlockInput = null;
        // The detached input of the next block lives here from the moment it is created until it becomes
        // ownedBlockInput, so the finally below releases it when the rest of its block throws.
        Tensor<T>? nextOwnedBlockInput = null;
        Tensor<T>? finalOutputObjective = null;
        Tensor<T>? finalPrediction = null;
        int totalLocals = 0;

        try
        {
        for (int b = 0; b < blocks.Count; b++)
        {
            var block = blocks[b];
            bool isTerminalBlock = b == blocks.Count - 1;

            using var blockTape = new GradientTape<T>();
            using var blockScope = TensorScope.Begin();

            var hiddenOut = new Tensor<T>?[layers.Count];
            var current = blockInput;
            int kCursor = block.StartHiddenK;
            for (int i = block.StartNet; i < block.EndNet; i++)
            {
                if (paramsOf[i].Count > 0)
                {
                    bool shouldDetach = i > block.StartNet
                        && seqRule.ShouldDetachBeforeHiddenLayer(kCursor, hiddenCount);
                    if (shouldDetach)
                        current = engine.StopGradient(current);
                    current = layers[i].Forward(current);
                    hiddenOut[i] = current;
                    kCursor++;
                }
                else
                {
                    current = layers[i].Forward(current);
                }
            }

            EnsureAlignedAndPrepared(current);

            bool preHeadAllDetachable = true;
            for (int i = readoutStart; i < headIndex; i++)
            {
                bool hasParams = paramsOf[i].Count > 0;
                if (layers[i] is IDetachablePreHeadLayer<T> detachablePreHead)
                {
                    if (!detachablePreHead.CanForwardWithDetachedParameters && hasParams)
                        preHeadAllDetachable = false;
                }
                else if (hasParams)
                {
                    preHeadAllDetachable = false;
                }
            }

            var blockPreHeadDetachedStates = preHeadAllDetachable && headIndex > readoutStart
                ? new object?[headIndex - readoutStart]
                : Array.Empty<object?>();
            FusedReadoutPreparedState<T> blockHeadPreparedState = default;

            Tensor<T> PreHeadReadout(Tensor<T> h)
            {
                var r = h;
                for (int i = readoutStart; i < headIndex; i++) r = layers[i].Forward(r);
                return r;
            }

            Tensor<T> PreHeadReadoutDetached(Tensor<T> h)
            {
                var r = h;
                for (int i = readoutStart; i < headIndex; i++)
                {
                    if (layers[i] is IDetachablePreHeadLayer<T> { CanForwardWithDetachedParameters: true } detachable)
                    {
                        int slot = i - readoutStart;
                        r = detachable.ForwardWithDetachedParameters(r, ref blockPreHeadDetachedStates[slot]);
                    }
                    else
                    {
                        r = layers[i].Forward(r);
                    }
                }
                return r;
            }

            Tensor<T> Readout(Tensor<T> h) => layers[headIndex].Forward(PreHeadReadout(h));
            Tensor<T> LossFn(Tensor<T> p, Tensor<T> t) => ReduceToScalar(engine, loss.ComputeTapeLoss(p, t));

            Tensor<T> ReadoutLossCore(Tensor<T> h, Tensor<T> t) => ReadoutLossOn(h, t, ref blockHeadPreparedState);

            // The prepared state is a parameter so the inner-tape fallback below can pass its own: a transpose traced on
            // an inner tape dies with it, and caching it in the block-wide state would hand later losses on this block's
            // tape a weight that tape never recorded (the tied head would get no gradient from them).
            Tensor<T> ReadoutLossOn(Tensor<T> h, Tensor<T> t, ref FusedReadoutPreparedState<T> state)
            {
                var preHead = PreHeadReadout(h);
                if (ReferenceEquals(t, alignedTarget) && preparedIds is not null && detachableFusedHead is not null
                    && detachableFusedHead.TryComputeFusedLossPrepared(
                        preHead, preparedIds, detachParameters: false,
                        ref state) is { } preparedFused)
                {
                    return ReduceToScalar(engine, preparedFused);
                }
                if (fusedHead?.TryComputeFusedLoss(preHead, t, loss) is { } fused)
                    return ReduceToScalar(engine, fused);
                return LossFn(layers[headIndex].Forward(preHead), t);
            }

            Tensor<T> ReadoutLossDetachedFn(Tensor<T> h, Tensor<T> t)
            {
                if (preHeadAllDetachable && ReferenceEquals(t, alignedTarget) && preparedIds is not null
                    && detachableFusedHead is not null)
                {
                    var preHead = PreHeadReadoutDetached(h);
                    if (detachableFusedHead.TryComputeFusedLossPrepared(
                        preHead, preparedIds, detachParameters: true,
                        ref blockHeadPreparedState) is { } detachedFused)
                    {
                        return ReduceToScalar(engine, detachedFused);
                    }
                }

                var hDetached = engine.StopGradient(h);
                Tensor<T> lossVal;
                Tensor<T> gradH;
                using (var innerScope = TensorScope.Begin())
                using (var innerTape = new GradientTape<T>())
                {
                    FusedReadoutPreparedState<T> innerState = default;
                    lossVal = ReadoutLossOn(hDetached, t, ref innerState);
                    var innerGrads = innerTape.ComputeGradients(lossVal, sources: new[] { hDetached });
                    innerTape.Retain(lossVal);
                    innerScope.Keep(lossVal);
                    if (innerGrads.TryGetValue(hDetached, out var gh))
                    {
                        innerTape.Retain(gh);
                        innerScope.Keep(gh);
                        gradH = gh;
                    }
                    else
                    {
                        gradH = new Tensor<T>(h.Shape.ToArray());
                        innerScope.Keep(gradH);
                    }
                }
                var dot = ReduceToScalar(engine, engine.TensorMultiply(h, gradH));
                var dotConst = engine.StopGradient(dot);
                return engine.TensorAdd(engine.StopGradient(lossVal), engine.TensorSubtract(dot, dotConst));
            }

            Tensor<T>? TrySampledReadoutLossFn(Tensor<T> h, Tensor<T> t, int maxCandidates, bool detachParams, int stepSeed)
            {
                if (!ReferenceEquals(t, alignedTarget) || preparedIds is null || detachableFusedHead is null
                    || preparedVocabSize < 2 || maxCandidates >= preparedVocabSize)
                    return null;
                if (!detachableFusedHead.TryGetVocabularyRowsForSampling(
                    out var vocabRows, out var headBias, out bool vocabRowsAreInputMajor))
                    return null;

                if (cachedCandidateIds is null || cachedRemappedIds is null
                    || cachedCandidateMax != maxCandidates || cachedCandidateSeed != stepSeed)
                {
                    cachedCandidateIds?.Dispose();
                    cachedRemappedIds?.Dispose();
                    cachedDetachedSampledWeight?.Dispose();
                    cachedDetachedSampledBias?.Dispose();
                    using (TensorScope.Suspend())
                    {
                        BuildSampledCandidates(preparedIds, preparedVocabSize, maxCandidates, stepSeed,
                            out cachedCandidateIds, out cachedRemappedIds);
                        cachedCandidateMax = maxCandidates;
                        cachedCandidateSeed = stepSeed;
                        cachedDetachedSampledWeight = null;
                        cachedDetachedSampledBias = null;
                    }
                }

                if (cachedCandidateIds is not { } candidateIds || cachedRemappedIds is not { } remappedIds)
                {
                    return null;
                }

                int u = candidateIds.Length;
                Tensor<T> sampledWeight;
                Tensor<T> sampledBias;

                if (detachParams)
                {
                    if (cachedDetachedSampledWeight is null || cachedDetachedSampledBias is null)
                    {
                        cachedDetachedSampledWeight?.Dispose();
                        cachedDetachedSampledBias?.Dispose();
                        using (new NoGradScope<T>())
                        {
                            Tensor<T> selectedWeight;
                            if (vocabRowsAreInputMajor)
                            {
                                selectedWeight = engine.TensorIndexSelect(vocabRows, candidateIds, axis: 1);
                            }
                            else
                            {
                                var pickedRows = engine.TensorEmbeddingLookup<T, int>(vocabRows, candidateIds);
                                selectedWeight = engine.TensorTranspose(pickedRows);
                            }

                            Tensor<T>? selectedBias = headBias is not null
                                ? engine.TensorIndexSelect(headBias, candidateIds, axis: 0)
                                : null;

                            using (TensorScope.Suspend())
                            {
                                cachedDetachedSampledWeight = engine.StopGradient(selectedWeight);
                                cachedDetachedSampledBias = selectedBias is not null
                                    ? engine.StopGradient(selectedBias)
                                    : new Tensor<T>(new[] { u });
                            }
                        }
                    }
                    sampledWeight = cachedDetachedSampledWeight;
                    sampledBias = cachedDetachedSampledBias;
                }
                else
                {
                    if (vocabRowsAreInputMajor)
                    {
                        sampledWeight = engine.TensorIndexSelect(vocabRows, candidateIds, axis: 1);
                    }
                    else
                    {
                        var pickedRows = engine.TensorEmbeddingLookup<T, int>(vocabRows, candidateIds);
                        sampledWeight = engine.TensorTranspose(pickedRows);
                    }
                    sampledBias = headBias is not null
                        ? engine.TensorIndexSelect(headBias, candidateIds, axis: 0)
                        : new Tensor<T>(new[] { u });
                }

                int rows = remappedIds.Length;
                int inputDim = sampledWeight.Shape[0];

                if (detachParams && !preHeadAllDetachable)
                {
                    var hDetached = engine.StopGradient(h);
                    Tensor<T>? innerLossVal = null;
                    Tensor<T>? gradH = null;
                    using (var innerTape = new GradientTape<T>())
                    {
                        var preHeadInner = PreHeadReadout(hDetached);
                        if (preHeadInner.Rank >= 2
                            && preHeadInner.Shape[preHeadInner.Rank - 1] == inputDim
                            && preHeadInner.Length == rows * inputDim)
                        {
                            var flatInner = preHeadInner.Rank == 2
                                ? preHeadInner
                                : engine.Reshape(preHeadInner, new[] { rows, inputDim });
                            DenseLayer<T>.CountFusedReadoutLoss();
                            innerLossVal = ReduceToScalar(
                                engine,
                                engine.FusedLinearCrossEntropyWithLogits(
                                    flatInner, sampledWeight, sampledBias, remappedIds));
                            var innerGrads = innerTape.ComputeGradients(innerLossVal, sources: new[] { hDetached });
                            innerTape.Retain(innerLossVal);
                            if (innerGrads.TryGetValue(hDetached, out var gh))
                            {
                                innerTape.Retain(gh);
                                gradH = gh;
                            }
                            else
                            {
                                gradH = new Tensor<T>(h.Shape.ToArray());
                            }
                        }
                    }
                    if (innerLossVal is null || gradH is null)
                        return null;
                    var dot = ReduceToScalar(engine, engine.TensorMultiply(h, gradH));
                    var dotConst = engine.StopGradient(dot);
                    return engine.TensorAdd(engine.StopGradient(innerLossVal), engine.TensorSubtract(dot, dotConst));
                }

                var preHead = detachParams ? PreHeadReadoutDetached(h) : PreHeadReadout(h);
                if (preHead.Rank < 2 || preHead.Shape[preHead.Rank - 1] != inputDim || preHead.Length != rows * inputDim)
                    return null;

                var flatHidden = preHead.Rank == 2 ? preHead : engine.Reshape(preHead, new[] { rows, inputDim });
                DenseLayer<T>.CountFusedReadoutLoss();
                var sampledLoss = engine.FusedLinearCrossEntropyWithLogits(
                    flatHidden, sampledWeight, sampledBias, remappedIds);
                return ReduceToScalar(engine, sampledLoss);
            }

            var step = new LocalObjectiveStep<T>(
                input, alignedTarget, engine, Readout, LossFn, hiddenCount,
                ReadoutLossCore, ReadoutLossDetachedFn, TrySampledReadoutLossFn);

            Tensor<T>? blockCombined = null;
            if (isTerminalBlock)
            {
                var preHeadFinal = PreHeadReadout(current);
                Tensor<T> prediction;
                Tensor<T> defaultLoss;

                if (canTryFuseTerminal && detachableFusedHead is not null && preparedIds is not null
                    && detachableFusedHead.TryComputeFusedLossPrepared(
                        preHeadFinal, preparedIds, detachParameters: false,
                        ref blockHeadPreparedState) is { } fusedOut)
                {
                    prediction = preHeadFinal;
                    defaultLoss = ReduceToScalar(engine, fusedOut);
                }
                else if (fusedHead is not null && canTryFuseTerminal
                    && fusedHead.TryComputeFusedLoss(preHeadFinal, alignedTarget, loss) is { } genericFusedOut)
                {
                    prediction = preHeadFinal;
                    defaultLoss = ReduceToScalar(engine, genericFusedOut);
                }
                else
                {
                    // A head that accepted this loss and these shapes earlier declined now, so the verdict depends on
                    // more than the cache key: drop it and let the next step probe again.
                    if (verdictFromCache && fusedHead is not null && s_fusedProbeVerdicts.TryGetValue(fusedHead, out var staleSlot))
                        staleSlot.Verdict = null;
                    prediction = layers[headIndex].Forward(preHeadFinal);
                    defaultLoss = LossFn(prediction, alignedTarget);
                }

                var outputObjective = rule.BuildOutputObjective(step, prediction, defaultLoss) ?? defaultLoss;
                blockCombined = outputObjective;
                finalOutputObjective = outputObjective;
                finalPrediction = prediction;
            }
            else
            {
                using (TensorScope.Suspend())
                {
                    nextOwnedBlockInput = engine.StopGradient(current);
                }
                BlockInputDetachedObserver?.Invoke(nextOwnedBlockInput);
            }

            for (int k = block.StartHiddenK; k <= block.EndHiddenK; k++)
            {
                int i = hiddenIdx[k];
                var local = rule.BuildLocalObjective(new LocalObjectiveContext<T>(
                    step, k, i, layers[i],
                    hiddenOut[i] ?? throw new InvalidOperationException($"Hidden layer {i} produced no output.")));
                if (local is null) continue;
                var reduced = ReduceToScalar(engine, local);
                blockCombined = blockCombined is null
                    ? reduced
                    : engine.TensorAdd(blockCombined, reduced);
                totalLocals++;
            }

            if (blockCombined is not null)
            {
                // Request gradients for all model/auxiliary leaf parameters: because blockTape only recorded
                // Block b (with blockInput detached via StopGradient), earlier blocks' private parameters have
                // zero graph path and are untouched, while shared/tied parameters (e.g., TiedEmbeddingHeadLayer
                // or shared-substrate roots owned by Layer 0) retain 100% of their block/readout gradients.
                var blockAll = blockTape.ComputeGradients(blockCombined, sources: allSources);
                AccumulateBlockGradients(blockAll, blockTape, blockScope);
            }

            if (isTerminalBlock)
            {
                if (finalOutputObjective is { } termObj)
                {
                    blockTape.Retain(termObj);
                    blockScope.Keep(termObj);
                }
                if (finalPrediction is { } termPred)
                {
                    blockTape.Retain(termPred);
                    blockScope.Keep(termPred);
                }
            }

            if (ownedBlockInput is { } prevBlockInput
                && !TensorReferenceComparer<Tensor<T>>.Instance.Equals(prevBlockInput, input))
            {
                prevBlockInput.Dispose();
            }
            ownedBlockInput = nextOwnedBlockInput;
            if (nextOwnedBlockInput is not null)
                blockInput = nextOwnedBlockInput;
            nextOwnedBlockInput = null;
        }
        }
        catch
        {
            var protectedOnError = new HashSet<Tensor<T>>(allModelSeen, TensorReferenceComparer<Tensor<T>>.Instance)
            {
                input,
                target,
                alignedTarget,
            };
            foreach (var g in grads.Values)
            {
                DisposeIfUnprotected(g, protectedOnError);
            }
            foreach (var ag in auxGrads.Values)
            {
                DisposeIfUnprotected(ag, protectedOnError);
            }
            DisposeIfUnprotected(finalOutputObjective, protectedOnError);
            DisposeIfUnprotected(finalPrediction, protectedOnError);
            throw;
        }
        finally
        {
            if (ownedBlockInput is { } remainingBlockInput
                && !TensorReferenceComparer<Tensor<T>>.Instance.Equals(remainingBlockInput, input))
            {
                remainingBlockInput.Dispose();
            }
            if (nextOwnedBlockInput is { } pendingBlockInput
                && !TensorReferenceComparer<Tensor<T>>.Instance.Equals(pendingBlockInput, input))
            {
                pendingBlockInput.Dispose();
            }
            cachedDetachedSampledWeight?.Dispose();
            cachedDetachedSampledBias?.Dispose();
            cachedCandidateIds?.Dispose();
            cachedRemappedIds?.Dispose();
            preparedIds?.Dispose();
        }

        var protectedTensors = new HashSet<Tensor<T>>(allModelSeen, TensorReferenceComparer<Tensor<T>>.Instance)
        {
            input,
            target,
            alignedTarget,
        };
        try
        {
            rule.ApplyAuxiliaryGradients(auxGrads);
            var auxDisposed = new HashSet<Tensor<T>>(protectedTensors, TensorReferenceComparer<Tensor<T>>.Instance);
            foreach (var ag in auxGrads.Values)
            {
                DisposeIfUnprotected(ag, auxDisposed);
            }
        }
        catch
        {
            foreach (var ag in auxGrads.Values)
            {
                DisposeIfUnprotected(ag, protectedTensors);
            }
            foreach (var g in grads.Values)
            {
                DisposeIfUnprotected(g, protectedTensors);
            }
            DisposeIfUnprotected(finalOutputObjective, protectedTensors);
            DisposeIfUnprotected(finalPrediction, protectedTensors);
            throw;
        }

        return new LocalObjectiveGradients<T>(
            grads,
            finalOutputObjective ?? throw new InvalidOperationException("Terminal block did not produce an output objective."),
            finalPrediction ?? throw new InvalidOperationException("Terminal block did not produce a prediction."),
            hiddenCount,
            totalLocals,
            protectedTensors);
    }

    private static void DisposeIfUnprotected(Tensor<T>? candidate, HashSet<Tensor<T>> seen)
    {
        if (candidate is { } tensor && seen.Add(tensor))
        {
            tensor.Dispose();
        }
    }

    internal static void BuildSampledCandidates(
        Tensor<int> targetIds,
        int vocabSize,
        int maxCandidates,
        int stepSeed,
        out Tensor<int> candidateIds,
        out Tensor<int> remappedIds)
    {
        int rows = targetIds.Length;
        var map = new Dictionary<int, int>(Math.Min(vocabSize, Math.Max(rows, maxCandidates)));
        var candidates = new List<int>(Math.Min(vocabSize, Math.Max(rows, maxCandidates)));
        remappedIds = new Tensor<int>(new[] { rows });

        for (int r = 0; r < rows; r++)
        {
            int id = targetIds.GetFlat(r);
            if (!map.TryGetValue(id, out int localIdx))
            {
                localIdx = candidates.Count;
                map[id] = localIdx;
                candidates.Add(id);
            }
            remappedIds.SetFlat(r, localIdx);
        }

        int targetCount = Math.Min(vocabSize, Math.Max(candidates.Count, maxCandidates));
        uint state = unchecked((uint)stepSeed * 2654435761u) ^ 0x9E3779B9u;
        if (state == 0u) state = 0x6D2B79F5u;

        // Fill remaining slots with uniform distinct negative vocabulary indices; fall back to linear probe if dense.
        int attempts = 0;
        int maxRandomAttempts = (targetCount - candidates.Count) * 4;
        while (candidates.Count < targetCount && attempts < maxRandomAttempts)
        {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            int neg = (int)(state % (uint)vocabSize);
            attempts++;
            if (!map.ContainsKey(neg))
            {
                map[neg] = candidates.Count;
                candidates.Add(neg);
            }
        }

        if (candidates.Count < targetCount)
        {
            int start = (int)(state % (uint)vocabSize);
            for (int offset = 0; offset < vocabSize && candidates.Count < targetCount; offset++)
            {
                int neg = (start + offset) % vocabSize;
                if (!map.ContainsKey(neg))
                {
                    map[neg] = candidates.Count;
                    candidates.Add(neg);
                }
            }
        }

        candidateIds = new Tensor<int>(candidates.ToArray(), new[] { candidates.Count });
    }

    private static bool SameShape(Tensor<T> a, Tensor<T> b)
    {
        if (a.Rank != b.Rank) return false;
        for (int axis = 0; axis < a.Rank; axis++)
            if (a.Shape[axis] != b.Shape[axis]) return false;
        return true;
    }

    private static Tensor<int> TileIntIds(Tensor<int> ids, int count)
    {
        if (count == 1) return ids;
        int rows = ids.Length;
        var tiled = new int[count * rows];
        ids.AsSpan().Slice(0, rows).CopyTo(tiled.AsSpan(0, rows));
        for (int c = 1; c < count; c++)
            Array.Copy(tiled, 0, tiled, c * rows, rows);
        return new Tensor<int>(tiled, new[] { count * rows });
    }

    private static bool CanBatchReadout(
        BatchedLocalReadoutMode mode,
        bool preHeadBatchIndependent,
        bool detach,
        bool preHeadAllDetachable,
        bool progressive)
    {
        if (mode == BatchedLocalReadoutMode.None || !preHeadBatchIndependent)
            return false;
        return detach ? preHeadAllDetachable : !progressive;
    }

    private static bool CanBatchStandardReadoutLoss(
        ILayer<T> headLayer,
        LossFunctionBase<T> loss,
        Tensor<T> alignedTarget,
        Tensor<T> terminalHidden)
    {
        if (typeof(T) != typeof(float))
        {
            return false;
        }

        var headType = headLayer.GetType();
        if (headType != typeof(DenseLayer<T>)
            && headType != typeof(FullyConnectedLayer<T>)
            && headType != typeof(TiedEmbeddingHeadLayer<T>))
        {
            return false;
        }

        var lossType = loss.GetType();
        if (lossType != typeof(CategoricalCrossEntropyLoss<T>)
            && lossType != typeof(CrossEntropyWithLogitsLoss<T>)
            && lossType != typeof(MeanSquaredErrorLoss<T>))
        {
            return false;
        }

        return alignedTarget.Rank >= 1
            && terminalHidden.Rank >= 2
            && alignedTarget.Shape[0] == terminalHidden.Shape[0];
    }

    private static Tensor<T> TileFirstAxis(IEngine engine, Tensor<T> tensor, int count)
    {
        if (count <= 1) return tensor;
        var multiples = new int[tensor.Rank];
        multiples[0] = count;
        for (int d = 1; d < multiples.Length; d++) multiples[d] = 1;
        return engine.TensorTile(tensor, multiples);
    }

    internal static bool TryBuildCompilableLocalObjective(
        NeuralNetworkBase<T> network,
        Tensor<T> sampleInput,
        ILocalObjectiveCreditRule<T> rule,
        LossFunctionBase<T> loss,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> alignTarget,
        out Func<Tensor<T>, Tensor<T>> forward,
        out Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss)
    {
        forward = static x => x;
        computeLoss = static (p, _) => p;

        if (rule is not TiedReadoutLocalErrorCreditRule<T> tiedRule
            || rule.AuxiliaryParameters.Count != 0
            || BlockInputDetachedObserver is not null
            || ResultObserver is not null)
        {
            return false;
        }

        var lossType = loss.GetType();
        if (lossType != typeof(CategoricalCrossEntropyLoss<T>)
            && lossType != typeof(CrossEntropyWithLogitsLoss<T>)
            && lossType != typeof(MeanSquaredErrorLoss<T>))
        {
            return false;
        }

        var layers = network.Layers;
        int readoutCount = tiedRule.ReadoutLayerCount;
        if (readoutCount < 1 || readoutCount >= layers.Count)
            return false;

        if (AnyLayerUninitialized(layers))
            MaterializeLazyHiddenLayers(network, layers, layers.Count, sampleInput);

        var (paramsOf, hiddenIdx, _, _) = GetOrBuildTopology(network, readoutCount);
        if (hiddenIdx.Count == 0)
        {
            MaterializeLazyHiddenLayers(network, layers, layers.Count, sampleInput);
            (paramsOf, hiddenIdx, _, _) = GetOrBuildTopology(network, readoutCount);
            if (hiddenIdx.Count == 0)
                return false;
        }

        int readoutStart = layers.Count - readoutCount;
        int headIndex = layers.Count - 1;
        var batchedRule = (IBatchedLocalReadoutRule)tiedRule;
        int lastHidden = hiddenIdx.Count - 1;
        var selectedHidden = new List<int>(Math.Max(0, lastHidden));
        for (int k = 0; k < lastHidden; k++)
        {
            if (batchedRule.IsSelectedIntermediateHidden(k, hiddenIdx.Count))
                selectedHidden.Add(k);
        }

        var selectedIndices = selectedHidden.ToArray();
        Tensor<T>[]? stepIntermediates = null;
        Tensor<T>? terminalHidden = null;
        var fusedHead = layers[headIndex] as IFusedReadoutLossLayer<T>;
        var detachableFusedHead = layers[headIndex] as IDetachableFusedReadoutLossLayer<T>;
        var detachableHeadAsPre = layers[headIndex] as IDetachablePreHeadLayer<T>;
        bool detachHiddenReadout = tiedRule.DetachReadoutOnHiddenLayers;

        if (detachHiddenReadout)
        {
            for (int i = readoutStart; i < headIndex; i++)
            {
                bool hasParams = paramsOf[i].Count > 0 || layers[i] is LayerBase<T> { IsInitialized: false };
                if (hasParams && layers[i] is not IDetachablePreHeadLayer<T> { CanForwardWithDetachedParameters: true })
                {
                    return false;
                }
            }

            bool headHasParams = paramsOf[headIndex].Count > 0 || layers[headIndex] is LayerBase<T> { IsInitialized: false };
            if (headHasParams
                && detachableFusedHead is null
                && (detachableHeadAsPre is null || !detachableHeadAsPre.CanForwardWithDetachedParameters))
            {
                return false;
            }
        }

        Tensor<T> RunPreHead(Tensor<T> h)
        {
            var r = h;
            for (int i = readoutStart; i < headIndex; i++)
                r = layers[i].Forward(r);
            return r;
        }

        Tensor<T> RunReadout(Tensor<T> h)
        {
            return layers[headIndex].Forward(RunPreHead(h));
        }

        forward = x =>
        {
            var eng = AiDotNetEngine.Current;
            var hiddenOut = new Tensor<T>?[readoutStart];
            var current = x;
            for (int i = 0; i < readoutStart; i++)
            {
                if (paramsOf[i].Count > 0 && i > 0)
                    current = eng.StopGradient(current);
                current = layers[i].Forward(current);
                hiddenOut[i] = current;
            }

            terminalHidden = current;
            if (selectedIndices.Length > 0)
            {
                var captured = new Tensor<T>[selectedIndices.Length];
                for (int j = 0; j < selectedIndices.Length; j++)
                {
                    var hk = hiddenOut[hiddenIdx[selectedIndices[j]]];
                    if (hk is null)
                        throw new InvalidOperationException("Selected hidden layer produced no output.");
                    captured[j] = hk;
                }
                stepIntermediates = captured;
            }
            else
            {
                stepIntermediates = Array.Empty<Tensor<T>>();
            }

            return fusedHead is not null ? RunPreHead(current) : RunReadout(current);
        };

        computeLoss = (terminalOut, tgt) =>
        {
            var eng = AiDotNetEngine.Current;
            var ops = MathHelper.GetNumericOperations<T>();
            Tensor<T>? terminalPred = null;
            Tensor<T> alignedTgt;
            Tensor<T> combined;

            if (fusedHead is not null && fusedHead.TryComputeFusedLoss(terminalOut, tgt, loss) is { } fusedTerm)
            {
                alignedTgt = tgt;
                combined = ReduceToScalar(eng, fusedTerm);
            }
            else
            {
                terminalPred = fusedHead is not null ? layers[headIndex].Forward(terminalOut) : terminalOut;
                alignedTgt = alignTarget(terminalPred, tgt);
                combined = ReduceToScalar(eng, loss.ComputeTapeLoss(terminalPred, alignedTgt));
            }

            var interms = stepIntermediates;
            if (interms is null || interms.Length == 0)
                return combined;

            int m = interms.Length;
            var hTerm = terminalHidden;
            var preHeadDetachedStates = detachHiddenReadout ? new object?[Math.Max(0, headIndex - readoutStart)] : null;
            object? headDetachedPreState = null;
            FusedReadoutPreparedState<T> headDetachedFusedState = default;

            Tensor<T> RunPreHeadIntermediate(Tensor<T> h)
            {
                if (!detachHiddenReadout || preHeadDetachedStates is null)
                    return RunPreHead(h);
                var r = h;
                for (int i = readoutStart; i < headIndex; i++)
                {
                    if (layers[i] is IDetachablePreHeadLayer<T> dp && dp.CanForwardWithDetachedParameters)
                        r = dp.ForwardWithDetachedParameters(r, ref preHeadDetachedStates[i - readoutStart]);
                    else
                        r = layers[i].Forward(r);
                }
                return r;
            }

            Tensor<T> ComputeIntermediateHeadLoss(Tensor<T> preHeadInput, Tensor<T> targetForHead)
            {
                if (detachHiddenReadout)
                {
                    if (detachableFusedHead is not null
                        && detachableFusedHead.TryComputeFusedLossDetached(preHeadInput, targetForHead, loss, ref headDetachedFusedState) is { } fusedDetached)
                    {
                        return ReduceToScalar(eng, fusedDetached);
                    }
                    if (detachableHeadAsPre is not null && detachableHeadAsPre.CanForwardWithDetachedParameters)
                    {
                        var predDet = detachableHeadAsPre.ForwardWithDetachedParameters(preHeadInput, ref headDetachedPreState);
                        return ReduceToScalar(eng, loss.ComputeTapeLoss(predDet, targetForHead));
                    }
                }
                else if (fusedHead is not null
                         && fusedHead.TryComputeFusedLoss(preHeadInput, targetForHead, loss) is { } fusedAttached)
                {
                    return ReduceToScalar(eng, fusedAttached);
                }

                return ReduceToScalar(eng, loss.ComputeTapeLoss(layers[headIndex].Forward(preHeadInput), targetForHead));
            }

            bool preHeadBatchIndep = true;
            if (hTerm is not null)
            {
                for (int i = readoutStart; i < headIndex; i++)
                {
                    if (layers[i] is not IDetachablePreHeadLayer<T> dp || !dp.PreservesIndependentStackedBatches(hTerm.Rank))
                    {
                        preHeadBatchIndep = false;
                        break;
                    }
                }
            }
            else
            {
                preHeadBatchIndep = false;
            }

            bool allSameShape = hTerm is not null;
            if (hTerm is not null)
            {
                for (int j = 0; j < m; j++)
                {
                    if (!SameShape(interms[j], hTerm))
                    {
                        allSameShape = false;
                        break;
                    }
                }
            }

            if (preHeadBatchIndep
                && allSameShape
                && hTerm is not null
                && !tiedRule.UseDepthProgressiveWeight
                && CanBatchStandardReadoutLoss(layers[headIndex], loss, alignedTgt, hTerm))
            {
                var hStacked = m == 1 ? interms[0] : eng.TensorConcatenate(interms, axis: 0);
                var rawTiledTgt = m == 1 ? alignedTgt : TileFirstAxis(eng, alignedTgt, m);
                var tiledTgt = AiDotNet.Tensors.Engines.Autodiff.DifferentiableOps.IsRecording<T>() && alignedTgt.GradFn is not null
                    ? eng.StopGradient(rawTiledTgt)
                    : rawTiledTgt;
                using var suppressTiledCapture = MeanReductionCapture<T>.Begin();
                var preHeadStacked = RunPreHeadIntermediate(hStacked);
                var batchedLocal = ComputeIntermediateHeadLoss(preHeadStacked, tiledTgt);

                double scale = m * batchedRule.BaseLocalWeight;
                var scaledBatched = BitConverter.DoubleToInt64Bits(scale) == BitConverter.DoubleToInt64Bits(1.0)
                    ? batchedLocal
                    : eng.TensorMultiplyScalar(batchedLocal, ops.FromDouble(scale));
                return eng.TensorAdd(combined, scaledBatched);
            }

            int totalHidden = hiddenIdx.Count;
            for (int j = 0; j < m; j++)
            {
                int k = selectedIndices[j];
                Tensor<T> localLoss;
                using (MeanReductionCapture<T>.Begin())
                {
                    var preHeadK = RunPreHeadIntermediate(interms[j]);
                    localLoss = ComputeIntermediateHeadLoss(preHeadK, alignedTgt);
                }
                double weight = batchedRule.BaseLocalWeight;
                if (tiedRule.UseDepthProgressiveWeight)
                {
                    double depthFrac = (k + 1.0) / totalHidden;
                    weight *= depthFrac * depthFrac;
                }
                var weightedLocal = BitConverter.DoubleToInt64Bits(weight) == BitConverter.DoubleToInt64Bits(1.0)
                    ? localLoss
                    : eng.TensorMultiplyScalar(localLoss, ops.FromDouble(weight));
                combined = eng.TensorAdd(combined, weightedLocal);
            }

            return combined;
        };

        return true;
    }

    private static Tensor<T> ReduceToScalar(IEngine engine, Tensor<T> t)
    {
        int rank = t.Shape.Length;
        if (rank == 0) return t;
        int[] axes = rank < s_axesByRank.Length ? s_axesByRank[rank] : BuildFallbackAxes(rank);
        return engine.ReduceSum(t, axes, keepDims: false);

        static int[] BuildFallbackAxes(int r)
        {
            var a = new int[r];
            for (int i = 0; i < r; i++) a[i] = i;
            return a;
        }
    }

    /// <summary>
    /// Whether <paramref name="layer"/> or any sublayer is an <see cref="ITrainableLayer{T}"/> that does not derive from
    /// <see cref="LayerBase{T}"/>, i.e. one whose tensor replacement is not tracked by
    /// <see cref="LayerBase{T}.ParameterSurfaceEpoch"/>.
    /// </summary>
    private static bool ContainsUnversionedTrainableLayer(ILayer<T> layer)
    {
        if (layer is LayerBase<T> lb)
        {
            foreach (var sub in lb.GetSubLayers())
                if (ContainsUnversionedTrainableLayer(sub)) return true;
            return false;
        }

        return layer is ITrainableLayer<T>;
    }

    internal static List<Tensor<T>> CollectParameters(ILayer<T> layer)
    {
        var result = new List<Tensor<T>>();
        var seen = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        Collect(layer, result, seen);
        return result;

        static void Collect(ILayer<T> l, List<Tensor<T>> acc, HashSet<Tensor<T>> seen)
        {
            if (l is ITrainableLayer<T> t)
                foreach (var p in t.GetTrainableParameters())
                    if (p is not null && p.Length > 0 && seen.Add(p)) acc.Add(p);
            if (l is LayerBase<T> lb)
                foreach (var sub in lb.GetSubLayers())
                    Collect(sub, acc, seen);
        }
    }

    /// <summary>
    /// The progressive per-layer gradient scale w_j = base * ((k_j + 1) / hiddenCount)^2 of each selected hidden layer,
    /// with whether it is exactly 1 (the input is then used as-is, so its forward value is untouched).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One scale per selected hidden layer (a handful), not one per tensor element.")]
    private static (T Value, bool IsIdentity)[] ProgressiveScales(List<int> selectedHidden, int count, int hiddenCount,
        double baseWeight)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var scales = new (T Value, bool IsIdentity)[count];
        for (int j = 0; j < count; j++)
        {
            double depthFrac = (selectedHidden[j] + 1.0) / hiddenCount;
            double w = baseWeight * depthFrac * depthFrac;
            scales[j] = (numOps.FromDouble(w),
                BitConverter.DoubleToInt64Bits(w) == BitConverter.DoubleToInt64Bits(1.0));
        }
        return scales;
    }
}
