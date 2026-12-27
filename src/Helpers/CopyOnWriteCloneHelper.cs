using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Training;

namespace AiDotNet.Helpers;

/// <summary>Structured outcome for a copy-on-write parameter-share attempt.</summary>
internal enum CopyOnWriteShareStatus
{
    Shared,
    BothGraphsEmpty,
    InvalidArguments,
    TypeMismatch,
    AliasedLayerGraph,
    StructureMismatch,
    IncompleteCoverage
}

/// <summary>
/// Copy-on-write clone lever (#1624): shares a model's trainable weight tensors with its clone via the
/// Tensors O(1)-until-write <see cref="Tensor{T}.CloneShared"/> (issue #624), instead of the
/// <c>SetParameters(GetParameters())</c> flatten round-trip that materializes the whole weight set a
/// second time (plus a giant intermediate flat vector) — the source of large-model <c>Clone()</c> OOMs
/// on the 16 GB CI runner.
/// </summary>
/// <remarks>
/// <para>Universal across base classes: any <c>Clone()</c> that builds a fresh same-typed instance can
/// replace <c>clone.SetParameters(GetParameters())</c> with
/// <c>if (!CopyOnWriteCloneHelper.TryShareTrainableParameters&lt;T&gt;(this, clone)) clone.SetParameters(GetParameters());</c>.
/// The first in-place write to either side privatizes that tensor, so the clone is observationally
/// identical to the flat-copy clone. Fidelity is equivalent to the flat copy because both transfer
/// exactly the model's trainable tensors.</para>
/// </remarks>
internal static class CopyOnWriteCloneHelper
{

    /// <summary>Clone of a trainable tensor for the fast copy path, including sparse storage.</summary>
    /// <remarks>
    /// <para>
    /// <c>Tensor.CloneShared()</c> falls through to <c>CloneDeepCopy</c>, which Tensors refuses for
    /// sparse storage ("CloneDeepCopy is not supported on sparse tensors. Use SparseTensor-specific
    /// APIs"). SparseNeuralNetwork therefore threw from inside the copy-on-write path.
    /// </para>
    /// <para>
    /// A sparse tensor shares exactly as well as a dense one once it is built through its own API:
    /// the constructor taking a <c>Vector&lt;T&gt;</c> keeps the SAME value storage, and the index
    /// arrays describe structure that copy-on-write does not mutate. The clone therefore shares
    /// values with its source, which is the point of the fast path. This is support, not a fallback:
    /// nothing is densified and no eager copy is taken.
    /// </para>
    /// </remarks>
    internal static Tensor<T> ShareTensor<T>(Tensor<T> source)
    {
        if (source is SparseTensor<T> sparse)
        {
            // COPIED, not aliased. Handing the clone the SAME DataVector looked like a
            // copy-on-write share and is not one: a dense CloneShared returns storage that detaches
            // on write, and a SparseTensor built over the same vector has no such semantics, so a
            // write through the clone would silently reach the original. The clone sweep caught it
            // immediately -- "copy is not independent of the original" -- which is the same test
            // reporting a real aliasing bug rather than the earlier throw.
            //
            // Copying the non-zero values and the index arrays keeps this sparse-native: nothing is
            // densified, and the cost is the non-zero count rather than rows * columns.
            return new SparseTensor<T>(
                sparse.Rows,
                sparse.Columns,
                (int[])sparse.RowIndices.Clone(),
                (int[])sparse.ColumnIndices.Clone(),
                sparse.DataVector.ToArray());
        }

        if (t_sharesWithMany && TryShareAgain(source) is { } another) return another;

        // CloneShared materializes device-backed tensors on the host. Preserve clone
        // independence with a device copy when executing on the GPU.
        return source.HasPendingGpuData && AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine
            ? TensorCheckpoint<T>.Capture(new[] { source })[0]
            : (Tensor<T>)source.CloneShared();
    }

    /// <summary>
    /// Returns a disposed layer's parameter to the pool, unless a copy-on-write copy still reads its values: the pool
    /// would hand them out to be overwritten. The garbage collector then frees them after the last copy.
    /// </summary>
    internal static void ReturnUnlessShared<T>(Tensor<T> tensor)
    {
        if (tensor.IsCowShared && tensor._storage.RefCount > 1) return;
        AiDotNet.Tensors.Helpers.TensorAllocator.Return(tensor);
    }

    [ThreadStatic]
    private static bool t_sharesWithMany;

    /// <summary>
    /// Runs <paramref name="copy"/> with clones on this thread sharing a tensor that already has a sharer, which
    /// <c>CloneShared</c> copies instead. For a source that is only ever copied, never trained, run or disposed.
    /// </summary>
    internal static TResult ShareWithMany<TResult>(Func<TResult> copy)
    {
        bool before = t_sharesWithMany;
        t_sharesWithMany = true;
        try { return copy(); }
        finally { t_sharesWithMany = before; }
    }

    /// <summary>One more sharer of a tensor that CloneShared has shared before, or null when it cannot be shared like that.</summary>
    /// <remarks>
    /// The new tensor gets an alias family of its own. A write to any sharer compares the storage's reference count with the
    /// size of its own family, so it takes a private copy however many others there are.
    /// </remarks>
    private static Tensor<T>? TryShareAgain<T>(Tensor<T> source)
    {
        if (!source.IsCowShared || source.IsSparse || source.IsView || !source.IsContiguous || source._storageOffset != 0
            || source._storage.Length != source.Length || source.Device != AiDotNet.Tensors.TensorDevice.CPU)
            return null;

        var another = new Tensor<T>(source._storage.GetVector(), source.Shape.ToArray(), source.Strides.ToArray(),
            source._storageOffset, source._storage, isView: false);
        another.Layout = source.Layout;
        another.MarkCowShared();
        return another;
    }

    /// <summary>
    /// Returns whether two distinct tensors are the live copy-on-write peers produced by an
    /// earlier clone step. Composite model reconstruction can clone a child before the parent
    /// transfers its complete graph; retaining this pair avoids turning that second transfer into
    /// Tensors' deliberate third-share deep-copy fallback.
    /// </summary>
    internal static bool AreLiveCowPeers<T>(Tensor<T> source, Tensor<T> destination)
        => !ReferenceEquals(source, destination)
           && source.IsCowShared
           && destination.IsCowShared
           && source.SharesStorageWith(destination);

    /// <summary>
    /// Re-binds every trainable parameter and registered persistent buffer of <paramref name="dest"/>
    /// to the corresponding state of <paramref name="source"/>. Walks both object graphs in parallel by
    /// reflection (identical runtime type ⇒ identical field order ⇒ matching layer order). Returns
    /// <c>false</c> — leaving <paramref name="dest"/> untouched — if the trainable-layer structure does
    /// not line up 1:1 (e.g. a freshly-constructed clone whose lazy layers aren't resolved yet), so the
    /// caller can fall back to the eager flat copy.
    /// </summary>
    internal static bool TryShareTrainableParameters<T>(
        IFullModel<T, Tensor<T>, Tensor<T>>? source,
        IFullModel<T, Tensor<T>, Tensor<T>>? dest)
        => TryShareTrainableParameters(source, dest, out _, out _);

    /// <summary>Attempts the complete state share and reports the first preflight mismatch.</summary>
    internal static bool TryShareTrainableParameters<T>(
        IFullModel<T, Tensor<T>, Tensor<T>>? source,
        IFullModel<T, Tensor<T>, Tensor<T>>? dest,
        out string mismatch)
        => TryShareTrainableParameters(source, dest, out _, out mismatch);

    /// <summary>Attempts the complete state share and reports a stable outcome plus diagnostic detail.</summary>
    internal static bool TryShareTrainableParameters<T>(
        IFullModel<T, Tensor<T>, Tensor<T>>? source,
        IFullModel<T, Tensor<T>, Tensor<T>>? dest,
        out CopyOnWriteShareStatus status,
        out string mismatch)
    {
        status = CopyOnWriteShareStatus.StructureMismatch;
        mismatch = string.Empty;
        if (source is null || dest is null || ReferenceEquals(source, dest))
        {
            status = CopyOnWriteShareStatus.InvalidArguments;
            mismatch = "source and destination must be distinct non-null models";
            return false;
        }
        if (source.GetType() != dest.GetType())
        {
            status = CopyOnWriteShareStatus.TypeMismatch;
            mismatch = $"model types differ ({source.GetType().Name} vs {dest.GetType().Name})";
            return false;
        }

        var srcLayers = CollectTrainableState<T>(source, out var srcWeights);
        var dstLayers = CollectTrainableState<T>(dest, out var dstWeights);
        if (srcLayers.Count == 0 && dstLayers.Count == 0)
        {
            mismatch = $"trainable layer counts differ ({srcLayers.Count} vs {dstLayers.Count})";
            if (source is AiDotNet.Models.Parameters.IParameterManifestProvider emptyManifest
                && emptyManifest.ParameterLayout.MaterializedParameterCount != 0)
            {
                status = CopyOnWriteShareStatus.IncompleteCoverage;
                mismatch += $"; registered parameter surface contains "
                            + $"{emptyManifest.ParameterLayout.MaterializedParameterCount} materialized values";
                return false;
            }

            status = CopyOnWriteShareStatus.BothGraphsEmpty;
            return false;
        }
        if (srcLayers.Count != dstLayers.Count)
        {
            mismatch = $"trainable layer counts differ ({srcLayers.Count} vs {dstLayers.Count})";
            return false;
        }

        // A configuration clone must own an independent module graph before any parameter state is
        // transferred. Accepting the same layer object on both sides makes SetTrainableParameters
        // rewrite the source through the destination reference and can leave ordinary, non-COW
        // tensor aliases behind. This is not a shape mismatch with a safe streaming fallback: every
        // fallback writes through the same aliased layer too, so report it as a distinct unsafe
        // reconstruction outcome before mutating either graph.
        for (int i = 0; i < srcLayers.Count; i++)
        {
            if (!ReferenceEquals(srcLayers[i], dstLayers[i])) continue;
            status = CopyOnWriteShareStatus.AliasedLayerGraph;
            mismatch = $"clone reconstruction reused source layer {i} ({srcLayers[i].GetType().Name})";
            return false;
        }

        // Lazy weights (the KL autoencoder's modules) are parameter state outside any layer. Pair them like layers:
        // same count, distinct objects, same shapes, before anything is mutated.
        if (srcWeights.Count != dstWeights.Count)
        {
            mismatch = $"lazy weight counts differ ({srcWeights.Count} vs {dstWeights.Count})";
            return false;
        }
        for (int i = 0; i < srcWeights.Count; i++)
        {
            if (ReferenceEquals(srcWeights[i], dstWeights[i]))
            {
                status = CopyOnWriteShareStatus.AliasedLayerGraph;
                mismatch = $"clone reconstruction reused source lazy weight {i}";
                return false;
            }
            if (!srcWeights[i].Shape.SequenceEqual(dstWeights[i].Shape))
            {
                mismatch = $"lazy weight {i} shapes differ ([{string.Join(", ", srcWeights[i].Shape)}] vs "
                           + $"[{string.Join(", ", dstWeights[i].Shape)}])";
                return false;
            }
        }

        // Constructor replay can rebuild the right layer types while leaving a runtime-resolved
        // dimension deferred. A transposed convolution is the canonical case: its output depth and
        // kernel are constructor state, but its input depth is learned allocation-free when its
        // owning U-Net propagates shapes. A wholly deferred source owns no tensors whose shapes can
        // repair that omission, so the old path reported a successful share and returned a clone
        // with an unknown manifest. Replay only that missing STRUCTURE from the corresponding source
        // layer before parameter preflight. This never reads or allocates source weights.
        if (!TryAlignDeclaredStructures(srcLayers, dstLayers, out mismatch))
            return false;

        // Shape-only resolution may construct registered children for a composite destination.
        // Re-collect the graph and repeat the identity/type checks before using positional pairing.
        dstLayers = CollectTrainableState<T>(dest, out dstWeights);
        if (srcWeights.Count != dstWeights.Count)
        {
            mismatch = $"lazy weight counts differ after structural alignment ({srcWeights.Count} vs {dstWeights.Count})";
            return false;
        }
        if (srcLayers.Count != dstLayers.Count)
        {
            mismatch = $"trainable layer counts differ after structural alignment "
                       + $"({srcLayers.Count} vs {dstLayers.Count})";
            return false;
        }
        for (int i = 0; i < srcLayers.Count; i++)
        {
            if (ReferenceEquals(srcLayers[i], dstLayers[i]))
            {
                status = CopyOnWriteShareStatus.AliasedLayerGraph;
                mismatch = $"clone reconstruction reused source layer {i} ({srcLayers[i].GetType().Name})";
                return false;
            }
            if (srcLayers[i].GetType() != dstLayers[i].GetType())
            {
                mismatch = $"layer {i} types differ after structural alignment "
                           + $"({srcLayers[i].GetType().Name} vs {dstLayers[i].GetType().Name})";
                return false;
            }
        }

        // A model-level parameter registry may include sources that are not layers. The reflective
        // layer walk cannot share those matrices/vectors, so reject the COW path when the manifest
        // proves that its live surface is wider than the trainable tensors and persistent buffers
        // about to be rebound. Check this definitive global blocker before detailed layer shapes:
        // conditional zero-length placeholders can have different current views while both graphs
        // are still deferred, but they cannot make an uncovered registered component shareable.
        // Some legacy aggregate manifests expose one ShapeResolvedUnmaterialized slot for a mixed
        // live/deferred graph; their MaterializedParameterCount is zero even when live layer state
        // exists, so a smaller manifest total is not evidence of missing coverage and must not reject
        // a valid share.
        if (source is AiDotNet.Models.Parameters.IParameterManifestProvider manifestProvider)
        {
            long covered = 0;
            for (int i = 0; i < srcLayers.Count; i++)
            {
                if (srcLayers[i] is AiDotNet.NeuralNetworks.Layers.LayerBase<T> layerBase)
                {
                    var stateSlots = layerBase.GetOwnParameterStateValueSlots();
                    if (stateSlots.Count > 0)
                    {
                        foreach (var slot in stateSlots)
                            covered = checked(covered + slot.ScalarCount);
                        continue;
                    }
                }

                // Legacy/non-LayerBase trainables have no declared checkpoint-state slots.
                foreach (Tensor<T> tensor in GetAuthoritativeValues(srcLayers[i]))
                    covered = checked(covered + tensor.Length);
            }

            // An allocated lazy weight is shared below; an unallocated one carries no values (its seed is copied).
            foreach (var weight in srcWeights)
            {
                if (weight.IsMaterialized)
                    covered = checked(covered + weight.Count);
            }

            long registered = manifestProvider.ParameterLayout.MaterializedParameterCount;
            if (registered > covered)
            {
                status = CopyOnWriteShareStatus.IncompleteCoverage;
                mismatch = $"registered layer state covers {covered} parameters, but the registered "
                           + $"parameter surface proves at least {registered} materialized values";
                return false;
            }
        }


        // Verify the full structure — per-layer parameter COUNT and per-tensor SHAPE — matches BEFORE
        // mutating anything, so we never leave a half-shared clone and never rebind a shape-incompatible
        // tensor. A count-only check would let a same-count but differently-shaped graph (e.g. a custom
        // source whose predictor/VAE was built with different channel widths than the clone's defaults)
        // pass, share, and silently corrupt the clone. A shape-resolved lazy destination is the one safe
        // exception: its generated declarations prove the exact shapes even though its current tensors
        // are still zero-sized placeholders. Validate against those declarations instead of forcing a
        // throwaway forward merely to allocate destination storage that will immediately be replaced.
        for (int i = 0; i < srcLayers.Count; i++)
        {
            if (srcLayers[i].GetType() != dstLayers[i].GetType())
            {
                mismatch = $"layer {i} types differ ({srcLayers[i].GetType().Name} vs "
                           + $"{dstLayers[i].GetType().Name})";
                return false;
            }

            var sps = GetAuthoritativeValues(srcLayers[i]);
            // Compare the same declaration-backed view on both sides. The generated public
            // trainable view deliberately omits optional zero-sized placeholders, while the
            // declaration-backed value view retains every conditionally-enabled slot that will
            // exist after lazy initialization. Mixing those views made an untouched convolution
            // with UseBias=true look like [kernel,bias] on the source and [kernel] on the clone.
            // Multi-level UNets expose that split because cloning their block containers
            // materializes the children while the top-level projections remain deferred.
            var dps = GetAuthoritativeValues(dstLayers[i]);
            bool hasMaterializedSourceValue = false;
            bool hasSourcePlaceholder = false;
            for (int p = 0; p < sps.Count; p++)
            {
                if (sps[p].Length == 0)
                {
                    hasSourcePlaceholder = true;
                }
                else
                {
                    hasMaterializedSourceValue = true;
                }
            }

            // A mixed live/placeholder surface cannot be shared atomically: skipping the layer
            // would drop its live values, while cloning the zero-sized entries would pretend they
            // contain learned state. Route that partial lifecycle through the eager fallback.
            // A WHOLLY deferred layer is different: it contains no values to transfer, and both
            // graphs retain the same declaration-driven lazy state. Rejecting it disabled COW for
            // ordinary predictors with optional branches (DiT's unused conditioning projections).
            if (hasSourcePlaceholder && hasMaterializedSourceValue)
            {
                mismatch = $"layer {i} ({srcLayers[i].GetType().Name}) has a deferred "
                           + $"partial trainable surface: source={DescribeShapes(sps)}";
                return false;
            }

            bool currentShapesMatch = sps.Count == dps.Count;
            if (currentShapesMatch)
            {
                for (int p = 0; p < sps.Count; p++)
                {
                    if (ShapesEqual(sps[p], dps[p])) continue;
                    currentShapesMatch = false;
                    break;
                }
            }

            if (currentShapesMatch) continue;
            if (dstLayers[i] is not AiDotNet.NeuralNetworks.Layers.LayerBase<T> destinationBase
                || !destinationBase.CanAdoptTrainableParametersWithoutMaterialization(sps))
            {
                mismatch = $"layer {i} ({srcLayers[i].GetType().Name}) has incompatible trainable shapes: "
                           + $"source={DescribeShapes(sps)}, clone={DescribeShapes(dps)}";
                return false;
            }
        }

        // The parameter-state contract is wider than the optimizer view: registered buffers carry
        // running statistics, learned non-gradient state, and shape-bearing constants. Validate the
        // complete buffer graph before sharing any trainable tensor; otherwise the helper can return
        // true while a freshly reconstructed predictor still owns empty or differently-sized state.
        for (int i = 0; i < srcLayers.Count; i++)
        {
            if (srcLayers[i] is not AiDotNet.NeuralNetworks.Layers.LayerBase<T> sourceBase
                || dstLayers[i] is not AiDotNet.NeuralNetworks.Layers.LayerBase<T> destinationBase)
                continue;
            if (!destinationBase.CanAdoptRegisteredBuffersFrom(sourceBase, out string bufferMismatch))
            {
                mismatch = $"layer {i} ({srcLayers[i].GetType().Name}) {bufferMismatch}";
                return false;
            }
        }

        for (int i = 0; i < srcLayers.Count; i++)
        {
            var sp = GetAuthoritativeValues(srcLayers[i]);
            bool hasSourceValues = sp.Count > 0;
            for (int p = 0; p < sp.Count && hasSourceValues; p++)
                hasSourceValues = sp[p].Length > 0;

            if (hasSourceValues)
            {
                var destinationParameters = GetWithoutMaterialization(dstLayers[i]);
                var shared = new Tensor<T>[sp.Count];
                for (int p = 0; p < sp.Count; p++)
                {
                    // CloneEngine duplicates model-valued constructor arguments before the owning
                    // composite base transfers its full parameter graph. Those children have
                    // already installed the correct COW tensors. Calling CloneShared on the source
                    // again is a third-share attempt; Tensors correctly falls back to a deep copy,
                    // which would discard the valid peer, double memory, and put source/clone on
                    // different inference-allocation paths. Preserve only a proven live peer;
                    // every other destination still receives the normal independent share/copy.
                    shared[p] = p < destinationParameters.Count
                        && AreLiveCowPeers(sp[p], destinationParameters[p])
                            ? destinationParameters[p]
                            : ShareTensor(sp[p]);
                }
                dstLayers[i].SetTrainableParameters(shared);
            }
            else if (sp.Count > 0
                     && srcLayers[i] is AiDotNet.NeuralNetworks.Layers.LayerBase<T> deferredSource
                     && dstLayers[i] is AiDotNet.NeuralNetworks.Layers.LayerBase<T> deferredDestination)
            {
                // Zero-sized placeholders still carry FUTURE parameter state: the seed, RNG
                // progress, and initialization counter that determine the values allocated on the
                // first read/forward. Copying no tensors and reporting success made two untouched
                // lazy predictors initialize independently after Clone. Preserve that state with
                // the same shared-base mechanism used by LayerCloning, without materializing either
                // side or sacrificing the foundation-scale O(1) path.
                AiDotNet.NeuralNetworks.Layers.LayerCloning.CopyDeferredRandomState(
                    deferredSource, deferredDestination);
            }

            // A composite can own no tensor itself while owning trainable descendants. Shape-only
            // graph bring-up still leaves that parent at a pending first-forward boundary; if it is
            // skipped merely because sp.Count == 0, its real first forward may rebuild the children
            // after their COW tensors were installed. Commit every graph node, including parameter-
            // free parents, so the adopted descendant graph is the graph execution keeps.
            // Commit nodes that received real values, and parameter-free composites whose child
            // graph must survive first-forward reconciliation. A node whose source owns only
            // a mixed live/placeholder source cannot reach this phase: preflight routes that graph
            // through the state-transfer fallback so a clone never reports success after dropping
            // real values. A wholly deferred node deliberately remains lazy on both sides.
            if ((hasSourceValues || sp.Count == 0)
                && dstLayers[i] is AiDotNet.NeuralNetworks.Layers.LayerBase<T> destinationBase)
                destinationBase.CommitTrainableParameterAdoption();
        }

        for (int i = 0; i < srcLayers.Count; i++)
        {
            if (srcLayers[i] is AiDotNet.NeuralNetworks.Layers.LayerBase<T> sourceBase
                && dstLayers[i] is AiDotNet.NeuralNetworks.Layers.LayerBase<T> destinationBase)
                destinationBase.AdoptRegisteredBuffersFrom(sourceBase);
        }

        for (int i = 0; i < srcWeights.Count; i++)
            dstWeights[i].AdoptFrom(srcWeights[i]);

        status = CopyOnWriteShareStatus.Shared;
        return true;
    }

    private static bool TryAlignDeclaredStructures<T>(
        IReadOnlyList<ITrainableLayer<T>> sourceLayers,
        IReadOnlyList<ITrainableLayer<T>> destinationLayers,
        out string mismatch)
    {
        mismatch = string.Empty;
        for (int i = 0; i < sourceLayers.Count; i++)
        {
            if (sourceLayers[i].GetType() != destinationLayers[i].GetType())
            {
                mismatch = $"layer {i} types differ ({sourceLayers[i].GetType().Name} vs "
                           + $"{destinationLayers[i].GetType().Name})";
                return false;
            }

            if (sourceLayers[i] is not AiDotNet.NeuralNetworks.Layers.LayerBase<T> sourceBase
                || destinationLayers[i] is not AiDotNet.NeuralNetworks.Layers.LayerBase<T> destinationBase
                || !sourceBase.TryGetOwnDeclaredParameterCount(out long sourceCount, out _))
                continue;

            // Generated code can transfer declaration roots such as InputDepth directly. This is
            // the only complete route when the source deliberately retains dynamic spatial axes:
            // there is no fully concrete input shape to replay and no materialized tensor to infer
            // the missing dimension from. Do this even when the aggregate counts happen to match:
            // different shapes can have the same scalar product, so count equality alone is not a
            // structural identity proof.
            destinationBase.TryAdoptDeclaredParameterStructure(sourceBase);
            if (destinationBase.TryGetOwnDeclaredParameterCount(out long destinationCount, out _)
                && destinationCount == sourceCount)
                continue;

            int[] sourceShape;
            try
            {
                sourceShape = sourceBase.GetInputShape();
            }
            catch (Exception ex)
            {
                mismatch = $"layer {i} ({sourceBase.GetType().Name}) declares {sourceCount} parameters, "
                           + $"but its clone cannot recover that declaration and the source input shape "
                           + $"is unavailable ({ex.GetType().Name})";
                return false;
            }

            if (!sourceBase.IsShapeResolved || sourceShape.Length == 0 || sourceShape.Any(d => d <= 0))
            {
                mismatch = $"layer {i} ({sourceBase.GetType().Name}) declares {sourceCount} parameters, "
                           + "but its clone cannot recover that declaration from a concrete source shape";
                return false;
            }

            try
            {
                destinationBase.ResolveStructureShapesOnly(sourceShape);
            }
            catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
            {
                mismatch = $"layer {i} ({sourceBase.GetType().Name}) could not replay its resolved "
                           + $"structure on the clone ({ex.GetType().Name}: {ex.Message})";
                return false;
            }

            if (!destinationBase.TryGetOwnDeclaredParameterCount(out destinationCount, out _)
                || destinationCount != sourceCount)
            {
                mismatch = $"layer {i} ({sourceBase.GetType().Name}) declared {sourceCount} parameters, "
                           + $"but its structurally aligned clone declares "
                           + $"{(destinationBase.TryGetOwnDeclaredParameterCount(out destinationCount, out _) ? destinationCount.ToString() : "?")}";
                return false;
            }
        }

        return true;
    }

    private static string DescribeShapes<T>(IReadOnlyList<Tensor<T>> tensors)
        => "[" + string.Join(", ", tensors.Select(t => "[" + string.Join(",", t.Shape.ToArray()) + "]")) + "]";

    private static IReadOnlyList<Tensor<T>> GetWithoutMaterialization<T>(ITrainableLayer<T> layer) =>
        layer is AiDotNet.NeuralNetworks.Layers.LayerBase<T> layerBase
            ? layerBase.GetTrainableParametersWithoutMaterialization()
            : layer.GetTrainableParameters();

    private static IReadOnlyList<Tensor<T>> GetAuthoritativeValues<T>(ITrainableLayer<T> layer) =>
        layer is AiDotNet.NeuralNetworks.Layers.LayerBase<T> layerBase
            ? layerBase.GetOwnTrainableParameterValueTensors()
            : layer.GetTrainableParameters();

    private static bool ShapesEqual<T>(Tensor<T> a, Tensor<T> b)
    {
        var sa = a.Shape;
        var sb = b.Shape;
        if (sa.Length != sb.Length) return false;
        for (int i = 0; i < sa.Length; i++)
            if (sa[i] != sb[i]) return false;
        return true;
    }

    /// <summary>
    /// Collects every <see cref="ITrainableLayer{T}"/> reachable from <paramref name="root"/> by reflection,
    /// in a deterministic order. Captures layers held both in a base <c>_layers</c> list AND in dedicated
    /// fields (e.g. a tabular transformer's feature tokenizer / encoder stack / final layer-norm), which a
    /// <c>_layers</c>-only walk misses. Two instances of the same runtime type yield matching order, so the
    /// result pairs 1:1 between a model and its fresh clone.
    /// </summary>
    internal static List<ITrainableLayer<T>> CollectTrainableLayers<T>(IFullModel<T, Tensor<T>, Tensor<T>> root)
        => CollectTrainableState<T>(root, out _);

    /// <summary>
    /// <see cref="CollectTrainableLayers{T}"/>, plus every <see cref="AiDotNet.Diffusion.VAE.LazyWeight{T}"/> the
    /// reflective walk reaches: parameter state held by lazy-weight modules (the KL autoencoder's blocks) rather than
    /// by layers, in the same deterministic order, so a model and its fresh clone pair 1:1.
    /// </summary>
    internal static List<ITrainableLayer<T>> CollectTrainableState<T>(
        IFullModel<T, Tensor<T>, Tensor<T>> root,
        out List<AiDotNet.Diffusion.VAE.LazyWeight<T>> lazyWeights)
    {
        lazyWeights = new List<AiDotNet.Diffusion.VAE.LazyWeight<T>>();
        // NeuralNetworkBase owns an explicit module graph: top-level Layers plus
        // each LayerBase's registered sub-layers. Walk that graph directly, just
        // as training does. Reflection over only the concrete model type cannot
        // see NeuralNetworkBase's private _layers field; that made ordinary
        // sequential models appear empty and forced the lossy eager fallback.
        // More importantly, a reflective object-graph walk also wandered through
        // optimizers/options/caches, which are not modules and can differ between
        // a trained source and a fresh destination. The registered layer graph is
        // the stable, PyTorch-style ownership boundary for cloning.
        if (root is NeuralNetworkBase<T> neuralNetwork)
        {
            // Use the base's explicit module ROOTS, not only its canonical sequential Layers list.
            // Generated/model-declared auxiliary layers participate in training through
            // GetExtraTrainableLayers; omitting them here made the COW coverage check compare an
            // incomplete walk with the complete parameter manifest, reject the candidate, and send
            // dozens of models through the lossy eager serializer. TapeTrainingStep recursively
            // walks registered children from both root kinds in the same deterministic order.
            // structureVersion -1 keeps caching disabled for this one-off clone snapshot.
            return new List<ITrainableLayer<T>>(
                TapeTrainingStep<T>.CollectTrainableLayers(
                    neuralNetwork.GetCopyOnWriteLayerRoots(),
                    structureVersion: -1));
        }

        var layers = new List<ITrainableLayer<T>>();
        // CollectInto walks arbitrary instance fields, so it is necessarily typed `object?` internally;
        // the public entry point constrains the root to a model so callers can't pass an unrelated graph.
        try
        {
            CollectInto(root, layers, lazyWeights, new HashSet<object>(TensorReferenceComparer<object>.Instance), 0);
        }
        catch (CollectDepthExceededException)
        {
            // Absolute backstop: a pathologically deep/cyclic object graph that the visited-set could
            // not bound. Returning an empty list makes TryShareTrainableParameters fall back to the
            // eager flat copy (always correct, just not COW-shared) instead of risking a host stack
            // overflow. With the leaf-skips below this is unreachable for every real model graph — so a
            // trip is a genuine regression signal (a new self-regenerating field type), NOT a routine
            // event. Surface it via Trace (observable in Release; the codebase's existing diagnostic
            // idiom) rather than swallowing it silently, otherwise the COW-disabling fallback would
            // quietly reintroduce the large-Clone() OOM pressure (#1624) with zero observability.
            System.Diagnostics.Trace.TraceWarning(
                $"CopyOnWriteCloneHelper: trainable-layer walk for '{root.GetType().FullName}' exceeded " +
                $"MaxWalkDepth ({MaxWalkDepth}) and fell back to the eager Clone copy. This is expected to " +
                "be unreachable — investigate a newly-introduced self-regenerating field type in the model " +
                "object graph (the #1669 failure class).");
            layers.Clear();
            lazyWeights.Clear();
        }
        return layers;
    }

    /// <summary>
    /// Hard ceiling on the reflective walk's recursion depth. Real model object graphs nest only a few
    /// dozen levels, so this is a conservative ~5–10× margin above any legitimate depth: it never trips
    /// for a real model, yet caps frames well short of a host stack overflow. The guard exists purely as
    /// a fail-safe so a previously-unseen self-regenerating field type can never stack-overflow the test
    /// host (the failure mode behind #1669) before the pointer/leaf skips below intercept it.
    /// </summary>
    private const int MaxWalkDepth = 256;

    private sealed class CollectDepthExceededException : System.Exception { }

    private static void CollectInto<T>(
        object? obj,
        List<ITrainableLayer<T>> layers,
        List<AiDotNet.Diffusion.VAE.LazyWeight<T>> lazyWeights,
        HashSet<object> visited,
        int depth)
    {
        if (obj is null || !visited.Add(obj)) return;
        if (depth > MaxWalkDepth) throw new CollectDepthExceededException();
        if (obj is ITrainableLayer<T> trainable) layers.Add(trainable);

        // A lazy weight is a leaf: one tensor slot plus its initializer delegate, which holds no layers.
        if (obj is AiDotNet.Diffusion.VAE.LazyWeight<T> lazyWeight)
        {
            lazyWeights.Add(lazyWeight);
            return;
        }

        var type = obj.GetType();
        if (IsLeafType<T>(type)) return;

        // Walk the FULL inheritance chain with DeclaredOnly. Type.GetFields(Instance|NonPublic)
        // does NOT return a base class's PRIVATE fields, so a concrete-type-only enumeration could
        // never see NeuralNetworkBase<T>._layers (private readonly) or LayerBase<T>._registeredTensors
        // — making the walk return 0 layers for every model that keeps its layers in the base list
        // (i.e. most models) and silently disabling the COW clone fast path, so every Clone() fell
        // back to a full serialize/deserialize round-trip. DeclaredOnly also means each FieldInfo is
        // yielded exactly ONCE across the chain (no inherited-public duplicates, and a derived field
        // that shadows a base field is a distinct FieldInfo still visited once), so no double-visiting
        // is introduced. Order is derived-first then base — deterministic for a given runtime type,
        // which is what the src/dst pairing and the caller's parameter-coverage guard rely on.
        for (var t = type; t is not null && t != typeof(object); t = t.BaseType)
        {
        foreach (var field in t.GetFields(
            BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly))
        {
            // Tensor fields are leaves (their owning layer already exposed them via
            // GetTrainableParameters); skip primitives/strings/enums that can't hold a layer.
            if (IsLeafType<T>(field.FieldType))
                continue;

            // Skip unmanaged pointer fields (void*, byte*, T*, ...). Reflecting a pointer field via
            // FieldInfo.GetValue boxes it into a FRESH System.Reflection.Pointer object on EVERY call,
            // and that wrapper's own `_ptr` field is itself a pointer — so following it spirals into
            // unbounded recursion (a brand-new Pointer per level, never deduped by the visited set),
            // stack-overflowing the host. A pointer can never reference an ITrainableLayer, so it is
            // always a leaf. This was the single shared cycle behind #1669's NN/Generated shard host
            // crashes: any model whose graph transitively reached a native pointer (e.g. the
            // foundation-scale weight-streaming / mmap path) hit it.
            if (field.FieldType.IsPointer)
                continue;

            var val = field.GetValue(obj);
            if (val is null) continue;

            // Defensive companion to the IsPointer field-skip above: a pointer can also surface through
            // an object-/interface-typed field, where the declared FieldType is not IsPointer but the
            // runtime value is a System.Reflection.Pointer. Treat it as a leaf too so the same
            // wrap-per-call spiral cannot recur via that path.
            if (val is System.Reflection.Pointer) continue;

            if (val is IEnumerable enumerable && val is not string)
            {
                // Only enumerate sequences whose ELEMENTS could be a layer. Tensor<T>, Vector<T>,
                // Matrix<T> and T[]/int[]/List<double> are all IEnumerable over primitives: iterating
                // them boxes every scalar into the visited set (millions of allocations for a real
                // weight tensor). Critical now that the BaseType walk above reaches
                // LayerBase<T>._registeredTensors (List<Tensor<T>>) and every weight buffer behind it.
                if (!CanHoldLayers<T>(val.GetType())) continue;
                foreach (var item in enumerable)
                    CollectInto(item, layers, lazyWeights, visited, depth + 1);
            }
            else
            {
                CollectInto(val, layers, lazyWeights, visited, depth + 1);
            }
        }
        }
    }

    /// <summary>
    /// Types that can never transitively hold an <see cref="ITrainableLayer{T}"/>, so the walk stops.
    /// Includes the whole AiDotNet.Tensors assembly (Tensor/Vector/Matrix/ParameterBuffer/engines):
    /// that assembly does not reference AiDotNet, so no layer type can live inside one of its objects.
    /// Being wrong here is fail-safe: a missed layer only makes the caller fall back to the eager copy.
    /// </summary>
    private static bool IsLeafType<T>(Type t) =>
        t.IsPrimitive || t.IsEnum || t.IsPointer
        || t == typeof(string) || t == typeof(decimal)
        || t == typeof(IntPtr) || t == typeof(UIntPtr)
        || t.Assembly == typeof(Tensor<T>).Assembly;

    /// <summary>
    /// True when a sequence's element type could contain a trainable layer. Unknown (non-generic
    /// IEnumerable) is treated as walkable so nothing is lost silently.
    /// </summary>
    private static bool CanHoldLayers<T>(Type sequenceType)
    {
        if (sequenceType.IsArray)
        {
            var el = sequenceType.GetElementType();
            return el is null || !IsLeafType<T>(el);
        }

        bool sawGeneric = false;
        foreach (var iface in sequenceType.GetInterfaces()
                     .Where(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IEnumerable<>)))
        {
            sawGeneric = true;
            if (!IsLeafType<T>(iface.GetGenericArguments()[0])) return true;
        }
        return !sawGeneric;
    }
}
