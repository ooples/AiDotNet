using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Attributes;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// Provides PyTorch-style training step using tape-based automatic differentiation,
/// with two-level caching for parameter collection that outperforms PyTorch's
/// <c>model.parameters()</c> which rebuilds the full list on every call.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para><b>Performance advantages over PyTorch:</b></para>
/// <list type="bullet">
/// <item><b>Level 1 — Parameter array cache:</b> The recursive walk and flat array are
/// computed once and reused across training steps. PyTorch's <c>parameters()</c> is a
/// generator that walks the module tree on every call. Our cache turns O(N) recursive
/// walk per step into O(1) array return.</item>
/// <item><b>Level 2 — ParameterBuffer cache:</b> When a ParameterBuffer is attached,
/// the contiguous buffer layout is preserved across steps. PyTorch's FSDP periodically
/// rebuilds the flat parameter buffer. Ours stays valid until layers change.</item>
/// </list>
/// <para>Both caches are invalidated via a version counter that increments when
/// the layer structure changes (layers added/removed).</para>
/// </remarks>
public static class TapeTrainingStep<T>
{
    // Level 1 cache: flattened parameter array from recursive walk.
    //
    // Cache validity is keyed on a TOPOLOGY FINGERPRINT instead of just
    // (firstLayer, count, version). The previous tuple key collided when
    // two distinct graphs shared the same first top-level layer instance
    // and the same count — e.g. CycleGAN's 2 generators + 2 discriminators
    // that all start with a Conv2D and have similar layer counts. A cache
    // hit on a wrong-graph entry could return stale tensors that ZeroGrad
    // / optimizer updates would then operate on, silently corrupting
    // training. The fingerprint is a deterministic FNV-1a hash over each
    // layer's runtime type + ParameterCount, walked top-level only (the
    // recursive walk happens on miss). One-time cost: ~O(layers); collision
    // probability over a 64-bit FNV is negligible for any realistic graph.
    [ThreadStatic]
    [Scratch]
    private static List<Tensor<T>>? _cachedParameters;
    [ThreadStatic]
    private static int _cachedVersion;
    [ThreadStatic]
    private static int _cachedLayerCount;
    [ThreadStatic]
    private static ILayer<T>? _cachedFirstLayer;
    [ThreadStatic]
    private static ulong _cachedTopologyFingerprint;
    [ThreadStatic]
    private static int _cachedParameterEpoch;

    // Level 2 cache: trainable layer references for ZeroGrad
    [ThreadStatic]
    private static ITrainableLayer<T>[]? _cachedTrainableLayers;
    [ThreadStatic]
    private static int _cachedTrainableVersion;
    [ThreadStatic]
    private static int _cachedTrainableLayerCount;
    [ThreadStatic]
    private static ILayer<T>? _cachedTrainableFirstLayer;
    [ThreadStatic]
    private static ulong _cachedTrainableTopologyFingerprint;

    /// <summary>
    /// Computes a topology fingerprint over the layer list using FNV-1a 64-bit.
    /// Two distinct graphs with the same first layer and same count will have
    /// different fingerprints whenever any layer's runtime type or
    /// ParameterCount differs at any position — which catches the
    /// collision case the prior (firstLayer, count) key missed.
    /// </summary>
    private static ulong ComputeTopologyFingerprint(IList<ILayer<T>> layers)
    {
        const ulong FnvOffsetBasis = 14695981039346656037UL;
        const ulong FnvPrime = 1099511628211UL;
        ulong hash = FnvOffsetBasis;
        for (int i = 0; i < layers.Count; i++)
        {
            var layer = layers[i];
            if (layer is null)
            {
                hash ^= 0xDEADBEEFUL;
                hash *= FnvPrime;
                continue;
            }
            // Hash the runtime type + parameter count + index. Type
            // captured by FNV-1a folded over the chars of
            // AssemblyQualifiedName. We CANNOT use string.GetHashCode
            // here — even with StringComparison.Ordinal it is randomized
            // per-process in .NET 6+ (the runtime salts the hash on
            // startup), so it would break the cross-process cache-key
            // determinism the cache docs promise. Folding the chars
            // directly is process- and version-stable AND
            // allocation-free — the previous Encoding.UTF8.GetBytes
            // form was correct but allocated a fresh byte[] on every
            // CollectParameters call (including cache-hit paths),
            // defeating the "O(1) on cache hit" goal.
            hash ^= (ulong)i;
            hash *= FnvPrime;
            string typeName = layer.GetType().AssemblyQualifiedName ?? layer.GetType().FullName ?? "?";
            for (int c = 0; c < typeName.Length; c++)
            {
                ushort ch = typeName[c];
                // Two-byte fold preserves a deterministic mapping for
                // any char (typeName is mostly ASCII, but the same loop
                // also handles non-ASCII identifiers cleanly).
                hash ^= (byte)(ch & 0xFF);
                hash *= FnvPrime;
                hash ^= (byte)((ch >> 8) & 0xFF);
                hash *= FnvPrime;
            }
            try
            {
                // ParameterCount is both non-materializing and CACHED. Routing this through a
                // separate uncached walk instead cost a full subtree traversal per layer, on every
                // Dispose and every CollectTrainableLayers -- quadratic over the layer graph, and it
                // is what pushed the parameter-count contract sweep from 12 minutes past its
                // 30-minute limit while leaving the layer-only sweep unchanged at 3 seconds.
                hash ^= (ulong)layer.ParameterCount;
                hash *= FnvPrime;
            }
            catch (InvalidOperationException)
            {
                // Lazy layer with unresolved shape — ParameterCount may
                // throw because it indexes into an unresolved InputShape.
                // Treat as a stable contributing value so the cache still
                // distinguishes pre/post-resolution.
                hash ^= 0xC0FFEEUL;
                hash *= FnvPrime;
            }
            catch (ArgumentException)
            {
                // Same as above: rank-mismatched shape access during a
                // pre-resolution ParameterCount read.
                hash ^= 0xC0FFEEUL;
                hash *= FnvPrime;
            }
            catch (IndexOutOfRangeException)
            {
                // Direct shape array access on an empty / sentinel-valued
                // InputShape. Same handling as the others — keep it
                // narrow so unexpected exceptions still surface.
                hash ^= 0xC0FFEEUL;
                hash *= FnvPrime;
            }
        }
        return hash;
    }

    /// <summary>
    /// Executes a single training step using tape-based autodiff.
    /// </summary>
    public static T Step(
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T> input,
        Tensor<T> target,
        T learningRate,
        Func<Tensor<T>, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients = null)
    {
        var numOps = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;

        // 1. Zero gradients (PyTorch: optimizer.zero_grad())
        foreach (var layer in layers)
        {
            layer.ZeroGrad();
        }

        // 2. Collect all trainable parameters (deduplicated by reference identity in O(P))
        var paramSet = new HashSet<Tensor<T>>(Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        var allParams = new List<Tensor<T>>();
        foreach (var layer in layers)
        {
            foreach (var p in layer.GetTrainableParameters())
            {
                if (p is not null && paramSet.Add(p))
                {
                    allParams.Add(p);
                }
            }
        }
        var paramArray = allParams.ToArray();

        // 3. Forward pass + loss computation + backward + update under deterministic TensorScope
        Tensor<T> loss;
        T lossScalar;
        using (var stepScope = TensorScope.Begin())
        {
            Dictionary<Tensor<T>, Tensor<T>> grads;
            using (var tape = new GradientTape<T>())
            {
                bool needsRecollect = false;
                Tensor<T> predicted;
                try
                {
                    predicted = forward(input);
                }
                finally
                {
                    // Detach any parameters lazily allocated during forward (including on exception) so
                    // stepScope disposal frees only transient activations and gradients, never persistent weights.
                    foreach (var layer in layers)
                    {
                        foreach (var p in layer.GetTrainableParameters())
                        {
                            if (p is not null)
                            {
                                TensorScope.Detach(p);
                                if (p.Length > 0 && !paramSet.Contains(p))
                                {
                                    needsRecollect = true;
                                }
                            }
                        }
                    }
                }

                if (needsRecollect)
                {
                    allParams.Clear();
                    paramSet.Clear();
                    foreach (var layer in layers)
                    {
                        foreach (var p in layer.GetTrainableParameters())
                        {
                            if (p is not null && paramSet.Add(p))
                            {
                                allParams.Add(p);
                            }
                        }
                    }
                    paramArray = allParams.ToArray();
                }

                loss = computeLoss(predicted, target);

                // 4. Compute gradients (PyTorch: loss.backward())
                grads = tape.ComputeGradients(loss, paramArray);
            }

            // Publish before the update while every gradient buffer is still valid.
            onGradients?.Invoke(grads);

            // 5. Update parameters with SGD (PyTorch: optimizer.step())
            using (new NoGradScope<T>())
            {
                foreach (var param in paramArray)
                {
                    if (grads.TryGetValue(param, out var grad))
                    {
                        var update = engine.TensorMultiplyScalar(grad, learningRate);
                        engine.TensorSubtractInPlace(param, update);
                    }
                }
            }

            lossScalar = loss.Length > 0 ? loss[0] : numOps.Zero;
        }

        return lossScalar;
    }

    /// <summary>
    /// Collects all trainable parameters by recursively walking layers and their sub-layers.
    /// Uses Level 1 caching: the recursive walk runs once, subsequent calls return the cached array.
    /// </summary>
    /// <param name="layers">Top-level layers to collect parameters from.</param>
    /// <param name="structureVersion">Optional version counter. When this changes, the cache
    /// is invalidated and the recursive walk runs again. Pass -1 to force refresh.</param>
    /// <returns>Read-only list of all trainable parameter tensors, deduplicated by reference identity. Zero allocation on cache hit.</returns>
    public static IReadOnlyList<Tensor<T>> CollectParameters(IEnumerable<ILayer<T>> layers, int structureVersion = 0)
    {
        var layerList = layers as IList<ILayer<T>> ?? layers.ToList();
        ILayer<T>? firstLayer = layerList.Count > 0 ? layerList[0] : null;
        ulong fingerprint = ComputeTopologyFingerprint(layerList);

        // Cache hit ALSO requires topology fingerprint match. Without this,
        // two sibling networks (e.g. CycleGAN's two generators) that happen
        // to share the same first-layer instance and layer count would
        // alias to the same cache entry — ZeroGrad / optimizer.step would
        // then operate on the wrong network's parameter list. Fingerprint
        // catches the collision class.
        if (_cachedParameters is not null
            && _cachedVersion == structureVersion
            && _cachedLayerCount == layerList.Count
            && ReferenceEquals(_cachedFirstLayer, firstLayer)
            && _cachedTopologyFingerprint == fingerprint
            && _cachedParameterEpoch == NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch
            && structureVersion >= 0)
        {
            return _cachedParameters;
        }

        // Cache miss: recursive walk
        var seen = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        var parameters = new List<Tensor<T>>();

        CollectRecursive(layerList, parameters, seen);

        // Update cache — List<T> implements IReadOnlyList<T>, zero-allocation return
        _cachedParameters = parameters;
        _cachedVersion = structureVersion;
        _cachedLayerCount = layerList.Count;
        _cachedFirstLayer = firstLayer;
        _cachedTopologyFingerprint = fingerprint;
        // Freezing a layer changes what is collected but neither the layers nor their weights.
        _cachedParameterEpoch = NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;

        return _cachedParameters;
    }

    /// <summary>
    /// Recursively walks layers and sub-layers to collect all ITrainableLayer parameters.
    /// Deduplicates by tensor reference identity to handle shared parameters.
    /// </summary>
    private static void CollectRecursive(
        IEnumerable<ILayer<T>> layers,
        List<Tensor<T>> parameters,
        HashSet<Tensor<T>> seen)
    {
        foreach (var layer in layers)
        {
            CollectLayerParameters(layer, parameters, seen);
        }
    }

    /// <summary>
    /// Adds a registered layer subtree without replacing the primary-layer parameter cache.
    /// </summary>
    /// <remarks>
    /// Model-owned auxiliary branches use the same recursive traversal as ordinary layers.
    /// The caller's identity set also deduplicates tensors shared across those two routes.
    /// </remarks>
    internal static void CollectLayerParameters(
        ILayer<T> layer,
        List<Tensor<T>> parameters,
        HashSet<Tensor<T>> seen,
        bool materializedOnly = false)
    {
        if (layer is ITrainableLayer<T> trainable && layer is not NeuralNetworks.Layers.LayerBase<T> { OwnParametersFrozen: true })
        {
            foreach (var parameter in trainable.GetTrainableParameters())
            {
                if (parameter is null || (materializedOnly && parameter.Length == 0)) continue;
                if (seen.Add(parameter)) parameters.Add(parameter);
            }
        }

        // A child frozen with FreezeSubLayerParameters (requires_grad = False: a LoRA adapter's base layer) is out of the
        // parameter surface; collecting it handed its weights to the optimizer, which updated them every step.
        foreach (var child in layer.GetSubLayers())
            if (!NeuralNetworks.Layers.LayerBase<T>.IsFrozenChildOf(layer, child))
                CollectLayerParameters(child, parameters, seen, materializedOnly);
    }

    /// <summary>
    /// Collects both owned trainable parameters and externally shared trainable parameters referenced
    /// by <paramref name="layer"/> (e.g., <see cref="ISharedParameterConsumerLayer{T}"/> or detachable
    /// fused readout tables) for gradient-checkpointing dependency and multi-touch tracking.
    /// </summary>
    internal static void CollectLayerReferencedParameters(
        ILayer<T> layer,
        List<Tensor<T>> parameters,
        HashSet<Tensor<T>> seen,
        bool materializedOnly = false)
    {
        if (layer is ITrainableLayer<T> trainable && layer is not NeuralNetworks.Layers.LayerBase<T> { OwnParametersFrozen: true })
        {
            foreach (var parameter in trainable.GetTrainableParameters())
            {
                if (parameter is null || (materializedOnly && parameter.Length == 0)) continue;
                if (seen.Add(parameter)) parameters.Add(parameter);
            }
        }

        if (layer is ISharedParameterConsumerLayer<T> shared)
        {
            foreach (var parameter in shared.GetSharedTrainableParameters())
            {
                if (materializedOnly && (parameter is null || parameter.Length == 0)) continue;
                if (seen.Add(parameter)) parameters.Add(parameter);
            }
        }

        if (layer is IDetachableFusedReadoutLossLayer<T> detachableHead
            && detachableHead.TryGetVocabularyRowsForSampling(out var vocabRows, out var headBias, out _))
        {
            if (vocabRows is not null && vocabRows.GradFn is null && (!materializedOnly || vocabRows.Length > 0) && seen.Add(vocabRows))
                parameters.Add(vocabRows);
            if (headBias is not null && headBias.GradFn is null && (!materializedOnly || headBias.Length > 0) && seen.Add(headBias))
                parameters.Add(headBias);
        }

        foreach (var child in layer.GetSubLayers())
            if (!NeuralNetworks.Layers.LayerBase<T>.IsFrozenChildOf(layer, child))
                CollectLayerReferencedParameters(child, parameters, seen, materializedOnly);
    }

    /// <summary>
    /// Collects all ITrainableLayer instances for ZeroGrad. Cached separately from parameters.
    /// </summary>
    public static ITrainableLayer<T>[] CollectTrainableLayers(IEnumerable<ILayer<T>> layers, int structureVersion = 0)
    {
        var layerList = layers as IList<ILayer<T>> ?? layers.ToList();
        ILayer<T>? firstLayer = layerList.Count > 0 ? layerList[0] : null;
        ulong fingerprint = ComputeTopologyFingerprint(layerList);

        // Same topology-fingerprint guard as CollectParameters: prevents
        // sibling-network cache collisions on (firstLayer, count) alone.
        if (_cachedTrainableLayers is not null
            && _cachedTrainableVersion == structureVersion
            && _cachedTrainableLayerCount == layerList.Count
            && ReferenceEquals(_cachedTrainableFirstLayer, firstLayer)
            && _cachedTrainableTopologyFingerprint == fingerprint
            && structureVersion >= 0)
        {
            return _cachedTrainableLayers;
        }

        var result = SnapshotTrainableLayerIdentities(layerList);
        _cachedTrainableLayers = result;
        _cachedTrainableVersion = structureVersion;
        _cachedTrainableLayerCount = layerList.Count;
        _cachedTrainableFirstLayer = firstLayer;
        _cachedTrainableTopologyFingerprint = fingerprint;
        return result;
    }

    /// <summary>
    /// Recursively snapshots trainable-layer identities without reading parameter counts or
    /// materializing lazy weights. Disposal uses this path solely to compare cache ownership.
    /// </summary>
    internal static ITrainableLayer<T>[] SnapshotTrainableLayerIdentities(
        IEnumerable<ILayer<T>> layers)
    {
        var trainableLayers = new List<ITrainableLayer<T>>();
        var seen = new HashSet<ILayer<T>>(TensorReferenceComparer<ILayer<T>>.Instance);
        CollectTrainableRecursive(layers, trainableLayers, seen);
        return trainableLayers.ToArray();
    }

    /// <summary>
    /// <see cref="CollectTrainableLayers"/> without the layers whose own weights are frozen
    /// (<see cref="NeuralNetworks.Layers.LayerBase{T}.OwnParametersFrozen"/>). Training uses this list; cloning needs
    /// every layer and uses the other one.
    /// </summary>
    internal static ITrainableLayer<T>[] CollectUpdatedLayers(IEnumerable<ILayer<T>> layers, int structureVersion = 0)
    {
        var all = CollectTrainableLayers(layers, structureVersion);
        return Array.Exists(all, IsFrozen) ? Array.FindAll(all, layer => !IsFrozen(layer)) : all;

        static bool IsFrozen(ITrainableLayer<T> layer) => layer is NeuralNetworks.Layers.LayerBase<T> { OwnParametersFrozen: true };
    }

    private static void CollectTrainableRecursive(
        IEnumerable<ILayer<T>> layers,
        List<ITrainableLayer<T>> result,
        HashSet<ILayer<T>> seen)
    {
        foreach (var layer in layers)
        {
            if (!seen.Add(layer)) continue; // Skip already-visited (handles diamond patterns)

            if (layer is ITrainableLayer<T> trainable)
                result.Add(trainable);

            var subLayers = layer.GetSubLayers();
            if (subLayers.Count > 0)
            {
                // Frozen children (FreezeSubLayerParameters) are not trained: the compiled step reads its parameters
                // from this list.
                var trained = new List<ILayer<T>>(subLayers.Count);
                foreach (var child in subLayers)
                    if (!NeuralNetworks.Layers.LayerBase<T>.IsFrozenChildOf(layer, child)) trained.Add(child);
                CollectTrainableRecursive(trained, result, seen);
            }
        }
    }

    /// <summary>
    /// Zeros gradients for all trainable layers, including those nested in composite layers.
    /// Uses cached trainable layer list for O(1) access after first call.
    /// </summary>
    public static void ZeroGradAll(IEnumerable<ILayer<T>> layers, int structureVersion = 0)
    {
        var trainableLayers = CollectTrainableLayers(layers, structureVersion);
        foreach (var trainable in trainableLayers)
        {
            trainable.ZeroGrad();
        }
    }

    /// <summary>
    /// Invalidates all caches. Call when layer structure changes (layers added/removed).
    /// </summary>
    public static void InvalidateCache()
    {
        _cachedParameters = null;
        _cachedLayerCount = 0;
        _cachedFirstLayer = null;
        _cachedTrainableLayers = null;
        _cachedTrainableLayerCount = 0;
        _cachedTrainableFirstLayer = null;
    }
}
