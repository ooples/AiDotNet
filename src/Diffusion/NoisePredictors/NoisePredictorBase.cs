using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Engines;
using AiDotNet.Extensions;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// Base class for noise prediction networks used in diffusion models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This abstract base class provides common functionality for all noise predictors,
/// including timestep embedding, parameter management, serialization, and gradient computation.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation that all noise prediction networks build upon.
/// Noise predictors are the neural networks at the heart of diffusion models that learn to
/// predict what noise was added to a sample. Different architectures (U-Net, DiT, etc.)
/// extend this base class.
/// </para>
/// </remarks>
public abstract partial class NoisePredictorBase<T> : IRecordsUsedSeed, INoisePredictor<T>, IOwnTrainingSetup<T>, IModelShape,
    AiDotNet.Interfaces.IStreamingModelSerializer,
    AiDotNet.Models.Parameters.IParameterLayoutSource,
    AiDotNet.Models.Parameters.IParameterManifestProvider,
    AiDotNet.Models.Parameters.IParameterSurfaceLifecycle, IDisposable
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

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
            }
            return _declaredState;
        }
    }
    /// <summary>
    /// Provides access to the hardware-accelerated tensor engine.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Composable inference-compilation helper. Concrete predictors route their
    /// <see cref="PredictNoiseWithEmbedding"/> through <see cref="PredictCompiled"/>
    /// to get compiled-plan replay across the 50+ denoising steps in the diffusion
    /// loop. First call traces, subsequent calls replay. Falls back to eager when
    /// compilation is disabled or fails.
    /// </summary>
    private readonly AiDotNet.NeuralNetworks.CompiledModelHost<T> _compileHost;

    /// <summary>
    /// Verify-then-trust gate (#1622 L3b) shared with <c>NeuralNetworkBase</c>: the per-step
    /// <see cref="PredictCompiled"/> call a diffusion denoising loop makes runs eager once per shape to
    /// confirm the compiled plan matches, then replays the trusted plan for the remaining 50+ steps —
    /// the dominant inference cost of a foundation-scale diffusion model. Output stays numerically
    /// identical to eager (rejected/unverified shapes fall back to eager). Only consulted when the
    /// compiled inference path is opted in (see <see cref="s_autoCompiledInferenceEnabled"/>); the
    /// default-eager path never constructs a verdict.
    /// </summary>
    private readonly AiDotNet.NeuralNetworks.VerifiedInferenceGate<T> _inferenceGate = new();

    /// <summary>
    /// Auto-compiled inference replay (#1622) is OPT-IN for noise predictors and OFF by default.
    /// </summary>
    /// <remarks>
    /// The AiDotNet.Tensors compiled lazy-graph executor (through 0.101.7) shares process-global
    /// scratch buffers with the eager executor. The verify-then-trust gate MUST execute a compiled
    /// plan once to compare it against eager — and that single compiled execution leaves the shared
    /// scratch in a state that makes EVERY subsequent eager forward for a REJECTED shape oscillate
    /// with period 2: non-deterministic across calls, and numerically wrong on half of them. Model
    /// parameters and inputs are provably untouched (hashed identical across calls) and dropping the
    /// cached plan does not help, so the corruption is in the package's global scratch, not anything
    /// this layer owns. Diffusion noise predictors fall back to eager for any shape whose compiled
    /// plan does not match (which is the common case for these architectures), so the previously
    /// default-on path silently corrupted inference and broke <c>Predict_ShouldBeDeterministic</c>.
    /// <para>
    /// Until the package isolates the two executors' scratch buffers, the compiled inference replay
    /// is opt-in via <c>AIDOTNET_ENABLE_AUTO_COMPILE=1</c> (set only after verifying a given model's
    /// compiled path is both correct and side-effect-free). This does NOT affect #1624 foundation-scale
    /// TRAINING: <see cref="PredictCompiledMulti"/> runs eager whenever a gradient tape is active, so
    /// training never touches the compiled inference path regardless of this flag.
    /// </para>
    /// </remarks>
    private static readonly bool s_autoCompiledInferenceEnabled =
        string.Equals(System.Environment.GetEnvironmentVariable("AIDOTNET_ENABLE_AUTO_COMPILE"), "1", System.StringComparison.Ordinal);

    /// <summary>
    /// Monotonic layer-graph version. Concrete predictors bump this via
    /// <see cref="InvalidateCompiledPlans"/> after lazy-init expands tensor shapes
    /// or after <see cref="SetParameters"/> swaps weights. The host drops stale
    /// plans automatically when the version changes.
    /// </summary>
    // Scratch: the compile host's cache key for "has the layer structure changed since that plan was traced".
    // A checkpoint that restored it would hand a fresh process a version from the saving run, so a plan keyed to a
    // DIFFERENT structure could pass the verify-then-trust gate's version check.
    [Scratch]
    private int _layerStructureVersion;

    // Scratch: object lifetime, not model state. Restored as true -- which a checkpoint taken from a disposed
    // predictor would do -- every call on the freshly loaded model throws ObjectDisposedException.
    [Scratch]
    private bool _disposed;

    /// <summary>
    /// Throws <see cref="ObjectDisposedException"/> when the predictor has already
    /// been disposed. Public entry points that touch <see cref="_compileHost"/>,
    /// the timestep-embedding cache, or the layer graph must call this first so
    /// post-Dispose use surfaces a predictable error instead of arbitrary downstream
    /// failures from torn-down resources.
    /// </summary>
    protected void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName);
    }

    /// <summary>
    /// Concrete predictors can override to expose their <see cref="ILayer{T}"/>
    /// instances for (a) Dispose cascade — pool-rented weight tensors return to
    /// the allocator, and (b) future compilation features (plan serialization,
    /// CUDA Graph capture) that need visibility into the layer graph.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Default behavior</b>: returns an empty enumeration. Reflection-based discovery
    /// is NOT the default because it would dispose layers the predictor doesn't own
    /// (e.g., injected/shared cross-attention layers from a shared encoder, a VAE
    /// reference passed in by the caller). <see cref="DisposeOnceGuard"/> only protects
    /// against double-dispose; it does not stop the first predictor from tearing down
    /// a dependency another model still needs. Ownership is expressed by what a
    /// predictor explicitly enumerates, not by what reflection happens to find.
    /// </para>
    /// <para>
    /// Concrete predictors that own their layers and want Dispose-time cleanup must
    /// opt in by overriding this method. They have two options:
    /// </para>
    /// <list type="number">
    /// <item>Override and yield specific field references explicitly
    /// (recommended — zero reflection cost, explicit ownership).</item>
    /// <item>Override to call <c>ReflectInstanceLayers(this)</c> when the predictor
    /// owns every reachable layer. <see cref="ReflectInstanceLayers"/> walks fields
    /// plus <see cref="System.Collections.IEnumerable"/> and
    /// <see cref="System.Collections.IDictionary"/> elements that implement
    /// <see cref="ILayer{T}"/>, and recurses into wrapper objects (DiTBlock,
    /// ResidualStage, etc.) with a cycle guard.</item>
    /// </list>
    /// </remarks>
    protected virtual IEnumerable<ILayer<T>> EnumerateLayers() =>
        Enumerable.Empty<ILayer<T>>();

    /// <summary>
    /// Walks an object's instance fields and yields anything that implements
    /// <see cref="ILayer{T}"/>, recursively descending into owned wrapper objects
    /// (e.g. <c>DiTBlock</c>, <c>UNetEncoderStage</c>) so block-heavy predictors get
    /// correct cleanup without each block needing to manually re-implement
    /// <c>EnumerateLayers</c>. The cycle guard via <c>visited</c> prevents infinite
    /// recursion on graphs that share sublayers.
    /// </summary>
    protected static IEnumerable<ILayer<T>> ReflectInstanceLayers(object root)
    {
        var visited = new HashSet<object>(AiDotNet.Helpers.TensorReferenceComparer<object>.Instance);
        var stack = new Stack<object>();
        if (!visited.Add(root)) yield break;
        stack.Push(root);

        while (stack.Count > 0)
        {
            var current = stack.Pop();
            var currentType = current.GetType();
            for (var t = currentType; t != null && t != typeof(object); t = t.BaseType)
            {
                // Cached, pre-filtered reference-type declared fields for this type — see
                // GetDeclaredWalkableFields. Skips the per-field value-type/string probe
                // (RuntimeType.IsPrimitiveImpl) that dominated the forward (#1646).
                foreach (var field in GetDeclaredWalkableFields(t))
                {
                    object? value;
                    try { value = field.GetValue(current); }
                    catch (Exception ex)
                    {
                        // Trace rather than silently skip — without this a private
                        // field whose getter throws would leak its layer's resources
                        // without any diagnostic trail at Dispose time.
                        System.Diagnostics.Trace.TraceWarning(
                            $"NoisePredictorBase.Dispose: skipping field '{field.Name}' " +
                            $"on {t.Name} due to reflection read failure: {ex.GetType().Name}: {ex.Message}");
                        continue;
                    }
                    if (value is null || !visited.Add(value)) continue;

                    if (value is ILayer<T> layer)
                    {
                        yield return layer;
                        // Layers may also own sublayers via reflectable fields
                        // (composite layers, attention with internal projections);
                        // descend into them too.
                        stack.Push(value);
                    }
                    else if (value is System.Collections.IDictionary dictionary)
                    {
                        // Dictionary<K, V>.GetEnumerator yields KeyValuePair<K,V>,
                        // not the values — so the generic IEnumerable branch below
                        // would MISS layers held in the values slot. Handle
                        // IDictionary explicitly so Dictionary<K, ILayer<T>> is
                        // disposed correctly.
                        foreach (System.Collections.DictionaryEntry entry in dictionary)
                        {
                            if (entry.Value is null || !visited.Add(entry.Value)) continue;
                            if (entry.Value is ILayer<T> nestedLayer)
                            {
                                yield return nestedLayer;
                                stack.Push(entry.Value);
                            }
                            else if (IsWalkableWrapper(entry.Value.GetType()))
                            {
                                stack.Push(entry.Value);
                            }
                        }
                    }
                    else if (value is System.Collections.IEnumerable enumerable && value is not string)
                    {
                        if (IsScalarStorageEnumerable(value.GetType()))
                            continue;

                        // Collections of layer or wrapper references must be walked completely.
                        foreach (var item in enumerable)
                        {
                            if (item is null || item is ValueType) continue;
                            if (!visited.Add(item)) continue;
                            if (item is ILayer<T> nestedLayer)
                            {
                                yield return nestedLayer;
                                stack.Push(item);
                            }
                            else if (IsWalkableWrapper(item.GetType()))
                            {
                                // Recurse into wrapper objects (DiTBlock, ResidualStage, etc.)
                                // that hold layer fields but are not themselves layers.
                                stack.Push(item);
                            }
                        }
                    }
                    else if (IsWalkableWrapper(value.GetType()))
                    {
                        // Recurse into single owned wrapper objects (e.g. an Encoder
                        // composite that holds layers in its own fields).
                        stack.Push(value);
                    }
                }
            }
        }
    }

    private static bool IsScalarStorageEnumerable(Type type)
    {
        if (type.IsArray)
            return IsScalarValueType(type.GetElementType());

        if (type.Name is "Vector`1" or "Matrix`1" or "Tensor`1")
            return true;

        return type.IsGenericType
            && type.GetGenericArguments().Length == 1
            && IsScalarValueType(type.GetGenericArguments()[0])
            && typeof(System.Collections.IEnumerable).IsAssignableFrom(type);
    }

    private static bool IsScalarValueType(Type? type)
        => type is not null
            && (type == typeof(T) || type.IsPrimitive || type.IsEnum || type == typeof(decimal));

    /// <summary>
    /// Returns true for reference types that look like AiDotNet-internal wrapper objects
    /// worth descending into during layer enumeration. We exclude system types and
    /// anything explicitly opt-out (e.g. tensor / vector containers) to keep the walk
    /// bounded; wrappers inside this assembly's namespaces are fair game.
    /// </summary>
    private static bool IsWalkableWrapper(Type type)
        => s_walkableWrapperCache.GetOrAdd(type, static t =>
        {
            if (t.IsPrimitive || t.IsEnum) return false;
            var ns = t.Namespace ?? string.Empty;
            if (ns.StartsWith("System", StringComparison.Ordinal)) return false;
            // Avoid recursing into low-level numeric containers — their fields are arrays
            // of T, not layers, and walking them adds noise for no benefit.
            if (ns.StartsWith("AiDotNet.Tensors", StringComparison.Ordinal)) return false;
            if (t.Name == "Vector`1" || t.Name == "Matrix`1" || t.Name == "Tensor`1") return false;
            // Only walk types within known AiDotNet namespaces — caller-injected objects
            // (custom ILossFunction implementations, etc.) are not walked.
            if (!ns.StartsWith("AiDotNet", StringComparison.Ordinal)) return false;
            return true;
        });

    // Per-type reflection-metadata caches. GetFields and "is this a walkable wrapper" are
    // pure functions of the Type, so resolve each once across every instance and every
    // forward instead of re-probing runtime type handles on the hot streaming path (#1646).
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, System.Reflection.FieldInfo[]> s_walkableFieldCache = new();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, bool> s_walkableWrapperCache = new();

    /// <summary>
    /// Reference-type, non-string instance fields declared directly on <paramref name="declaringType"/>.
    /// Value-type and string fields are filtered out at cache-build time — they can never be,
    /// or own, an <see cref="ILayer{T}"/> — so the walk never re-checks them. The walk calls
    /// this once per type in the base chain (the caller iterates <c>BaseType</c>).
    /// </summary>
    private static System.Reflection.FieldInfo[] GetDeclaredWalkableFields(Type declaringType)
        => s_walkableFieldCache.GetOrAdd(declaringType, static t =>
        {
            const System.Reflection.BindingFlags flags =
                System.Reflection.BindingFlags.Instance |
                System.Reflection.BindingFlags.Public |
                System.Reflection.BindingFlags.NonPublic |
                System.Reflection.BindingFlags.DeclaredOnly;
            var fields = new List<System.Reflection.FieldInfo>();
            foreach (var f in t.GetFields(flags))
            {
                var ft = f.FieldType;
                if (ft.IsValueType || ft == typeof(string)) continue;
                fields.Add(f);
            }
            return fields.ToArray();
        });

    /// <summary>
    /// Runs <paramref name="eagerFallback"/> under the compile host — traces on
    /// first call at each input shape, replays the compiled plan on subsequent
    /// calls. Concrete predictors call this from hot forward paths (e.g., the
    /// per-step <see cref="Forward"/> during the diffusion denoising loop) to
    /// get near-zero-overhead replay after the first trace.
    /// </summary>
    /// <param name="input">Shape key for the compile cache.</param>
    /// <param name="eagerFallback">The eager forward pass (traced, replayed, or fallback). It must read its input only
    /// from its argument: the compiled trace runs it on a host-owned copy, so <paramref name="input"/> is never written
    /// to by a later replay.</param>
    protected Tensor<T> PredictCompiled(Tensor<T> input, Func<Tensor<T>, Tensor<T>> eagerFallback)
    {
        if (eagerFallback is null) throw new ArgumentNullException(nameof(eagerFallback));
        Func<Tensor<T>> eager = () => eagerFallback(input);
        // Compiled inference replay is opt-in (see s_autoCompiledInferenceEnabled): the verify pass
        // corrupts the package's shared eager/compiled scratch for rejected shapes. Default to pure
        // eager, which is correct and bit-identical across calls.
        if (!s_autoCompiledInferenceEnabled)
            return RunEagerInference(new[] { input }, eager);

        // #1622 L3b: front the compile host with the verify-then-trust gate so a compiled plan is
        // adopted for a shape only after it matches the eager forward — then replayed for the rest of
        // the denoising loop. Output stays numerically identical to eager (rejected shapes stay eager).
        return DetachPlanOutput(_inferenceGate.Run(
            input,
            _layerStructureVersion,
            eager: eager,
            compiled: () => _compileHost.Predict(input, _layerStructureVersion, eagerFallback),
            onDecision: (enabled, reason) => AiDotNet.Helpers.InferenceDiagnostics.RecordDecision(
                area: "NoisePredictorBase", feature: "AutoCompiledInference", enabled: enabled, reason: reason)));
    }

    /// <summary>
    /// Multi-input compiled replay for a forward that reads SEVERAL per-call-varying leaves —
    /// the diffusion per-step <see cref="Forward"/> reads the noisy sample, the per-step timestep
    /// embedding, and optional conditioning. The single-input <see cref="PredictCompiled"/> bakes
    /// every leaf but the first as a constant, so it would replay step 0's timestep embedding for
    /// the whole denoising loop (silent corruption); this overload marks EVERY tensor in
    /// <paramref name="inputs"/> as a mutable slot the compiled plan re-binds each step
    /// (AiDotNet.Tensors#616), compiling the expensive forward once while keeping the per-step
    /// inputs live. The verify-then-trust gate still adopts the compiled plan for a shape only
    /// after it matches eager, so output stays numerically identical to eager.
    /// </summary>
    /// <param name="inputs">The per-step mutable input leaves, in a stable order. Each must be a
    /// tensor the forward reads directly; otherwise compile fails closed and this falls back to eager.</param>
    /// <param name="eagerFallback">The eager forward pass (traced, replayed, verified, or fallback), given the inputs in
    /// the order of <paramref name="inputs"/>. It must read them only from its argument: the compiled path runs it on
    /// host-owned copies, so the caller's tensors are never written to by a replay.</param>
    protected Tensor<T> PredictCompiledMulti(Tensor<T>[] inputs, Func<IReadOnlyList<Tensor<T>>, Tensor<T>> eagerFallback)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (eagerFallback is null) throw new ArgumentNullException(nameof(eagerFallback));
        Func<Tensor<T>> eager = () => eagerFallback(inputs);
        // Under an active gradient tape (TRAINING), run eager directly. The compiled/lazy-graph
        // host is an INFERENCE replay optimization; building + realizing the lazy graph while a
        // tape is recording is pure overhead — measured ~14% of a foundation-scale diffusion
        // train step (CompiledModelHost.Predict + LazyNode.Realize) — on top of the eager op
        // record the backward needs anyway. Eager records the identical ops on the tape, so the
        // gradients are unchanged; inference (no tape / NoGradScope) still gets the fast replay.
        if (AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>())
            return eager();

        // Compiled inference replay is opt-in (see s_autoCompiledInferenceEnabled): the verify pass
        // corrupts the package's shared eager/compiled scratch for rejected shapes. Default to pure
        // eager, which is correct and bit-identical across the denoising loop and across calls.
        if (!s_autoCompiledInferenceEnabled)
            return RunEagerInference(inputs, eager);

        return DetachPlanOutput(_inferenceGate.Run(
            inputs,
            _layerStructureVersion,
            eager: eager,
            compiled: () => _compileHost.Predict(inputs, _layerStructureVersion, eagerFallback),
            onDecision: (enabled, reason) => AiDotNet.Helpers.InferenceDiagnostics.RecordDecision(
                area: "NoisePredictorBase", feature: "AutoCompiledMultiInputInference", enabled: enabled, reason: reason)));
    }

    /// <summary>
    /// Returns a tensor the caller can safely RETAIN, copying the compiled plan's resident output.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A compiled plan is reused across calls: CompiledModelHost.Predict does SetInputs(...) then
    /// returns plan.Execute(), and that result IS the plan's resident output buffer, overwritten by the
    /// next call. These helpers are reached from the concrete predictors' PUBLIC PredictNoise /
    /// PredictNoiseWithEmbedding overrides, so without this copy two predictions hand back the same
    /// object.
    /// </para>
    /// <para>
    /// Measured before this fix: ReferenceEquals(PredictNoise(a, t), PredictNoise(b, t)) was true and
    /// the two results differed by exactly 0 for clearly different latents. That is the same defect
    /// found in the VAE Encode/Decode path, where it silently defeated every test that predicted twice
    /// and compared — such a test measures no difference because it holds one buffer twice.
    /// </para>
    /// <para>
    /// The copy is a per-denoising-step allocation of one latent (small next to the UNet forward that
    /// produced it), which is the deliberate price of a public method returning a tensor the caller
    /// owns. BOTH paths are detached, not just the compiled one: the eager fallback aliases as well,
    /// because layers reuse preallocated output buffers on the inference fast path (see
    /// ConvolutionalLayer's _preAllocatedOutput), so the final layer's output tensor is the same object
    /// on every call. That was verified by measurement rather than assumed — detaching only the
    /// compiled path left ReferenceEquals(PredictNoise(a), PredictNoise(b)) still true.
    /// </para>
    /// </remarks>
    private static Tensor<T> DetachPlanOutput(Tensor<T> planOutput) => planOutput.Clone();

    /// <summary>
    /// Whether eager inference forwards run inside a reused <see cref="TensorArena"/> (#653). On by default;
    /// <c>AIDOTNET_DISABLE_INFERENCE_ARENA=1</c> turns it off. Internal so tests can compare both paths.
    /// </summary>
    /// <remarks>
    /// Retention: an arena keeps its backing arrays between forwards (that is the reuse), sized by the largest forward
    /// it served. A predictor keeps at most <see cref="MaxIdleInferenceArenas"/> idle arenas whatever number of threads
    /// call it; an arena returned while that many are idle, or from before a layer-graph change, is disposed instead.
    /// A disposed arena's arrays go to the Tensors cross-arena pool of the disposing thread, which bounds them per size
    /// and drops what goes unused.
    /// </remarks>
    internal static bool InferenceArenaEnabled { get; set; } =
        !string.Equals(System.Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_INFERENCE_ARENA"), "1", System.StringComparison.Ordinal);

    // A detached arena and the layer-graph generation it was filled under. An arena is not thread-safe, so each forward
    // rents one for itself and returns it afterwards.
    private sealed class InferenceArenaSlot
    {
        internal readonly TensorArena Arena = TensorArena.CreateDetached();
        internal int Generation;
    }

    // Idle arenas, guarded by itself. A per-thread arena kept one for every thread that ever called, including threads
    // that had exited, and a graph change only replaced a thread's arena when that thread called again; the pool
    // holds at most MaxIdleInferenceArenas and retires stale ones as they come back.
    private readonly Stack<InferenceArenaSlot> _idleInferenceArenas = new();
    private static readonly int MaxIdleInferenceArenas = Math.Max(1, Environment.ProcessorCount);
    // Scratch, both: ModelStateGenerator persists a supported unannotated field by default, so these would be
    // emitted as DeclareInt32/DeclareInt64 and a checkpoint would carry -- and restore -- an arena generation and a
    // forward count from the run that saved it. Neither means anything to the model that loads it.
    [Scratch]
    private int _inferenceArenaGeneration;
    [Scratch]
    private long _inferenceArenaForwards;

    /// <summary>Forwards this predictor ran inside its inference arena. Test/diagnostic hook.</summary>
    internal long InferenceArenaForwards => System.Threading.Interlocked.Read(ref _inferenceArenaForwards);

    /// <summary>Arenas this predictor holds idle between forwards. Test/diagnostic hook.</summary>
    internal int IdleInferenceArenaCount
    {
        get { lock (_idleInferenceArenas) return _idleInferenceArenas.Count; }
    }

    private InferenceArenaSlot RentInferenceArena(int generation)
    {
        var stale = new List<InferenceArenaSlot>();
        InferenceArenaSlot? rented = null;
        lock (_idleInferenceArenas)
        {
            while (rented is null && _idleInferenceArenas.Count > 0)
            {
                var idle = _idleInferenceArenas.Pop();
                if (idle.Generation == generation) rented = idle;
                else stale.Add(idle);
            }
        }

        foreach (var old in stale) old.Arena.Dispose();
        return rented ?? new InferenceArenaSlot { Generation = generation };
    }

    // Keeps the arena for the next forward unless the graph changed while it ran, the pool is full, or the predictor
    // is being disposed; otherwise disposes it now that its forward is done.
    private void ReturnInferenceArena(InferenceArenaSlot slot)
    {
        lock (_idleInferenceArenas)
        {
            if (!_disposed
                && slot.Generation == System.Threading.Volatile.Read(ref _inferenceArenaGeneration)
                && _idleInferenceArenas.Count < MaxIdleInferenceArenas)
            {
                _idleInferenceArenas.Push(slot);
                return;
            }
        }

        slot.Arena.Dispose();
    }

    private void DisposeIdleInferenceArenas()
    {
        InferenceArenaSlot[] idle;
        lock (_idleInferenceArenas)
        {
            idle = _idleInferenceArenas.ToArray();
            _idleInferenceArenas.Clear();
        }

        foreach (var slot in idle) slot.Arena.Dispose();
    }

    // Input-shape signatures that already ran one forward outside the arena. Guarded by itself.
    private readonly HashSet<string> _inferenceShapesWarmed = new(StringComparer.Ordinal);

    /// <summary>
    /// Runs an eager inference forward and returns a copy the caller owns. From the second forward of an input shape
    /// on, the forward runs inside this thread's detached arena, reset after each call, so every intermediate reuses
    /// the previous forward's arrays instead of fresh memory.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Why: fresh large arrays are faulted in and zeroed by the OS on first write, and those page faults serialize, so
    /// an op over fresh memory gains almost nothing from more threads (#653, Threadripper 3990X: writing a fresh 1.2 MB
    /// output took 230-283 us on one thread and still 191-249 us on 16, against 141 us and 13-25 us into a reused
    /// buffer). A DiT-XL/2 forward allocated 1.5 GB of such memory; in an arena it allocates 0.3 GB, GC pauses drop
    /// from ~47 to ~1 ms per forward, and the forward ran 1.13-1.43x faster at 16 threads.
    /// </para>
    /// <para>
    /// Safety: the first forward of each input shape runs outside the arena, so lazily initialized weights and any
    /// buffer a layer caches across calls (a preallocated output, an embedding cache) live in ordinary memory, not in
    /// arena memory that the next reset would hand out again, and the arena forward runs in an <c>InferenceMode</c>
    /// scope so no layer caches a backward activation in arena memory. The output is deep-copied after the arena is
    /// deactivated, so the caller's copy is ordinary memory too. The arena is not used under an arena the caller
    /// already activated (DiffusionModelBase.Generate runs its denoising loop in its own per-step arena, so this
    /// covers callers that drive the predictor directly), or while transparent weight streaming is engaged
    /// (rehydrated weights must not land in arena memory).
    /// </para>
    /// </remarks>
    private Tensor<T> RunEagerInference(Tensor<T>[] inputs, Func<Tensor<T>> eagerFallback)
    {
        // TRAINING, checked here rather than only in PredictCompiledMulti: the single-input PredictCompiled reaches
        // this method directly, so a subclass that calls it from a forward a tape is recording would have got
        // InferenceMode activations and arena memory the Reset below recycles, and a backward over that yields wrong
        // or missing gradients with nothing raised. Returned RAW, not through DetachPlanOutput, because that clones
        // and a clone is off the tape.
        if (AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>())
            return eagerFallback();

        if (!InferenceArenaEnabled || TensorArena.Current is not null
            || System.Threading.Volatile.Read(ref _streamingEngaged) != 0)
            return DetachPlanOutput(eagerFallback());

        var key = new System.Text.StringBuilder();
        foreach (var input in inputs)
        {
            key.Append('[');
            foreach (int d in input._shape) key.Append(d).Append(',');
            key.Append(']');
        }
        string shapeKey = key.ToString();
        bool warmed;
        lock (_inferenceShapesWarmed) warmed = _inferenceShapesWarmed.Contains(shapeKey);
        if (!warmed)
        {
            var output = DetachPlanOutput(eagerFallback());
            lock (_inferenceShapesWarmed) _inferenceShapesWarmed.Add(shapeKey);
            return output;
        }

        var slot = RentInferenceArena(System.Threading.Volatile.Read(ref _inferenceArenaGeneration));
        try
        {
            Tensor<T> result;
            // InferenceMode, as DiffusionModelBase.Generate's per-step arena uses (#1668): no layer populates a
            // backward-activation cache, so nothing keeps a reference into arena memory across the Reset below.
            using (InferenceMode.Enter())
            using (slot.Arena.Activate())
                result = eagerFallback();
            System.Threading.Interlocked.Increment(ref _inferenceArenaForwards);
            // An eager deep copy, not Clone(): Clone shares the storage copy-on-write and privatizes only when a write
            // goes through a tensor, but the arena hands the array itself to the next forward's tensors after Reset, so
            // a shared clone would change under the caller.
            return (Tensor<T>)result.CloneDeepCopy();
        }
        finally
        {
            // Reset even when the forward or the copy threw: an arena left at its advanced cursors would make the next
            // forward allocate past them instead of reusing them, and repeated failures would grow it without bound.
            slot.Arena.Reset();
            ReturnInferenceArena(slot);
        }
    }

    // After the layer graph changed (new weights, new shapes): every shape warms again outside the arena. The idle
    // arenas are disposed now; one a forward is using (this can run inside that forward) is rented, not idle, and is
    // disposed when the forward returns it under the old generation.
    private void ResetInferenceArenas()
    {
        lock (_inferenceShapesWarmed) _inferenceShapesWarmed.Clear();
        System.Threading.Interlocked.Increment(ref _inferenceArenaGeneration);
        DisposeIdleInferenceArenas();
    }

    /// <summary>
    /// Count of successful multi-input compiled-plan executions on this predictor's compile
    /// host (the per-step denoising path). Test/diagnostic hook: a test can assert this grew
    /// to confirm the compiled plan actually ran rather than silently falling back to eager.
    /// </summary>
    internal long CompiledMultiInputReplays => _compileHost.MultiInputReplays;

    /// <summary>
    /// Async overload of <see cref="PredictCompiled"/> — routes through
    /// <see cref="CompiledModelHost{T}.PredictAsync"/> so the compiled plan's
    /// <c>ExecuteAsync</c> path is taken. CPU engines complete synchronously
    /// on the same thread (no work transfer cost); GPU engines wrap their
    /// stream completion event as a polling task that does not block a
    /// threadpool worker for the GPU's tail kernels. Concrete noise
    /// predictors call this from <see cref="PredictNoiseAsync"/> overrides
    /// to expose the same trace-and-replay benefit on their async surface.
    /// </summary>
    protected async System.Threading.Tasks.ValueTask<Tensor<T>> PredictCompiledAsync(
        Tensor<T> input,
        Func<Tensor<T>, Tensor<T>> eagerFallback,
        System.Threading.CancellationToken cancellationToken)
    {
        ThrowIfDisposed();
        // The trace reads a host-owned copy (the caller's tensor is never written to), and the plan's resident output
        // is copied so the caller can keep it, as the synchronous path does.
        var output = await _compileHost.PredictAsync(input, _layerStructureVersion, eagerFallback, cancellationToken).ConfigureAwait(false);
        return DetachPlanOutput(output);
    }

    /// <summary>
    /// Bump to signal the layer graph has changed — lazy init expanded a tensor,
    /// weights were reassigned, a sub-layer was replaced. The compile host drops
    /// any plan captured against the prior graph on the next <see cref="PredictCompiled"/>.
    /// </summary>
    protected void InvalidateCompiledPlans()
    {
        _layerStructureVersion++;
        // Drop the cache eagerly rather than wait for the next PredictCompiled
        // to detect the version mismatch. This releases captured tensor buffers
        // immediately — important when the caller is invalidating because the
        // old graph holds memory we want to reclaim now.
        _compileHost.Invalidate();
        ResetInferenceArenas();
        // The gate's verdicts/memo are version-scoped (stale entries are ignored after the bump), but
        // clear eagerly so the memo's retained input/output clones are released now too.
        _inferenceGate.Clear();
    }

    /// <summary>
    /// Wraps a layer's flat parameter vector in a 1-D <see cref="Tensor{T}"/> chunk for the streaming
    /// <c>GetParameterChunks</c> contract (#1624). The chunk's flat order matches <c>GetParameters</c>.
    /// </summary>
    /// <param name="layer">The layer whose parameters become one chunk.</param>
    /// <returns>A 1-D tensor holding the layer's parameters.</returns>
    protected static Tensor<T> ChunkOf(DenseLayer<T> layer)
    {
        var p = layer.GetParameters();
        return new Tensor<T>(new[] { p.Length }, p);
    }

    /// <summary>
    /// Pulls the next chunk from <paramref name="e"/> and assigns it to <paramref name="layer"/>, used by
    /// streaming <c>SetParameterChunks</c> (#1624). Throws if the sequence is exhausted early so a short
    /// chunk stream fails loudly instead of leaving later layers silently un-set.
    /// </summary>
    /// <param name="e">Enumerator positioned before the chunk for <paramref name="layer"/>.</param>
    /// <param name="layer">The layer to assign the next chunk to.</param>
    protected static void SetChunk(IEnumerator<Tensor<T>> e, DenseLayer<T> layer)
    {
        if (e is null) throw new System.ArgumentNullException(nameof(e));
        if (layer is null) throw new System.ArgumentNullException(nameof(layer));
        if (!e.MoveNext())
            throw new System.ArgumentException(
                "SetParameterChunks received fewer chunks than the predictor has parameter groups.", nameof(e));
        if (e.Current is null)
            throw new System.ArgumentException("SetParameterChunks received a null chunk.", nameof(e));
        layer.SetParameters(e.Current.ToVector());
    }

    /// <summary>
    /// Provides numeric operations for the specific type T.
    /// </summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Random number generator for initialization and stochastic operations.
    /// </summary>
    protected Random RandomGenerator;

    /// <summary>
    /// The loss function used for training (typically MSE for noise prediction).
    /// </summary>
    protected readonly ILossFunction<T> LossFunction;

    /// <summary>
    /// Active feature indices used by the model.
    /// </summary>
    private HashSet<int> _activeFeatureIndices = new HashSet<int>();

    /// <inheritdoc />
    public abstract int InputChannels { get; }

    /// <inheritdoc />
    public abstract int OutputChannels { get; }

    /// <inheritdoc />
    public abstract int BaseChannels { get; }

    /// <inheritdoc />
    public abstract int TimeEmbeddingDim { get; }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Derived from construction-declared tensor shapes when the layer graph can describe them,
    /// otherwise from the predictor's concrete weight tensors in the order
    /// <see cref="ReflectInstanceLayers"/> yields them. The declaration path is allocation-free,
    /// while explicit value reads still materialize and validate the same shapes.
    /// </para>
    /// <para>
    /// This was abstract, which forced all six predictors to hand-write it, and they were badly
    /// wrong: MMDiTNoisePredictor declared 384 against a real 60,304 across 66 tensors, and
    /// SiTPredictor declared 0 against 49,328 across 46. Being wrong was not even the worst of it.
    /// GetParameterChunks gates its per-tensor path on the reflected total EQUALLING this count, so
    /// a wrong count silently collapsed chunking to a single flat blob -- which is what the
    /// Chunks_IndexIdentical and SetChunks_RoundTrips tests were failing on.
    /// </para>
    /// </remarks>
    public virtual long ParameterCount
    {
        get
        {
            EnsureParameterStructureReady();
            if (TryGetDeclaredParameterCount(out long declaredCount, out _))
                return declaredCount;

            PrepareParameterSurface(AiDotNet.Models.Parameters.ParameterSurfaceIntent.Read);
            long total = 0;
            foreach (var slot in EnumerateParameterValueSlots())
            {
                total += slot.ScalarCount;
            }
            return total;
        }
    }

    /// <inheritdoc />
    public IReadOnlyList<AiDotNet.Models.Parameters.ParameterSlotDescriptor> GetParameterLayout()
    {
        EnsureParameterStructureReady();
        if (!TryGetDeclaredParameterCount(out long count, out bool materialized))
        {
            return new[]
            {
                new AiDotNet.Models.Parameters.ParameterSlotDescriptor(
                    "$", AiDotNet.Models.Parameters.ParameterSlotRole.Trainable,
                    AiDotNet.Models.Parameters.ParameterReadiness.ShapeDeferred, null)
            };
        }

        return new[]
        {
            new AiDotNet.Models.Parameters.ParameterSlotDescriptor(
                "$", AiDotNet.Models.Parameters.ParameterSlotRole.Trainable,
                count == 0
                    ? AiDotNet.Models.Parameters.ParameterReadiness.ParameterFree
                    : materialized
                        ? AiDotNet.Models.Parameters.ParameterReadiness.Materialized
                        : AiDotNet.Models.Parameters.ParameterReadiness.ShapeResolvedUnmaterialized,
                count)
        };
    }

    /// <inheritdoc />
    /// <remarks>
    /// Noise predictors expose the same readiness-aware layout as every other model base. Keeping
    /// this adapter here means derived predictors automatically distinguish a genuinely
    /// parameter-free graph from one whose trainable shapes or values are still deferred; model
    /// authors do not need a per-predictor manifest override.
    /// </remarks>
    public AiDotNet.Models.Parameters.ParameterLayoutSnapshot ParameterLayout =>
        new(GetParameterLayout());

    /// <summary>
    /// Builds any layer objects whose dimensions are fixed by construction, without allocating
    /// their weight tensors. Deferred-construction predictors override this shape-only hook;
    /// concrete reads and writes are materialized uniformly by the layer lifecycle below.
    /// </summary>
    protected virtual void EnsureParameterStructureReady()
    {
    }

    private bool TryGetDeclaredParameterCount(out long count, out bool materialized)
    {
        count = 0;
        materialized = true;
        bool foundLayer = false;
        foreach (var layer in ReflectInstanceLayers(this))
        {
            if (layer is not LayerBase<T> layerBase) continue;
            foundLayer = true;
            if (!layerBase.TryGetOwnDeclaredParameterCount(
                    out long layerCount, out bool layerMaterialized))
                return false;
            count = checked(count + layerCount);
            materialized &= layerMaterialized;
        }
        return foundLayer;
    }

    /// <summary>
    /// Every trainable weight tensor this predictor owns, in one stable order: the single source
    /// the count, the flat vector, the restore and the chunk stream all read.
    /// </summary>
    protected IEnumerable<Tensor<T>> EnumerateParameterTensors()
    {
        foreach (var slot in EnumerateParameterValueSlots())
        {
            if (slot.ScalarCount == 0) continue;
            yield return slot.Snapshot();
        }
    }

    /// <summary>
    /// Every logical trainable slot in the same reflected-layer order as the public parameter
    /// surfaces, including values held by an alternate fp16-resident backing tensor.
    /// </summary>
    private IEnumerable<LayerBase<T>.TrainableParameterValueSlot> EnumerateParameterValueSlots()
    {
        bool streamingEngaged = false;

        foreach (var layer in ReflectInstanceLayers(this))
        {
            if (layer is not LayerBase<T> lb) continue;

            // This is a VALUE boundary -- every caller below is about to read or write real
            // scalars -- and a component whose weights are still lazy reports ScalarCount 0 and is
            // then skipped, silently shrinking the surface this method describes. GetParameterChunks
            // materializes per layer and so has no such gap: on a cloned UNetNoisePredictor it
            // counted 954,084 scalars while this enumeration yielded 904,740, and Clone() handed the
            // larger stream to a SetParameters sized by the smaller one -- "Expected 904740
            // parameters, got 954084", the whole of failure class P1.
            //
            // Only the layers the DECLARATION reports as not yet materialized are prepared. That
            // set is exactly the one whose slots would come up short, it is computed from the
            // generated manifest without allocating a value, and it is the same set the chunk path
            // would have materialized anyway. Preparing every layer unconditionally instead also
            // fixes P1, but recurses through each sub-layer tree on every enumeration and lifts
            // peak memory enough to abort the run: the diffusion family died on a host crash after
            // 65 of 206 tests where the unmodified base completed all 206.
            if (lb.DeclaredSurfaceNeedsMaterialization())
            {
                // Engage streaming before the first materialization, exactly as GetParameterChunks
                // does and for the reason recorded there: materializing lazy weights routes through
                // TensorAllocator.RentPinned and accumulates the whole weight set in the pinned heap,
                // which OOMs a billion-parameter predictor. Streaming flags the layers so
                // AllocateLazyWeight routes to WeightRegistry.AllocateStreaming and the resident set
                // stays bounded. Deferred to here so a fully-resident predictor -- the common case --
                // never pays for the ParameterCount walk the threshold test needs.
                if (!streamingEngaged)
                {
                    EngageStreamingForParameterIo();
                    streamingEngaged = true;
                }

                // LayerBase<T> declares IParameterSurfaceLifecycle in its base list, so the type
                // test this replaces was always true (CodeQL: useless type test). The cast is still
                // needed because LayerBase implements the member EXPLICITLY, which keeps it off the
                // public surface.
                ((AiDotNet.Models.Parameters.IParameterSurfaceLifecycle)lb).PrepareParameterSurface(
                    AiDotNet.Models.Parameters.ParameterSurfaceIntent.Read);
            }

            // STATE slots, not trainable-only: this enumeration backs the flat vector and the chunk
            // stream, and both must carry everything a restore has to reproduce. ParameterCount
            // answers from the declaration, which counts persistent buffers, so enumerating only
            // the trainable ones made the two surfaces disagree on width -- and
            // SetParameters(GetParameters()) then failed on this predictor's own output. A
            // checkpoint that silently drops a BatchNorm's running statistics does not restore the
            // model it claims to either.
            //
            // The trainable-only view is still correct for gradients and copy-on-write, which are
            // about what TRAINS rather than what must be RESTORED, and those paths keep using it.
            foreach (var slot in lb.GetOwnParameterStateValueSlots())
            {
                if (slot.ScalarCount == 0) continue;
                yield return slot;
            }
        }
    }

    /// <summary>
    /// The chunk surface's slots: the same walk as <see cref="EnumerateParameterValueSlots"/> but
    /// covering every component <c>GetOwnParameterStateChunks</c> emits, so the chunk pair is
    /// symmetric where the flat pair is the narrower trainable-only optimizer view.
    /// </summary>
    private IEnumerable<LayerBase<T>.ParameterStateWriteTarget> EnumerateParameterStateValueSlots()
    {
        foreach (var layer in ReflectInstanceLayers(this))
        {
            if (layer is not LayerBase<T> lb) continue;
            foreach (var target in lb.GetOwnParameterStateWriteTargets())
            {
                if (target.ScalarCount == 0) continue;
                yield return target;
            }
        }
    }

    /// <inheritdoc />
    void AiDotNet.Models.Parameters.IParameterSurfaceLifecycle.PrepareParameterSurface(
        AiDotNet.Models.Parameters.ParameterSurfaceIntent intent)
        => PrepareParameterSurface(intent);

    /// <summary>
    /// Advances the reflected layer graph through the one shared parameter lifecycle. Shape-only
    /// queries never allocate; every concrete operation asks each generated layer manifest to
    /// materialize exactly its construction-declared slots. Predictor authors therefore do not
    /// need value-readiness overrides or dummy forwards.
    /// </summary>
    private void PrepareParameterSurface(
        AiDotNet.Models.Parameters.ParameterSurfaceIntent intent)
    {
        EnsureParameterStructureReady();
        if (intent == AiDotNet.Models.Parameters.ParameterSurfaceIntent.Describe) return;

        // Engage streaming BEFORE the walk below materializes anything (#2447). GetParameters and
        // SetParameters reach this first, and only engaged later (inside the slot enumeration), by
        // which point every layer had already been materialized onto the heap: SiT at paper scale held
        // its whole 6.3 GB fp64 weight set resident and then OOMed allocating the 6.3 GB flat vector
        // under the nightly's 11.2 GB heap cap. No-op below the threshold and after the first call.
        EngageStreamingForParameterIo();

        foreach (var layer in ReflectInstanceLayers(this))
        {
            if (layer is AiDotNet.Models.Parameters.IParameterSurfaceLifecycle lifecycle)
                lifecycle.PrepareParameterSurface(intent);
        }
    }

    /// <summary>
    /// Streams the predictor's trainable weight tensors per-tensor without
    /// materialising a flat aggregate, mirroring PyTorch's
    /// <c>nn.Module.parameters()</c> generator pattern. Default
    /// implementation walks <see cref="Layers"/> and yields each layer's
    /// own chunks; subclasses with non-Layer-based weight storage
    /// (registered tensors, embedded sub-models) override to surface
    /// those too. Foundation-scale predictors (DiT-XL/2 with HiddenDim
    /// 3072 and 48 layers) overflow <see cref="int.MaxValue"/> in the
    /// aggregate; callers walking these chunks accumulate length into a
    /// <see cref="long"/>.
    /// </summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
    {
        // Foundation-scale (#1715): the param-materialization path must engage weight streaming just
        // like the forward path (BeginWeightStreamingForward), otherwise materializing every layer's
        // lazy weights here routes through TensorAllocator.RentPinned and accumulates the full weight
        // set in the pinned heap → OOM for billion-parameter predictors (Flux2/SiT). Engaging streaming
        // flags the layers so AllocateLazyWeight routes to WeightRegistry.AllocateStreaming, which
        // pre-evicts competing weights to disk and keeps the resident set bounded. No-op below the
        // param-count/memory threshold, so tractable predictors stay fully resident.
        EngageStreamingForParameterIo();

        // The generated layer manifest can prove the complete parameter width before any values are
        // allocated. Stream each reflected layer's OWN manifest entries in the same reflection order
        // used by ParameterCount and GetParameters. This is deliberately lazy: MoveNext materializes
        // only the layer that owns the next chunk, so inspecting four chunks of an 865M-parameter
        // U-Net does not first allocate the other hundreds of tensors.
        //
        // Validate the completed stream against the declaration. A partial consumer may stop early by
        // design; a full consumer can never silently receive an incomplete or duplicated surface.
        EnsureParameterStructureReady();
        if (TryGetDeclaredParameterCount(out long declaredCount, out _))
        {
            long actualCount = 0;
            int layerIndex = 0;
            foreach (var layer in ReflectInstanceLayers(this))
            {
                if (layer is not LayerBase<T> layerBase) continue;
                foreach (var chunk in layerBase.GetOwnParameterStateChunks($"layers/{layerIndex:D8}"))
                {
                    var tensor = chunk.Tensor;
                    if (tensor is null || tensor.Length == 0) continue;
                    actualCount = checked(actualCount + tensor.Length);
                    if (actualCount > declaredCount)
                    {
                        throw new AiDotNet.Models.Parameters.ParameterContractViolationException(
                            "enumerate chunks", GetType().Name, declaredCount, actualCount);
                    }
                    yield return tensor;
                }
                layerIndex++;
            }

            if (actualCount != declaredCount)
            {
                throw new AiDotNet.Models.Parameters.ParameterContractViolationException(
                    "enumerate chunks", GetType().Name, declaredCount, actualCount);
            }
            yield break;
        }

        // Flat-free default: when reflection sees the FULL parameter set — every trainable weight
        // lives in a reflectable LayerBase field and is already resolved, so the reflected lengths
        // sum EXACTLY to ParameterCount — yield each weight tensor per-tensor, so a foundation-scale
        // predictor that didn't override this still avoids materialising the flat aggregate that
        // overflows Vector.Length's int contract / OOMs. When completeness can't be verified
        // (non-LayerBase weight storage, or lazy weights not yet resolved) fall back to the legacy
        // single flat chunk — correct (keeps ParameterCount == sum-of-chunk-lengths, the #1237
        // contract), though not flat-free; such a predictor SHOULD override to be flat-free.
        if (TryCollectReflectedParameterSlots(out var slots))
        {
            foreach (var slot in slots) yield return slot.Snapshot();
            yield break;
        }
        var p = GetParameters();
        if (p.Length == 0) yield break;
        yield return new Tensor<T>(new[] { p.Length }, p);
    }

    /// <summary>
    /// Collects the slots backing this predictor's CHUNK surface (skipping null / empty), summing
    /// their lengths, and reports whether that sum equals <see cref="ParameterCount"/> — i.e. whether
    /// reflection sees the FULL parameter set. Only then is the flat-free per-tensor chunk path (used
    /// by both <see cref="GetParameterChunks"/> and <see cref="SetParameterChunks"/>) safe; otherwise
    /// those fall back to the legacy flat path so a predictor with non-LayerBase weight storage (or
    /// unresolved lazy weights) round-trips correctly rather than dropping weights. Both callers use
    /// this same walk on the same instance, so Get and Set agree on order by construction.
    /// </summary>
    /// <remarks>
    /// The walk must be the STATE surface, not the trainable-only one. ParameterCount and the
    /// declared manifest both count buffers, so collecting trainable slots made the gate compare
    /// 88,860 against 95,116: it could never pass, every predictor silently collapsed to a single
    /// flat blob (the failure mode the ParameterCount remarks warn about), and the resulting stream
    /// was then too wide for the trainable-only SetParameters that consumed it.
    /// </remarks>
    private bool TryCollectReflectedParameterSlots(
        out List<LayerBase<T>.ParameterStateWriteTarget> slots)
    {
        slots = new List<LayerBase<T>.ParameterStateWriteTarget>();

        // Ready the parameter structure BEFORE walking it. The completeness gate below compares the
        // reflected total against ParameterCount, whose getter readies the structure as a side effect
        // -- so without this call the walk runs against a still-lazy graph while the comparand is
        // materialized, the totals cannot agree, and the caller silently drops to the flat path. On a
        // freshly cloned predictor that path then threw "Expected 88860 parameters, got 95116": the
        // copy's own weights had never been brought up. Readying first leaves the fallback for what it
        // was meant for -- genuinely non-LayerBase weight storage.
        PrepareParameterSurface(AiDotNet.Models.Parameters.ParameterSurfaceIntent.Read);

        long total = 0;
        foreach (var slot in EnumerateParameterStateValueSlots())
        {
            slots.Add(slot);
            total += slot.ScalarCount;
        }
        return total > 0 && total == ParameterCount;
    }

    /// <summary>
    /// Streaming counterpart to <see cref="SetParameters"/>: assigns the predictor's weights from
    /// per-tensor chunks in <see cref="GetParameterChunks"/> order without materializing a flat
    /// aggregate. Default buffers the chunks into one flat <see cref="Vector{T}"/> and delegates to
    /// <see cref="SetParameters"/> (back-compatible for tractable predictors); foundation-scale
    /// predictors override to consume one chunk per sub-block and stay flat-free.
    /// </summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        // Public weight-mutating entry point: validate external input deterministically (null
        // sequence / null element would otherwise surface as a NullReferenceException), and refuse
        // to touch a disposed predictor's layer graph.
        ThrowIfDisposed();
        if (chunks is null) throw new ArgumentNullException(nameof(chunks));

        // Foundation-scale (#1715): engage streaming before materializing weights — see GetParameterChunks.
        EngageStreamingForParameterIo();

        // Flat-free in-place copy, mirroring GetParameterChunks: when reflection sees the FULL
        // parameter set (same completeness gate → same order), consume one chunk per weight tensor and
        // copy it in place — no flat aggregate. The over/under-run + length guards make a scrambled or
        // mis-framed chunk stream fail loudly instead of silently corrupting weights.
        if (TryCollectReflectedParameterSlots(out var slots))
        {
            // A block streamed from a seekable payload already knows every chunk length. Check them all against
            // the destination first, then decode and copy one tensor at a time, so a restore never holds a decoded
            // copy of the whole predictor next to the weights it is filling.
            if (chunks is AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.StreamedChunks streamed)
            {
                var lengths = streamed.Lengths;
                if (lengths.Count != slots.Count)
                    throw new ArgumentException(
                        $"SetParameterChunks received {lengths.Count} chunks but the predictor has {slots.Count} parameter tensors.",
                        nameof(chunks));
                for (int chunkIndex = 0; chunkIndex < slots.Count; chunkIndex++)
                {
                    if (lengths[chunkIndex] != slots[chunkIndex].ScalarCount)
                        throw new ArgumentException(
                            $"SetParameterChunks chunk {chunkIndex} length {lengths[chunkIndex]} does not match " +
                            $"parameter length {slots[chunkIndex].ScalarCount}.",
                            nameof(chunks));
                }

                int next = 0;
                foreach (var src in streamed)
                    slots[next++].CopyFrom(src);
                InvalidateCompiledPlans();
                return;
            }

            using var e = chunks.GetEnumerator();
            // Validate the ENTIRE stream (count, null, per-tensor length) into a src/dst pair list
            // BEFORE mutating any weights, so a scrambled or mis-framed chunk stream fails atomically
            // instead of leaving the predictor holding a mix of old and new tensors. The list holds
            // only tensor REFERENCES (no flat aggregate / no per-tensor data copy), so this stays
            // flat-free — matching the buffer-then-single-SetParameters atomicity of the legacy branch
            // and VAEModelBase/DiffusionModelBase without reintroducing the flat-vector OOM.
            var pairs = new List<(Tensor<T> Src, LayerBase<T>.ParameterStateWriteTarget Dst)>(slots.Count);
            for (int chunkIndex = 0; chunkIndex < slots.Count; chunkIndex++)
            {
                var dst = slots[chunkIndex];
                if (!e.MoveNext())
                    throw new ArgumentException(
                        $"SetParameterChunks received fewer chunks than the predictor has parameter tensors " +
                        $"(missing chunk {chunkIndex} of {slots.Count}).",
                        nameof(chunks));
                var src = e.Current;
                if (src is null)
                    throw new ArgumentException(
                        $"Chunk sequence contains a null tensor at index {chunkIndex}.", nameof(chunks));
                if (src.Length != dst.ScalarCount)
                    throw new ArgumentException(
                        $"SetParameterChunks chunk {chunkIndex} length {src.Length} does not match " +
                        $"parameter length {dst.ScalarCount}.",
                        nameof(chunks));
                pairs.Add((src, dst));
            }
            if (e.MoveNext())
                throw new ArgumentException(
                    "SetParameterChunks received more chunks than the predictor has parameter tensors.",
                    nameof(chunks));
            // All chunks validated — now copy in place. No exception can surface past this point, so
            // the predictor is never left in a partially-written state.
            foreach (var (src, dst) in pairs)
                dst.CopyFrom(src); // in place — no rebinding, no flat aggregate
            InvalidateCompiledPlans();
            return;
        }

        // Legacy fallback (reflection incomplete): buffer the chunks into one flat vector and delegate.
        // Shared with DiffusionModelBase/VAEModelBase and the composite latent-diffusion models via
        // DiffusionParameterChunkHelper (single source of truth for the framing/validation rules).
        SetParameters(DiffusionParameterChunkHelper.BufferToFlatVector(chunks));
        // Weights changed — drop any plan captured against the old graph so the next compiled
        // forward re-traces (mirrors every other in-place weight-update path).
        InvalidateCompiledPlans();
    }

    /// <inheritdoc/>
    public virtual bool SupportsParameterInitialization => ParameterCount > 0;
    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;


    /// <inheritdoc />
    public abstract bool SupportsCFG { get; }

    /// <inheritdoc />
    public abstract bool SupportsCrossAttention { get; }

    /// <inheritdoc />
    public abstract int ContextDimension { get; }

    /// <inheritdoc />
    public ILossFunction<T> DefaultLossFunction => LossFunction;

    /// <summary>
    /// Initializes a new instance of the NoisePredictorBase class.
    /// </summary>
    /// <param name="lossFunction">Optional custom loss function. Defaults to MSE.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    protected NoisePredictorBase(ILossFunction<T>? lossFunction = null, int? seed = null)
    {
        // Noise predictors are model roots but do not derive from NeuralNetworkBase, which normally
        // establishes the per-layer seed sequence. Reset here before any derived constructor builds
        // layers so an explicit predictor seed cannot fall through to the process-shared RNG.
        // With no seed from anywhere, the predictor draws one and records it.
        int usedSeed = AiDotNet.Helpers.FitSeed.Choose(seed ?? LayerInitializationSeedScope.AmbientFallbackSeed);
        UsedSeed = usedSeed;
        LayerInitializationSeedScope.ResetForModelConstruction(usedSeed);
        LossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        RandomGenerator = RandomHelper.CreateSeededRandom(usedSeed);
        _compileHost = new AiDotNet.NeuralNetworks.CompiledModelHost<T>(
            shapeMode: AiDotNet.NeuralNetworks.SymbolicShapeMode.BatchDynamic,
            modelIdentity: GetType().FullName ?? GetType().Name);
    }

    #region Transparent Weight Streaming (Tensors #602 / issue #430)

    // 0 = not engaged, 1 = engaged. Int (not bool) so the engage transition can be claimed
    // atomically via Interlocked.CompareExchange — concurrent callers on the same instance
    // then can't both reconfigure the process-global WeightRegistry.
    // Scratch: this is a latch over PROCESS-GLOBAL state, so it cannot travel. Restored as 1 in a fresh process,
    // MaybeEngageWeightStreaming returns early on it and the global WeightRegistry is never configured: the flag
    // says streaming is engaged while nothing set it up, and the forward quietly runs without it.
    [Scratch]
    private int _streamingEngaged;

    // Serializes engagement on this instance, so a second caller waits for the first one's outcome instead of
    // reading a half-finished one: _streamingEngaged is published as 1 only after the registry is configured and
    // every layer is flagged for the streaming allocator. Scratch: a lock does not travel.
    [Scratch]
    private readonly object _streamingEngageGate = new();

    // The managed thread running an engagement on this instance, or 0. A call that re-enters from that thread
    // (an engagement reads the count, and a count with no declaration walks the parameter surface, which engages
    // for parameter IO) returns at once instead of recursing. Scratch: it describes this process's threads.
    [Scratch]
    private int _streamingEngagingThread;

    // 0 = no successful weight registration yet, 1 = resolved lazy weights have
    // been registered with the streaming pool at least once.
    // Scratch, for the same reason: restored as 1, RegisterResolvedWeights returns early and the streaming pool
    // never receives weights it has no record of.
    [Scratch]
    private int _streamingWeightsRegistered;

    // The session-owner set (WeightStreamingSessions.Version) that last refused this predictor a session, or -1,
    // read under the same gate as the refusal. Scratch: it describes this process's other predictors.
    [Scratch]
    private long _streamingSessionDeniedAtVersion = -1;

    // Refusals by that same owner set that skipped the collection since the last one that ran. Bounded by
    // MaxRefusalsWithoutCollection: an unchanged owner set is not proof that its owners are still reachable.
    [Scratch]
    private int _streamingRefusalsWithoutCollection;

    /// <summary>
    /// How many engagements refused by an unchanged owner set skip the blocking collection before one runs again.
    /// An owner that was alive at the last collection can be dropped later without Dispose; it leaves the owner
    /// set as it was, so an unbounded skip would keep this predictor resident for the life of the process.
    /// </summary>
    internal const int MaxRefusalsWithoutCollection = 4;

    // 1 once every weight of this predictor is mapped into the parameter file, so the free-space check before
    // a parameter walk has nothing left to ask for. Scratch: a mapping does not travel.
    [Scratch]
    private int _parameterFileFullyMapped;

    // Parameter walks admitted on this instance, counted before each one reads _streamingEngaged. A rollback of a
    // fresh engagement compares it with the count its own walk took: a walk admitted since may already be
    // allocating through the streaming allocator, so the engagement is kept. Scratch: it counts this process's calls.
    [Scratch]
    private long _parameterWalkAdmissions;

    /// <summary>
    /// Parameter-count threshold above which <see cref="MaybeEngageWeightStreaming"/>
    /// engages disk-backed weight streaming for the denoising forward loop. 500 M
    /// is the same memory-pressure inflection point <c>NeuralNetworkBase</c> uses.
    /// </summary>
    private const long DefaultStreamingThresholdParams = 500_000_000L;

    /// <summary>
    /// Test/diagnostic override for <see cref="DefaultStreamingThresholdParams"/> so
    /// controlled-scale tests can exercise the streaming path without a
    /// foundation-scale model. <c>null</c> ⇒ use the default. Process-global.
    /// </summary>
    internal static long? StreamingThresholdOverride { get; set; }

    // G4 (#1624) activation checkpointing. Opt-in, OFF by default — same default as PyTorch's
    // torch.utils.checkpoint, which never engages automatically and must be requested per module.
    private bool _activationCheckpointing;

    /// <summary>
    /// Whether this predictor recomputes block activations during backward instead of storing them
    /// (activation checkpointing — the standard transformer memory/compute trade). <b>Opt-in: OFF by
    /// default</b>, matching PyTorch's <c>torch.utils.checkpoint</c>, which is never enabled
    /// automatically — set this to <c>true</c> to trade ~one extra forward of recompute for ~sqrt(N)
    /// retained activations. Implemented via the package's tape-integrated
    /// <see cref="AiDotNet.Tensors.Engines.Autodiff.GradientCheckpointing{T}"/> primitive, which
    /// recomputes each segment in backward with a correct VJP seed (AiDotNet.Tensors#361/#643), so it
    /// is mathematically gradient-equivalent to the non-checkpointed forward for both the input and the
    /// weight gradients (verified by <c>PackageCheckpoint_GradientsMatchEager_ForInputAndParameters</c>).
    /// </summary>
    public bool ActivationCheckpointingEnabled
    {
        get => _activationCheckpointing;
        set => _activationCheckpointing = value;
    }

    /// <summary>
    /// Runs a sequence of residual-stream blocks under activation checkpointing when
    /// <see cref="ActivationCheckpointingEnabled"/> is set, otherwise eagerly. Each entry of
    /// <paramref name="blocks"/> is a block's forward as a pure function of the residual-stream tensor
    /// (conditioning captured by the closure); the blocks read their LIVE trainable weights, so the
    /// package primitive's recompute backward attributes gradients to those weights via the active tape.
    /// Mathematically identical to running the blocks sequentially — it only changes when each segment's
    /// activations are materialized (recomputed in backward instead of retained), which is the memory win.
    /// </summary>
    /// <param name="blocks">Per-block forward functions, applied in order.</param>
    /// <param name="input">The residual-stream tensor entering the first block.</param>
    protected Tensor<T> CheckpointBlocks(System.Func<Tensor<T>, Tensor<T>>[] blocks, Tensor<T> input)
    {
        if (!ActivationCheckpointingEnabled || blocks.Length == 0)
        {
            var x = input;
            foreach (var b in blocks) x = b(x);
            return x;
        }

        // sqrt(N) segment size — the classic memory/compute optimum (Chen et al. 2016, "Training Deep
        // Nets with Sublinear Memory Cost"): the backward recomputes ONE segment at a time, so the peak
        // activation memory is O(sqrt(N)) (sqrt(N) retained segment boundaries + one segment's worth of
        // recomputed activations), for ~one extra forward of compute. This bounds the PEAK — the binding
        // constraint that OOMs the 16 GiB runner in #1624. (A single segment would recompute the whole
        // stack into one tape, spiking peak back to a full forward, so it is NOT the right trade here.)
        // Multi-segment correctness requires AiDotNet.Tensors >= 0.101.5 (the per-segment input is
        // detached in the recompute so a later segment can't re-enter and double-count an earlier one —
        // ooples/AiDotNet.Tensors#645). Verified gradient-equivalent (input + weights) by the diffusion
        // and Tensors multi-segment checkpoint tests.
        int segmentSize = System.Math.Max(1, (int)System.Math.Sqrt(blocks.Length));
        return AiDotNet.Tensors.Engines.Autodiff.GradientCheckpointing<T>.Checkpoint(blocks, input, segmentSize);
    }

    /// <summary>
    /// Test/diagnostic override for the streaming pool's resident-byte cap so a
    /// Test/diagnostic override for the streaming pool's resident-byte cap so a
    /// small model can be forced to page (the auto-cap is sized for foundation
    /// models). <c>null</c> ⇒ use <see cref="ComputeResidentCapBytes"/>.
    /// </summary>
    internal static long? StreamingResidentCapOverride { get; set; }

    /// <summary>
    /// Engages transparent weight streaming for this predictor when it is large
    /// enough to pressure host RAM. Idempotent — runs at most once per instance.
    /// <para>
    /// When engaged it configures the process-wide <see cref="WeightRegistry"/> for
    /// transparent auto-eviction and flags every owned layer to allocate its lazy
    /// weights through the disk-backed streaming pool. Combined with
    /// <see cref="RegisterResolvedStreamingWeights"/> (called after the first
    /// forward resolves weights), the multi-step denoising loop then keeps only a
    /// bounded resident set: each weight auto-rehydrates on access and the
    /// symmetric owner-drop evicts cold ones.
    /// </para>
    /// <para>
    /// <b>Safety guard.</b> The registry is process-global and
    /// <see cref="WeightRegistry.Configure"/> throws on a pool that already has
    /// live handles. So this only engages when the registry is empty — if another
    /// model currently owns a streaming session, this predictor runs resident
    /// rather than clobbering it. The common single-model inference path sees an
    /// empty registry.
    /// </para>
    /// </summary>
    protected void MaybeEngageWeightStreaming() => TryEngageWeightStreaming();

    /// <summary>
    /// <see cref="MaybeEngageWeightStreaming"/>, reporting whether THIS call engaged streaming (as opposed to an
    /// earlier call, or not at all), so a caller whose follow-up check fails can roll a fresh engagement back.
    /// </summary>
    private bool TryEngageWeightStreaming()
    {
        if (System.Threading.Volatile.Read(ref _streamingEngaged) != 0) return false;

        int thread = Environment.CurrentManagedThreadId;
        if (System.Threading.Volatile.Read(ref _streamingEngagingThread) == thread) return false;

        // Concurrent callers wait here for the engagement in progress and then see its outcome: engaged (the
        // check below returns), or not engaged after a refusal or a failure (they try again themselves).
        lock (_streamingEngageGate)
        {
            if (System.Threading.Volatile.Read(ref _streamingEngaged) != 0) return false;
            System.Threading.Volatile.Write(ref _streamingEngagingThread, thread);
            try
            {
                return EngageWeightStreamingUnderGate();
            }
            finally
            {
                System.Threading.Volatile.Write(ref _streamingEngagingThread, 0);
            }
        }
    }

    /// <summary>
    /// The parameter count the engagement threshold is tested against, without recursing into the engagement.
    /// </summary>
    /// <remarks>
    /// The layers' declared count is used when every layer has one: it allocates nothing. When one is unknown, the
    /// <see cref="ParameterCount"/> getter (or a derived predictor's override) is used as it was before parameter IO
    /// engaged streaming (#2447): its fallback walks the parameter surface, which materializes the layers resident,
    /// and the engagement for parameter IO that walk triggers returns at once on this thread
    /// (<c>_streamingEngagingThread</c>) instead of reading the count again, which recursed until the stack
    /// overflowed. Streaming is still decided on the real count, so a predictor whose layers have not yet declared
    /// their counts streams when it is large, as it did before.
    /// </remarks>
    private long ParameterCountForStreamingDecision()
    {
        EnsureParameterStructureReady();
        return TryGetDeclaredParameterCount(out long declared, out _) ? declared : ParameterCount;
    }

    private bool EngageWeightStreamingUnderGate()
    {
        long threshold = StreamingThresholdOverride ?? DefaultStreamingThresholdParams;
        long parameterCount = ParameterCountForStreamingDecision();
        if (parameterCount <= threshold) return false;

        // Memory-aware engagement (S1): even above the parameter-count floor, only
        // stream when the resident weight set would NOT fit comfortably in available
        // host RAM. Streaming a model whose weights already fit can't reduce a
        // footprint that's within budget — it only pays the per-access rehydrate /
        // disk-IO overhead, which for a fits-in-RAM model turns a seconds-long
        // forward into a multi-hour disk-thrash (measured: a 2.3 GB FLUX-class
        // predictor ran ~1,670× slower and OOM'd under streaming vs resident).
        // This mirrors PyTorch's policy: weights stay resident unless the user
        // explicitly opts into device-map / CPU offload. The check is skipped when
        // StreamingThresholdOverride is set, so controlled-scale tests can still
        // force the streaming path on a small model on purpose.
        if (StreamingThresholdOverride is null)
        {
            long available = GetAvailableMemoryBytesOrZero();
            if (available > 0)
            {
                long weightBytes = checked(parameterCount * (long)System.Runtime.CompilerServices.Unsafe.SizeOf<T>());
                // Half of available RAM leaves headroom for activations, the optimizer
                // state during training, and other live allocations on the host.
                if (weightBytes <= available / 2) return false;
            }
        }

        // Don't reconfigure (or clobber) a registry another model is using. A model that was dropped
        // without Dispose (a test that failed mid round-trip, a caller that let a predictor go) still
        // owns its entries until they are pruned: counting those kept every later foundation-scale
        // predictor in the process from streaming at all, so it materialized fully resident and
        // OOMed -- MMDiT-X's round-trip after FLUX's in the nightly (#2447).
        //
        // "In use" is decided by who holds a streaming session, not by what the registry has registered
        // at this instant. Parameter IO unregisters each weight as soon as it is mapped, so a predictor
        // half-way through GetParameters shows no registered entry between two of its weights; judged by
        // the entry count alone, a second predictor engaging on another thread reset the registry and
        // disposed the pool the first was reading from. A predictor that engaged owns the session until
        // it is disposed or collected, and the claim, the release of the previous parameter file and the
        // reconfiguration are one step under the session gate.
        var offloadOptions = new GpuOffloadOptions
        {
            StreamingPoolMaxResidentBytes = StreamingResidentCapOverride ?? ComputeResidentCapBytes(),
            TransparentAutoEviction = true,
            // #1715/#1719: the store must be lossless full-precision — this is unconditional, which is
            // why there is no store-dtype parameter (a misleading one that was always ignored has been
            // removed). The parameter-IO path (GetParameters round-trip / Clone) MUTATES rehydrated
            // weights and reads them back, so a bf16 store would round-trip lossily and its eviction
            // write-back (native-only) would skip, losing the mutation. Streaming also engages once and
            // returns early on subsequent calls (and an already-occupied registry cannot be safely
            // reconfigured — see the RegisteredEntryCount guard above), so a bf16 engagement from an
            // earlier forward could never be upgraded when a later Clone / GetParameters needs full
            // precision — parameter IO would be silently lossy depending on call order. Every noise
            // predictor supports parameter round-trips, so full precision is the correct order-independent
            // behavior; resident memory is still bounded by the resident cap.
            StreamingStoreDtype = AiDotNet.Tensors.LinearAlgebra.StreamingStoreDtype.FullPrecision,
            // #2447: parameter IO maps each weight writably into one parameter file instead of round-
            // tripping it through the pool. The pool's backing file is append-only -- every dirty
            // eviction appends and no slice is ever reused -- and the owner write-back marks every
            // materialized weight dirty whether or not it changed, so each parameter walk appended the
            // whole model again: a FLUX GetParameterChunks/SetParameterChunks round-trip wrote ~5.9x its
            // 48 GB weight set and filled the CI runner's disk (and then the runner itself). A writable
            // mapping is updated in place, so the model occupies the disk once however often it is read
            // or written; LayerBase releases the duplicate pool entry as soon as a weight is mapped.
            // Inference keeps the read-only path (the mapping is only taken outside inference mode).
            EnableZeroCopyMmapResidency = true,
        };
        // A refusal by the owner set that refused last time skips the blocking collection, but only a bounded
        // number of times: an owner alive at the last collection may have been dropped since without leaving the
        // set, and the set's version cannot tell.
        bool collectUnreachableOwners = _streamingSessionDeniedAtVersion < 0
            || _streamingSessionDeniedAtVersion != WeightStreamingSessions.Version
            || _streamingRefusalsWithoutCollection >= MaxRefusalsWithoutCollection;
        bool began = WeightStreamingSessions.TryBegin(
            this,
            collectUnreachableOwners,
            claim: () =>
            {
                // Entries of an owner that was collected are pruned first; a LIVE owner's are never touched.
                // What is left belongs to a model outside this session list (a network that configured the
                // registry itself), and it keeps the registry. Concurrent callers on this instance are
                // serialized by _streamingEngageGate, so no claim on _streamingEngaged is needed here.
                WeightRegistry.PruneDeadEntries();
                if (WeightRegistry.GetStreamingReport().RegisteredEntryCount != 0) return false;

                // The registry is configured as part of the claim, so a registry that cannot be configured
                // declines the claim and this predictor runs resident. Configure refuses while the registry
                // holds something live: GPU offload allocations of another model, or streaming reservations
                // of a forward in flight. Neither may be reset away -- Reset frees offload allocations and
                // disposes their allocator, and the registry cannot tell an orphaned reservation from one in
                // use -- so nothing is reset here; ReleaseIdleParameterFile resets only a registry holding
                // none of them.
                try
                {
                    ReleaseIdleParameterFile();
                    WeightRegistry.Configure(offloadOptions);
                    return true;
                }
                catch (InvalidOperationException ex)
                {
                    System.Diagnostics.Trace.TraceWarning(
                        "NoisePredictorBase.MaybeEngageWeightStreaming: the streaming registry holds live " +
                        "allocations it cannot be reconfigured over (" + ex.GetType().Name + "); this predictor " +
                        "runs resident.");
                    return false;
                }
            },
            // Configured by the claim above.
            configure: () => { },
            out long refusedAtVersion);
        if (!began)
        {
            // Another predictor holds the session: run resident, as the safety guard above describes. Remember
            // which owner set refused -- read by TryBegin under the gate that refused, not afterwards, when a
            // hand-off could already have replaced it -- and how often it has refused without a collection.
            if (!collectUnreachableOwners && refusedAtVersion == _streamingSessionDeniedAtVersion)
            {
                _streamingRefusalsWithoutCollection++;
            }
            else
            {
                _streamingRefusalsWithoutCollection = 0;
            }

            _streamingSessionDeniedAtVersion = refusedAtVersion;
            return false;
        }

        _streamingSessionDeniedAtVersion = -1;
        _streamingRefusalsWithoutCollection = 0;

        List<(LayerBase<T> Layer, bool Previous)>? flagged = null;
        try
        {
            // Walk owned layer fields recursively (including those inside the DiT block list)
            // and flag each for the streaming allocator. Iterated LAZILY: each layer is flagged
            // as the walk yields it, BEFORE the walk descends into that layer — the layer's own
            // lazy weight allocation (triggered while descending) reads UseStreamingAllocator, so
            // the flag must be set first. Do NOT materialize this into a list and flag afterwards.
            // Each layer's previous flag is recorded as it is set, so a walk that fails part-way can put back
            // what it changed without walking again.
            foreach (var layer in ReflectInstanceLayers(this))
            {
                if (layer is not LayerBase<T> lb) continue;
                (flagged ??= new List<(LayerBase<T> Layer, bool Previous)>()).Add((lb, lb.UseStreamingAllocator));
                lb.UseStreamingAllocator = true;
            }
        }
        catch
        {
            // Not engaged: the layers flagged so far would otherwise allocate into a registry whose session this
            // predictor gives back, so their flags are restored before the session is.
            if (flagged is not null)
            {
                foreach (var (layer, previous) in flagged) layer.UseStreamingAllocator = previous;
            }

            WeightStreamingSessions.End(this);
            throw;
        }

        // Ready only now: the registry is configured and every layer allocates through it.
        System.Threading.Volatile.Write(ref _streamingEngaged, 1);
        return true;
    }

    /// <summary>
    /// Undoes an engagement this call made when the parameter walk it was for is refused before it started
    /// (<see cref="EnsureParameterFileCapacity"/>), so the session does not stay with a predictor that holds
    /// nothing in it: another predictor that fits can stream, and this one engages again once space is freed.
    /// </summary>
    /// <remarks>
    /// An engagement that has been used is kept: a weight with a streaming lifetime, a pool handle or a mapping
    /// lives in the session's registry, and giving the session up would let the next predictor reset it.
    /// </remarks>
    /// <param name="admission">The <c>_parameterWalkAdmissions</c> value the refused walk took.</param>
    private void RollBackUnusedStreamingEngagement(long admission)
    {
        lock (_streamingEngageGate)
        {
            if (System.Threading.Volatile.Read(ref _streamingEngaged) == 0) return;

            foreach (var layer in ReflectInstanceLayers(this))
            {
                if (layer is not LayerBase<T> lb) continue;
                foreach (var tensor in lb.GetTrainableParametersWithoutMaterialization())
                {
                    if (tensor is null) continue;
                    if (tensor.Lifetime == WeightLifetime.Streaming || tensor.StreamingPoolHandle >= 0
                        || tensor.IsWritableMmapAliased)
                        return;
                }
            }

            // A walk admitted on the engaged fast path does not take this gate. Each walk counts its admission
            // before it reads _streamingEngaged, and the engagement is withdrawn here before the count is read
            // (both full fences), so a concurrent walk either sees it withdrawn and engages again under this gate
            // once the rollback is done, or is counted here; a counted walk may already allocate through the
            // streaming allocator, so the session stays with this predictor.
            System.Threading.Interlocked.Exchange(ref _streamingEngaged, 0);
            if (System.Threading.Interlocked.Read(ref _parameterWalkAdmissions) != admission)
            {
                System.Threading.Volatile.Write(ref _streamingEngaged, 1);
                return;
            }

            foreach (var layer in ReflectInstanceLayers(this))
            {
                if (layer is LayerBase<T> lb) lb.UseStreamingAllocator = false;
            }

            System.Threading.Volatile.Write(ref _parameterFileFullyMapped, 0);
            WeightStreamingSessions.End(this);
        }
    }

    // One process-exit hook for the whole process, however many predictors engage streaming.
    private static int _parameterFileExitHookInstalled;

    /// <summary>
    /// Returns the registry's parameter file (the writable mappings parameter IO places weights in,
    /// see <see cref="MaybeEngageWeightStreaming"/>) to the disk before a new streaming session starts,
    /// and makes sure the process deletes it on exit.
    /// </summary>
    /// <remarks>
    /// <para>The file is bump-allocated and only <see cref="WeightRegistry.Reset"/> releases it --
    /// <see cref="WeightRegistry.Configure"/> keeps it. Without this, every foundation-scale predictor a
    /// process engages appends its whole weight set to the same file: the nightly's
    /// NewConditionerContractTests alone engage SiT (6 GB), FLUX (48 GB) and MMDiT-X (15 GB) in one
    /// process, which is nearly all of the runner's 76 GB /tmp. A process that ends without a Reset also
    /// left the file behind for the next test process.</para>
    /// <para>Only an idle registry is reset. The caller holds the session gate and has established that
    /// no other predictor owns a streaming session (<see cref="WeightStreamingSessions"/>) and that no
    /// streaming entry is registered; on top of that there must be no outstanding reservation from a
    /// forward in flight and no GPU offload allocator, whose live allocations Reset would free. The
    /// session check is the one that matters: a predictor in the middle of a parameter walk has no
    /// registered entry between two of its weights, so the entry count alone cannot tell an idle
    /// registry from one in use.</para>
    /// </remarks>
    private static void ReleaseIdleParameterFile()
    {
        if (System.Threading.Interlocked.Exchange(ref _parameterFileExitHookInstalled, 1) == 0)
        {
            AppDomain.CurrentDomain.ProcessExit += (_, _) =>
            {
                try { WeightRegistry.Reset(); }
                catch (Exception ex)
                {
                    System.Diagnostics.Trace.TraceWarning(
                        "NoisePredictorBase: could not release the streaming parameter file at exit: " + ex.Message);
                }
            };
        }

        if (WeightRegistry.OffloadAllocator is not null) return;
        var pool = WeightRegistry.CurrentStreamingPool;
        if (pool is not null && (pool.RegisteredEntryCount > 0 || pool.ReservedBytes > 0)) return;
        WeightRegistry.Reset();
    }

    /// <summary>
    /// Engages streaming for a parameter walk (GetParameters, SetParameters, the chunk streams, Clone) and
    /// checks that the disk can hold what the walk is about to map.
    /// </summary>
    private void EngageStreamingForParameterIo()
    {
        // Counted before the engagement is read; see RollBackUnusedStreamingEngagement.
        long admission = System.Threading.Interlocked.Increment(ref _parameterWalkAdmissions);
        bool engagedNow = TryEngageWeightStreaming();
        try
        {
            EnsureParameterFileCapacity();
        }
        catch (System.IO.IOException) when (engagedNow)
        {
            // Nothing has been mapped yet: the session this call took is given back rather than held by a
            // predictor whose walk was refused.
            RollBackUnusedStreamingEngagement(admission);
            throw;
        }
    }

    /// <summary>
    /// Test override for the free bytes of the volume holding <see cref="ParameterFileDirectory"/>.
    /// <c>null</c> reads the volume. Process-global.
    /// </summary>
    internal static System.Func<string, long>? AvailableDiskBytesOverride { get; set; }

    /// <summary>
    /// The directory the registry's parameter file is created in. AiDotNet.Tensors creates it in the temp
    /// directory whatever <see cref="GpuOffloadOptions.StreamingBackingStorePath"/> says (that option moves only
    /// the pool's backing file), so the temp directory's volume is the one to probe.
    /// </summary>
    internal static string ParameterFileDirectory => System.IO.Path.GetTempPath();

    /// <summary>
    /// Refuses a parameter walk the disk cannot hold, before anything is mapped (#2447).
    /// </summary>
    /// <remarks>
    /// <para>Parameter IO on a streamed predictor copies each weight into a sparse, memory-mapped parameter
    /// file and writes it through the mapping. A filesystem that runs out of blocks under such a write does
    /// not fail the write: on Linux the process receives SIGBUS, which no managed code can catch, so a full
    /// temp volume killed the host with no test-level message instead of raising the
    /// "No space left on device" the pool's file writes used to raise. Until AiDotNet.Tensors reserves the
    /// blocks itself (MemoryMappedWeightStore.Allocate/Grow), the bytes still to be mapped are compared with
    /// the volume's free space here and the shortfall is an <see cref="System.IO.IOException"/>.</para>
    /// <para>This is a check, not a reservation: another process can take the space between it and the
    /// writes. It turns the predictable case (a model larger than the free disk) into an exception.</para>
    /// </remarks>
    private void EnsureParameterFileCapacity()
    {
        if (System.Threading.Volatile.Read(ref _streamingEngaged) == 0) return;
        if (System.Threading.Volatile.Read(ref _parameterFileFullyMapped) != 0) return;

        // What the walk will put on the disk. A layer whose own weights are not materialized yet allocates them
        // through the streaming allocator (it was flagged when streaming engaged), and the walk then maps every
        // one. Of a materialized layer's weights it maps those with a streaming lifetime that are not mapped yet.
        // Not counted:
        //  - a weight that was allocated resident (before streaming engaged, or by a layer that does not allocate
        //    lazily): it is never mapped;
        //  - a weight already mapped writably: the walk reuses its slice.
        // A weight a forward registered with the pool IS counted. Materializing it maps it writably into the
        // parameter file as a new slice -- the pool's entry is not that slice -- whenever the registry is not in
        // inference mode, and AiDotNet never declares that mode (WeightRegistry.SetStreamingExecutionTraining),
        // so every materialization of a pool-held weight here takes that route.
        long pendingElements = 0;
        HashSet<Tensor<T>>? counted = null;
        foreach (var layer in ReflectInstanceLayers(this))
        {
            if (layer is not LayerBase<T> lb) continue;
            if (lb.TryGetOwnDeclaredParameterCount(out long declared, out bool materialized) && !materialized)
            {
                pendingElements = checked(pendingElements + declared);
                continue;
            }

            foreach (var tensor in lb.GetTrainableParametersWithoutMaterialization())
            {
                if (tensor is null || tensor.Length == 0) continue;
                if (tensor.IsWritableMmapAliased || tensor.Lifetime != WeightLifetime.Streaming) continue;

                // A container and its child can both list the same tensor.
                counted ??= new HashSet<Tensor<T>>(TensorReferenceComparer.Instance);
                if (counted.Add(tensor)) pendingElements = checked(pendingElements + tensor.Length);
            }
        }

        long elementBytes = System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
        long remainingBytes = checked(pendingElements * elementBytes);
        if (remainingBytes <= 0)
        {
            // Nothing left to ask the volume for until a forward registers more weights with the pool, which
            // clears this again (RegisterResolvedStreamingWeights).
            System.Threading.Volatile.Write(ref _parameterFileFullyMapped, 1);
            return;
        }

        string directory = ParameterFileDirectory;
        long freeBytes = AvailableDiskBytesOverride is { } probe ? probe(directory) : AvailableDiskBytes(directory);
        if (freeBytes >= 0 && freeBytes < remainingBytes)
        {
            throw new System.IO.IOException(
                $"Not enough free space on '{directory}' for the streamed parameter file of {GetType().Name}: " +
                $"{remainingBytes:N0} bytes are still to be mapped and {freeBytes:N0} bytes are free. Free space on " +
                "that volume or point the temp directory (TMPDIR on Linux and macOS, TMP on Windows) at a larger one.");
        }
    }

    /// <summary>Compares weight tensors by identity: two distinct tensors may hold equal values.</summary>
    private sealed class TensorReferenceComparer : IEqualityComparer<Tensor<T>>
    {
        internal static readonly TensorReferenceComparer Instance = new();

        public bool Equals(Tensor<T>? x, Tensor<T>? y) => ReferenceEquals(x, y);

        public int GetHashCode(Tensor<T> obj) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(obj);
    }

    /// <summary>Free bytes of the volume holding <paramref name="directory"/>, or -1 when it cannot be read.</summary>
    private static long AvailableDiskBytes(string directory)
    {
        try
        {
            string fullPath = System.IO.Path.GetFullPath(directory);
            // DriveInfo takes a mount point or any path under one on Unix, and needs the root on Windows.
            string volume = System.IO.Path.DirectorySeparatorChar == '\\'
                ? System.IO.Path.GetPathRoot(fullPath) ?? fullPath
                : fullPath;
            return new System.IO.DriveInfo(volume).AvailableFreeSpace;
        }
        catch (Exception ex) when (ex is System.IO.IOException or UnauthorizedAccessException or ArgumentException)
        {
            // An unreadable volume is not evidence of a full one; the walk proceeds as it did before this check.
            System.Diagnostics.Trace.TraceWarning(
                "NoisePredictorBase: could not read the free space of the streaming parameter file's volume: " +
                ex.GetType().Name);
            return -1;
        }
    }

    /// <summary>
    /// Gives a guidance-distilled network the scale it embeds, until the result is disposed. Null, for a network without such an
    /// input: guidance then combines two predictions.
    /// </summary>
    internal virtual IDisposable? BeginGuidance(double scale) => null;

    /// <summary>Receives every prediction. Tests use it to see that a comparison had something to compare.</summary>
    [Scratch]
    internal Action<Tensor<T>>? PredictionObserver;

    /// <summary>The layers whose weights are this predictor's parameters.</summary>
    internal IEnumerable<ILayer<T>> ParameterLayers()
    {
        _ = ParameterCount; // builds the layers of a predictor that has not run yet
        return ReflectInstanceLayers(this);
    }

    /// <summary>
    /// Starts a predictor forward that may need transparent weight streaming.
    /// The returned scope registers resolved lazy weights on successful completion
    /// and releases any in-flight streaming reservations if the first forward fails.
    /// </summary>
    protected WeightStreamingForwardScope BeginWeightStreamingForward()
    {
        MaybeEngageWeightStreaming();
        // A forward materializes pool-held weights by the same writable route a parameter walk does (the registry
        // is never put in inference mode), so it is checked the same way: a volume that cannot hold the mappings
        // is an IOException here rather than a fault inside a write through a mapping. After the first check
        // finds every weight mapped this returns at once until a forward registers more.
        EnsureParameterFileCapacity();
        return new WeightStreamingForwardScope(this);
    }

    /// <summary>
    /// Registers this predictor's now-resolved weights with the streaming pool,
    /// dropping their resident in-memory copies to disk-backed storage. No-op
    /// unless <see cref="MaybeEngageWeightStreaming"/> engaged. Called after the
    /// first forward resolves the lazy weights, so from the second forward on the
    /// transparent auto-rehydrate + owner-drop keep the resident set bounded.
    /// </summary>
    protected void RegisterResolvedStreamingWeights()
    {
        if (System.Threading.Volatile.Read(ref _streamingEngaged) == 0) return;

        // The first forward runs every layer (a diffusion predictor exercises its whole graph
        // each denoising step), so it resolves and registers all lazy weights. Skip the full
        // graph re-walk on forwards 2..N — that per-forward walk was the dominant streaming
        // cost on foundation models (#1646). Worst case a weight that only resolves on a later
        // forward stays resident rather than streamed: identical output, slightly more RAM,
        // never wrong.
        if (System.Threading.Volatile.Read(ref _streamingWeightsRegistered) == 1) return;

        bool registeredAny = false;
        foreach (var layer in ReflectInstanceLayers(this))
        {
            if (layer is not LayerBase<T> lb) continue;
            foreach (var tensor in lb.GetTrainableParameters())
            {
                // Skip placeholders (lazy weights not yet resolved) and tensors
                // already registered (idempotent across forwards).
                if (tensor is null || tensor.Length == 0 || tensor.StreamingPoolHandle >= 0) continue;
                // Already mapped by a parameter walk (#2447): the mapping is the weight's only copy and is
                // resident by construction; registering would copy it back into the pool and drop it.
                if (tensor.IsWritableMmapAliased) continue;
                tensor.Lifetime = WeightLifetime.Streaming;
                WeightRegistry.RegisterWeight(tensor);
                registeredAny = true;
            }
        }

        // Weights the pool now holds are mapped by the next parameter walk, which must check the disk for them.
        if (registeredAny) System.Threading.Volatile.Write(ref _parameterFileFullyMapped, 0);
        System.Threading.Volatile.Write(ref _streamingWeightsRegistered, 1);
    }

    private void ReleaseStreamingWeights(bool includeRegistered)
    {
        if (System.Threading.Volatile.Read(ref _streamingEngaged) == 0) return;

        foreach (var layer in ReflectInstanceLayers(this))
        {
            // GetTrainableParameters would allocate any lazy weight that never resolved: on the failure
            // path after an out-of-memory forward that second allocation threw over the original error.
            // The unmaterialized view still sees tensors a half-initialized layer already created.
            if (layer is not LayerBase<T> lb) continue;
            foreach (var tensor in lb.GetTrainableParametersWithoutMaterialization())
            {
                if (tensor is null || tensor.Lifetime != WeightLifetime.Streaming) continue;
                if (!includeRegistered && tensor.StreamingPoolHandle >= 0) continue;

                try
                {
                    WeightRegistry.UnregisterWeight(tensor);
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Trace.TraceWarning(
                        $"NoisePredictorBase: failed to release streaming weight " +
                        $"from {layer.GetType().Name}: {ex.GetType().Name}: {ex.Message}");
                }
            }
        }

        if (includeRegistered)
        {
            System.Threading.Volatile.Write(ref _streamingWeightsRegistered, 0);
        }
    }

    /// <summary>
    /// Per-forward streaming guard used by concrete predictors. Call
    /// <see cref="Complete"/> with the final output immediately before returning.
    /// </summary>
    protected sealed class WeightStreamingForwardScope : IDisposable
    {
        private readonly NoisePredictorBase<T> _owner;
        private bool _completed;

        internal WeightStreamingForwardScope(NoisePredictorBase<T> owner)
        {
            _owner = owner;
        }

        public Tensor<T> Complete(Tensor<T> result)
        {
            _owner.RegisterResolvedStreamingWeights();
            _completed = true;
            _owner.PredictionObserver?.Invoke(result);
            return result;
        }

        public void Dispose()
        {
            if (!_completed)
            {
                var firstForwardDidNotRegister =
                    System.Threading.Volatile.Read(ref _owner._streamingWeightsRegistered) == 0;
                _owner.ReleaseStreamingWeights(includeRegistered: firstForwardDidNotRegister);
            }
        }
    }

    /// <summary>
    /// Resident-byte cap for the streaming pool: half the host's available managed
    /// memory, clamped to [512 MiB, 8 GiB]. Big enough for several layers' working
    /// set (so a single op never needs more than the cap), small enough to leave
    /// headroom for activations and runtime on a 16 GB host.
    /// </summary>
    private static long ComputeResidentCapBytes()
    {
        long cap;
#if NET5_0_OR_GREATER
        long avail = 0;
        try { avail = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes; } catch { /* fall through */ }
        cap = avail > 0 ? avail / 2 : 4L * 1024 * 1024 * 1024;
#else
        // GCMemoryInfo isn't available on net471; use a conservative fixed cap.
        cap = 4L * 1024 * 1024 * 1024;
#endif
        const long min = 512L * 1024 * 1024;
        const long max = 8L * 1024 * 1024 * 1024;
        if (cap < min) cap = min;
        if (cap > max) cap = max;
        return cap;
    }

    /// <summary>
    /// Best-effort available host memory in bytes, used by the memory-aware
    /// streaming-engagement heuristic (<see cref="MaybeEngageWeightStreaming"/>).
    /// Returns 0 when it can't be determined (net471, or the GC info API throws),
    /// in which case the caller falls through to its parameter-count decision.
    /// </summary>
    private static long GetAvailableMemoryBytesOrZero()
    {
#if NET5_0_OR_GREATER
        try { return GC.GetGCMemoryInfo().TotalAvailableMemoryBytes; }
        catch { return 0; }
#else
        return 0;
#endif
    }

    #endregion

    #region Lazy Layer Factories

    // Large diffusion noise predictors (DiT-XL: 28 layers × 1152 hidden × 4× MLP ratio)
    // allocate ~4 GB of weight tensors at construction time when layers eagerly call
    // TensorAllocator.Rent from their ctors. That crushes CI and masks real test
    // failures behind OOM. These helpers wire every layer with
    // InitializationStrategies<T>.Lazy so weight tensors stay at size 0 until the
    // first Forward() pass actually needs them — construction becomes O(1) and
    // allocation scales with the actual tests that exercise the model.

    /// <summary>
    /// Creates a <see cref="DenseLayer{T}"/> with lazy weight allocation —
    /// weight/bias tensors stay zero-sized until the first Forward() call.
    /// Resolves shape eagerly (without consuming RNG) so <c>ParameterCount</c>,
    /// <c>GetParameters</c>, and <c>SetParameters</c> work before the first forward pass.
    /// </summary>
    protected static DenseLayer<T> LazyDense(
        int inputSize,
        int outputSize,
        IActivationFunction<T>? activation = null)
    {
        var layer = new DenseLayer<T>(outputSize, activation, InitializationStrategies<T>.Lazy);
        layer.ResolveShapesOnly(new[] { inputSize });
        return layer;
    }

    /// <summary>
    /// Creates a <see cref="DenseLayer{T}"/> with a vector activation and lazy weight
    /// allocation. Distinct name from <see cref="LazyDense(int, int, IActivationFunction{T}?)"/>
    /// because the two ctor overloads otherwise collide on overload resolution for
    /// activations that implement both scalar and vector interfaces.
    /// </summary>
    protected static DenseLayer<T> LazyDenseVec(
        int inputSize,
        int outputSize,
        IVectorActivationFunction<T> vectorActivation)
    {
        var layer = new DenseLayer<T>(outputSize, vectorActivation, InitializationStrategies<T>.Lazy);
        layer.ResolveShapesOnly(new[] { inputSize });
        return layer;
    }

    /// <summary>
    /// Creates a lazily-allocated <see cref="DenseLayer{T}"/> whose weights and biases zero-fill on
    /// first resolve (the <see cref="InitializationStrategies{T}.Zero"/> strategy is non-lazy, so the
    /// deferred <c>EnsureInitialized</c> applies it). This is the memory-safe form of adaLN-zero
    /// (Peebles &amp; Xie 2022): it keeps the layer deferred — no weight tensor is allocated at
    /// construction — instead of eagerly resolving a foundation-scale layer just to write zeros into
    /// it (which OOMs the host on Flag-DiT / Lumina-scale stacks). The first forward zero-fills exactly
    /// as eager zero-init would, so the block still begins as the identity.
    /// </summary>
    protected static DenseLayer<T> LazyDenseZero(int inputSize, int outputSize)
    {
        var layer = new DenseLayer<T>(outputSize, (IActivationFunction<T>?)null, InitializationStrategies<T>.Zero);
        layer.ResolveShapesOnly(new[] { inputSize });
        return layer;
    }

    /// <summary>
    /// Creates a <see cref="LayerNormalizationLayer{T}"/> pre-resolved against
    /// <paramref name="featureSize"/> so its gamma/beta tensors are fully allocated
    /// at construction time. Use when callers iterate <c>ParameterCount</c>,
    /// <c>GetParameters</c>, <c>SetParameters</c>, or <c>Clone</c> before the first
    /// forward — a stock lazy LayerNorm would report zero parameters until forward,
    /// leading to wrong parameter vectors during initialization, serialization,
    /// or cloning.
    /// </summary>
    protected static LayerNormalizationLayer<T> EagerLayerNorm(int featureSize)
    {
        if (featureSize <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(featureSize),
                $"EagerLayerNorm requires a positive feature size; got {featureSize}.");
        }
        var ln = new LayerNormalizationLayer<T>();
        // Resolve from a [1, featureSize] shape — LayerNorm reads input.Shape[^1]
        // as featureSize, allocates gamma + beta, and registers them. The dummy
        // tensor allocated by ResolveFromShape is discarded; only the shape is used.
        ln.ResolveFromShape(new[] { 1, featureSize });
        return ln;
    }

    /// <summary>
    /// Creates a layer normalization whose architecture-known width is visible to the parameter
    /// manifest without allocating gamma or beta until a concrete value operation or forward pass.
    /// </summary>
    protected static LayerNormalizationLayer<T> LazyLayerNorm(int featureSize)
    {
        if (featureSize <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(featureSize),
                $"LazyLayerNorm requires a positive feature size; got {featureSize}.");
        }

        var layer = new LayerNormalizationLayer<T>();
        layer.ResolveArchitectureFeatureSizeOnly(featureSize);
        return layer;
    }

    /// <summary>
    /// Creates a <see cref="ConvolutionalLayer{T}"/> with lazy weight allocation.
    /// </summary>
    protected static ConvolutionalLayer<T> LazyConv2D(
        int inputDepth,
        int inputHeight,
        int inputWidth,
        int outputDepth,
        int kernelSize,
        int stride = 1,
        int padding = 0,
        IActivationFunction<T>? activation = null)
        => ConvolutionalLayer<T>.WithInputDepth(
            inputDepth, outputDepth, kernelSize, stride, padding, activation,
            InitializationStrategies<T>.Lazy);

    /// <summary>
    /// Creates a <see cref="MultiHeadAttentionLayer{T}"/> with lazy Q/K/V/O weight
    /// allocation. DiT transformer stacks contain ~112 of these per tower at
    /// default sizes (16 heads × 4 projections × 28 blocks + 4 projections × 28
    /// cross-attention blocks) — each holding a [hidden, hidden] weight tensor.
    /// Lazy init defers the full ~1 GB of attention weights to first Forward().
    /// </summary>
    protected static MultiHeadAttentionLayer<T> LazyMHA(
        int sequenceLength,
        int embeddingDimension,
        int headCount,
        IActivationFunction<T>? activation = null)
    {
        if (sequenceLength <= 0) throw new ArgumentOutOfRangeException(nameof(sequenceLength), "sequenceLength must be positive.");
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension), "embeddingDimension must be positive.");
        if (headCount <= 0) throw new ArgumentOutOfRangeException(nameof(headCount), "headCount must be positive.");
        if (embeddingDimension % headCount != 0)
        {
            throw new ArgumentException(
                $"embeddingDimension ({embeddingDimension}) must be evenly divisible by " +
                $"headCount ({headCount}); got remainder {embeddingDimension % headCount}. " +
                "Integer division would silently produce a narrower attention layer than requested.",
                nameof(embeddingDimension));
        }

        return new MultiHeadAttentionLayer<T>(headCount, embeddingDimension / headCount,
            activation, InitializationStrategies<T>.Lazy);
    }

    /// <summary>
    /// Creates a <see cref="SelfAttentionLayer{T}"/> with lazy Q/K/V weight
    /// allocation. DiT and UViT predictors construct one of these per transformer
    /// block — 28 per DiT-XL tower, each carrying 3 × [hidden, hidden] weight
    /// tensors (~32 MB per block at hidden=1152 = ~900 MB per tower). Lazy init
    /// defers the full attention-weight budget to first Forward().
    /// </summary>
    protected static SelfAttentionLayer<T> LazySelfAttention(
        int sequenceLength,
        int embeddingDimension,
        int headCount = 8,
        IActivationFunction<T>? activation = null)
        => new SelfAttentionLayer<T>(
            sequenceLength, embeddingDimension, headCount,
            activation, InitializationStrategies<T>.Lazy);

    #endregion

    #region INoisePredictor<T> Implementation

    /// <inheritdoc />
    public abstract Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep, Tensor<T>? conditioning = null);

    /// <summary>
    /// Batched noise prediction (industry-standard: HuggingFace diffusers / DDPM
    /// reference sample one timestep per batch element and condition per-element).
    /// Default implementation calls the scalar <see cref="PredictNoise"/> per element
    /// and stacks results — subclasses should override for a fused batched forward
    /// to keep the training loop on-device.
    /// </summary>
    /// <param name="noisyBatch">Noisy samples, shape <c>[B, ...]</c>.</param>
    /// <param name="timesteps">Per-batch-element timesteps, shape <c>[B]</c>.</param>
    /// <param name="conditioning">Optional conditioning (e.g. class embedding, text).</param>
    /// <returns>Predicted noise, shape matches <paramref name="noisyBatch"/>.</returns>
    public virtual Tensor<T> PredictNoiseBatched(Tensor<T> noisyBatch, int[] timesteps, Tensor<T>? conditioning = null)
    {
        int batchSize = noisyBatch.Shape[0];
        if (timesteps.Length != batchSize)
            throw new System.ArgumentException(
                $"timesteps length {timesteps.Length} does not match batch size {batchSize}.",
                nameof(timesteps));

        // Slice each element out of the batch, call the scalar predictor, stack results.
        // Slow default; subclasses that expose a fused batched forward should override
        // this to keep the whole thing on-device.
        int perElement = noisyBatch.Length / batchSize;
        var elemShape = new int[noisyBatch.Rank - 1];
        for (int i = 1; i < noisyBatch.Rank; i++) elemShape[i - 1] = noisyBatch.Shape[i];
        var resultShape = new int[noisyBatch.Rank];
        System.Array.Copy(noisyBatch._shape, resultShape, noisyBatch.Rank);
        var result = new Tensor<T>(resultShape);
        var nbSpan = noisyBatch.AsSpan();
        var resSpan = result.AsWritableSpan();
        // Detect batch-aligned conditioning: if its leading dim matches batchSize
        // (typical for classifier-free-guidance where each sample carries its own
        // text/class embedding), slice per element. If the leading dim doesn't
        // match batchSize, treat conditioning as shared (broadcast the same
        // tensor to every scalar call). Bind conditioning to a local so the
        // nullable analysis sees the null-guarded value across the slicing block.
        var condLocal = conditioning;
        int condPerElement = 0;
        int[]? condElemShape = null;
        if (condLocal is not null && condLocal.Rank > 0 && condLocal.Shape[0] == batchSize)
        {
            condPerElement = condLocal.Length / batchSize;
            condElemShape = new int[condLocal.Rank - 1];
            for (int i = 1; i < condLocal.Rank; i++) condElemShape[i - 1] = condLocal.Shape[i];
        }

        for (int b = 0; b < batchSize; b++)
        {
            var elem = new Tensor<T>(elemShape);
            var elemSpan = elem.AsWritableSpan();
            for (int j = 0; j < perElement; j++)
                elemSpan[j] = nbSpan[b * perElement + j];

            Tensor<T>? elementConditioning = condLocal;
            if (condLocal is not null && condElemShape is not null)
            {
                var condElem = new Tensor<T>(condElemShape);
                var condElemSpan = condElem.AsWritableSpan();
                var condFullSpan = condLocal.AsSpan();
                for (int j = 0; j < condPerElement; j++)
                    condElemSpan[j] = condFullSpan[b * condPerElement + j];
                elementConditioning = condElem;
            }

            var pred = PredictNoise(elem, timesteps[b], elementConditioning);
            var predSpan = pred.AsSpan();
            for (int j = 0; j < perElement; j++)
                resSpan[b * perElement + j] = predSpan[j];
        }
        return result;
    }

    /// <summary>
    /// Async overload of <see cref="PredictNoise(Tensor{T}, int, Tensor{T})"/>.
    /// Routes the forward through <see cref="CompiledModelHost{T}.PredictAsync"/>
    /// so the underlying compiled plan's <c>ExecuteAsync</c> path is taken,
    /// allowing per-step noise predictions in a denoising loop to overlap
    /// host-side scheduler work with the backend's tail kernels.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Concrete noise predictors are encouraged to override this to expose
    /// their own compile-host-aware async path. The base implementation
    /// falls back to running the sync <see cref="PredictNoise"/> on the
    /// threadpool — which is no worse than the prior all-sync surface — so
    /// that callers in async pipelines never have to add a Task.Run wrapper
    /// at the call site even before each predictor migrates.
    /// </para>
    /// </remarks>
    public virtual System.Threading.Tasks.ValueTask<Tensor<T>> PredictNoiseAsync(
        Tensor<T> noisySample,
        int timestep,
        Tensor<T>? conditioning = null,
        System.Threading.CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();
        // Route through the compile host's async path. The compile cache
        // is keyed on (shape, structureVersion); after the first call at
        // each shape, replays go through plan.ExecuteAsync, which on CPU
        // completes synchronously on the same thread (zero overhead vs
        // sync) and on GPU returns a ValueTask that polls the stream
        // completion event without blocking a threadpool worker.
        //
        // We close over (timestep, conditioning) for the eager-fallback
        // capture so the trace-time lambda matches what PredictNoise would
        // do for the same args; the host's shape key is just `noisySample`.
        return PredictCompiledAsync(
            noisySample,
            sample => PredictNoise(sample, timestep, conditioning),
            cancellationToken);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The base class cannot recover an integer timestep from a sinusoidal time
    /// embedding: <see cref="GetTimestepEmbedding"/> emits <c>sin(t * freq)</c> /
    /// <c>cos(t * freq)</c> values, so reading the first slot would just return a
    /// frequency-modulated sample — not the original timestep — and downstream
    /// <see cref="PredictNoise"/> would denoise against the wrong schedule. Concrete
    /// predictors that consume the embedding directly (e.g., DiT-style time-MLP
    /// conditioning) must override this; predictors that work in integer-timestep
    /// space should call <see cref="PredictNoise(Tensor{T}, int, Tensor{T})"/> with
    /// an explicit timestep instead of routing through this method.
    /// </remarks>
    public virtual Tensor<T> PredictNoiseWithEmbedding(Tensor<T> noisySample, Tensor<T> timeEmbedding, Tensor<T>? conditioning = null)
    {
        throw new NotSupportedException(
            $"{GetType().Name}: PredictNoiseWithEmbedding has no meaningful base " +
            "implementation. The sinusoidal time embedding produced by GetTimestepEmbedding " +
            "encodes the timestep as sin/cos features; the original integer timestep cannot " +
            "be recovered from a single embedding slot. Override this method on the concrete " +
            "predictor to consume the embedding directly (DiT-style time-MLP), or call " +
            "PredictNoise(Tensor<T>, int, Tensor<T>?) with an explicit integer timestep.");
    }

    /// <summary>
    /// Cache for timestep embeddings to avoid recomputing sinusoidal embeddings
    /// for the same timestep during the denoising loop.
    /// </summary>
    /// <summary>
    /// The width of the sinusoidal timestep embedding <see cref="GetTimestepEmbedding(int)"/> emits: the input width of
    /// the predictor's time MLP. It is <see cref="TimeEmbeddingDim"/> unless the predictor projects a narrower sinusoid
    /// up to it, as the latent-diffusion U-Net does (diffusers' <c>Timesteps(block_out_channels[0])</c> feeding
    /// <c>TimestepEmbedding(block_out_channels[0], 4 * block_out_channels[0])</c>).
    /// </summary>
    internal virtual int TimestepSinusoidDim => TimeEmbeddingDim;

    /// <summary>
    /// Whether the timestep embedding holds the cosines before the sines (diffusers' <c>flip_sin_to_cos</c>). Default: false.
    /// </summary>
    internal virtual bool TimestepCosineFirst => false;

    /// <summary>
    /// What is subtracted from the number of frequencies when they are spaced (diffusers' <c>downscale_freq_shift</c>):
    /// frequency i is exp(-ln(10000) i / (half - shift)). Default: 1, so that the last frequency is 1 / 10000.
    /// </summary>
    internal virtual double TimestepFrequencyShift => 1;

    [Scratch]
    private readonly Dictionary<int, Tensor<T>> _timestepEmbeddingCache = new();

    /// <summary>The continuous timestep of the prediction in progress (<see cref="PredictNoiseAtContinuousTimestep"/>).</summary>
    [Scratch]
    private double? _continuousTimestep;

    /// <summary>
    /// Maps an integer scheduler timestep to the continuous value the denoiser was trained on (EDM's c_noise =
    /// ln(sigma) / 4), set by the diffusion model from a scheduler whose model timesteps are not integers; null for
    /// integer timesteps.
    /// </summary>
    [Scratch]
    private Func<int, double>? _continuousTimestepMap;

    /// <summary>
    /// Installs (or, with null, removes) the integer-to-continuous timestep map every <see cref="GetTimestepEmbedding(int)"/>
    /// reads, so each predictor path that embeds its timestep through the base embeds the continuous value.
    /// </summary>
    internal void SetContinuousTimestepMap(Func<int, double>? map)
    {
        if (map is null && _continuousTimestepMap is null) return;
        _continuousTimestepMap = map;
        _timestepEmbeddingCache.Clear();
    }

    /// <summary>
    /// Predicts the noise at a continuous (real-valued) timestep, such as EDM's preconditioned noise level
    /// c_noise = ln(sigma) / 4 (Karras et al. 2022), which an integer timestep cannot carry.
    /// </summary>
    /// <param name="noisySample">The noisy sample.</param>
    /// <param name="timestep">The continuous timestep the denoiser embeds.</param>
    /// <param name="conditioning">Optional conditioning.</param>
    /// <returns>The prediction.</returns>
    /// <remarks>
    /// Runs the predictor's integer path with every <see cref="GetTimestepEmbedding(int)"/> call answering the
    /// sinusoidal embedding of <paramref name="timestep"/>, so every predictor that embeds its timestep through the
    /// base supports it. The integer the path receives is the nearest non-negative one.
    /// </remarks>
    public virtual Tensor<T> PredictNoiseAtContinuousTimestep(Tensor<T> noisySample, double timestep, Tensor<T>? conditioning = null)
    {
        if (double.IsNaN(timestep) || double.IsInfinity(timestep))
            throw new ArgumentOutOfRangeException(nameof(timestep), timestep, "The timestep must be finite.");
        var previous = _continuousTimestep;
        _continuousTimestep = timestep;
        try
        {
            return PredictNoise(noisySample, Math.Max(0, (int)Math.Round(timestep)), conditioning);
        }
        finally
        {
            _continuousTimestep = previous;
        }
    }

    /// <summary>
    /// The sinusoidal embedding of a continuous timestep, [1, <see cref="TimestepSinusoidDim"/>]: sin(t f_i) and
    /// cos(t f_i) with f_i = exp(-i ln(10000) / (half - 1)), the integer embedding's formula at a real t. A network whose
    /// published form puts the cosines first or spaces the frequencies differently uses that form.
    /// </summary>
    /// <param name="timestep">The continuous timestep.</param>
    /// <returns>The embedding.</returns>
    public virtual Tensor<T> GetTimestepEmbedding(double timestep)
    {
        ThrowIfDisposed();
        return SinusoidalTimestepEmbedding(timestep);
    }

    /// <inheritdoc />
    public virtual Tensor<T> GetTimestepEmbedding(int timestep)
    {
        ThrowIfDisposed();
        if (_continuousTimestep is double continuous)
            return SinusoidalTimestepEmbedding(continuous);
        if (_timestepEmbeddingCache.TryGetValue(timestep, out var cached))
            return cached;
        return _timestepEmbeddingCache[timestep] = SinusoidalTimestepEmbedding(ModelTimestep(timestep));
    }

    /// <summary>
    /// The value the denoiser embeds for integer scheduler timestep <paramref name="timestep"/>: the installed
    /// continuous map's value (EDM's c_noise = ln(sigma) / 4), or the timestep itself when no map is installed.
    /// </summary>
    /// <param name="timestep">The integer scheduler timestep.</param>
    /// <returns>The model timestep <see cref="GetTimestepEmbedding(int)"/> embeds.</returns>
    /// <remarks>
    /// The <see cref="GetTimestepEmbedding(Tensor{T})"/> overload embeds its values as given, so a caller that builds
    /// a timestep tensor from integer timesteps writes these values into it: the two overloads then embed the same
    /// coordinate, and the tensor stays a live input (a compiled plan replays each batch's own values).
    /// </remarks>
    internal double ModelTimestep(int timestep) =>
        _continuousTimestepMap is { } map ? map(timestep) : timestep;

    private Tensor<T> SinusoidalTimestepEmbedding(double timestep)
    {
        // Sinusoidal timestep embedding emitted as rank-2 [1, TimestepSinusoidDim].
        // DiffusionResBlock requires rank >= 2 to validate the timeEmbed contract
        // before its lazy time-MLP bakes the input feature dim from the last axis.
        // An odd width carries one trailing zero (diffusers' get_timestep_embedding pads the same way), so the scalar
        // and tensor overloads both emit exactly TimestepSinusoidDim features.
        int width = TimestepSinusoidDim;
        var halfDim = width / 2;
        var embedding = new Tensor<T>(new[] { 1, width });
        var embSpan = embedding.AsWritableSpan();

        var logScale = TimestepLogScale(halfDim);
        bool cosineFirst = TimestepCosineFirst;

        var values = new double[width];
        for (int i = 0; i < halfDim; i++)
        {
            var freq = Math.Exp(-i * logScale);
            var angle = timestep * freq;

            values[cosineFirst ? i + halfDim : i] = Math.Sin(angle);
            values[cosineFirst ? i : i + halfDim] = Math.Cos(angle);
        }

        ConversionsHelper.FromDoubles<T>(values, embSpan);
        return embedding;
    }

    /// <summary>
    /// The sinusoidal timestep embedding of a <c>[B]</c> tensor of timesteps, <c>[B, TimestepSinusoidDim]</c>, built
    /// from engine ops.
    /// </summary>
    /// <remarks>
    /// The values are model timesteps: row b equals <see cref="GetTimestepEmbedding(double)"/> of value b, and
    /// a tensor of <see cref="ModelTimestep"/> values gives row b equal to <see cref="GetTimestepEmbedding(int)"/> of
    /// integer timestep b (with no continuous map installed the two are the same integers). Because the timesteps
    /// arrive as a tensor rather than an int, a compiled training plan can take them as an input and replay with each
    /// batch's own timesteps; the int overload bakes the traced timestep into the plan.
    /// </remarks>
    public virtual Tensor<T> GetTimestepEmbedding(Tensor<T> timesteps)
    {
        ThrowIfDisposed();
        int batch = timesteps.Length;
        int width = TimestepSinusoidDim;
        int halfDim = width / 2;
        if (halfDim == 0)
            return new Tensor<T>(new[] { batch, width });
        var angles = Engine.TensorMultiply(
            Engine.Reshape(timesteps, new[] { batch, 1 }), TimestepFrequencies(halfDim));      // [B, half]
        var sines = Engine.TensorSin(angles);
        var cosines = Engine.TensorCos(angles);
        var (first, second) = TimestepCosineFirst ? (cosines, sines) : (sines, cosines);
        var parts = width % 2 == 0
            ? new[] { first, second }
            : new[] { first, second, new Tensor<T>(new[] { batch, 1 }) };
        return Engine.TensorConcatenate(parts, 1);
    }

    // ln(10000) / (half - shift), the log spacing of the sinusoid frequencies; a single frequency (half == 1) is 1, so
    // the spacing is unused and zero rather than a division by zero.
    private double TimestepLogScale(int halfDim) =>
        halfDim > 1 ? Math.Log(10000.0) / (halfDim - TimestepFrequencyShift) : 0.0;

    [Scratch]
    private Tensor<T>? _timestepFrequencies;

    // exp(-i * ln(10000) / (half - shift)) for i < half, as [1, half]; the frequencies of GetTimestepEmbedding(int).
    private Tensor<T> TimestepFrequencies(int halfDim)
    {
        if (_timestepFrequencies is { } cached && cached.Length == halfDim)
            return cached;
        var logScale = TimestepLogScale(halfDim);
        var frequencies = new double[halfDim];
        for (int i = 0; i < halfDim; i++)
            frequencies[i] = Math.Exp(-i * logScale);
        var data = Vector<T>.Wrap(ConversionsHelper.FromDoubles<T>(frequencies));
        return _timestepFrequencies = new Tensor<T>(new[] { 1, halfDim }, data);
    }

    /// <summary>
    /// Whether <see cref="PredictNoiseWithEmbedding"/> accepts a <c>[B, TimeEmbeddingDim]</c> embedding, one row
    /// per batch element, and returns what <see cref="PredictNoise(Tensor{T}, int, Tensor{T})"/> returns for each
    /// element at its own timestep. The fused diffusion training step needs it.
    /// </summary>
    public virtual bool SupportsBatchedTimeEmbedding => false;
    #endregion

    #region IModel<Tensor<T>, Tensor<T>, ModelMetadata<T>> Implementation

    /// <inheritdoc />
    public virtual void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        ThrowIfDisposed();
        // Unknown until this step reports it: the last step's loss, or zero, would pass for this one's.
        _lastTrainingLoss = NumOps.FromDouble(double.NaN);
        var gradients = ComputeGradients(input, expectedOutput, LossFunction);
        SetParameters(AiDotNet.Optimizers.JoinedParameterStep<T>.Run(GetOrCreateTrainingOptimizer(), GetParameters(), gradients));
    }

    private AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>? _trainingOptimizer;

    // Adam at a fixed 1e-4, as DDPM (Ho et al. 2020) trains its predictor.
    private AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateTrainingOptimizer()
        => _trainingOptimizer ??= new AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            null,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 1e-4,
                UseAdaptiveBetas = false,
                UseAdaptiveLearningRate = false,
                UseAMSGrad = false,
            });

    bool IOwnTrainingSetup<T>.DeclaresTrainingOptimizer => false;

    // Predict needs a timestep, so a predictor on its own cannot be scored.
    bool IOwnTrainingSetup<T>.HasValidationScore => false;

    IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> IOwnTrainingSetup<T>.ResolveTrainingOptimizer()
        => GetOrCreateTrainingOptimizer();

    private T _lastTrainingLoss = MathHelper.GetNumericOperations<T>().Zero;

    T IOwnTrainingSetup<T>.GetLastLoss() => _lastTrainingLoss;

    /// <summary>
    /// Reports the loss of the current training step, which training history, early stopping and learning-rate schedules read.
    /// </summary>
    /// <param name="loss">The value of the objective the gradients were taken of, averaged over the batch.</param>
    /// <remarks>
    /// Call it from <see cref="ComputeGradients"/> when that takes its gradients some other way than with
    /// <see cref="ComputeGradientsWithTape"/>, which reports its loss itself. The loss of a step that reports none is NaN.
    /// <para><b>For Beginners:</b> The loss says how far off the model still is. Reporting it lets the library show you
    /// whether training is working.</para>
    /// </remarks>
    protected void ReportTrainingLoss(T loss) => _lastTrainingLoss = loss;

    void IOwnTrainingSetup<T>.EndTrainingEpoch(T epochLoss) => _trainingOptimizer?.OnEpochEnd();

    /// <inheritdoc />
    /// <remarks>
    /// Noise predictors are timestep-conditional: the model's output for the same input
    /// at <c>t = 0</c> is different from the output at <c>t = 999</c>. Picking an
    /// arbitrary default (the previous behavior of <c>t = 500</c>) returns the wrong
    /// function for any scheduler whose noise schedule isn't centered on that timestep.
    /// Callers must use <see cref="PredictNoise"/> directly with an explicit timestep
    /// (and conditioning context, if applicable) instead.
    /// </remarks>
    public virtual Tensor<T> Predict(Tensor<T> input)
    {
        throw new NotSupportedException(
            $"{GetType().Name}: noise predictors are timestep-conditional and have no " +
            "meaningful single-tensor Predict(input) default. Call PredictNoise(input, " +
            "timestep, context?) directly with an explicit timestep, or run inference " +
            "through the parent diffusion model's sampling loop which orchestrates the " +
            "full timestep schedule.");
    }

    /// <inheritdoc />
    public virtual ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = GetType().Name,
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount,
            Description = $"Noise predictor with {ParameterCount} parameters, {InputChannels} input channels, {BaseChannels} base channels."
        };
    }

    #endregion

    #region IParameterizable<T, Tensor<T>, Tensor<T>> Implementation

    /// <inheritdoc />
    /// <remarks>Concatenates <see cref="EnumerateParameterTensors"/> in order. A bare
    /// <see cref="ParameterCount"/> can use construction-declared shapes without allocating;
    /// this explicit value read materializes lazy tensors and emits those concrete values.</remarks>
    public virtual Vector<T> GetParameters()
    {
        PrepareParameterSurface(AiDotNet.Models.Parameters.ParameterSurfaceIntent.Read);

        long total = 0;
        var slots = EnumerateParameterValueSlots().ToList();
        foreach (var slot in slots)
        {
            total += slot.ScalarCount;
        }

        var result = new Vector<T>(ParameterCountHelper.ToFlatVectorSize(total));
        int offset = 0;
        foreach (var slot in slots)
        {
            for (int i = 0; i < slot.ScalarCount; i++)
            {
                result[offset++] = slot.ReadScalar(i);
            }
        }

        return result;
    }

    /// <inheritdoc />
    /// <remarks>The exact inverse of <see cref="GetParameters"/>: same walk, same order, each
    /// tensor taking back the slice it contributed.</remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        PrepareParameterSurface(AiDotNet.Models.Parameters.ParameterSurfaceIntent.Restore);

        long expected = 0;
        var slots = EnumerateParameterValueSlots().ToList();
        foreach (var slot in slots)
        {
            expected += slot.ScalarCount;
        }

        // Hold the VALUE surface to the generated declaration, exactly as GetParameterChunks holds
        // the chunk stream to it. The declaration is the single source of truth for how wide this
        // predictor is, and it can prove that width before a single value is allocated.
        //
        // Without this check the failure was silent and arrived far away: a value enumeration that
        // came up short simply reported a smaller `expected`, and the caller learned about it as an
        // opaque "Expected 904740 parameters, got 954084" from whatever happened to hand it a
        // full-width vector. Comparing against the declaration names the real fault -- this
        // predictor's value surface is incomplete -- at the point where it is incomplete.
        if (TryGetDeclaredParameterCount(out long declaredCount, out _) && expected != declaredCount)
        {
            throw new AiDotNet.Models.Parameters.ParameterContractViolationException(
                "restore values", GetType().Name, declaredCount, expected);
        }

        if (parameters.Length != expected)
        {
            throw new ArgumentException(
                $"Expected {expected} parameters, got {parameters.Length}.", nameof(parameters));
        }

        int offset = 0;
        foreach (var slot in slots)
        {
            for (int i = 0; i < slot.ScalarCount; i++)
            {
                slot.WriteScalar(i, parameters[offset++]);
            }
        }

        // The inference gate's value memo is keyed by the input and the structure version, not the weights:
        // drop it so the next accelerated prediction reflects the restored parameters.
        _inferenceGate.Clear();
    }

    /// <summary>
    /// COW clone lever (#1624): shares each trainable weight tensor's STORAGE with <paramref name="source"/>
    /// via the global <see cref="AiDotNet.Helpers.CopyOnWriteCloneHelper"/> (O(1)-until-write), instead of
    /// the flat <c>GetParameters()</c> → <c>SetParameters()</c> round-trip that materializes the entire
    /// predictor a second time — the source of large-predictor (DiT/UNet, hundreds of millions of params)
    /// <c>Clone()</c> OOMs. Returns <c>false</c> (leaving this predictor untouched) if the trainable-layer
    /// structure doesn't line up 1:1, so the caller falls back to the eager flat copy.
    /// </summary>
    protected bool TryShareParametersFrom(NoisePredictorBase<T> source)
        => TryShareParametersFrom(source, out _);

    private bool TryShareParametersFrom(NoisePredictorBase<T> source, out string mismatch)
    {
        bool shared = AiDotNet.Helpers.CopyOnWriteCloneHelper.TryShareTrainableParameters<T>(
            source, this, out AiDotNet.Helpers.CopyOnWriteShareStatus status, out mismatch);
        if (status == AiDotNet.Helpers.CopyOnWriteShareStatus.AliasedLayerGraph)
            throw new InvalidOperationException(
                $"Clone configuration for {GetType().Name} retained source-owned layers: {mismatch}.");
        return shared || status == AiDotNet.Helpers.CopyOnWriteShareStatus.BothGraphsEmpty;
    }

    /// <inheritdoc />
    public virtual IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters)
    {
        var clone = (NoisePredictorBase<T>)Clone();
        clone.SetParameters(parameters);
        return clone;
    }

    #endregion

    #region IModelSerializer Implementation

    /// <inheritdoc />
    /// <remarks>
    /// A predictor whose payload cannot fit in one byte array (more than ~2 GB) throws
    /// <see cref="NotSupportedException"/>; save it with <see cref="SaveModel"/> or
    /// <see cref="Serialize(Stream)"/>, which stream the same bytes.
    /// </remarks>
    public virtual byte[] Serialize()
    {
        ThrowIfDisposed();
        ModelPersistenceGuard.EnforceBeforeSerialize();
        return AiDotNet.Helpers.StreamingModelPersistence.ToByteArray(this, WriteSerializedPayload);
    }

    /// <inheritdoc />
    public virtual void Serialize(Stream destination)
    {
        ThrowIfDisposed();
        AiDotNet.Helpers.StreamingModelPersistence.RequireWritable(destination, nameof(destination));
        ModelPersistenceGuard.EnforceBeforeSerialize();
        WriteSerializedPayload(destination);
    }

    /// <inheritdoc />
    public virtual void Deserialize(byte[] data)
    {
        ThrowIfDisposed();
        if (data is null) throw new ArgumentNullException(nameof(data));
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        using var stream = new MemoryStream(data, writable: false);
        ReadSerializedPayload(stream);
    }

    /// <inheritdoc />
    public virtual void Deserialize(Stream source)
    {
        ThrowIfDisposed();
        AiDotNet.Helpers.StreamingModelPersistence.RequireReadableSeekable(source, nameof(source));
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        ReadSerializedPayload(source);
    }

    private void WriteSerializedPayload(Stream destination)
    {
        SaveState(destination);
        AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, destination);
    }

    private void ReadSerializedPayload(Stream payload)
    {
        // Applies the declared-state trailer, then reads the state in front of it through a window that ends
        // where the trailer begins -- what the array form did by copying the payload without its trailer.
        long innerLength = AiDotNet.Models.ModelStateEnvelope.ReadOwned(DeclaredState, payload, restoreAfterParameters: null);
        using var window = new AiDotNet.Helpers.PayloadWindowStream(payload, 0, innerLength);
        LoadState(window);
    }

    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        return new[] { InputChannels };
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        return new[] { OutputChannels };
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        return DynamicShapeInfo.None;
    }


    /// <inheritdoc />
    public virtual void SaveModel(string filePath)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be null or whitespace.", nameof(filePath));

        ModelPersistenceGuard.EnforceBeforeSerialize();
        AiDotNet.Helpers.StreamingModelPersistence.SaveToFile(
            filePath, this, GetInputShape(), GetOutputShape(), dynamicShapeInfo: null,
            AiDotNet.Helpers.StreamingModelPersistence.SelectWriter(this, WriteSerializedPayload));
    }

    /// <inheritdoc />
    public virtual void LoadModel(string filePath)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be null or whitespace.", nameof(filePath));

        ModelPersistenceGuard.EnforceBeforeDeserialize();
        AiDotNet.Helpers.StreamingModelPersistence.LoadFromFile(filePath, allowHeaderless: false,
            AiDotNet.Helpers.StreamingModelPersistence.SelectReader(this, ReadSerializedPayload));
    }

    #endregion

    #region ICheckpointableModel Implementation

    /// <inheritdoc />
    public virtual void SaveState(Stream stream)
    {
        ThrowIfDisposed();
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);

        // Save version for future compatibility
        writer.Write(2); // Version 2 adds the recorded seed after the weights.

        // Save architecture info
        writer.Write(InputChannels);
        writer.Write(OutputChannels);
        writer.Write(BaseChannels);
        writer.Write(TimeEmbeddingDim);

        // Per-tensor, not GetParameters(): the flat vector is a second resident copy of every weight and
        // cannot exist past int.MaxValue scalars. The reader below has accepted this block all along.
        AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.Write(writer, GetParameterChunks());
        writer.Write(UsedSeed.HasValue);
        if (UsedSeed is int seed) writer.Write(seed);
        writer.Flush();
        stream.Flush();
    }

    /// <summary>
    /// The value of a pixel in the masked area of the image an inpainting network reads: 0, the middle of the range, as Stable
    /// Diffusion Inpainting does, unless the network was trained with another one.
    /// </summary>
    internal virtual double MaskedPixelValue => 0.0;

    /// <summary>The parts of the denoiser that training reads but never changes.</summary>
    internal virtual IEnumerable<object> FrozenParts => Array.Empty<object>();

    /// <summary>Called before a training step collects the parameters it changes.</summary>
    internal virtual void PrepareForTraining()
    {
    }

    /// <summary>One prediction of a generation, for a network that acts only in part of the steps or not without a prompt.</summary>
    /// <param name="noisySample">What the network reads.</param>
    /// <param name="timestep">The timestep.</param>
    /// <param name="conditioning">The text.</param>
    /// <param name="step">The step's number, from 0.</param>
    /// <param name="steps">The number of steps.</param>
    /// <param name="textless">Whether this is the prediction guidance steers away from.</param>
    internal virtual Tensor<T> PredictSamplingStep(
        Tensor<T> noisySample, int timestep, Tensor<T>? conditioning, int step, int steps, bool textless) =>
        PredictNoise(noisySample, timestep, conditioning);

    /// <summary>What the error about a save of another network adds, such as which older saves are refused and why.</summary>
    internal virtual string SavedArchitectureNote => string.Empty;

    /// <summary>The side of the square latent patch the network reads as one token; the latent's sides are multiples of it.</summary>
    internal virtual int SpatialPatchSize => 1;

    /// <inheritdoc />
    public virtual void LoadState(Stream stream)
    {
        ThrowIfDisposed();
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);

        // Read version
        var version = reader.ReadInt32();
        if (version is not (1 or 2))
            throw new InvalidOperationException($"Unsupported model version: {version}");

        // Read and validate architecture info
        var savedInputChannels = reader.ReadInt32();
        var savedOutputChannels = reader.ReadInt32();
        var savedBaseChannels = reader.ReadInt32();
        var savedTimeEmbeddingDim = reader.ReadInt32();

        if (savedInputChannels != InputChannels || savedOutputChannels != OutputChannels ||
            savedBaseChannels != BaseChannels || savedTimeEmbeddingDim != TimeEmbeddingDim)
        {
            throw new InvalidOperationException(
                $"Architecture mismatch: saved ({savedInputChannels}, {savedOutputChannels}, {savedBaseChannels}, {savedTimeEmbeddingDim}) " +
                $"vs current ({InputChannels}, {OutputChannels}, {BaseChannels}, {TimeEmbeddingDim}).{SavedArchitectureNote}");
        }

        AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.Restore(reader, GetType(), SetParameterChunks, SetParameters, SavedArchitectureNote);

        // Older direct checkpoints carry no seed. Never attribute loaded weights to the receiver's constructor.
        UsedSeed = version >= 2 && reader.ReadBoolean() ? reader.ReadInt32() : null;
    }

    #endregion

    #region IFeatureAware Implementation

    /// <summary>
    /// Ensures active feature indices are initialized with default values if empty.
    /// </summary>
    private void EnsureActiveFeatureIndicesInitialized()
    {
        if (_activeFeatureIndices.Count == 0 && ParameterCount > 0)
        {
            for (int i = 0; i < ParameterCount; i++)
            {
                _activeFeatureIndices.Add(i);
            }
        }
    }

    /// <inheritdoc />
    public virtual IEnumerable<int> GetActiveFeatureIndices()
    {
        EnsureActiveFeatureIndicesInitialized();
        return _activeFeatureIndices;
    }

    /// <inheritdoc />
    public virtual void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        _activeFeatureIndices = new HashSet<int>(featureIndices);
    }

    /// <inheritdoc />
    public virtual bool IsFeatureUsed(int featureIndex)
    {
        EnsureActiveFeatureIndicesInitialized();
        return _activeFeatureIndices.Contains(featureIndex);
    }

    #endregion

    #region IFeatureImportance<T> Implementation

    /// <inheritdoc />
    public virtual Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        var uniformImportance = NumOps.FromDouble(1.0 / Math.Max(1, ParameterCount));

        for (int i = 0; i < ParameterCount; i++)
        {
            importance[$"param_{i}"] = uniformImportance;
        }

        return importance;
    }

    #endregion

    #region ICloneable<IFullModel<T, Tensor<T>, Tensor<T>>> Implementation

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// No longer abstract. Declaring it abstract here is what produced 267 hand-written DeepCopy and
    /// Clone pairs across this family -- one per model, each re-listing the constructor arguments
    /// its type happens to take. The clone plan records that constructor at compile time, so the
    /// rebuild is the same code for every model and a new argument cannot be forgotten in 266 places.
    /// </para>
    /// <para>
    /// Configuration is rebuilt, learned state is carried through the model's own Serialize and
    /// Deserialize -- the public, overridable pair, so a model that persists something extra keeps
    /// it. The guard is told this is an internal operation because a clone is not a save.
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Tensor<T>, Tensor<T>> DeepCopy()
    {
        using (ModelPersistenceGuard.InternalOperation())
        {
            var copy = (NoisePredictorBase<T>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);
            // Structure applied after construction (an adapter decorating attention blocks) is not a constructor
            // argument, so the configuration copy lacks it; replay it before any parameters move.
            copy.ReplayPostConstructionStructureFrom(this);

            // Copy the weights CHUNK BY CHUNK rather than through Serialize/Deserialize. The
            // roundtrip funnels every parameter into one MemoryStream, and a foundation-scale
            // predictor crosses the CLR's ~2 GB single-array ceiling on the way in. That cost is
            // why eleven predictors grew their own hand-written Clone() overrides, and those
            // overrides are where cloning defects accumulated -- one of them decided whether to
            // copy weights at all from a flag that records "a forward has run", so a freshly
            // constructed model was cloned with its weights discarded. Making the base both
            // correct and cheap is what lets those overrides be deleted rather than each fixed.
            // Make copy-on-write the common predictor clone path instead of requiring each large
            // predictor to repeat it in an override. The helper performs a complete structural and
            // per-tensor shape preflight before it mutates the destination, so the streaming copy
            // remains the correctness fallback for custom or otherwise non-isomorphic graphs.
            bool shared = copy.TryShareParametersFrom(this, out string shareMismatch);
            if (!shared)
                copy.SetParameterChunks(GetParameterChunks());

            var sourceLayout = ParameterLayout;
            var copyLayout = copy.ParameterLayout;
            // Restoring a clone may allocate storage for a shape-resolved lazy slot. That changes
            // readiness but not the durable parameter schema. Reject identity, role, shape, type,
            // ownership, availability, order, or declared-count changes; allow only that lifecycle
            // transition, using the common manifest contract rather than a predictor override.
            if (!string.Equals(sourceLayout.DeclaredLayoutFingerprint,
                    copyLayout.DeclaredLayoutFingerprint,
                    StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"Clone state transfer changed the parameter manifest for {GetType().Name}: "
                    + $"source declared/materialized={sourceLayout.ParameterCount?.ToString() ?? "?"}/"
                    + $"{sourceLayout.MaterializedParameterCount}, clone="
                    + $"{copyLayout.ParameterCount?.ToString() ?? "?"}/{copyLayout.MaterializedParameterCount}. "
                    + (shared ? "The copy-on-write transfer reported success."
                        : $"Copy-on-write preflight rejected the clone because {shareMismatch}; "
                          + "the streaming fallback did not restore an identical manifest."));
            }
            return copy;
        }
    }

    /// <summary>
    /// Gives a configuration copy the structure <paramref name="source"/> acquired after its constructor ran, so the
    /// copy's parameter layout matches the source's before <see cref="DeepCopy"/> transfers the parameters.
    /// </summary>
    /// <param name="source">The predictor being cloned.</param>
    /// <remarks>The default does nothing: most predictors' structure is fixed by their constructor arguments.</remarks>
    private protected virtual void ReplayPostConstructionStructureFrom(NoisePredictorBase<T> source)
    {
    }

    /// <inheritdoc />
    IFullModel<T, Tensor<T>, Tensor<T>> ICloneable<IFullModel<T, Tensor<T>, Tensor<T>>>.Clone()
    {
        return Clone();
    }

    /// <summary>
    /// Creates a deep copy of the noise predictor.
    /// </summary>
    /// <returns>A new instance with the same parameters.</returns>
    public virtual INoisePredictor<T> Clone() => (INoisePredictor<T>)DeepCopy();

    #endregion

    #region IGradientComputable<T, Tensor<T>, Tensor<T>> Implementation

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Noise predictors compute gradients via the engine's <see cref="GradientTape{T}"/>:
    /// every Engine op recorded during <see cref="PredictNoise"/> contributes a
    /// <c>GradFn</c> entry, so reverse-mode AD via
    /// <see cref="ComputeGradientsWithTape"/> produces exact per-tensor gradients
    /// without a manual backward pass through layers (<see cref="ILayer{T}"/> has no
    /// <c>Backward</c> in this codebase — autodiff is tape-only).
    /// </para>
    /// <para>
    /// The default implementation throws because the base class cannot enumerate the
    /// concrete predictor's trainable tensors. Concrete predictors must override either
    /// <see cref="ComputeGradients"/> directly or implement a tape-based path on top of
    /// <see cref="ComputeGradientsWithTape"/>.
    /// </para>
    /// </remarks>
    public virtual Vector<T> ComputeGradients(Tensor<T> input, Tensor<T> target, ILossFunction<T>? lossFunction = null)
    {
        if (input == null)
            throw new ArgumentNullException(nameof(input));
        if (target == null)
            throw new ArgumentNullException(nameof(target));

        throw new NotSupportedException(
            $"{GetType().Name} does not implement ComputeGradients. " +
            "Override this method on the concrete predictor and route through " +
            "ComputeGradientsWithTape with the predictor's collected trainable tensors. " +
            "AiDotNet has no per-layer Backward; autodiff goes through the GradientTape " +
            "(see DiffusionModelBase.ComputeGradients for the canonical pattern).");
    }

    /// <summary>
    /// Forward pass through the noise predictor's layers, used as the differentiable
    /// path for tape-based gradient computation in <see cref="ComputeGradientsWithTape"/>.
    /// Concrete predictors must override this to call <see cref="PredictNoise"/> with the
    /// correct timestep (and conditioning context) for the training sample.
    /// </summary>
    /// <remarks>
    /// The base class cannot pick a meaningful default timestep — noise predictors are
    /// timestep-conditional, so any hardcoded value (the previous behavior of <c>t = 0</c>)
    /// would only train one branch of the schedule. Failing fast here forces concrete
    /// predictors / training loops to supply the timestep explicitly.
    /// </remarks>
    protected virtual Tensor<T> Forward(Tensor<T> input)
    {
        throw new NotSupportedException(
            $"{GetType().Name}: Forward(Tensor<T>) has no meaningful default for a " +
            "timestep-conditional noise predictor. Override this method to call " +
            "PredictNoise(input, timestep, context?) with the training sample's timestep, " +
            "or invoke ComputeGradientsWithTape with a custom forwardBuilder so the " +
            "differentiable path knows which timestep / conditioning to use.");
    }

    /// <summary>
    /// Computes gradients using the engine's <see cref="GradientTape{T}"/> for automatic
    /// differentiation. This is the preferred training path — gradients are computed by
    /// recording all engine ops during the forward pass and then running reverse-mode AD.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <param name="target">The target tensor for loss computation.</param>
    /// <param name="trainableParams">The trainable parameter tensors to compute gradients for.</param>
    /// <param name="lossBuilder">
    /// Optional callback that builds a scalar loss tensor from the recorded
    /// <c>(predicted, target)</c> pair using engine ops (so the tape can differentiate
    /// through it). When <c>null</c>, an MSE loss is used as a sensible default. Pass a
    /// non-null builder when the caller's training loop uses a different objective —
    /// otherwise gradients would silently optimize the wrong loss.
    /// </param>
    /// <param name="forwardBuilder">
    /// Optional callback that runs the differentiable forward pass against
    /// <paramref name="input"/>, recording the engine ops the tape needs. When
    /// <c>null</c>, falls back to the protected <see cref="Forward"/> hook (which
    /// concrete predictors override with their timestep-aware implementation). Pass a
    /// non-null builder to bind a specific timestep / conditioning per call without
    /// requiring a Forward override.
    /// </param>
    /// <returns>Dictionary mapping each parameter tensor to its gradient.</returns>
    /// <remarks>The loss is reported with <see cref="ReportTrainingLoss"/>.</remarks>
    public Dictionary<Tensor<T>, Tensor<T>> ComputeGradientsWithTape(
        Tensor<T> input,
        Tensor<T> target,
        Tensor<T>[] trainableParams,
        Func<Tensor<T>, Tensor<T>, Tensor<T>>? lossBuilder = null,
        Func<Tensor<T>, Tensor<T>>? forwardBuilder = null)
    {
        var result = new Dictionary<Tensor<T>, Tensor<T>>();
        T loss = AiDotNet.Training.TapeGradients<T>.Of(
            () =>
            {
                var predicted = forwardBuilder is not null ? forwardBuilder(input) : Forward(input);
                if (lossBuilder is not null)
                    return lossBuilder(predicted, target);

                // Default: MSE loss using engine ops so the tape records the backward graph.
                var diff = Engine.TensorSubtract(predicted, target);
                var squared = Engine.TensorMultiply(diff, diff);
                var allAxes = Enumerable.Range(0, squared.Shape.Length).ToArray();
                return Engine.ReduceMean(squared, allAxes, keepDims: false);
            },
            trainableParams,
            gradients =>
            {
                // The gradients live in the tape's arena, which rewinds when the tape is disposed: returned as
                // they are, the caller's next allocation of the same shape overwrote them. Copy each into its own
                // host array while the tape is still open.
                foreach (var entry in gradients)
                    result[entry.Key] = new Tensor<T>(entry.Value.ToArray(), entry.Value.Shape.ToArray());
            });
        ReportTrainingLoss(loss);
        return result;
    }
    /// <summary>
    /// Extracts accumulated parameter gradients from all layers after backpropagation.
    /// </summary>
    protected virtual Vector<T> GetParameterGradients()
    {
        throw new NotSupportedException(
            $"{GetType().Name} does not implement GetParameterGradients. " +
            "Override this method to extract layer-level gradients.");
    }

    /// <inheritdoc />
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        var parameters = GetParameters();

        // Vectorized SGD: params = params - lr * gradients
        var scaledGradients = Engine.Multiply(gradients, learningRate);
        var updated = Engine.Subtract(parameters, scaledGradients);

        SetParameters(updated);
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Samples random noise from a standard normal distribution.
    /// </summary>
    /// <param name="shape">The shape of the noise tensor.</param>
    /// <param name="rng">Optional random number generator.</param>
    /// <returns>A tensor of random noise values.</returns>
    protected virtual Tensor<T> SampleNoise(int[] shape, Random? rng = null)
    {
        rng = rng ?? RandomGenerator;
        long totalElements = 1;
        foreach (var dim in shape)
            totalElements = checked(totalElements * dim);

        var noise = new Tensor<T>(shape);
        var noiseSpan = noise.AsWritableSpan();

        SeededNoiseTensors.WriteNextGaussian(noiseSpan, rng);

        return noise;
    }

    #endregion

    #region IDisposable

    /// <inheritdoc />
    public void Dispose()
    {
        Dispose(disposing: true);
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Releases managed resources — compiled plans first (so pooled tensor
    /// buffers the plans captured are freed before layers Dispose and return
    /// their weights), then every <see cref="ILayer{T}"/> exposed by
    /// <see cref="EnumerateLayers"/> that implements <see cref="IDisposable"/>.
    /// </summary>
    /// <remarks>
    /// <see cref="EnumerateLayers"/> defaults to an empty enumeration so injected
    /// or shared layers (cross-attention from a shared encoder, a VAE reference
    /// passed in by the caller) are NOT torn down here. Concrete predictors that
    /// own their layers must opt in to cleanup by overriding
    /// <see cref="EnumerateLayers"/> — either yielding specific owned-field
    /// references or returning <c>ReflectInstanceLayers(this)</c>. The
    /// <see cref="ObjectDisposedException"/> catch additionally prevents a
    /// shared-layer graph — the same <see cref="ILayer{T}"/> instance used by
    /// multiple predictors or networks — from aborting the cascade when a previous
    /// owner already disposed it.
    /// </remarks>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed || !disposing) return;
        _disposed = true;

        ReleaseStreamingWeights(includeRegistered: true);
        // Its weights are released, so the streaming session it held is free for the next predictor.
        WeightStreamingSessions.End(this);

        _compileHost.Dispose();
        DisposeIdleInferenceArenas();

        // Release tensor handles cached per integer timestep — these are
        // owned exclusively by this predictor and have no other Dispose path.
        foreach (var embedding in _timestepEmbeddingCache.Values)
        {
            if (embedding is IDisposable d) d.Dispose();
        }
        _timestepEmbeddingCache.Clear();

        // Route layer Dispose through DisposeOnceGuard — shared layers
        // between predictors (ensemble predictors, cross-attention layers
        // reused from a shared encoder, VAE layers injected into multiple
        // wrappers) are common. Relying on ObjectDisposedException is
        // unsafe because many layer Dispose implementations double-return
        // pooled tensor buffers on a second Dispose call without throwing.
        foreach (var layer in EnumerateLayers())
        {
            if (layer is IDisposable disposable)
            {
                AiDotNet.Helpers.DisposeOnceGuard.TryDispose(disposable);
            }
        }
    }

    #endregion
}
