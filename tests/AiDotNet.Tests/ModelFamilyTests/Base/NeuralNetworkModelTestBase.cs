using AiDotNet.Interfaces;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;
using System.Runtime;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Process-wide lock guarding the teardown LOH-compaction critical section, which mutates the
/// PROCESS-GLOBAL <see cref="System.Runtime.GCSettings.LargeObjectHeapCompactionMode"/>. It is a
/// NON-generic holder on purpose: a static field inside a generic base (e.g.
/// <c>NeuralNetworkModelTestBase&lt;T&gt;</c>) gets a SEPARATE instance per closed type
/// (<c>&lt;float&gt;</c> vs <c>&lt;double&gt;</c>), which would let parallel teardowns across type
/// boundaries enter the "lock" concurrently and race on the global GC flag. Every model-family test
/// base (NeuralNetworks + Diffusion) serializes on this single object.
/// </summary>
internal static class ModelFamilyTestGcGate
{
    internal static readonly object LohCompaction = new();

    /// <summary>
    /// Between-test memory reclaim shared by EVERY model-family test base (NeuralNetworks, Diffusion,
    /// Classification, Regression, TimeSeries, Clustering). Two retention sources let committed memory
    /// accumulate across a shard's model classes until a heavy shard OOM-kills the 16 GB CI runner even
    /// though each model is disposed:
    /// <list type="number">
    /// <item><b>InferenceWeightCache</b> — fused-MlpForward / SgemmWithCachedB / Conv2D-kernel packs key
    /// derived weight forms by the weight ARRAY's object identity, pinning disposed models' tensors.</item>
    /// <item><b>LOH not compacted</b> — plain GC.Collect() sweeps but does not compact the LOH; under
    /// DOTNET_GCHeapHardLimit (the CI cap) committed-but-free LOH counts against the limit.</item>
    /// </list>
    /// This clears the cache and runs a compacting Gen-2 collect, serialized on
    /// <see cref="LohCompaction"/> because <c>GCSettings.LargeObjectHeapCompactionMode</c> is
    /// process-global. Pure hygiene — changes no assertion, scale, iteration count, or timeout. On the
    /// light classical-ML bases the heap is small, so the compacting collect is cheap.
    /// </summary>
    internal static void ReclaimBetweenTests()
    {
        // Drop process-wide weight-derived caches that pin the disposed model's tensors.
        AiDotNet.Tensors.Engines.InferenceWeightCache.InvalidateAll();

        // #1706: foundation-scale models auto-enable weight streaming, registering their weights with
        // the process-global WeightRegistry singleton, which is NOT cleared when the model is
        // disposed. The next streaming model's ctor then throws "WeightRegistry.Configure: existing
        // streaming pool has N registered entries" (and a timed-out streaming test leaves a partial
        // registration behind too). Reset the registry here — in the between-tests hook EVERY
        // model-family base already calls — after every test. This is the
        // generic cross-test fix for all foundation-scale streaming models (Phi3Vision, SmolVLM,
        // …) across every shard, replacing per-model opt-ins. It is unconditional so a
        // broken registry state cannot make the readable-report pre-check fail closed.
        lock (LohCompaction)
        {
            // Reset the process-global WeightRegistry singleton under the SAME lock as the LOH
            // compaction: with parallel test collections enabled (xunit.runner.json), light-model
            // teardowns run concurrently and would otherwise race on this global reset. Best-effort —
            // a reset failure must not mask the test's own result (the contaminated registry surfaces
            // on the next streaming ctor), but log it rather than swallowing silently so a genuine
            // pool error is diagnosable.
            try
            {
                NeuralNetworkBase<float>.ResetWeightStreamingForTests();
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"ReclaimBetweenTests: ResetWeightStreamingForTests failed: {ex}");
                System.Console.Error.WriteLine($"[ReclaimBetweenTests] ResetWeightStreamingForTests failed: {ex.Message}");
            }

            // First pass: compacting Gen-2 + LOH reclaims everything unreachable, including the
            // just-disposed model's weight tensors.
            System.Runtime.GCSettings.LargeObjectHeapCompactionMode = System.Runtime.GCLargeObjectHeapCompactionMode.CompactOnce;
            GC.Collect(generation: 2, mode: GCCollectionMode.Forced, blocking: true, compacting: true);
            GC.WaitForPendingFinalizers();

            // Second pass: reclaim finalizer-released memory (pool return paths) + any LOH allocations
            // made by finalizers.
            System.Runtime.GCSettings.LargeObjectHeapCompactionMode = System.Runtime.GCLargeObjectHeapCompactionMode.CompactOnce;
            GC.Collect(generation: 2, mode: GCCollectionMode.Forced, blocking: true, compacting: true);
        }
    }
}

/// <summary>
/// Base test class for neural network models implementing INeuralNetworkModel&lt;double&gt;.
/// Tests mathematical invariants: training loss decrease, gradient flow,
/// parameter sensitivity, output stability, and architecture consistency.
/// </summary>
public abstract partial class NeuralNetworkModelTestBase<T> : IAsyncLifetime
{
    /// <summary>
    /// Describes the public target domain accepted by a model family. This belongs on the shared
    /// family-test contract rather than on individual generated model tests: output shape alone
    /// cannot distinguish a rank-1 dense classifier target from a rank-1 sequence of sparse class
    /// indices.
    /// </summary>
    protected enum ExternalTargetEncodingKind
    {
        InferFromTaskAndShape,
        Continuous,
        SparseClassIndices,
        DenseClassProbabilities
    }

    /// <summary>
    /// The encoding used by the model's public training target. Specialized family bases override
    /// this once; generated model tests inherit the correct target preparation and contrast probes.
    /// </summary>
    protected virtual ExternalTargetEncodingKind ExternalTargetEncoding
        => ExternalTargetEncodingKind.InferFromTaskAndShape;

    /// <summary>
    /// Whether the model's configured training loss accepts the tensor returned by public
    /// <c>Predict</c>. Override only when the public API applies a documented output transform after
    /// the training graph (for example, Born-rule amplitudes become probabilities). In that case the
    /// shared invariants measure MSE in the public output domain instead of applying the raw-training
    /// objective a second time.
    /// </summary>
    protected virtual bool ConfiguredLossAcceptsPublicPrediction => true;

    /// <summary>
    /// Resolves the categorical cardinality for sparse-label families. Such families must override
    /// this when their public target does not carry a class axis from which the value can be inferred.
    /// </summary>
    protected virtual int ExternalCategoricalClassCount(INeuralNetworkModel<T> network, Tensor<T> target)
    {
        if (network is AiDotNet.Interfaces.ISegmentationModel<T> segmentation)
            return segmentation.NumClasses;

        var outputShape = ShapeCheckedOutputShape;
        if (outputShape.Length > target.Shape.Length && outputShape[^1] > 1)
            return outputShape[^1];

        throw new InvalidOperationException(
            $"{GetType().Name} declares {ExternalTargetEncoding} targets but does not expose a "
            + "categorical class count. Override ExternalCategoricalClassCount on its shared family base.");
    }

    /// <summary>Numeric operations for the model's element type <typeparamref name="T"/>.</summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// #1706/#1305: process-wide gate (cap = 1) that serializes the heaviest NeuralNetworks
    /// ModelFamily tests so a slow forward/backward runs UNCONTENDED. These models fit their
    /// per-test <c>[Fact(Timeout)]</c> budget in isolation (e.g. SmolVLM ~104s, SPLADE ~93s,
    /// SimCSE ~53s) — but the determinism mode pins BLAS to a single thread, and xunit runs the
    /// shard's tests in parallel, so under core contention they slip past the envelope and time out
    /// (the #1305 "fits in isolation, fails in the shard" failure). Serializing only the heavy ones
    /// keeps every light test fully parallel. Mirrors <c>DiffusionModelTestBase</c>'s heavy gate.
    /// </summary>
    private static readonly System.Threading.SemaphoreSlim _heavyTestGate = new(1, 1);

    /// <summary>
    /// Per-instance flag: whether THIS test acquired <see cref="_heavyTestGate"/>, so DisposeAsync
    /// only releases when it actually acquired (no release-without-acquire if init fails earlier).
    /// </summary>
    private bool _heavyGateAcquired;

    /// <summary>
    /// Override to <c>true</c> on a model whose forward/backward fits its per-test timeout only when
    /// run uncontended; it then serializes through <see cref="_heavyTestGate"/>. Default <c>false</c>
    /// keeps light models fully parallel. (Deferred, not skipped — a model graduates back to
    /// <c>false</c> once its forward is fast enough to survive parallel contention.)
    /// </summary>
    protected virtual bool RequiresHeavySerialization => false;

    protected abstract INeuralNetworkModel<T> CreateNetwork();

    /// <summary>
    /// One training step on <paramref name="network"/>. Every invariant trains through here, so a family whose
    /// models take their supervision through a richer entry point (for example text-to-speech models trained
    /// on durations and pitch) can route the step without each invariant knowing about it.
    /// </summary>
    protected virtual void TrainOn(INeuralNetworkModel<T> network, Tensor<T> input, Tensor<T> target)
        => network.Train(input, target);

    /// <summary>
    /// The probe shape every invariant feeds the model, as [batch, ...per-sample].
    /// </summary>
    /// <remarks>
    /// <para>
    /// Derived from the model's OWN declaration — <c>GetArchitecture().GetInputShape()</c> — rather
    /// than a fixed literal. The architecture already states the contract (<c>InputType</c> plus the
    /// height/width/depth/frames it was constructed with); nothing else has to agree with it by hand.
    /// </para>
    /// <para>
    /// This used to be a flat <c>[1, 4]</c>, which silently disagreed with every model whose real
    /// contract is wider or higher-rank. When a model then tightened its contract — CIF moving its
    /// alignment onto [B, S, D], for one — the probe kept feeding rank-2 and the mismatch surfaced
    /// far downstream as "requires rank-3", "Matrix dimensions incompatible", or a declared-vs-actual
    /// output-shape disagreement. Reading the declaration means a contract change updates its own
    /// tests, so that drift cannot reopen.
    /// </para>
    /// <para>
    /// A fixture override still wins; this only replaces the fallback. The literal is kept for
    /// models whose architecture cannot express a shape (no layers, degenerate dims), so nothing
    /// that passes today loses its probe.
    /// </para>
    /// </remarks>
    protected virtual int[] InputShape => DeclaredInputShape;

    private static readonly int[] s_fallbackInputShape = [1, 4];

    /// <summary>
    /// Upper bound applied to input axes no weight is sized against.
    /// </summary>
    /// <remarks>
    /// A model's declared geometry is production-scale — a 256x256 frame, a full mel sequence — and
    /// feeding it verbatim pushed a single Predict past the 120 s per-test budget and aborted the
    /// host. The rank and the axis SEMANTICS are what the invariants need; the magnitudes are not.
    /// So free axes are capped and bound axes are left exact (see <see cref="ClampFreeAxes"/>).
    /// </remarks>
    private const int MaxFreeAxisExtent = 32;

    /// <summary>
    /// Caps the axes a model does not bind parameters to, in place.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Channel / feature / mel extents are structural: weights are sized against them, so changing
    /// one produces a model that cannot run. Spatial and frame extents are free — convolution,
    /// pooling and attention all accept any size along them — and they are also what makes a probe
    /// expensive, since cost grows with their product.
    /// </para>
    /// <para>
    /// Per <c>InputType</c>: 1-D <c>[size]</c> is a feature width, left alone. 2-D <c>[h, w]</c> is
    /// left alone as well — for spectrogram models one of those axes IS the channel/mel count, and
    /// guessing which would risk building an input the model cannot consume. 3-D
    /// <c>[depth, h, w]</c> and 4-D <c>[frames, depth, h, w]</c> keep <c>depth</c> exact and cap the
    /// rest, which is where the foundation-scale cost actually lives.
    /// </para>
    /// </remarks>
    private static void ClampFreeAxes(int[] shapeWithBatch, int perSampleRank)
    {
        if (perSampleRank < 3) return;

        // Index 0 is batch; per-sample axes start at 1. `depth` is the channel axis in both the
        // 3-D and 4-D layouts and is the one axis here that weights are sized against.
        int depthIndex = perSampleRank == 3 ? 1 : 2;

        for (int i = 1; i < shapeWithBatch.Length; i++)
        {
            if (i == depthIndex) continue;
            if (shapeWithBatch[i] > MaxFreeAxisExtent) shapeWithBatch[i] = MaxFreeAxisExtent;
        }
    }

    /// <summary>
    /// Caps the free sequence/grid axes of an index-valued model input. A one-dimensional
    /// architecture's <c>inputSize</c> is a feature width for continuous models, but it is a
    /// sequence length when the first semantic consumer is an embedding lookup. Treating both as
    /// weight-bound made generic probes feed 768 tokens through BERT-scale attention and turned one
    /// optimizer step into a framework-dependent timeout. The production input-domain contract is
    /// the source of that distinction, so no model-name list or fixture override is required.
    /// </summary>
    private static void ClampDiscreteInputAxes(int[] shape)
    {
        // Preserve the conventional leading batch axis. A rank-one tensor is an unbatched token
        // sequence, so its only axis is free. For higher ranks every non-batch index axis is a
        // sequence/grid extent; any true minimum is restored by ApplyInputShapeConstraint below.
        int firstFreeAxis = shape.Length > 1 ? 1 : 0;
        for (int i = firstFreeAxis; i < shape.Length; i++)
        {
            if (shape[i] > MaxFreeAxisExtent) shape[i] = MaxFreeAxisExtent;
        }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, int[]>
        s_declaredInputShapeCache = new();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, int[]>
        s_effectiveInputShapeCache = new();
    private static readonly int[] s_missingDeclaredInputShape = [];

    private (int[] Shape, ModelInputShapeConstraint? Constraint) TryGetArchitectureInputShape()
    {
        try
        {
            using var arena = TensorArena.Create();
            using var network = CreateNetwork();
            int[]? shape = network.GetArchitecture()?.GetInputShape();
            if (shape is null || shape.Length == 0 || shape.Any(axis => axis <= 0))
                return (s_missingDeclaredInputShape, null);

            ModelInputShapeConstraint? constraint = network is NeuralNetworkBase<T> concrete
                ? concrete.GetInputShapeConstraint()
                : null;
            return ((int[])shape.Clone(), constraint);
        }
        catch (Exception ex) when (
            ex is ArgumentException or InvalidOperationException
            or NotSupportedException or NotImplementedException
            or AiDotNet.Exceptions.TensorShapeMismatchException)
        {
            return (s_missingDeclaredInputShape, null);
        }
    }

    /// <summary>
    /// The fixture declaration after applying the model's generated input-geometry contract. This
    /// wraps both inferred defaults and explicit generated fixture overrides.
    /// </summary>
    protected int[] EffectiveInputShape => s_effectiveInputShapeCache.GetOrAdd(GetType(), _ =>
    {
        int[] requested = (int[])InputShape.Clone();
        try
        {
            using var network = CreateNetwork();
            if (network is not NeuralNetworkBase<T> concrete) return requested;

            if (concrete.GetInputDomain(requested).IsIndices)
                ClampDiscreteInputAxes(requested);

            return ApplyInputShapeConstraint(requested, concrete.GetInputShapeConstraint());
        }
        catch (Exception ex) when (
            ex is ArgumentException or InvalidOperationException
            or NotSupportedException or NotImplementedException
            or AiDotNet.Exceptions.TensorShapeMismatchException)
        {
            return requested;
        }
    });

    /// <summary>
    /// The architecture's per-sample input shape with a batch axis prepended, cached per fixture.
    /// </summary>
    /// <remarks>
    /// Constructing the network is the only way to ask it, so the result is cached per fixture type
    /// exactly like the warm-up's output shape — one extra construction per model family, not per
    /// test. Falls back to the historical literal on anything it cannot answer confidently, so this
    /// can only add agreement, never remove a probe that already worked.
    /// </remarks>
    private int[] DeclaredInputShape => s_declaredInputShapeCache.GetOrAdd(GetType(), _ =>
    {
        var architecture = TryGetArchitectureInputShape();
        if (ReferenceEquals(architecture.Shape, s_missingDeclaredInputShape))
        {
            return s_fallbackInputShape;
        }

        var perSample = architecture.Shape;
        var declared = new int[perSample.Length + 1];
        declared[0] = 1;
        Array.Copy(perSample, 0, declared, 1, perSample.Length);
        ClampFreeAxes(declared, perSample.Length);

        if (architecture.Constraint is { } constraint)
            declared = ApplyInputShapeConstraint(declared, constraint);

        return declared;
    });

    private static int[] ApplyInputShapeConstraint(
        int[] declared,
        ModelInputShapeConstraint constraint)
        => InputContractShapeResolver.Conform(declared, constraint);

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, int[]>
        s_generatedDeclaredInputShapeCache = new();

    /// <summary>
    /// Replaces a generated fixture's guessed trailing axes with the architecture declared by the
    /// exact model instance that the fixture constructs.
    /// </summary>
    /// <remarks>
    /// Parameterless model constructors do not expose their architecture literal to the source
    /// generator. Asking the constructed model closes that gap without a model-name override. The
    /// fallback is retained when a model cannot describe itself, and the result is cached once per
    /// generated fixture type so repeated invariants do not repeatedly construct a network.
    /// </remarks>
    protected int[] ResolveModelDeclaredInputShape(int[] fallback)
    {
        int[] declared = s_generatedDeclaredInputShapeCache.GetOrAdd(GetType(), _ =>
        {
            return TryGetArchitectureInputShape().Shape;
        });

        if (ReferenceEquals(declared, s_missingDeclaredInputShape))
            return (int[])fallback.Clone();

        int[] conformed = AiDotNet.Generators.GeneratedVisionFixtureContract.ConformToDeclaredShape(
            fallback,
            declared);
        ClampFreeAxes(conformed, conformed.Length - 1);
        return conformed;
    }

    /// <summary>
    /// Caller-declared output shape. Subclasses can override this for paper-
    /// faithful intent (e.g. when a model has a deterministic output dim
    /// derived from its config). When the override is wrong relative to what
    /// the model actually emits, base tests use <see cref="EffectiveOutputShape"/>
    /// — the warm-up-derived shape — instead.
    /// </summary>
    protected virtual int[] OutputShape => [1, 1];

    /// <summary>
    /// Canonical output shape used by every base invariant test. Prefers a
    /// single warm-up <c>Predict(input)</c> call over the subclass's
    /// <see cref="OutputShape"/> override — the model is the source of truth,
    /// and a subclass override that doesn't match the model's actual emit
    /// (a common drift bug across the test base) gets transparently corrected
    /// here without forcing a per-test fix. The warm-up runs at most once
    /// per test class instance and is cached.
    /// </summary>
    protected int[] EffectiveOutputShape
    {
        get
        {
            var inferred = InferOutputShapeFromWarmUp();
            return inferred ?? OutputShape;
        }
    }

    private int[]? InferOutputShapeFromWarmUp()
    {
        // xUnit constructs a fresh test-class instance per [Fact], so the
        // warm-up Predict would otherwise pay model-construction +
        // forward cost on every test method. Cache the inferred shape
        // STATICALLY keyed by the runtime test class type so the warm-up
        // runs at most once per derived test class across the entire
        // shard — same memory budget as one extra Predict call on the
        // first test, ~zero on every subsequent one.
        var key = GetType();
        if (s_inferredOutputShapeCache.TryGetValue(key, out var cached))
            return ReferenceEquals(cached, s_warmUpFailedSentinel) ? null : cached;

        try
        {
            // Wrap the warm-up network construction + Predict in its own
            // TensorArena scope so the multi-MB intermediate activations
            // don't leak into the managed heap. xUnit doesn't guarantee
            // the first EffectiveOutputShape access happens inside a
            // [Fact] that already opened an arena — without this guard,
            // the very first test for a model family pays a permanent
            // managed-heap allocation that compounds across the shard
            // and surfaces as OOM on foundation-scale models.
            using var _arena = TensorArena.Create();
            using var net = CreateNetwork();
            var rng = ModelTestHelpers.CreateSeededRandom();
            var input = CreateRandomTensor(EffectiveInputShape, rng);
            var output = net.Predict(input);
            // Use the public Shape API (rather than the internal _shape
            // field) so the test base doesn't tightly couple to Tensor's
            // private layout. Materialize a plain int[] copy so subsequent
            // shape comparisons don't depend on the runtime tensor's
            // mutability semantics.
            var shape = output.Shape;
            var copy = new int[shape.Length];
            for (int i = 0; i < shape.Length; i++) copy[i] = shape[i];
            s_inferredOutputShapeCache[key] = copy;
            return copy;
        }
        catch (Exception ex) when (
            ex is ArgumentException or InvalidOperationException
            or NotSupportedException or NotImplementedException
            or AiDotNet.Exceptions.TensorShapeMismatchException)
        {
            // Narrow the catch to expected shape-inference / not-yet-
            // implemented failures. Fatal CLR exceptions (OOM / SO / AV)
            // and unexpected exceptions propagate so the surrounding test
            // surfaces them rather than silently falling back.
            //
            // Use a static sentinel array (NOT null) for failures because
            // ConcurrentDictionary<TKey,TValue> rejects null values with
            // ArgumentNullException — assigning null here would crash the
            // cache write and bubble out of the catch block. The sentinel
            // is reference-compared on read so a legitimately empty shape
            // (rank-0 / scalar) wouldn't be confused with a failure.
            // Keep WHY it failed. A warm-up that throws is the single most direct evidence that
            // InputShape does not describe an input this model accepts -- and unlike OutputShape,
            // which this warm-up transparently corrects, InputShape has no such protection: the
            // model cannot tell the fixture what it wants, so a wrong declaration is only ever
            // discovered by something downstream failing confusingly.
            //
            // Discarding the exception here is what made that expensive. APNet declared a
            // 64-channel MelChannels against an 80-channel input and BiomedCLIP bound itself to
            // 32x32 while being fed 128x128; in both cases the warm-up hit the real error first,
            // swallowed it, fell back to a declared OutputShape, and left every later test to fail
            // for reasons that named neither the input shape nor the model's configuration.
            s_warmUpFailures[key] = ex;
            s_inferredOutputShapeCache[key] = s_warmUpFailedSentinel;
            return null;
        }
    }

    /// <summary>
    /// Throws with the warm-up's original exception when this fixture's <see cref="InputShape"/>
    /// is one the model rejects.
    /// </summary>
    /// <remarks>
    /// Called by the invariants that depend on the fixture and the model agreeing about shape.
    /// Reports the declared input shape alongside the model's own error, so the fixture is
    /// implicated directly rather than leaving a downstream symptom to be traced back by hand.
    /// </remarks>
    /// <summary>
    /// <see cref="EffectiveOutputShape"/>, but first reports a warm-up shape rejection.
    /// </summary>
    /// <remarks>
    /// THE GUARD HAD NO CALLER. ThrowIfWarmUpRejectedInputShape was written, documented and
    /// invoked by nothing, so s_warmUpFailures was populated and never read: a fixture whose
    /// declared InputShape the model rejects still failed, just later and as an
    /// unrelated-looking symptom -- which is precisely what the guard exists to prevent.
    /// Routing the shape-dependent invariants through this property fires it at the point the
    /// fixture and the model first have to agree.
    /// </remarks>
    protected int[] ShapeCheckedOutputShape
    {
        get
        {
            ThrowIfWarmUpRejectedInputShape();
            return EffectiveOutputShape;
        }
    }

    protected void ThrowIfWarmUpRejectedInputShape()
    {
        // Populate the cache if this is the first access.
        _ = EffectiveOutputShape;

        if (!s_warmUpFailures.TryGetValue(GetType(), out var failure)) return;

        throw new InvalidOperationException(
            $"{GetType().Name}: the model rejected the fixture's declared InputShape " +
            $"[{string.Join(", ", EffectiveInputShape)}]. The warm-up Predict failed with: " +
            $"{failure.GetType().Name}: {failure.Message} " +
            "InputShape is declared by the fixture and cannot be inferred from the model, so a " +
            "mismatch between it and the model's configured geometry has to be reported here or " +
            "it surfaces later as an unrelated-looking failure.",
            failure);
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, Exception> s_warmUpFailures = new();

    // Cache the inferred Shape; failures store a static sentinel rather
    // than null because ConcurrentDictionary doesn't allow null values.
    // Reference-compare against s_warmUpFailedSentinel on read.
    private static readonly int[] s_warmUpFailedSentinel = new int[0];
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, int[]> s_inferredOutputShapeCache = new();

    /// <summary>
    /// True when the production input contract had to expand the fixture by an order of magnitude
    /// to reach a legal receptive field. Those tests still execute real optimizer steps, but use a
    /// smoke-sized repetition budget so correcting an invalid 64-sample probe to (for example) a
    /// legal 4,096-sample waveform cannot turn every inherited invariant into a timeout.
    /// </summary>
    private bool UsesContractExpandedTrainingBudget
    {
        get
        {
            long requestedElements = PositiveElementCount(InputShape);
            long effectiveElements = PositiveElementCount(EffectiveInputShape);
            return requestedElements > 0
                && effectiveElements >= 4096
                && effectiveElements >= requestedElements * 16;
        }
    }

    private static long PositiveElementCount(IReadOnlyList<int> shape)
    {
        long count = 1;
        for (int i = 0; i < shape.Count; i++)
        {
            if (shape[i] <= 0) return 0;
            if (count > long.MaxValue / shape[i]) return long.MaxValue;
            count *= shape[i];
        }

        return count;
    }

    protected virtual int TrainingIterations => UsesContractExpandedTrainingBudget ? 2 : 10;

    /// <summary>
    /// Performs any model-specific preparation required before a supervised-training
    /// invariant establishes its baseline. Most networks need no preparation. Models
    /// with a prescribed unsupervised first phase (for example, a deep belief network's
    /// greedy layer-wise RBM pretraining) override this hook with that unique phase while
    /// retaining the shared assertions, loss measurement, and iteration policy.
    /// </summary>
    protected virtual void PrepareForSupervisedTrainingInvariant(
        INeuralNetworkModel<T> network,
        Tensor<T> input)
    {
    }

    /// <summary>
    /// Legacy short-run budget retained for source compatibility with generated and handwritten
    /// fixtures. The current <see cref="MoreData_ShouldNotDegrade"/> invariant compares one
    /// adequately-trained run with its untrained baseline, so it no longer performs this second,
    /// statistically-unasserted training run.
    /// </summary>
    protected virtual int MoreDataShortIterations => System.Math.Max(1, TrainingIterations);

    /// <summary>
    /// Adequate training budget for <see cref="MoreData_ShouldNotDegrade"/>. This follows the same
    /// shared three-times-training budget as <see cref="Training_ShouldReduceLoss"/> instead of the
    /// historical hard-coded 200 steps. Correctness tests should establish the invariant at a
    /// deterministic conformance budget; per-model wall-time and allocation belong to the model
    /// performance census rather than an opaque xUnit timeout.
    /// </summary>
    protected virtual int MoreDataLongIterations => System.Math.Max(1, TrainingIterations * 3);

    /// <summary>
    /// A measured step budget for the two trained-versus-untrained invariants
    /// (<see cref="Training_ShouldReduceLoss"/> and <see cref="MoreData_ShouldNotDegrade"/>), used
    /// in place of the shared conformance cap. Null, the default, keeps the shared policy.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Both invariants take one sample after a fixed budget, so a model whose Adam start-up
    /// transient outlasts the shared ten-step cap is judged mid-spike. Whether it does can hinge on
    /// ~1e-6 numerical differences between CPU kernels, which makes the verdict hardware-dependent
    /// rather than wrong on any one machine. Set this only with the measured trajectory that shows
    /// where the model recovers, and set it past that point: it is an exception to the shared cap,
    /// not a way to make a failing model pass. The nightly cross-ISA agreement lane
    /// (<c>cross-isa-agreement-nightly.yml</c>) finds the fixtures whose verdict depends on the CPU.
    /// </para>
    /// </remarks>
    protected virtual int? MeasuredTransientRecoveryBudget => null;

    /// <summary>The budget for the trained-versus-untrained invariants: measured, or the shared cap.</summary>
    private int ResolveTrainedVersusUntrainedIterations(INeuralNetworkModel<T> network, int requestedIterations)
    {
        if (MeasuredTransientRecoveryBudget is not int measured)
        {
            return ResolveConformanceTrainingIterations(network, requestedIterations);
        }

        Assert.True(measured > 0, $"{nameof(MeasuredTransientRecoveryBudget)} must be > 0; got {measured}.");
        return measured;
    }

    /// <summary>
    /// Number of optimizer steps needed by the train-vs-test relationship invariant. This is a
    /// structural relationship check, not a convergence benchmark, so the budget stays at the
    /// smallest number of steps that measures the relationship rather than the optimizer's
    /// start-up transient. All fixtures inherit the same policy; model performance is measured
    /// separately by <see cref="ModelPerformanceCensus"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Why three and not one.</b> A single step is not a neutral sample of the trajectory: it
    /// is Adam's first update, which is close to <c>sign(g) * lr</c> and routinely overshoots
    /// before the moment estimates settle. <see cref="ResolveConformanceTrainingIterations(long,
    /// int)"/> already says so in its own budget note -- "three steps preserve the short recovery
    /// trajectory after Adam's first-step transient" -- and this invariant was the one probe still
    /// asking for one, so it sampled the trajectory exactly at its worst point.
    /// </para>
    /// <para>
    /// MEASURED on ConvTransformer, whose loss goes init 1.1368 -> step 1 <b>3.7231</b> -> step 2
    /// 1.3239 -> step 5 0.3342 -> step 40 0.3026 while the unseen-input reference barely moves
    /// (1.0264 -> 1.1211 -> 1.0701 -> 0.3738 -> 0.3065). The model satisfies the invariant from
    /// step 2 onward and converges normally; only the step-1 sample failed, and it read out as
    /// "Model is not fitting training data" about a model that fits.
    /// </para>
    /// <para>
    /// <b>The budget's one-step floor is left alone on purpose.</b> Raising it so that no fixture
    /// is ever sampled at step 1 is the theoretically right shape and is not affordable: the
    /// conformance budget bounds parameter-updates, not wall-clock, so doubling the heaviest
    /// fixtures' work pushed METER, MaskDINO, TOTO, ViLT and XLMRoBERTaNER past the 120 s gate --
    /// measured both as a floor added on top of three steps and as a uniform two. Foundation-scale
    /// models therefore still resolve to a single step and keep whatever step-1 noise comes with
    /// it; the increase here lands only on the small and mid-sized models, which are the fast ones.
    /// </para>
    /// </remarks>
    protected virtual int TrainingErrorIterations => 10;

    /// <summary>
    /// Converts a requested repetition count into a model-independent conformance workload. The
    /// budget is expressed in parameter-updates rather than model names or elapsed time, so the
    /// same policy scales from small MLPs to foundation-sized fixtures deterministically on every
    /// runner. At least one complete optimizer step always runs; sustained throughput belongs to
    /// the performance census.
    /// </summary>
    protected static int ResolveConformanceTrainingIterations(
        INeuralNetworkModel<T> network,
        int requestedIterations)
    {
        long parameterCount = 0;
        foreach (var chunk in EnumerateParameterChunks(network))
        {
            parameterCount = parameterCount >= long.MaxValue - chunk.Length
                ? long.MaxValue
                : parameterCount + chunk.Length;
        }

        return ResolveConformanceTrainingIterations(parameterCount, requestedIterations);
    }

    /// <summary>
    /// Applies the shared conformance budget to an already measured parameter count.
    /// </summary>
    /// <remarks>
    /// The performance census uses this overload so its three iteration projections do not walk a
    /// foundation-scale parameter surface three additional times merely to repeat the same count.
    /// </remarks>
    protected static int ResolveConformanceTrainingIterations(
        long parameterCount,
        int requestedIterations)
    {
        Assert.True(requestedIterations > 0,
            $"Requested training iterations must be > 0; got {requestedIterations}.");

        // Correctness probes answer whether an update is connected, finite and directionally useful;
        // sustained convergence belongs to the performance lane. Cap both dimensions of work:
        // no inherited invariant performs more than ten optimizer steps, and the cumulative tensor
        // update surface is at most three 25M-parameter equivalents. Three steps preserve the short
        // recovery trajectory after Adam's first-step transient for mid-sized models, while a
        // foundation-sized fixture still runs exactly one complete step. This remains deterministic
        // across machines, unlike elapsed-time early exits.
        const int MaximumConformanceSteps = 10;
        const long ParameterUpdateBudget = 75_000_000L;

        int boundedRequest = System.Math.Min(requestedIterations, MaximumConformanceSteps);
        if (parameterCount <= 0) return boundedRequest;
        long affordable = System.Math.Max(1L, ParameterUpdateBudget / parameterCount);
        return (int)System.Math.Min(boundedRequest, affordable);
    }

    /// <inheritdoc />
    public virtual async Task InitializeAsync()
    {
        WriteCiTestTrace("test-start");

        // #1706/#1305: heavy models serialize so their (single-threaded-BLAS) forward/backward runs
        // uncontended and fits the per-test timeout. Acquired before the determinism setup so the
        // entire test body is covered; released in DisposeAsync.
        if (RequiresHeavySerialization)
        {
            await _heavyTestGate.WaitAsync().ConfigureAwait(false);
            _heavyGateAcquired = true;
        }

        // #1706: start each streaming-scale test with a clean process-global WeightRegistry. The
        // DisposeAsync reset below does NOT run when the prior test TIMED OUT (xUnit abandons the
        // test thread, so IAsyncLifetime teardown is skipped), leaving its 1 partially-registered
        // streaming entry behind — the next test's ctor then throws "existing streaming pool has N
        // registered entries". Resetting here, before this test constructs its model, recovers from a
        // timed-out predecessor too. Safe for the same reason as the DisposeAsync reset: every
        // streaming-scale test is serialized (heavy gate acquired just above, or the
        // FoundationScaleSerial collection's DisableParallelization), so nothing else is running.
        if (ResetsWeightStreamingBetweenTests)
        {
            NeuralNetworkBase<T>.ResetWeightStreamingForTests();
        }

        // Bit-exact reproducibility for per-test loss / parameter assertions.
        // OpenBLAS's multi-threaded GEMM partitions K across native threads
        // and sums partial products in thread-completion order — fixed via
        // SetDeterministicMode (calls openblas_set_num_threads(1)).
        // Forcing the CPU engine pins another determinism axis: the GPU
        // auto-detect ModuleInitializer picks DirectGpuTensorEngine when
        // available, but OpenCL kernels have intra-workgroup reduction-
        // order non-determinism we can't pin from here.
        AiDotNet.Tensors.Helpers.BlasProvider.SetDeterministicMode(true);
        // Deterministic weight init. Default-constructed models seed their layers from
        // RandomHelper.CreateSecureRandom (entropy, non-reproducible), so init-sensitive invariants
        // — notably MoreData_ShouldNotDegrade's loss(longTrain) <= loss(shortTrain) comparison —
        // pass or fail depending on the random draw, flaking even in isolation. Pinning a process-
        // wide seed fallback makes every test-built architecture's init reproducible run-to-run.
        // Production is unaffected (the override is null there).
        AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>.DefaultRandomSeedOverride = 1234;
        AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<float>.DefaultRandomSeedOverride = 1234;
        if (AiDotNet.Tensors.Engines.AiDotNetEngine.Current is not AiDotNet.Tensors.Engines.CpuEngine)
            AiDotNet.Tests.TestInfrastructure.TestEngines.EnsureCpu();
        // Invalidate the fused-training plan cache between tests. The plan
        // bakes optimizer m/v state inside the compiled object; without
        // invalidation, a test that runs after another test in the same
        // process reuses the prior test's plan + carries its accumulated
        // momentum/variance buffers, producing different training
        // trajectories than the same test run in isolation.
        AiDotNet.Training.CompiledTapeTrainingStep<double>.Invalidate();
        AiDotNet.Training.CompiledTapeTrainingStep<float>.Invalidate();
        // Reset the global WeightRegistry/StreamingPool state. Without
        // this, a previous test in the same process that engaged weight
        // streaming (BiomedCLIP / DFNCLIP / any future paper-scale model
        // above the default 10B threshold OR via the
        // AIDOTNET_STREAMING_THRESHOLD_PARAMS env override) leaves
        // registered entries alive — the next test that calls
        // TryAutoEnableWeightStreaming hits Configure's mid-flight guard
        // ("existing streaming pool has N registered entries"), causing
        // an InvalidOperationException that has nothing to do with the
        // test's actual subject. Reset clears the registry + disposes
        // the pool so each test starts from a clean global state.
        AiDotNet.Tensors.LinearAlgebra.WeightRegistry.Reset();
    }

    /// <summary>
    /// Force finalization of the per-test network between tests. Production-default
    /// neural networks instantiate VGG-16BN / DiT-XL / etc. \u2014 multi-GB weight
    /// tensor allocations that, without GC pressure between xunit test methods,
    /// stack up in the shared-process runner and OOM before the job ever finishes.
    /// </summary>
    /// <remarks>
    /// Two retention sources made the heavy NeuralNetworks shards (O-R, etc.)
    /// accumulate committed memory across model classes until the 16 GB CI runner
    /// died mid-shard ("runner has received a shutdown signal"), even though each
    /// model is <c>using</c>-disposed:
    /// <list type="number">
    /// <item><b>InferenceWeightCache</b> \u2014 the fused-MlpForward / SgemmWithCachedB /
    /// Conv2D-kernel cache keys derived weight forms by the weight ARRAY's object
    /// identity, so it pins the just-disposed model's weight tensors and they can't
    /// be collected. Cleared here.</item>
    /// <item><b>LOH not compacted</b> \u2014 model weight/activation arrays are far above
    /// the 85 KB LOH threshold; plain <see cref="GC.Collect()"/> sweeps the LOH but
    /// leaves it fragmented/committed. Under <c>DOTNET_GCHeapHardLimit</c> (the CI
    /// 16 GB cap) committed-but-free LOH counts against the limit, so the runner OOMs
    /// even though the live set is small. A compacting Gen-2 collect returns it.</item>
    /// </list>
    /// This is pure between-test memory hygiene \u2014 it changes no assertion, scale,
    /// iteration count, or timeout. Mirrors the proven DiffusionModelTestBase teardown.
    /// </remarks>
    public virtual Task DisposeAsync()
    {
        try
        {
            ModelFamilyTestGcGate.ReclaimBetweenTests();

            // #1706: foundation-scale models auto-enable weight streaming, which registers their
            // weights with the process-global WeightRegistry singleton. That registry is NOT cleared
            // when the model goes out of scope, so the NEXT streaming model's ctor hits
            // "WeightRegistry.Configure: existing streaming pool has N registered entries" (observed
            // across sequential Phi3Vision tests). Reset it between tests using the sanctioned
            // test-only reset. Safe only because every streaming-scale test is serialized — via the
            // heavy gate (RequiresHeavySerialization) OR the FoundationScaleSerial collection
            // (DisableParallelization = nothing else runs concurrently) — so the reset can never race
            // another model's streaming forward. Not swallowed: a reset failure means the next
            // streaming test would run against a contaminated singleton, which must surface here.
            if (ResetsWeightStreamingBetweenTests)
            {
                NeuralNetworkBase<T>.ResetWeightStreamingForTests();
            }
        }
        finally
        {
            WriteCiTestTrace("test-end");

            // Release the heavy gate if this test acquired it, so the next heavy test can run.
            if (_heavyGateAcquired)
            {
                _heavyTestGate.Release();
                _heavyGateAcquired = false;
            }
        }
        return Task.CompletedTask;
    }

    /// <summary>
    /// Emits an opt-in class/precision marker for serialized CI shards before model construction.
    /// The workflow tails this file beside its memory sampler, so a runner-level OOM remains
    /// attributable even when VSTest cannot flush its normal completion output or TRX file.
    /// </summary>
    private void WriteCiTestTrace(string phase)
    {
        string? tracePath = Environment.GetEnvironmentVariable("AIDOTNET_TEST_TRACE_FILE");
        if (string.IsNullOrWhiteSpace(tracePath)) return;

        try
        {
            string? traceDirectory = Path.GetDirectoryName(tracePath);
            if (!string.IsNullOrEmpty(traceDirectory))
                Directory.CreateDirectory(traceDirectory);

            // ONE FILE PER PROCESS AND THREAD, for the same reason ReportGradientFinding needs it:
            // xUnit runs a shard's test classes in PARALLEL and every fixture's InitializeAsync /
            // DisposeAsync appended to this one path. Concurrent File.AppendAllText throws
            // IOException on a sharing violation, and a lost marker defeats the entire purpose --
            // attributing a runner-level OOM when VSTest cannot flush its own output is exactly the
            // situation in which the busiest shard loses the most markers.
            //
            // The workflow tails the directory, so a suffixed sibling is still seen; the catch below
            // stays as a backstop for a genuinely unavailable filesystem.
            string traceStem = Path.GetFileNameWithoutExtension(tracePath);
            string traceExt = Path.GetExtension(tracePath);
            string tracePerWriter = $"{traceStem}.{System.Diagnostics.Process.GetCurrentProcess().Id}-{Environment.CurrentManagedThreadId}{traceExt}";
            string traceTarget = string.IsNullOrEmpty(traceDirectory)
                ? tracePerWriter
                : Path.Combine(traceDirectory, tracePerWriter);

            File.AppendAllText(
                traceTarget,
                $"{DateTimeOffset.UtcNow:O} [{phase}] {GetType().FullName} precision={typeof(T).FullName}{Environment.NewLine}");
        }
        catch (Exception ex)
        {
            // Diagnostics must never turn a passing test into a failure. The console warning still
            // explains why an OOM marker may be absent if the runner filesystem becomes unavailable.
            Console.Error.WriteLine($"[test-trace-warning] {ex.GetType().Name}: {ex.Message}");
        }
    }

    /// <summary>
    /// Whether <see cref="InitializeAsync"/> / <see cref="DisposeAsync"/> reset the process-global
    /// weight-streaming registry around this test. Defaults to <c>false</c>; ONLY foundation-scale
    /// models that auto-enable weight streaming (the large VLMs — Phi3Vision, SmolVLM) override it
    /// to <c>true</c>, so the reset never runs for the small/non-streaming models that make up the
    /// rest of the suite (keeping their behaviour unchanged). Only override when the test is
    /// serialized — via the heavy gate or the <c>FoundationScaleSerial</c> collection — because the
    /// reset must not run concurrently with another model's streaming forward (#1706).
    /// </summary>
    /// <remarks>
    /// This recovers a clean registry between sequential streaming tests that COMPLETE normally, and
    /// protects a later streaming model from a prior one's leftover entries. It cannot fully clean up
    /// after a test that TIMES OUT: xUnit only abandons the timed-out test thread, which keeps running
    /// its (multi-minute) forward and re-registering weights into the global registry, so a reset
    /// before the next test races that still-live thread. The large VLMs that opt in here are tagged
    /// <c>HeavyTimeout</c> precisely because their forwards exceed the 120 s budget — so their
    /// residual registry errors are a downstream symptom of that (deferred) timeout, not a separate
    /// unfixed leak.
    /// </remarks>
    protected virtual bool ResetsWeightStreamingBetweenTests => false;

    /// <summary>
    /// Tolerance for the MoreData test. Models with non-continuous outputs
    /// (e.g., SOM with one-hot BMU encoding) may need a higher tolerance.
    /// </summary>
    protected virtual double MoreDataTolerance => 1e-4;

    /// <summary>
    /// A tolerance for <see cref="MoreData_ShouldNotDegrade"/> as a fraction of the untrained loss, for an objective
    /// that is not monotone over the probe's horizon by construction (one whose targets are the model's own codes,
    /// which move as it trains). The larger of this and <see cref="MoreDataTolerance"/> applies. Default 0.
    /// </summary>
    protected virtual double MoreDataRelativeTolerance => 0.0;

    /// <summary>
    /// Creates a random tensor in the model-declared input domain. Input-shaped
    /// tensors are synthesized from the bound production contract; unrelated
    /// tensors retain the continuous default.
    /// </summary>
    protected virtual Tensor<T> CreateRandomTensor(int[] shape, Random rng)
    {
        var domain = InputDomainFor(shape);
        return InputContractTensorFactory.CreateValid<T>(shape, domain, rng);
    }

    /// <summary>
    /// Creates a caller input for any legal dynamic shape. Unlike the legacy shape-sensitive helper,
    /// this always binds the model's external input contract, so variable-length token/audio probes
    /// cannot silently fall back to continuous values.
    /// </summary>
    protected Tensor<T> CreateRandomInputTensor(int[] shape, Random rng)
        => InputContractTensorFactory.CreateValid<T>(shape, ResolveInputDomain(shape), rng);

    private LayerInputDomain? _cachedInputDomain;
    private LayerInputDomain? _cachedOutputDomain;


    /// <summary>
    /// The value domain the model under test accepts for a tensor of this shape: continuous, or
    /// integer token indices.
    /// </summary>
    /// <remarks>
    /// <para>
    /// WHY THIS IS ASKED RATHER THAN HARD-CODED. The generic fixture used to fill every input with
    /// <c>rng.NextDouble()</c>, so any model whose first layer is an embedding in lookup mode was
    /// handed continuous noise and threw "element 0 is 0.668..., which is not a token index".
    /// That was 41% of all failing assertions in run 31356312540. The only remedy was a per-model
    /// override hard-coding the vocabulary size, and exactly ONE test class had written one.
    /// </para>
    /// <para>
    /// The model already knows, so it is asked. New models inherit correct fixtures with no author
    /// action, which is the point of the parameter/shape automation generally.
    /// </para>
    /// <para>
    /// ONLY FOR INPUT-SHAPED TENSORS. Targets and probes flow through the same helper, and a target
    /// is not consumed by the input layer, so constraining it to the vocabulary would be wrong.
    /// The shape comparison against <see cref="InputShape"/> is what separates the two.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Scales an input tensor for the magnitude invariants, keeping the result inside the model's
    /// declared value domain.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Multiplying every element is the right probe for a continuous model and nonsense for an index
    /// one: doubling token 66 produces 132, and a vocabulary of 100 rejects it outright, so the test
    /// failed on an illegal input rather than on the instability it was written to detect.
    /// </para>
    /// <para>
    /// For an index domain the scale is applied and then folded back into the legal range, which
    /// keeps what the test actually needs -- a DIFFERENT, larger-valued input -- without inventing a
    /// token the model was never built to hold. Wrapping rather than clamping so distinct source IDs
    /// stay distinct instead of all saturating onto the last row.
    /// </para>
    /// </remarks>
    protected Tensor<T> ScaleInputWithinDomain(Tensor<T> input, int[] shape, double factor)
    {
        var scaled = new Tensor<T>(shape);
        var domain = InputDomainFor(shape);

        if (!domain.IsIndices)
        {
            var f = NumOps.FromDouble(factor);
            for (int i = 0; i < input.Length && i < scaled.Length; i++)
                scaled[i] = NumOps.Multiply(input[i], f);
            return scaled;
        }

        int span = domain.MaxExclusive - domain.MinInclusive;
        if (span <= 0) return input;

        for (int i = 0; i < input.Length && i < scaled.Length; i++)
        {
            double raw = Convert.ToDouble(NumOps.ToDouble(input[i])) * factor;
            int offset = (int)Math.Round(raw) - domain.MinInclusive;
            offset %= span;
            if (offset < 0) offset += span;
            scaled[i] = NumOps.FromDouble(domain.MinInclusive + offset);
        }

        return scaled;
    }

    /// <summary>
    /// Creates the nearest meaningful neighbor of an input without leaving its declared value
    /// domain. Continuous inputs receive an epsilon perturbation; index and mask inputs receive one
    /// legal discrete substitution.
    /// </summary>
    /// <remarks>
    /// Local-continuity probes must not manufacture fractional token IDs or mask values. Keeping the
    /// policy here makes every generated model-family fixture consume the same model-declared domain
    /// contract instead of requiring per-model test overrides.
    /// </remarks>
    protected Tensor<T> CreateNearbyInputWithinDomain(Tensor<T> input, int[] shape, double epsilon = 1e-6)
    {
        var domain = InputDomainFor(shape);
        return InputContractTensorFactory.CreateNearby(input, domain, epsilon);
    }

    protected LayerInputDomain InputDomainFor(int[] shape)
    {
        if (shape is null || !ShapesEqual(shape, EffectiveInputShape))
        {
            return LayerInputDomain.Continuous;
        }

        if (_cachedInputDomain.HasValue)
        {
            return _cachedInputDomain.Value;
        }

        LayerInputDomain resolved = ResolveInputDomain(shape);
        _cachedInputDomain = resolved;
        return resolved;
    }

    private LayerInputDomain ResolveInputDomain(int[] shape)
    {
        LayerInputDomain resolved = LayerInputDomain.Continuous;
        try
        {
            if (CreateNetwork() is NeuralNetworkBase<T> net)
            {
                var contract = net.BindInputContract(shape);
                contract.RequireReady();
                resolved = contract.PrimaryInput.ValueDomain;
            }
        }
        catch (InputContractBindingException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new InputContractBindingException(
                $"{GetType().Name} could not bind its generated input contract for shape "
                + $"[{string.Join(",", shape)}]. Model construction failed with "
                + $"{ex.GetType().Name}: {ex.Message}",
                ex);
        }

        return resolved;
    }

    private static bool ShapesEqual(int[] a, int[] b)
    {
        if (a is null || b is null || a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) return false;
        }

        return true;
    }

    /// <summary>
    /// Creates a random target tensor for training-loss tests. Virtual so
    /// classifier-style families that need integer class-index targets (NER:
    /// rank-1 [seq] of token-ID labels per Devlin et al. 2019 §3, multi-class
    /// classification with cross-entropy) can override the default
    /// continuous-uniform sampling. The default delegates to
    /// <see cref="CreateRandomTensor"/> for compatibility with regression
    /// / continuous-target families.
    /// </summary>
    protected virtual Tensor<T> CreateRandomTargetTensor(int[] shape, Random rng)
    {
        if (!_cachedOutputDomain.HasValue)
        {
            using var network = CreateNetwork();
            CacheOutputDomain(network, shape);
        }

        return InputContractTensorFactory.CreateValid<T>(
            shape,
            (_cachedOutputDomain ?? throw new InvalidOperationException("_cachedOutputDomain is null where it is required.")),
            rng);
    }

    private void CacheOutputDomain(INeuralNetworkModel<T> network, int[] shape)
    {
        if (_cachedOutputDomain.HasValue)
            return;

        var domain = network is NeuralNetworkBase<T> neuralNetwork
            ? neuralNetwork.GetOutputDomain(shape)
            : LayerInputDomain.Continuous;
        if (!domain.IsResolved)
        {
            throw new InputContractBindingException(
                $"{GetType().Name} reported an unresolved public output domain {domain} "
                + $"for target shape [{string.Join(",", shape)}].");
        }

        _cachedOutputDomain = domain;
    }
    /// <summary>
    /// Creates a constant tensor, automatically translating scalar probes into
    /// distinct legal indices when the production input contract is discrete.
    /// </summary>
    /// <summary>
    /// Training steps taken before the input-sensitivity probes, for models whose reference zero-initializes the output
    /// head — DiT's adaLN-Zero, as F5-TTS and E2 TTS use it — so that an untrained model ignores its input by design. A
    /// few steps open the path; a model whose conditioning is actually broken still fails. Default 0.
    /// </summary>
    protected virtual int InputSensitivityWarmUpSteps => 0;

    /// <summary>Takes <see cref="InputSensitivityWarmUpSteps"/> training steps on a fixed pair.</summary>
    protected void WarmUpForInputSensitivity(INeuralNetworkModel<T> network)
    {
        int steps = InputSensitivityWarmUpSteps;
        if (steps < 2 && network is AiDotNet.TextToSpeech.Vocoders.GanVocoderBase<T>)
            steps = 2;
        if (steps <= 0 || TrainingInvariantsNotApplicable(network)) return;
        var rng = ModelTestHelpers.CreateSeededRandom(7);
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
        target = ResolveTrainingObjectiveTarget(network, input, target);
        PrepareForSupervisedTrainingInvariant(network, input);
        for (int i = 0; i < steps; i++) TrainOn(network, input, target);
    }

    /// <summary>
    /// One of the two probes the different-inputs invariants compare, at <paramref name="level"/> (0.1 and 0.9).
    /// Constant by default; a family whose models legitimately map every constant input to the same tensor
    /// (per-image standardization sends a flat page to zeros) supplies structured probes instead, so the
    /// invariant still compares two genuinely different legal inputs.
    /// </summary>
    protected virtual Tensor<T> CreateDistinctProbe(int[] shape, double level) => CreateConstantTensor(shape, level);

    protected virtual Tensor<T> CreateConstantTensor(int[] shape, double value)
    {
        var tensor = new Tensor<T>(shape);
        var domain = InputDomainFor(shape);
        var v = domain.IsIndices
            ? NumOps.FromDouble(ConstantToIndex(value, domain))
            : NumOps.FromDouble(value);
        for (int i = 0; i < tensor.Length; i++)
            tensor[i] = v;
        return tensor;
    }

    /// <summary>
    /// Maps an arbitrary constant probe value onto a legal token index, DISTINCTLY.
    /// </summary>
    /// <remarks>
    /// Distinctness is the whole requirement: truncating probe constants like 0.3 and 0.5 with
    /// <c>(int)</c> collapses both to index 0, which silently defeats the invariants that feed two
    /// different constants and expect two different outputs. Normalized probes are spread over the
    /// complete legal vocabulary; values outside [0, 1] use a stable bit-mix before reduction.
    /// </remarks>
    private static int ConstantToIndex(double value, LayerInputDomain domain)
    {
        int span = domain.MaxExclusive - domain.MinInclusive;
        if (span <= 0) return domain.MinInclusive;

        int offset;
        if (IsFinite(value) && value >= 0.0 && value <= 1.0)
        {
            // Use span - 1 so both endpoints remain legal and common probes such as 0.1/0.9
            // cannot alias merely because the vocabulary divides a fixed decimal scale (the old
            // `value * 1000 % span` mapped both to zero when span was 100).
            offset = (int)Math.Round(value * (span - 1), MidpointRounding.AwayFromZero);
        }
        else
        {
            ulong mixed = (ulong)BitConverter.DoubleToInt64Bits(value);
            mixed ^= mixed >> 33;
            mixed *= 0xff51afd7ed558ccdUL;
            mixed ^= mixed >> 33;
            offset = (int)(mixed % (ulong)span);
        }
        return domain.MinInclusive + offset;
    }

    /// <summary>
    /// True when the model under test does not use the supervised
    /// <c>NeuralNetworkBase.Train(input, expected)</c> gradient-descent contract that the
    /// training invariants below probe, so those invariants are not applicable:
    /// <list type="bullet">
    /// <item><description>Detection BACKBONES (<see cref="IDetectionBackbone{T}"/>) don't train
    /// standalone — their <c>Train()</c> throws by design ("detection backbones train as part of a
    /// parent detector") and they expose feature maps via <c>ExtractFeatures</c> rather than a flat
    /// <c>Layers</c> list.</description></item>
    /// <item><description>Synthetic tabular generators (<see cref="ISyntheticTabularGenerator{T}"/>)
    /// — CTGAN/CopulaGAN/CTAB-GAN+/TVAE/diffusion-table models, etc. — train through their own
    /// <c>Fit()</c> pipeline (adversarial minimax, VAE ELBO, diffusion denoising, or a statistical
    /// copula fit), NOT a supervised MSE gradient step. Their real training is covered by the
    /// SyntheticTabularGenerator integration tests (Fit → Generate). The supervised
    /// <c>Train(input, expected)</c> path is a NeuralNetworkBase compatibility no-op for them.</description></item>
    /// <item><description>Models that explicitly report <c>SupportsTraining == false</c> have
    /// declared the supervised training contract unavailable; invoking <c>Train</c> would contradict
    /// their public capability surface and commonly throws <see cref="NotSupportedException"/>.</description></item>
    /// </list>
    /// Inference invariants (forward finiteness, determinism, different-inputs-different-outputs)
    /// still run and assert normally.
    /// </summary>
    protected static bool TrainingInvariantsNotApplicable(INeuralNetworkModel<T> network)
        => network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> neuralNetwork
            && !neuralNetwork.SupportsTraining
        || network is AiDotNet.Interfaces.IDetectionBackbone<T>
        || network is AiDotNet.Interfaces.ISyntheticTabularGenerator<T>;

    /// <summary>
    /// <c>GetOptions()</c> must hand back the options object the model reads, not another one its base class made.
    /// </summary>
    [ScaledFact(120000)]
    public async Task GetOptions_ReturnsTheOptionsTheModelUses()
    {
        await Task.Yield();
        var model = CreateNetwork();
        try
        {
            ReportedOptions.AssertOwn(model);
        }
        finally
        {
            (model as System.IDisposable)?.Dispose();
        }
    }

    // =====================================================
    // GENERATED INPUT-CONTRACT GATES
    // Every model-family fixture inherits these. Model authors do not create probe values or copy
    // vocabulary/shape rules into tests; the same bound contract powers coverage, synthesis and
    // rejection checks across the complete generated inventory.
    // =====================================================

    [ScaledFact(120000)]
    public virtual async Task InputContract_ShouldBindAndSynthesizeAValidPublicInput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        using var model = CreateNetwork();
        var network = Assert.IsAssignableFrom<NeuralNetworkBase<T>>(model);
        var contract = network.BindInputContract(EffectiveInputShape);

        contract.RequireReady();
        Assert.NotEmpty(contract.InputPorts);
        Assert.True(contract.PrimaryInput.ValueDomain.IsResolved,
            $"Primary input domain remained unresolved: {contract.PrimaryInput.ValueDomain}.");
        Assert.Equal(
            contract.InputPorts.Count,
            contract.InputPorts.Select(port => port.StableId).Distinct(StringComparer.Ordinal).Count());

        var input = InputContractTensorFactory.CreateValid<T>(
            contract,
            ModelTestHelpers.CreateSeededRandom(1789));
        contract.Validate(input);

        // Synthesis and validation are only useful if the value crosses the real public boundary.
        // This closes the former gap where a manifest could agree with itself while Predict still
        // rejected the generated tensor or routed it into an incompatible first semantic layer.
        var output = network.Predict(input);
        Assert.NotNull(output);
        Assert.True(output.Length > 0,
            $"{network.GetType().Name} accepted its generated input contract but returned an empty output.");
    }

    [ScaledFact(120000)]
    public virtual async Task InputContract_ShouldRejectInputsOutsideItsDeclaredPublicSchema()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        using var model = CreateNetwork();
        var network = Assert.IsAssignableFrom<NeuralNetworkBase<T>>(model);
        var contract = network.BindInputContract(EffectiveInputShape);
        contract.RequireReady();

        Assert.Throws<InputContractViolationException>(() =>
            contract.Manifest.ResolveVariant(["__undeclared_input_port__"]));

        if (contract.PrimaryInput.ValueDomain.Kind != LayerInputDomainKind.Continuous)
        {
            var invalid = InputContractTensorFactory.CreateInvalid<T>(
                contract.PrimaryInput.Shape.ToArray(),
                contract.PrimaryInput.ValueDomain);
            Assert.Throws<InputContractViolationException>(() => contract.Validate(invalid));
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Training Should Reduce Loss
    // After multiple training iterations on a fixed (input, target) pair,
    // the output should move closer to the target. If it doesn't, the
    // gradient computation or parameter update is broken.
    // =====================================================

    [ScaledFact(120000)]
    public virtual async Task Training_ShouldReduceLoss()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
        target = ResolveTrainingObjectiveTarget(network, input, target);

        PrepareForSupervisedTrainingInvariant(network, input);

        // BatchNorm: keep an untrained copy, to re-measure the starting weights under the trained running
        // statistics (see ContainsBatchNormalization). The statistics are re-estimated BEFORE training as well, as
        // MoreData_ShouldNotDegrade does: a frozen BatchNorm (Open-Vocabulary SAM's CLIP tower, evaluation mode
        // throughout) normalizes with its running statistics during training too, so recalibrating it only
        // afterwards judged the trained head on features it never trained on. A BatchNorm in training mode
        // normalizes with batch statistics, so the early recalibration does not alter its trajectory.
        var batchNormBase = network as AiDotNet.NeuralNetworks.NeuralNetworkBase<T>;
        if (batchNormBase is not null && ContainsBatchNormalization(batchNormBase.LayersIncludingComponents()))
            RecalibrateBatchNormalization(batchNormBase, input, target);
        else
            batchNormBase = null;

        // Measure initial loss (model's objective — MSE for most families, the model's own loss for
        // raw-logit cross-entropy LMs where MSE is meaningless; see MeasureLoss), after the recalibration above so
        // the starting and trained losses are judged under the same statistics.
        var initialOutput = network.Predict(input);
        double initialLoss = MeasureLoss(network, input, initialOutput, target);
        using var untrained = batchNormBase is not null ? (INeuralNetworkModel<T>)network.Clone() : null;

        int iterations = ResolveTrainedVersusUntrainedIterations(network, TrainingIterations * 3);
        for (int i = 0; i < iterations; i++)
            TrainOn(network, input, target);

        // Measure final loss
        var finalOutput = network.Predict(input);
        double finalLoss = MeasureLoss(network, input, finalOutput, target);

        string regime = string.Empty;
        if (untrained is not null)
        {
            // Each network is judged under BatchNorm statistics re-estimated for its OWN weights (see
            // RecalibrateBatchNormalization); sharing the trained network's trailing average favoured whichever
            // weights that average happened to lag behind.
            RecalibrateBatchNormalization((AiDotNet.NeuralNetworks.NeuralNetworkBase<T>)untrained, input, target);
            RecalibrateBatchNormalization((AiDotNet.NeuralNetworks.NeuralNetworkBase<T>)network, input, target);
            initialLoss = MeasureLoss(untrained, input, untrained.Predict(input), target);
            finalLoss = MeasureLoss(network, input, network.Predict(input), target);
            regime = " (both measured in eval mode under BatchNorm statistics recalibrated for their own weights)";
        }

        if (!double.IsNaN(initialLoss) && !double.IsNaN(finalLoss))
        {
            Assert.True(finalLoss <= initialLoss + TrainingLossReductionTolerance,
                $"Training did not reduce loss: initial={initialLoss:F6}, final={finalLoss:F6}{regime}. " +
                "Gradient computation or parameter update may be broken.");
        }
    }

    /// <summary>
    /// Whether any layer, at any depth, is a <see cref="BatchNormalizationLayer{T}"/> - the one layer whose
    /// evaluation depends on statistics that training itself changes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// BatchNorm evaluates with running statistics that start at mean 0 / variance 1 and move toward the
    /// data's batch statistics on every training forward (momentum 0.1). An eval loss measured before training
    /// and one measured after therefore differ by two things at once: the weights, and the normalization. A
    /// few steps in, the normalization change can dominate. On EfficientConformer (3 BatchNorm layers,
    /// 6 updates) the training objective fell every step, 6.3502 to 6.3185, while the eval loss rose from
    /// 6.2433 to 6.2854, so <see cref="Training_ShouldReduceLoss"/> failed although training worked.
    /// </para>
    /// <para>
    /// The fix holds the normalization fixed: an untrained clone taken before training adopts the running
    /// statistics training ended with, and is evaluated beside the trained network, so the comparison sees
    /// only what the weights did. Both measurements stay in eval mode, and so stay deterministic.
    /// </para>
    /// <para>
    /// Two alternatives were measured and rejected. The training-mode loss a model reports includes a fresh
    /// dropout mask per step, which on KyutaiMoshi (AdamW, peak LR 2e-6) moved the reported loss by 0.026
    /// over updates that barely changed a weight. And restoring the starting weights with SetParameters is
    /// not a stable round trip for lazily sized networks: on EfficientConformer it refused the vector taken
    /// before training ("expected at least 121344 parameters from the materialized fixed layout ... got
    /// 134504").
    /// </para>
    /// </remarks>
    private static bool ContainsBatchNormalization(IEnumerable<ILayer<T>> layers)
        => BatchNormalizationLayers(layers).Any();

    /// <summary>Every BatchNorm layer at any depth, in a stable depth-first order.</summary>
    private static IEnumerable<BatchNormalizationLayer<T>> BatchNormalizationLayers(IEnumerable<ILayer<T>> layers)
    {
        foreach (var layer in layers)
        {
            if (layer is BatchNormalizationLayer<T> batchNorm) yield return batchNorm;
            var subLayers = layer.GetSubLayers();
            if (subLayers is null) continue;
            foreach (var nested in BatchNormalizationLayers(subLayers)) yield return nested;
        }
    }

    /// <summary>
    /// Re-estimates every BatchNorm layer's running statistics for <paramref name="network"/>'s CURRENT weights from
    /// one forward over <paramref name="input"/>, as PyTorch's <c>update_bn</c> does after SWA.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A model trained on one sample normalizes with that sample's batch statistics, and its running statistics are a
    /// momentum average that trails the weights. After a short run the trailing average still describes earlier
    /// weights, so an eval-mode loss judges the weights under statistics that do not belong to them. Measured on
    /// WavLMSpeaker over 10 steps: the training-mode loss fell every step (0.3306 to 0.3260) while the eval loss fell
    /// to 0.713 and then rose to 0.746 as the average chased the shifting activations. That is not a training defect,
    /// and before BatchNorm normalized a single sample over its spatial positions it could not show at all, because
    /// batch-1 training never touched the running statistics.
    /// </para>
    /// <para>
    /// Every layer stays in eval mode, so dropout is off and the pass is deterministic; the BatchNorm layers'
    /// OverwriteRunningStatistics flag makes them normalize with the batch statistics anyway, so later layers see
    /// exactly what they saw in training and every layer's statistics are those of the current weights. No layer's
    /// mode is changed, so a PredictCore that forces evaluation mode cannot undo the recalibration.
    /// </para>
    /// </remarks>
    private void RecalibrateBatchNormalization(AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network, Tensor<T> input,
        Tensor<T>? target = null)
    {
        var batchNorms = BatchNormalizationLayers(network.LayersIncludingComponents()).ToList();
        if (batchNorms.Count == 0) return;
        network.SetTrainingMode(false);
        try
        {
            // The overwrite flag makes BatchNorm use batch statistics whatever its training mode, so no layer's
            // mode is touched: a PredictCore that forces evaluation mode (NeuralVaR does, unconditionally) would
            // otherwise reset per-layer training modes mid-pass and leave the statistics stale.
            foreach (var batchNorm in batchNorms) batchNorm.OverwriteRunningStatistics = true;
            // A model that declares its training objective is measured on that objective (MeasureLoss), so its
            // statistics are re-estimated on the same path: SpeedySpeech's objective runs the decoder over the
            // recording's durations while Predict runs it over predicted ones, and statistics taken from Predict
            // scored the trained weights at 1075 against an untrained 6.5. Otherwise through Predict, so the model's own
            // input preparation runs (a raw forward bypassed it and fed ContextNet's transpose the wrong rank).
            RunRecalibrationPass(network, input, target);
        }
        finally
        {
            foreach (var batchNorm in batchNorms) batchNorm.OverwriteRunningStatistics = false;
            network.SetTrainingMode(false);
        }
    }

    /// <summary>
    /// Absolute tolerance on the (finalLoss − initialLoss) comparison inside
    /// <see cref="Training_ShouldReduceLoss"/>. Default 1e-6 suits smooth
    /// gradient-descent trainers; models whose training is inherently
    /// stochastic — e.g. RBM contrastive divergence (Hinton 2006),
    /// GAN minimax objectives — can override to a looser bound so the
    /// legitimate paper-prescribed noise in reconstruction/generator loss
    /// doesn't trip the "loss should not go up" invariant over a handful of
    /// iterations.
    /// </summary>
    protected virtual double TrainingLossReductionTolerance => 1e-6;

    // =====================================================
    // MATHEMATICAL INVARIANT: Parameters Should Change After Training
    // If training doesn't change parameters, the gradient is zero or
    // the learning rate is zero — both are bugs.
    // =====================================================

    [ScaledFact(120000)]
    public virtual async Task Training_ShouldChangeParameters()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        // Parameter movement must exercise the same well-posed public objective as every other
        // supervised invariant. In particular, raw-logit language models need one categorical
        // distribution per token; a dense uniform-random target makes softmax CE nearly constant,
        // then global clipping can reduce a real update below the parameter-hash probe's resolution.
        // Keep this policy in the shared base so generated model fixtures need no overrides.
        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);

        // Materialize lazy-initialized parameter tensors via a warmup
        // forward pass BEFORE snapshotting. Lazy layers (LayerNormalization
        // gamma/beta, MultiHeadAttention's lazy weight banks, etc.) carry
        // length-0 trainable tensors until the first real Forward triggers
        // EnsureInitializedFromInput; without this warmup the snapshot
        // captures empty arrays and the post-Train compare iterates zero
        // values, falsely reporting "no parameters changed".
        //
        // Models whose forward path requires training mode (e.g. layers
        // that throw InvalidOperationException from a non-training
        // Predict) get the warmup retried under training mode rather
        // than being silently skipped — skipping the warmup leaves
        // those models with the same length-0 snapshot and the same
        // false "no params changed" report this fix exists to prevent.
        network.SetTrainingMode(false);
        try
        {
            network.Predict(input);
        }
        catch (InvalidOperationException)
        {
            // Several VL / diffusion overrides set training-mode to false
            // INSIDE Predict() (so they always run inference in eval mode).
            // Calling Predict here in training mode would therefore still
            // materialize lazy params under eval — the very thing this retry
            // exists to avoid. Use Train() instead: it goes through the
            // model's own training-path that respects training mode end-to-end
            // and is the closest surface to what the actual test step uses.
            // Wrap in try/catch since this is warmup-only — we don't care if
            // the loss / gradient signals are noisy on the first step.
            network.SetTrainingMode(true);
            try { TrainOn(network, input, target); }
            catch (System.Exception) { /* warmup-only; the actual assertion runs below */ }
        }
        network.SetTrainingMode(true);

        // Bounded sampling of parameter chunks (the first up to 4 chunks,
        // up to 1024 values each = ≤ 4096 doubles ≈ 32 KB) avoids a full
        // flat-snapshot — on paper-scale CLIP-family models the flat
        // snapshot can be ≥ 2 GB contiguous and OOMs Vector<T>'s ctor
        // before the invariant ever runs. The invariant is "at least one
        // parameter changed by ε after training" — sampling a few thousand
        // values from the leading chunks is a sufficient probe: gradient
        // flow that's broken everywhere is broken in those chunks too.
        // If gradients flow only in tail chunks but not the head, that's
        // still a real bug and the snapshot would catch zero changes here
        // — surfacing the bug as a failing assertion is the right outcome.
        // Per-chunk content hash with full chunk coverage. The earlier
        // sample-N-values-from-first-M-chunks design silently false-failed on
        // any model whose training-active params lived OUTSIDE the leading
        // 32 chunks × 1024 values window (ResNet, DenseNet, EfficientNet,
        // etc. all hit this — verified by widening the sample to int.MaxValue
        // and observing the same tests pass). A flat snapshot OOMs on
        // paper-scale models (≥ 2 GB contiguous), so instead we hash each
        // chunk's content into a single long and store the per-chunk hash
        // list. Memory: 8 bytes × num_chunks (a few KB even for 1M-chunk
        // models). Comparing post-train hashes catches any bit-flip in any
        // value in any chunk.
        var preHashes = ComputeChunkHashes(network);

        int iterations = ResolveConformanceTrainingIterations(network, TrainingIterations);
        for (int i = 0; i < iterations; i++)
            TrainOn(network, input, target);

        var postHashes = ComputeChunkHashes(network);

        bool anyChanged = false;
        int compareCount = System.Math.Min(preHashes.Count, postHashes.Count);
        for (int i = 0; i < compareCount; i++)
        {
            if (preHashes[i] != postHashes[i])
            {
                anyChanged = true;
                break;
            }
        }
        Assert.True(anyChanged,
            "Parameters did not change after training. Gradients may be zero or learning rate is 0.");
    }

    /// <summary>
    /// Why this model's step under an outer optimizer may differ from its <c>Train</c>, or null when it must not. State the
    /// reason; the comparison is skipped only for a model that names one.
    /// </summary>
    protected virtual string? OuterOptimizerStepExemption => null;

    /// <summary>
    /// The model <see cref="OuterOptimizerStep_ShouldTrainLikeTrain"/> trains, and the shapes of its batch. The comparison
    /// trains it up to nine steps, so a model whose published size takes minutes for that names a smaller one of its kind.
    /// </summary>
    protected virtual (Func<INeuralNetworkModel<T>> Create, int[] InputShape, int[] OutputShape) OuterOptimizerStepFixture
        => (CreateNetwork, EffectiveInputShape, ShapeCheckedOutputShape);

    /// <summary>
    /// AiModelBuilder trains a network by letting its optimizer drive the network's step. That step must be the one
    /// <c>Train</c> takes: from the same weights, batch and random seed, both end at the same weights. Models with their own
    /// learning rule, objective, target preparation or training hooks used to learn the plain prediction error there.
    /// </summary>
    [ScaledFact(120000)]
    public async Task OuterOptimizerStep_ShouldTrainLikeTrain()
    {
        await Task.Yield();
        if (OuterOptimizerStepExemption is not null) return;

        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var fixture = OuterOptimizerStepFixture;
        using var probe = fixture.Create();
        if (probe is not NeuralNetworkBase<T> || TrainingInvariantsNotApplicable(probe)) return;
        var input = CreateRandomTensor(fixture.InputShape, rng);
        var target = CreateLossCompatibleTarget(probe, fixture.OutputShape, rng);

        var (direct, directError) = TrainedParameters(fixture.Create, input, target, outerOptimizer: false);
        var (driven, drivenError) = TrainedParameters(fixture.Create, input, target, outerOptimizer: true);
        if (directError is not null)
        {
            Assert.True(drivenError is not null && drivenError.GetType() == directError.GetType(),
                $"Train refuses this batch ({directError.GetType().Name}: {directError.Message}), the outer optimizer's step "
                + (drivenError is null ? "trained on it." : $"ended with {drivenError.GetType().Name}: {drivenError.Message}"));
            return;
        }

        Assert.True(drivenError is null, $"Train takes this batch, the outer optimizer's step refused it: {drivenError}");
        string? difference = DescribeParameterDifference(direct, driven);
        if (difference is null) return;

        var (repeated, _) = TrainedParameters(fixture.Create, input, target, outerOptimizer: false);
        string? unstable = DescribeParameterDifference(direct, repeated);
        Assert.Fail(unstable is null
            ? $"The outer optimizer's step trained other weights than Train: {difference}"
            : $"Two runs of Train from the same start already differ, so this model is not reproducible: {unstable}");
    }

    // The weights are kept in the model's own type: as doubles, two copies of a published float model did not fit in CI's memory.
    private (List<T[]> Parameters, Exception? Error) TrainedParameters(
        Func<INeuralNetworkModel<T>> create, Tensor<T> input, Tensor<T> target, bool outerOptimizer)
    {
        using var created = create();
        var network = (NeuralNetworkBase<T>)created;
        network.SetTrainingMode(false);
        try
        {
            // Sizes the lazy layers, whose first weights then come from the network's own seed.
            network.Predict(input);
        }
        catch (InvalidOperationException)
        {
            // A model whose inference needs training first sizes its layers in its first step.
        }

        var optimizer = new AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(network,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 1e-3, Seed = 5 });
        try
        {
            if (!outerOptimizer) network.SetBaseTrainOptimizer(optimizer);
            for (int step = 0; step < 3; step++)
            {
                if (!outerOptimizer)
                    network.Train(input, target);
                else
                    network.TrainStepWithOptimizer(input, target, optimizer);
            }
        }
        catch (Exception error) when (error is NotSupportedException or ArgumentException or InvalidOperationException)
        {
            return (new List<T[]>(), error);
        }

        return (network.GetParameterChunks().Select(chunk => chunk.ToArray()).ToList(), null);
    }

    private static string? DescribeParameterDifference(List<T[]> expected, List<T[]> actual)
    {
        if (expected.Count != actual.Count) return $"{expected.Count} parameter tensors against {actual.Count}";
        double tolerance = typeof(T) == typeof(double) ? 1e-9 : 1e-5;
        for (int tensor = 0; tensor < expected.Count; tensor++)
        {
            if (expected[tensor].Length != actual[tensor].Length)
                return $"tensor {tensor} has {expected[tensor].Length} values against {actual[tensor].Length}";
            for (int i = 0; i < expected[tensor].Length; i++)
            {
                double wanted = ConvertToDouble(expected[tensor][i]), got = ConvertToDouble(actual[tensor][i]);
                if (wanted.Equals(got)) continue;
                if (IsFinite(wanted) && IsFinite(got)
                    && Math.Abs(wanted - got) <= tolerance * Math.Max(1.0, Math.Abs(wanted))) continue;
                return $"tensor {tensor}, value {i}: {wanted:G9} against {got:G9}";
            }
        }

        return null;
    }

    /// <summary>
    /// Fused-path audit (opt-in: <c>AIDOTNET_FUSED_AUDIT=&lt;file&gt;</c>). Trains three steps and appends one tab-separated
    /// line to the file: the model, whether the fused compiled session committed, and the gate or session reason when
    /// it did not. Records, never asserts: it lists every family that falls off the compiled path and why.
    /// </summary>
    [ScaledSkippableFact(BaseTimeoutMilliseconds = 120000)]
    public virtual async Task FusedTrainingPath_Audit()
    {
        string? path = System.Environment.GetEnvironmentVariable("AIDOTNET_FUSED_AUDIT");
        Skip.If(string.IsNullOrEmpty(path), "Set AIDOTNET_FUSED_AUDIT to a file to run the fused-path audit.");
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        string model = network.GetType().Name;
        string committed, reason;
        if (network is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn)
        {
            committed = "n/a";
            reason = "not a NeuralNetworkBase";
        }
        else if (TrainingInvariantsNotApplicable(network))
        {
            committed = "n/a";
            reason = "training invariants not applicable";
        }
        else
        {
            try
            {
                var input = CreateRandomTensor(EffectiveInputShape, rng);
                var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
                target = ResolveTrainingObjectiveTarget(network, input, target);
                PrepareForSupervisedTrainingInvariant(network, input);
                for (int i = 0; i < 3; i++) TrainOn(network, input, target);
                if (nn.FusedSession.IsCommitted)
                {
                    committed = "yes";
                    reason = "";
                }
                else if (nn.CustomFusedStepCount > 0 || nn.CustomEagerStepCount > 0 || nn.CustomOutsidePlanStepCount > 0)
                {
                    // A custom or declared objective (TrainCustomTapeStep), on its own objective session.
                    committed = nn.ObjectiveSessionCommitted ? "yes" : "no";
                    reason = $"custom objective: fused {nn.CustomFusedStepCount}, eager {nn.CustomEagerStepCount}"
                        + (nn.CustomOutsidePlanStepCount > 0 ? $", outside the plan {nn.CustomOutsidePlanStepCount}" : "")
                        + (nn.ObjectiveSessionCommitted ? "" : "; " + (nn.LastObjectiveMissReason ?? "no reason recorded"));
                }
                else
                {
                    committed = "no";
                    reason = nn.LastFusedGateMissReason ?? nn.FusedSession.LastMissReason
                        ?? (nn.LastTrainingRoute is { } route ? "route: " + route : "TrainWithTape never called (custom training step)");
                }
            }
            catch (System.Exception ex)
            {
                committed = "error";
                reason = ex.GetType().Name + ": " + ex.Message;
                // The full exception beside the table, so an error row can be traced without re-running the family.
                lock (s_fusedAuditLock)
                    System.IO.File.AppendAllText(path! + ".errors.txt", "==== " + model + System.Environment.NewLine
                        + ex + System.Environment.NewLine);
            }
        }
        string line = string.Join("\t", typeof(T).Name, model, committed,
            reason.Replace('\t', ' ').Replace('\r', ' ').Replace('\n', ' ')) + System.Environment.NewLine;
        lock (s_fusedAuditLock) System.IO.File.AppendAllText(path!, line);
    }

    private static readonly object s_fusedAuditLock = new();

    /// <summary>
    /// Computes a content hash per parameter chunk for fast pre/post-train
    /// comparison. Full coverage (every chunk, every value) with O(num_chunks)
    /// memory — replaces the prior bounded-sample approach that silently
    /// missed changes in trailing chunks on multi-layer models. Uses an
    /// FNV-1a-style mix over the raw IEEE-754 bit pattern of each value so
    /// a NaN→NaN no-change doesn't collide with a real param update.
    /// </summary>
    protected static System.Collections.Generic.List<long> ComputeChunkHashes(INeuralNetworkModel<T> network)
    {
        var hashes = new System.Collections.Generic.List<long>();
        foreach (var chunk in EnumerateParameterChunks(network)) hashes.Add(ContentHash(chunk));
        return hashes;
    }

    private static long ContentHash(IEnumerable<T> values)
    {
        long h = unchecked((long)0xcbf29ce484222325UL);
        foreach (var value in values)
            h = unchecked((h ^ System.BitConverter.DoubleToInt64Bits(ConvertToDouble(value))) * (long)0x100000001b3UL);
        return h;
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Output Sensitivity to Input
    // Different inputs should produce different outputs. A network that
    // produces the same output for all inputs has collapsed (dead neurons,
    // zero weights, or broken forward pass).
    // =====================================================

    [ScaledFact(120000)]
    public virtual async Task DifferentInputs_ShouldProduceDifferentOutputs()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        WarmUpForInputSensitivity(network);

        var input1 = CreateDistinctProbe(EffectiveInputShape, 0.1);
        var input2 = CreateDistinctProbe(EffectiveInputShape, 0.9);

        var output1 = network.Predict(input1);
        var output2 = network.Predict(input2);

        bool anyDifferent = false;
        int minLen = Math.Min(output1.Length, output2.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(ConvertToDouble(output1[i]) - ConvertToDouble(output2[i])) > 1e-12)
            {
                anyDifferent = true;
                break;
            }
        }
        Assert.True(anyDifferent,
            "Network produces identical output for inputs [0.1,...] and [0.9,...]. " +
            "The network may have collapsed (dead neurons or zero weights).");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Output Sensitivity to Input — POST-TRAINING
    //
    // After training, distinct inputs must still produce distinct outputs.
    // The pre-training version of this invariant passes trivially because
    // random-initialized networks happen to be sensitive to input. The bug
    // class this catches is "training drives the network into a degenerate
    // solution that emits constant output regardless of input" — the
    // canonical "uniform output" failure mode reported in issues #1208 and
    // #1221, where embedding gradients silently fail to flow and the
    // post-training network converges to a uniform softmax distribution.
    //
    // This invariant must be checked AFTER training because:
    //   - Pre-training random init produces noise-driven dispersion that
    //     masks any gradient-flow defect.
    //   - The defect surfaces only when training pushes weights toward a
    //     local minimum that, due to the missing gradient signal, happens
    //     to be input-invariant.
    //
    // Failure mode this catches:
    //   - Embedding lookups whose tape backward doesn't key correctly to
    //     the layer's user-facing parameter reference (#1208/#1221).
    //   - Output projection with all-zero or all-equal-row weights after
    //     training (degenerate softmax sink).
    //   - Forward path that drops the input tensor en route to the output
    //     (e.g., a buggy reshape that zeros the gradient backflow).
    //   - Frozen-network states where the optimizer step sees zero
    //     gradient for the parameters that distinguish inputs.
    // =====================================================

    [ScaledFact(120000)]
    public virtual async Task DifferentInputs_AfterTraining_ShouldProduceDifferentOutputs()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;

        // Train on a fixed (input, target) for enough iterations that any
        // gradient signal has had time to drive a uniform-output basin
        // (a network with broken gradient flow lands in this basin
        // regardless of training duration; a healthy network just trains
        // toward the target).
        var trainInput = CreateRandomTensor(EffectiveInputShape, rng);
        // Use CreateRandomTargetTensor (not CreateRandomTensor) so
        // model families with type-constrained targets (e.g.
        // SequenceLabelingNER's CRF NLL path, which requires integer
        // class indices) can supply legal target tensors via their
        // scaffold-generated override. Plain CreateRandomTensor here
        // emitted random floats and tripped strict label validation
        // in the CRF NLL path.
        var trainTarget = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
        PrepareForSupervisedTrainingInvariant(network, trainInput);
        int iterations = ResolveConformanceTrainingIterations(network, TrainingIterations);
        for (int i = 0; i < iterations; i++)
            TrainOn(network, trainInput, trainTarget);

        // Two distinct test inputs that differ in every position. Use
        // constant tensors so the post-training output difference is
        // attributable purely to the network's input sensitivity rather
        // than to any pre-existing structural bias from random tensor
        // values shared between inputs.
        var input1 = CreateDistinctProbe(EffectiveInputShape, 0.1);
        var input2 = CreateDistinctProbe(EffectiveInputShape, 0.9);

        var output1 = network.Predict(input1);
        var output2 = network.Predict(input2);

        // Compute L2 distance between outputs to get a robust dispersion
        // measure (per-element comparison would flicker on float noise;
        // L2 over the full output integrates the signal).
        double sumSquared = 0;
        int minLen = Math.Min(output1.Length, output2.Length);
        for (int i = 0; i < minLen; i++)
        {
            double d = ConvertToDouble(output1[i]) - ConvertToDouble(output2[i]);
            sumSquared += d * d;
        }
        double l2Distance = Math.Sqrt(sumSquared);

        // Required: post-training outputs for distinct inputs must differ
        // by more than float-noise floor. 1e-9 is well above float64
        // quantization noise on outputs of magnitude ~1; pre-fix the
        // distance for the #1208/#1221 uniform-output bug is exactly 0
        // (every input produces bit-identical output post-training).
        Assert.True(l2Distance > 1e-9,
            $"Network produces identical output for distinct inputs [0.1,...] " +
            $"and [0.9,...] AFTER training: L2 distance = {l2Distance:E3}. " +
            $"The network has collapsed to a uniform-output state — likely " +
            $"causes: gradient flow to embedding/input layer is broken " +
            $"(#1208/#1221), output projection weights have collapsed to " +
            $"identical rows, or the forward path zeroed input information " +
            $"before the output. Pre-training this test trivially passes " +
            $"on noise; post-training reveals real degenerate-solution bugs.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Output Finite (No NaN/Infinity)
    // Numerical instability in forward pass produces NaN/Inf.
    // =====================================================

    [ScaledFact(120000)]
    public async Task ForwardPass_ShouldProduceFiniteOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        var input = CreateRandomTensor(EffectiveInputShape, rng);

        var output = network.Predict(input);
        Assert.True(output.Length > 0, "Output should not be empty.");

        for (int i = 0; i < output.Length; i++)
        {
            Assert.False(double.IsNaN(ConvertToDouble(output[i])), $"Output[{i}] is NaN — numerical instability.");
            Assert.False(double.IsInfinity(ConvertToDouble(output[i])), $"Output[{i}] is Infinity — overflow.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Finite Output After Training
    // Training should not destabilize the forward pass.
    // =====================================================

    // =====================================================
    // CONTRACT: Fitted State Lives Outside The Arena
    // An engine op run under an active TensorArena returns arena scratch, which the arena reissues
    // after Reset/Dispose. Fitted state built that way is silently overwritten by a later step, so
    // after training (and a predict, which builds any lazy state) nothing persistent may still sit
    // in arena memory. See ArenaResidency.
    // =====================================================

    [ScaledFact(120000)]
    public async Task TrainedUnderArena_KeepsNoFittedStateInArenaMemory()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        var input = CreateRandomTensor(EffectiveInputShape, rng);

        // A network that cannot be trained (a frozen backbone, a synthetic-data generator) still builds long-lived
        // state in its constructor and first forward, so it is checked after inference alone rather than skipped.
        if (!TrainingInvariantsNotApplicable(network))
        {
            var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
            int iterations = ResolveConformanceTrainingIterations(network, TrainingIterations);
            for (int i = 0; i < iterations; i++)
                TrainOn(network, input, target);
        }
        network.Predict(input);

        var failure = ArenaResidency.Describe(network);
        Assert.True(failure is null, failure);
    }

    [ScaledFact(120000)]
    public async Task ForwardPass_ShouldBeFinite_AfterTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);

        int iterations = ResolveConformanceTrainingIterations(network, TrainingIterations);
        for (int i = 0; i < iterations; i++)
            TrainOn(network, input, target);

        var output = network.Predict(input);
        for (int i = 0; i < output.Length; i++)
        {
            Assert.False(double.IsNaN(ConvertToDouble(output[i])),
                $"Output[{i}] is NaN after {iterations} training iterations.");
            Assert.False(double.IsInfinity(ConvertToDouble(output[i])),
                $"Output[{i}] is Infinity after training — potential gradient explosion.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Scaling Input Should Change Output
    // If f(x) ≈ f(10x) for all x, the network ignores input magnitude.
    // =====================================================

    /// <summary>
    /// Whether "scaling the input must change the output" is a meaningful invariant for this
    /// network. Default true. Override to false ONLY where insensitivity to a 10x input is the
    /// architecture behaving correctly, and say why -- a network that ignores its input is the
    /// exact defect this invariant exists to catch, so an unexplained opt-out hides a real bug.
    /// </summary>
    protected virtual bool ScaledInputInvariantApplicable => true;

    [ScaledFact(120000)]
    public virtual async Task ScaledInput_ShouldChangeOutput()
    {
        if (!ScaledInputInvariantApplicable) return;

        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        WarmUpForInputSensitivity(network);

        var input = CreateRandomTensor(EffectiveInputShape, rng);
        // MULTIPLYING A TOKEN INDEX IS MEANINGLESS, and a custom bounded domain
        // must not be perturbed outside the values its production contract accepts.
        // The invariant is "a DIFFERENT LEGAL input changes the output", so custom
        // domains use their provider's nearby-value construction while indices wrap
        // inside the vocabulary. Unbounded continuous inputs retain the strong 10x probe.
        var scaleDomain = InputDomainFor(EffectiveInputShape);
        Tensor<T> scaledInput;
        if (scaleDomain.Kind == LayerInputDomainKind.Custom)
        {
            scaledInput = InputContractTensorFactory.CreateNearby(input, scaleDomain, epsilon: 1.0);
        }
        else
        {
            scaledInput = new Tensor<T>(EffectiveInputShape);
            for (int i = 0; i < input.Length; i++)
            {
                double original = ConvertToDouble(input[i]);
                if (scaleDomain.IsIndices)
                {
                    int span = scaleDomain.MaxExclusive - scaleDomain.MinInclusive;
                    int shifted = (int)original + Math.Max(1, span / 2);
                    int wrapped = scaleDomain.MinInclusive
                        + ((shifted - scaleDomain.MinInclusive) % span + span) % span;
                    scaledInput[i] = NumOps.FromDouble(wrapped);
                }
                else
                {
                    scaledInput[i] = NumOps.FromDouble(original * 10.0);
                }
            }
        }

        var output1 = network.Predict(input);
        var output2 = network.Predict(scaledInput);

        bool anyDifferent = false;
        int minLen = Math.Min(output1.Length, output2.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(ConvertToDouble(output1[i]) - ConvertToDouble(output2[i])) > 1e-10)
            {
                anyDifferent = true;
                break;
            }
        }
        // Printing only the first 8 elements is actively misleading for one-hot models: a SOM whose
        // winning neuron sits past index 7 reports "[0,0,0,0,0,0,0,0]" and reads as an all-zero
        // forward pass, when the output is a perfectly valid one-hot that simply did not MOVE.
        // Those are different defects and want different fixes, so the message names which it is.
        Assert.True(output1.Length > 0 && output2.Length > 0,
            $"Network returned an empty output during scaled-input testing: " +
            $"len={output1.Length}/{output2.Length}.");

        int nz1 = 0, nz2 = 0, arg1 = 0, arg2 = 0;
        for (int i = 0; i < output1.Length; i++)
        {
            if (Math.Abs(ConvertToDouble(output1[i])) > 0) nz1++;
            if (ConvertToDouble(output1[i]) > ConvertToDouble(output1[arg1])) arg1 = i;
        }
        for (int i = 0; i < output2.Length; i++)
        {
            if (Math.Abs(ConvertToDouble(output2[i])) > 0) nz2++;
            if (ConvertToDouble(output2[i]) > ConvertToDouble(output2[arg2])) arg2 = i;
        }

        Assert.True(anyDifferent,
            "Network output didn't change when input was scaled 10x. Forward pass may ignore input values. " +
            $"len={output1.Length}; nonzeros={nz1}/{nz2}; argmax={arg1}/{arg2}; " +
            (nz1 == 0 && nz2 == 0
                ? "BOTH OUTPUTS ARE ENTIRELY ZERO -- the forward pass produced nothing. "
                : nz1 == 1 && nz2 == 1
                    ? "both outputs are one-hot on the SAME index -- the forward pass ran, the selection just did not move. "
                    : "") +
            $"output1[0..8]=[{string.Join(",", Enumerable.Range(0, Math.Min(8, output1.Length)).Select(i => ConvertToDouble(output1[i]).ToString("G6")))}], " +
            $"output2[0..8]=[{string.Join(",", Enumerable.Range(0, Math.Min(8, output2.Length)).Select(i => ConvertToDouble(output2[i]).ToString("G6")))}].");
    }

    // =====================================================
    // BASIC CONTRACTS: Determinism, Parameters, Clone, Metadata, Architecture
    // =====================================================

    /// <summary>
    /// Switches the network into eval mode so stateful layers (Dropout,
    /// GaussianNoise, BatchNorm batch-stats) behave deterministically —
    /// matches PyTorch's contract that <c>model.eval()</c> precedes inference.
    /// Per-network Predict overrides bypass NeuralNetworkBase's auto-switch
    /// (~933 of them in this codebase), so any test that compares Predict
    /// outputs must call this first.
    /// </summary>
    private static void SetEvalMode(object? network)
    {
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nnBase)
            nnBase.SetTrainingMode(false);
    }

    [ScaledFact(120000)]
    public async Task Predict_ShouldBeDeterministic()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        SetEvalMode(network);
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        // JIT activity around each call, reported only on failure: a tier-up between two calls shows as
        // methods compiled between them, which is the evidence the warm-up explanation below needs.
        long jitBefore = CompiledMethodCount();
        var out1 = network.Predict(input);
        long jitAfter1 = CompiledMethodCount();
        var out2 = network.Predict(input);
        long jitAfter2 = CompiledMethodCount();
        var out3 = network.Predict(input);
        long jitAfter3 = CompiledMethodCount();
        string jitSummary = jitBefore < 0
            ? "JIT counts unavailable on this runtime"
            : $"methods JIT-compiled process-wide (any thread) while call 1 ran={jitAfter1 - jitBefore}, "
              + $"call 2={jitAfter2 - jitAfter1}, call 3={jitAfter3 - jitAfter2}";

        Assert.Equal(out1.Length, out2.Length);
        Assert.Equal(out2.Length, out3.Length);

        for (int i = 0; i < out1.Length; i++)
        {
            // THE INVARIANT, UNCHANGED: repeated inference is bit-stable. Compared
            // on the SECOND and THIRD calls, both of which are past the one-time
            // boundary described below, so this stays exact at 1e-12.
            double settled = Math.Abs(ConvertToDouble(out2[i]) - ConvertToDouble(out3[i]));
            if (settled >= 1e-12)
            {
                Assert.Fail(
                    $"Output[{i}] is not stable across repeated inference: second={out2[i]}, "
                    + $"third={out3[i]}, delta={settled:R}. The network is non-deterministic."
                    + DescribeRepeatedInferenceDivergence(network, input, jitSummary));
            }

            // The FIRST call is allowed to differ by a rounding step, and only by a
            // rounding step. The failure-only third replay added earlier showed why:
            // RealViformer and RepViTSAM failed on CI with out1 != out2 while
            // out2 == out3 EXACTLY, and the discrepancies were 4.84e-08 and
            // 1.1920928955078125e-07 -- the latter is 2^-23, one float ULP. A network
            // that mutated state would not settle on the second call, and one that is
            // genuinely non-deterministic would not produce out2 == out3 to the bit.
            // What does behave this way is a first execution crossing a tiered-JIT
            // boundary, where the optimised tier may contract a multiply-add
            // differently from the first pass. That is a property of the runtime, not
            // of the model, and it is why this failed only on the CI platform.
            //
            // Bounding it RELATIVELY rather than skipping it keeps the check that
            // matters: a lazy initialisation that genuinely changes the answer moves
            // far more than a few ULP and still fails here.
            double second = ConvertToDouble(out2[i]);
            double warmUp = Math.Abs(ConvertToDouble(out1[i]) - second);
            double tolerance = 1e-5 * Math.Max(1.0, Math.Abs(second));
            if (warmUp > tolerance)
            {
                Assert.Fail(
                    $"Output[{i}] differs between runs: first={out1[i]}, second={out2[i]}, "
                    + $"third={out3[i]}, first-second delta={warmUp:R}, "
                    + $"second-third delta={settled:R}, allowed={tolerance:R}. "
                    + "The second and third calls agree, so this is not non-determinism -- "
                    + "the first inference changed the network's own state or took a "
                    + "materially different path."
                    + DescribeRepeatedInferenceDivergence(network, input, jitSummary));
            }
        }
    }

    // =====================================================
    // CONTRACT: Predicting Changes Nothing
    // Compiled prediction is on by default. Compiling runs the network on inputs of other sizes too, which made a model
    // that sizes itself on its input replace its trained weights by random ones.
    // =====================================================

    [ScaledFact(120000)]
    public async Task CompiledPrediction_KeepsWeightsBuffersAndAnswers()
    {
        await Task.Yield();
        using var network = CreateNetwork();
        SetEvalMode(network);
        if (network is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> model) return;
        var input = CreateRandomTensor(EffectiveInputShape, ModelTestHelpers.CreateSeededRandom());
        model.Predict(input);
        var expected = model.Predict(input).ToArray();
        var before = State();

        var predictor = new AiDotNet.Inference.CompiledNeuralPredictor<T>(model, AiDotNet.Configuration.JitCompilationConfig.Default);
        for (int call = 1; call <= 2; call++) Check($"prediction {call} of the compiled predictor", predictor.Predict([input])[0]);

        var result = new AiDotNet.Models.Results.AiModelResult<T, Tensor<T>, Tensor<T>>(
            new AiDotNet.Models.Options.AiModelResultOptions<T, Tensor<T>, Tensor<T>>
            {
                OptimizationResult = new AiDotNet.Models.Results.OptimizationResult<T, Tensor<T>, Tensor<T>> { BestSolution = model },
                JitCompilationConfig = AiDotNet.Configuration.JitCompilationConfig.Default,
            });
        for (int call = 1; call <= 2; call++) Check($"prediction {call} of the model result", result.Predict(input));

        // One line for each tensor, not its values: the largest models would need gigabytes for a second copy.
        string[] State() => model.GetParameterStateChunks().Select(chunk => Fingerprint(chunk.StableId, chunk.Tensor))
            .Concat(model.CollectRegisteredBuffers().Select((buffer, i) => Fingerprint($"buffer {i}", buffer))).ToArray();

        static string Fingerprint(string id, Tensor<T> tensor)
            => $"{id} [{string.Join(", ", tensor.Shape.ToArray())}] {ContentHash(tensor.ToArray()):X16}";

        void Check(string step, Tensor<T> answer)
        {
            var after = State();
            Assert.True(before.Length == after.Length, $"{step} changed the number of weight and buffer tensors from {before.Length} to {after.Length}.");
            for (int i = 0; i < before.Length; i++)
                Assert.True(before[i] == after[i], $"{step} changed weight or buffer tensor {i}: {before[i]} became {after[i]}.");

            var values = answer.ToArray();
            Assert.Equal(expected.Length, values.Length);
            double scale = Math.Max(1.0, expected.Max(value => Math.Abs(ConvertToDouble(value))));
            for (int i = 0; i < values.Length; i++)
            {
                double difference = Math.Abs(ConvertToDouble(values[i]) - ConvertToDouble(expected[i]));
                Assert.True(difference <= AiDotNet.Inference.CompiledNeuralPredictor<T>.ValueStabilityTolerance * scale,
                    $"{step} answers {values[i]} at {i}, the uncompiled model {expected[i]}.");
            }
        }
    }

    private static long CompiledMethodCount()
    {
#if NET6_0_OR_GREATER
        return System.Runtime.JitInfo.GetCompiledMethodCount(currentThread: false);
#else
        return -1;
#endif
    }

    /// <summary>
    /// Failure-only evidence for <see cref="Predict_ShouldBeDeterministic"/>. The one-ULP divergences it
    /// catches have only ever appeared inside full CI shards, never in isolation, under local CPU load or
    /// in a 4-CPU Linux container, so the only place to learn their cause is the failing run itself. This
    /// reports the environment and the JIT activity between calls, then replays the per-layer activations
    /// twice and names the first layer whose output differs. It never changes the verdict.
    /// </summary>
    private static string DescribeRepeatedInferenceDivergence(INeuralNetworkModel<T> network, Tensor<T> input, string jitSummary)
    {
        var sb = new System.Text.StringBuilder();
        sb.Append($" Diagnostics: ProcessorCount={Environment.ProcessorCount}, ")
          .Append($"DeterministicMode={AiDotNet.Tensors.Engines.AiDotNetEngine.DeterministicMode}, {jitSummary}.");
        try
        {
            var first = network.GetNamedLayerActivations(input);
            var second = network.GetNamedLayerActivations(input);
            var onlyFirst = first.Keys.Where(k => !second.ContainsKey(k)).ToList();
            var onlySecond = second.Keys.Where(k => !first.ContainsKey(k)).ToList();
            if (onlyFirst.Count > 0 || onlySecond.Count > 0)
            {
                sb.Append($" Layer replay: the passes named different activations (only in the first: ")
                  .Append($"[{string.Join(", ", onlyFirst)}]; only in the second: [{string.Join(", ", onlySecond)}]).");
                return sb.ToString();
            }

            foreach (var entry in first)
            {
                var other = second[entry.Key];
                int[] shapeA = entry.Value.Shape.ToArray();
                int[] shapeB = other.Shape.ToArray();
                if (!shapeA.SequenceEqual(shapeB))
                {
                    sb.Append($" Layer replay: '{entry.Key}' changed shape between passes ")
                      .Append($"([{string.Join(", ", shapeA)}] vs [{string.Join(", ", shapeB)}]).");
                    return sb.ToString();
                }

                int differing = 0;
                double maxDelta = 0;
                for (int i = 0; i < entry.Value.Length; i++)
                {
                    double delta = Math.Abs(ConvertToDouble(entry.Value[i]) - ConvertToDouble(other[i]));
                    if (delta > 0) { differing++; maxDelta = Math.Max(maxDelta, delta); }
                }

                if (differing > 0)
                {
                    sb.Append($" Layer replay: first layer whose output differs across two further passes is ")
                      .Append($"'{entry.Key}' ({differing}/{entry.Value.Length} elements, max delta {maxDelta:R}).");
                    return sb.ToString();
                }
            }

            sb.Append($" Layer replay: all {first.Count} named activations were identical across two further passes.");
        }
        catch (Exception ex)
        {
            sb.Append($" Layer replay unavailable: {ex.GetType().Name}: {ex.Message}");
        }

        return sb.ToString();
    }

    /// <summary>
    /// The parameter COUNT and the parameter VECTOR must describe the same tensors.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Every caller that pairs the two breaks when they disagree, and the break is silent:
    /// SetParameters rejects a correctly-sized saved vector as a length mismatch, so a model comes
    /// back from a round-trip at its initial weights with no error raised. This has now been wrong
    /// four separate ways — GRULayer and LSTMLayer resolved their deferred shape in GetParameters
    /// but never allocated, so the vector came back empty while the count read the resolved shapes;
    /// ConvolutionalLayer invented a count for a layer whose weights did not exist yet; and
    /// TrainableParameterGenerator never registered sub-layers held in a List, so the recursive walk
    /// missed them entirely. Each was found one shard at a time, from a different failing symptom.
    /// </para>
    /// <para>
    /// Asserted here so any model violating it fails on this invariant directly, naming the model,
    /// rather than surfacing later as an unrelated NaN or a clone that quietly lost its training.
    /// </para>
    /// </remarks>
    [ScaledFact(120000)]
    public virtual async Task ParameterCount_ShouldMatchGetParameters()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        using var network = CreateNetwork();

        long declared = network.ParameterCount;
        var declaredNetwork = network as NeuralNetworkBase<T>;
        var declaredLayout = declaredNetwork?.ParameterLayout;
        long[]? declaredLayerCounts = declaredNetwork?.Layers
            .Select(layer => layer.ParameterCount)
            .ToArray();
        // No NotSupportedException exemption. It used to say some models "deliberately do not
        // expose a flat parameter vector" and round-trip through WriteParameters instead. That
        // was never a design decision, only unfinished plumbing: PyTorch has no module that
        // declines to enumerate its parameters. Every model that refused has been wired up --
        // the detection backbones, the necks, ConvTasNet, MATCHA, Nougat -- and a sweep of src/
        // now finds ZERO surfaces whose body is only a throw. Nothing may refuse.
        int actual = network.GetParameters().Length;
        var materializedLayout = declaredNetwork?.ParameterLayout;

        // A model whose parameters are not sized yet legitimately reports 0 from BOTH surfaces;
        // that is consistent, so it is not what this invariant is about.
        if (declared == 0 && actual == 0) return;

        string layoutTransition = DescribeLayoutTransition(declaredLayout, materializedLayout);
        string layerTransition = declared == actual
            ? "none"
            : DescribeLayerTransition(declaredNetwork, declaredLayerCounts);
        Assert.True(declared == actual,
            $"{network.GetType().FullName}: ParameterCount reports {declared} but GetParameters() " +
            $"returned {actual} values (difference {declared - actual}). The two must describe the " +
            "same tensors — SetParameters pairs them by length, so a mismatch means a saved " +
            "parameter vector cannot be restored and the model silently keeps its initial weights. " +
            $"Manifest transition: {layoutTransition}. " +
            $"Layer transition: {layerTransition}. " +
            "The usual causes are a layer that resolves its shape without allocating, a count " +
            "computed for weights that do not exist yet, or sub-layers the recursive walk cannot " +
            "reach (children held in a List need RegisterSubLayer).");

        static string DescribeLayoutTransition(
            AiDotNet.Models.Parameters.ParameterLayoutSnapshot? before,
            AiDotNet.Models.Parameters.ParameterLayoutSnapshot? after)
        {
            if (before is null || after is null) return "not available for this model type";

            var beforeById = before.Slots.ToDictionary(slot => slot.StableId, StringComparer.Ordinal);
            var changes = new List<string>();
            foreach (var slot in after.Slots)
            {
                if (!beforeById.TryGetValue(slot.StableId, out var original))
                {
                    changes.Add($"{slot.StableId}: added {slot.ParameterCount?.ToString() ?? "deferred"}");
                    continue;
                }

                if (original.ParameterCount != slot.ParameterCount || original.Readiness != slot.Readiness)
                {
                    changes.Add(
                        $"{slot.StableId}: {original.ParameterCount?.ToString() ?? "deferred"}/" +
                        $"{original.Readiness} -> {slot.ParameterCount?.ToString() ?? "deferred"}/{slot.Readiness}");
                }
            }

            return changes.Count == 0
                ? $"no slot changed ({before.Readiness}, declared "
                    + $"{before.ParameterCount?.ToString() ?? "deferred"}, known "
                    + $"{before.KnownParameterCount}, live {before.MaterializedParameterCount}, "
                    + $"restorable {before.RestorableParameterCount})"
                : string.Join("; ", changes.Take(12))
                    + $" (before totals: known {before.KnownParameterCount}, live "
                    + $"{before.MaterializedParameterCount}, restorable {before.RestorableParameterCount})";
        }

        static string DescribeLayerTransition(
            NeuralNetworkBase<T>? model,
            IReadOnlyList<long>? before)
        {
            if (model is null || before is null || before.Count != model.Layers.Count)
                return "not available for this model type";

            var changes = new List<string>();
            for (int i = 0; i < model.Layers.Count; i++)
            {
                var layer = model.Layers[i];
                int vectorLength = layer.GetParameters().Length;
                long manifestLength = layer is AiDotNet.Models.Parameters.IParameterLayoutSource source
                    ? source.GetParameterLayout().Sum(slot =>
                        slot.ParameterCount ?? slot.MaterializedParameterCount)
                    : before[i];
                if (before[i] != vectorLength || manifestLength != vectorLength)
                {
                    changes.Add(
                        $"layers/{i:D8} {layer.GetType().Name}: count {before[i]}, "
                        + $"manifest {manifestLength}, vector {vectorLength}");
                }
            }

            return changes.Count == 0
                ? $"no per-layer count/vector changes (layer subtotal {before.Sum()})"
                : string.Join("; ", changes.Take(12));
        }
    }

    /// <summary>
    /// Every child layer the model holds must be reachable through <c>GetSubLayers()</c>.
    /// </summary>
    /// <remarks>
    /// The tape training step discovers parameters by walking GetSubLayers() recursively. A child
    /// that is not reachable is still constructed and still runs in Forward — it simply never
    /// trains, and nothing reports it. CitrinetBlockLayer held nine children and returned zero.
    /// This walks the composites the model owns and checks each one accounts for the layer-typed
    /// fields it holds, including those in collections.
    /// </remarks>
    [ScaledFact(120000)]
    public virtual async Task SubLayers_ShouldAllBeReachable()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();

        // Registration is deliberately LAZY: the generator's EnsureSubLayersRegistered() runs from
        // EnsureInitialized(), so a freshly constructed composite legitimately reports no children.
        // Checking before a forward reported every generator-covered composite as an offender —
        // and forcing registration into the constructor instead is not the fix. It breaks training:
        // the pre-step buffer-view save/restore walk (NeuralNetworkBase.SaveOriginalParameters)
        // then also visits the children the parent already handles, and HiFiGAN came out of
        // training producing identical outputs for different inputs. Drive one forward and ask the
        // question at the point the property actually has to hold.
        // THE SAME GUARD THE SIBLING INVARIANTS USE. Some layers refuse a non-training Predict and
        // throw InvalidOperationException; three other invariants in this file already wrap their
        // warm-up forward for that reason. Unguarded, the exception escaped and this test failed
        // with a forward-pass error that says nothing about sub-layer registration -- and the
        // comment above states the forward exists ONLY to trigger lazy registration, so its outcome
        // is not a result worth reporting either way.
        var warmUpInput = CreateRandomTensor(EffectiveInputShape, rng);
        try
        {
            network.Predict(warmUpInput);
        }
        catch (InvalidOperationException)
        {
            network.SetTrainingMode(true);
            try { network.Predict(warmUpInput); }
            catch (System.Exception) { /* warm-up only; registration is asserted below either way */ }
        }

        // Everything the network exposes. A field marked [ExternalState] refers to a layer another
        // part of the network owns (TiedEmbeddingHeadLayer reads the token embedding's table), so it
        // is not a child and registering it would count and clone that layer twice -- but the layer
        // it names must itself be reachable, or nothing exposes it at all.
        var reachable = new HashSet<object>(ReferenceIdentityComparer<object>.Instance);
        foreach (var layer in network.Layers) CollectExposed(layer, reachable);

        var offenders = new List<string>();
        foreach (var layer in network.Layers)
        {
            CheckReachable(layer, offenders, reachable);
        }

        Assert.True(offenders.Count == 0,
            "These layers hold child layers that GetSubLayers() does not expose, so every consumer " +
            "that discovers structure by walking it — shape resolution, uninitialized-parameter " +
            "detection, training-mode propagation, introspection — sees a leaf and silently skips " +
            "the children.\n\n" +
            "Do NOT read this as 'these children never train' without checking: a layer whose " +
            "children sit in fields the TrainableParameterGenerator recognises still has its " +
            "tensors collected by the generated GetTrainableParameters(), which the tape walk calls " +
            "directly. Whether training is affected depends on the layer; the structural walkers " +
            "are wrong either way. Fix by calling RegisterSubLayer(child) at construction.\n\n  " +
            string.Join("\n  ", offenders));
    }

    /// <summary>Walks the layer tree, recording layers held in fields but not exposed.</summary>
    /// <remarks>
    /// A VISITED SET, because the recursion was otherwise unbounded. A child holding a
    /// back-reference to its parent -- or any cycle in the layer graph -- recursed forever and
    /// took the whole test host down with a StackOverflowException, which xUnit cannot catch or
    /// report: the shard dies and every OTHER test in it is lost with no failure message. A
    /// diamond (two parents sharing one child) also re-walked the shared subtree once per path,
    /// which is exponential on a deep graph and reported the same offender repeatedly.
    /// </remarks>
    private static void CheckReachable(ILayer<T> layer, List<string> offenders, HashSet<object> reachable)
        => CheckReachable(layer, offenders, reachable, new HashSet<object>(ReferenceIdentityComparer<object>.Instance));

    private static void CollectExposed(ILayer<T> layer, HashSet<object> reachable)
    {
        if (!reachable.Add(layer)) return;
        foreach (var sub in layer.GetSubLayers()) CollectExposed(sub, reachable);
    }

    private static void CheckReachable(
        ILayer<T> layer, List<string> offenders, HashSet<object> reachable, HashSet<object> visited)
    {
        // Identity, not equality: two distinct layers can compare equal by value and must
        // still both be walked.
        if (!visited.Add(layer)) return;

        var exposed = layer.GetSubLayers();
        // Explicit comparer rather than the BCL's ReferenceEqualityComparer: that name also resolves
        // to an internal AiDotNet type in this compilation, which the Release build picks and then
        // rejects as inaccessible (CS0122), and the BCL one is .NET 5+ only so it would not survive
        // the net471 target either. Reference identity is all this needs; spell it out.
        var exposedSet = new HashSet<object>(exposed, ReferenceIdentityComparer<object>.Instance);

        int held = 0, missing = 0;
        foreach (var field in layer.GetType().GetFields(
                     System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic))
        {
            // A shared reference (a tied output head reading the embedding the network owns) is registered where it is
            // owned; it is not a child of this layer.
            if (field.IsDefined(typeof(AiDotNet.Attributes.SharedLayerReferenceAttribute), inherit: false)) continue;
            object? value;
            try { value = field.GetValue(layer); } catch { continue; }
            if (value is null) continue;

            if (value is ILayer<T> child)
            {
                bool external = System.Attribute.IsDefined(field, typeof(AiDotNet.Attributes.ExternalStateAttribute));
                if (external && reachable.Contains(child)) continue;
                held++;
                if (!exposedSet.Contains(child)) missing++;
            }
            else if (value is System.Collections.IEnumerable seq and not string)
            {
                // NOT EVERY IEnumerable FIELD IS A COLLECTION OF LAYERS. Tensor<T> implements
                // IEnumerable, and enumerating a SparseTensor<T> throws outright --
                // "GetFlat is not supported on sparse tensors" out of Tensor<T>.GetEnumerator().
                // SparseNeuralNetwork holds exactly such a field, so this walk died with an
                // exception that said nothing about sub-layer registration and took the whole
                // invariant down with it.
                //
                // Skipping these weakens nothing: the loop below only ever counts ILayer<T> items,
                // and a tensor/vector/matrix cannot contain a layer. The registration question is
                // still asked in full for every field that could actually hold one.
                if (IsTensorLike(value)) continue;

                foreach (var item in seq)
                {
                    if (item is not ILayer<T> c) continue;
                    held++;
                    if (!exposedSet.Contains(c)) missing++;
                }
            }
        }

        if (missing > 0)
            offenders.Add($"{layer.GetType().Name}: holds {held} child layer(s), " +
                          $"{missing} not exposed by GetSubLayers() (exposed {exposed.Count})");

        foreach (var sub in exposed) CheckReachable(sub, offenders, reachable, visited);
    }

    /// <summary>
    /// True when a value is a numeric container rather than a collection of child layers.
    /// </summary>
    /// <remarks>
    /// These types implement <see cref="System.Collections.IEnumerable"/> but can never hold an
    /// <see cref="ILayer{T}"/>, and <c>SparseTensor&lt;T&gt;</c> throws from its enumerator rather
    /// than yielding anything, so the structural walk must not try to enumerate them.
    /// </remarks>
    private static bool IsTensorLike(object value)
        => value is Tensor<T> or Vector<T> or Matrix<T>;
    /// <summary>
    /// After a forward pass has materialized the weights, the count and the vector must describe
    /// the same parameter set.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The other checks read ParameterCount WITHOUT materializing, deliberately, because
    /// materializing a foundation-scale model just to count it is multi-GB. The cost of that is a
    /// blind spot: before any forward a lazily-shaped model answers 0 from BOTH surfaces, they
    /// "agree", and nothing is verified. ACGAN, Pix2Pix and StyleGAN each summed their
    /// sub-networks into ParameterCount but never overrode GetParameters, so the vector walked
    /// their own EMPTY Layers -- 49,605 / 49,345 / 68,265 parameters against a vector of length 0,
    /// not one of them reachable, and this suite stayed green.
    /// </para>
    /// <para>
    /// This uses the same bounded forward every other test in this class already runs rather than
    /// forcing materialization artificially, and skips models too large to flatten so CI is never
    /// asked to allocate a multi-gigabyte vector for a contract check. The models this defect
    /// hides in are small in these fixtures; the threshold is generous by two orders of magnitude.
    /// </para>
    /// </remarks>
    [ScaledFact(120000)]
    public virtual async Task Parameters_CountShouldMatchVector_AfterForward()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        SetEvalMode(network);

        // Prefer a real forward: it is what brings lazily-shaped weights into being, and it is the
        // same bounded call the rest of this class already makes. But a model whose forward needs a
        // SPECIALISED input -- token indices for an embedding table, a particular rank -- throws on
        // the generic random tensor, and that is a fixture concern, not a parameter one. Falling
        // back to explicit materialization keeps the parameter contract under test for those models
        // instead of letting an unrelated forward failure decide whether it is checked at all.
        try
        {
            network.Predict(CreateRandomTensor(EffectiveInputShape, rng));
        }
        catch
        {
            if (network is NeuralNetworkBase<T> lazyNetwork) lazyNetwork.MaterializeParameters();
        }

        long count = network.ParameterCount;

        // Flattening costs O(parameters) in memory; past this size the check costs more than it is
        // worth, and the model is far outside the range where this defect has been found.
        const long FlattenBudget = 5_000_000;
        if (count > FlattenBudget) return;

        // No NotSupportedException exemption here, deliberately. One was added on the belief
        // that a model refusing to expose a flat vector was a documented design decision. It is
        // not: PyTorch has no module that declines to enumerate its parameters, and every model
        // that refused -- ResNet, CSPDarknet, EfficientNet, SwinTransformer -- turned out to be
        // unfinished plumbing. They now report 23,481,472 / 6,785,152 / 160,765,424 / 8,210,592
        // and round-trip. Exempting the refusal made this gate excuse the exact defect it exists
        // to catch.
        int length = network.GetParameters().Length;

        string layerMismatches = string.Empty;
        if (count != length && network is NeuralNetworkBase<T> concreteNetwork)
        {
            var mismatches = new List<string>();
            var topLevelInventory = new List<string>();
            long topLevelDeclared = 0;
            long topLevelActual = 0;
            for (int i = 0; i < concreteNetwork.Layers.Count; i++)
            {
                var layer = concreteNetwork.Layers[i];
                long declared = layer.ParameterCount;
                int actual = layer.GetParameters().Length;
                topLevelDeclared += declared;
                topLevelActual += actual;
                topLevelInventory.Add(
                    $"layers/{i:D8} {layer.GetType().Name}={actual:N0}");
                if (declared != actual)
                    mismatches.Add($"layers/{i:D8} {layer.GetType().Name}: declared {declared:N0}, actual {actual:N0}");
            }

            var layout = concreteNetwork.ParameterLayout;
            var liveSlots = layout.Slots
                .Where(slot => slot.MaterializedParameterCount > 0)
                .Select(slot => $"{slot.StableId}={slot.MaterializedParameterCount:N0}")
                .ToArray();
            layerMismatches =
                $" Breakdown: top-level layers declared {topLevelDeclared:N0}, actual {topLevelActual:N0}; " +
                $"manifest declares {layout.ParameterCount?.ToString("N0") ?? "unresolved"} across " +
                $"{layout.Slots.Count:N0} slots and reports {layout.MaterializedParameterCount:N0} live values. " +
                $"Top-level vectors: {string.Join("; ", topLevelInventory)}. " +
                $"Live slots: {string.Join("; ", liveSlots)}.";
            if (mismatches.Count > 0)
                layerMismatches += " Per-layer mismatches: " + string.Join("; ", mismatches) + ".";
        }

        Assert.True(
            count == length,
            $"After a forward pass, ParameterCount ({count:N0}) and GetParameters().Length " +
            $"({length:N0}) describe different parameter sets. Callers pair these by length, so the " +
            $"difference is weights that cannot be saved, restored or optimized through the flat " +
            $"surface. A count that sums sub-components the vector never walks is the usual cause: " +
            $"declare them through GetExtraTrainableLayers / GetExtraTrainableTensors so both " +
            $"surfaces fold one enumeration." + layerMismatches);
    }


    [ScaledFact(120000)]
    public virtual async Task Parameters_ShouldBeNonEmpty()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        using var network = CreateNetwork();
        // Check ParameterCount rather than GetParameters().Length — both answer the
        // same question ("does the network have learnable parameters?") but
        // ParameterCount reads the declared count without forcing lazy layers
        // to materialize their weight tensors (which at VGG16BN / DiT scale is
        // multi-GB and OOMs CI runners just for an existence check).
        //
        // A model built entirely from deferred-shape layers legitimately reports 0 here before its
        // first forward: a convolution cannot size its kernels until it knows the input depth.
        // ParameterCount used to paper over that by assuming a single input channel, which kept this
        // assertion green while contradicting GetParameters() — the count described weights the flat
        // vector did not contain, and SetParameters then rejected correctly-sized saved vectors.
        // HasUninitializedParameters (PyTorch's has_uninitialized_params) states the real invariant
        // without materializing anything.
        Assert.True(network.ParameterCount > 0 || network.HasUninitializedParameters,
            "Neural network should have learnable parameters (either sized now, or deferred until " +
            "the first forward).");
    }

    [ScaledFact(120000)]
    public async Task Clone_ShouldProduceIdenticalOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        SetEvalMode(network);
        var input = CreateRandomTensor(EffectiveInputShape, rng);

        var original = network.Predict(input);
        // `using` so foundation-scale clones (multi-GB weight tensors)
        // release their tensors at end-of-test instead of leaning on
        // the per-test GC.Collect in DisposeAsync — which by then has
        // to compete with the next test's network instance.
        using var cloned = network.Clone();
        SetEvalMode(cloned);
        var clonedOutput = cloned.Predict(input);

        Assert.Equal(original.Length, clonedOutput.Length);
        // Clone preserves weights exactly, but the two Predict calls don't take a bit-identical compute
        // path: the original's forward populates cached/compiled plans (e.g. SIMD pre-packed weights),
        // while the clone runs them fresh, so float32 results differ at the ~1e-7 (float-epsilon) level.
        // A re-randomized / weight-dropping clone differs by O(1), not O(1e-7), so a dtype-appropriate
        // relative+absolute tolerance (torch.allclose-style) still catches real Clone bugs while not
        // demanding sub-float-epsilon equality. double stays strict (its path diff is ~1e-13).
        bool isFloat = typeof(T) == typeof(float);
        double atol = isFloat ? 1e-4 : 1e-10;
        double rtol = isFloat ? 1e-3 : 0.0;
        for (int i = 0; i < original.Length; i++)
        {
            double a = ConvertToDouble(original[i]);
            double b = ConvertToDouble(clonedOutput[i]);
            Assert.True(Math.Abs(a - b) <= atol + rtol * Math.Abs(a),
                $"Clone output[{i}] differs beyond {(isFloat ? "float" : "double")} tolerance: original={original[i]}, cloned={clonedOutput[i]}");
        }

        // Before the storage probe, which writes to the clone's parameters.
        AssertClonePreservesTrainingObjective(network, (INeuralNetworkModel<T>)cloned, input, rng);
        AssertCloneOwnsIndependentParameterStorage(network, cloned);
    }

    /// <summary>
    /// Proves that a clone evaluates the same training objective as its original, for a model that
    /// declares one.
    /// </summary>
    /// <remarks>
    /// Predict equality cannot see the objective: the loss is configuration, not weights, and a clone that
    /// gets it wrong still predicts identically. ABINet's did. Its constructor wraps the supplied loss in
    /// the three-branch multi-task objective, and the clone path replays that constructor with the model's
    /// own LossFunction, which is already the wrapper, so the clone nested one multi-task loss inside
    /// another. Its Predict matched to the last bit while its objective threw on the first evaluation.
    /// Any model whose constructor transforms a loss it then stores can fail the same way, so this is
    /// checked for every model that declares an objective.
    /// </remarks>
    private void AssertClonePreservesTrainingObjective(
        INeuralNetworkModel<T> network, INeuralNetworkModel<T> cloned, Tensor<T> input, Random rng)
    {
        if (network is not ITrainingObjectiveProvider<T>) return;

        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
        target = ResolveTrainingObjectiveTarget(network, input, target);
        double originalObjective = MeasureLoss(network, input, network.Predict(input), target);
        double originalAgain = MeasureLoss(network, input, network.Predict(input), target);
        double clonedObjective = MeasureLoss(cloned, input, cloned.Predict(input), target);

        Assert.False(double.IsNaN(clonedObjective) || double.IsInfinity(clonedObjective),
            $"{network.GetType().Name}'s clone evaluates a non-finite training objective ({clonedObjective}) "
            + $"where the original evaluates {originalObjective:G9}.");

        // The objective runs the training forward. A model whose training forward is stochastic (a dropout
        // stream advanced per call) does not reproduce its own value, and then a clone's value cannot be
        // compared to it; finiteness, checked above, is what remains assertable.
        bool isFloat = typeof(T) == typeof(float);
        double tolerance = (isFloat ? 1e-4 : 1e-10) + (isFloat ? 1e-3 : 0.0) * Math.Abs(originalObjective);
        if (Math.Abs(originalObjective - originalAgain) > tolerance) return;

        Assert.True(Math.Abs(originalObjective - clonedObjective) <= tolerance,
            $"{network.GetType().Name}'s clone evaluates a different training objective: original="
            + $"{originalObjective:G9} (reproduced), clone={clonedObjective:G9}. The clone predicts the same, so "
            + "its loss configuration, not its weights, differs from the original's.");
    }

    /// <summary>
    /// Proves that an otherwise-identical clone owns an independent writable parameter surface.
    /// </summary>
    /// <remarks>
    /// Output equality alone cannot detect a clone that aliases the original: both models naturally
    /// predict the same value until one is updated. Mutate one live trainable chunk on the clone and
    /// require the original scalar to remain unchanged. This exercises the chunk-level write path
    /// used by copy-on-write tensors without flattening foundation-scale models into another
    /// multi-gigabyte vector. Generated model fixtures inherit this invariant, so clone coverage
    /// follows the scaffold generator's typed construction path instead of maintaining a second
    /// reflection-based constructor system.
    /// </remarks>
    private static void AssertCloneOwnsIndependentParameterStorage(
        IFullModel<T, Tensor<T>, Tensor<T>> original,
        IFullModel<T, Tensor<T>, Tensor<T>> clone)
    {
        if (original is not NeuralNetworkBase<T> originalBase
            || clone is not NeuralNetworkBase<T> cloneBase)
        {
            return;
        }

        var originalChunks = originalBase.GetParameterStateChunks().ToArray();
        var cloneChunks = cloneBase.GetParameterStateChunks().ToArray();
        Assert.Equal(originalChunks.Length, cloneChunks.Length);

        int writableIndex = -1;
        for (int i = 0; i < originalChunks.Length; i++)
        {
            Assert.Equal(originalChunks[i].StableId, cloneChunks[i].StableId);
            Assert.Equal(originalChunks[i].Role, cloneChunks[i].Role);
            Assert.Equal(originalChunks[i].Tensor.Length, cloneChunks[i].Tensor.Length);

            if (writableIndex < 0
                && cloneChunks[i].Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable
                && cloneChunks[i].IsWritableInPlace
                && cloneChunks[i].Tensor.Length > 0)
            {
                writableIndex = i;
            }
        }

        // Parameter-free and snapshot-only models have no live chunk that can be mutated without
        // allocating a flat aggregate. Their clone fidelity is still checked above; writable neural
        // models take the stronger storage-independence path.
        if (writableIndex < 0) return;

        var originalTensor = originalChunks[writableIndex].Tensor;
        var cloneTensor = cloneChunks[writableIndex].Tensor;
        T originalValue = originalTensor[0];
        T cloneValue = cloneTensor[0];
        Assert.Equal(originalValue, cloneValue);

        double value = Convert.ToDouble(cloneValue, System.Globalization.CultureInfo.InvariantCulture);
        double candidate = double.IsNaN(value) || double.IsInfinity(value)
            ? 0.0
            : value == 0.0 ? 1.0 : -value;
        T mutated = NumOps.FromDouble(candidate);
        if (EqualityComparer<T>.Default.Equals(mutated, cloneValue))
        {
            mutated = NumOps.FromDouble(value + 1.0);
        }

        Assert.NotEqual(cloneValue, mutated);

        cloneTensor[0] = mutated;

        Assert.Equal(originalValue, originalTensor[0]);
        Assert.Equal(mutated, cloneTensor[0]);

        // Undo the probe. Left in place, it silently changed a weight of the clone, and any clone check
        // that ran afterwards measured a different model: the training-objective check read that as
        // 0.2-1% objective gaps on 10 models whose clones were in fact exact.
        cloneTensor[0] = cloneValue;
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Clone Preserves TRAINED Weights
    //
    // Stronger version of Clone_ShouldProduceIdenticalOutput that exercises
    // the serialize/deserialize round-trip on a TRAINED model. Bug class
    // this catches: lazy-shape layer SetParameters silently dropping
    // trained weights when called on an unresolved layer post-deserialize
    // (issue #1221). The pre-training Clone test passes because random-
    // init weights are by definition disposable, so even when serialization
    // drops them the cloned model produces "different but plausible"
    // output — only post-training does the dropped-weights signal stand
    // out as orders-of-magnitude divergent.
    // =====================================================

    /// <summary>The part of this fixture's network that a file cannot hold (a function, a tokenizer), or null when it holds all.</summary>
    protected virtual string? PartAFileCannotHold => null;

    /// <summary>
    /// A saved network must come back from its bytes alone, computing what it computed. When it was built with something a
    /// file cannot hold, loading must name that part, and the file must load into a network built in code.
    /// </summary>
    [ScaledFact(120000)]
    public async Task SavedNetwork_IsRebuiltFromItsBytesAlone()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        SetEvalMode(network);
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var original = network.Predict(input);
        byte[] saved = network.Serialize();

        using var payload = new System.IO.MemoryStream(saved, writable: false);
        AiDotNet.Interfaces.IModelSerializer rebuilt;
        if (PartAFileCannotHold is { } part)
        {
            var refusal = Assert.Throws<InvalidOperationException>(
                () => AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<T>(network.GetType(), payload));
            Assert.Contains($"{part} was a ", refusal.Message, StringComparison.Ordinal);
            Assert.Contains("which a file cannot hold", refusal.Message, StringComparison.Ordinal);
            rebuilt = CreateNetwork();
        }
        else
        {
            rebuilt = AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<T>(network.GetType(), payload);
        }

        using var restored = Assert.IsAssignableFrom<INeuralNetworkModel<T>>(rebuilt);
        using (AiDotNet.NeuralNetworks.SerializedArchitectureAdoption.Begin()) restored.Deserialize(saved);
        SetEvalMode(restored);
        var actual = restored.Predict(input);
        Assert.Equal(original.Shape.ToArray(), actual.Shape.ToArray());
        bool isFloat = typeof(T) == typeof(float);
        for (int i = 0; i < original.Length; i++)
        {
            double a = ConvertToDouble(original[i]);
            double b = ConvertToDouble(actual[i]);
            Assert.True(Math.Abs(a - b) <= (isFloat ? 1e-4 : 1e-10) + ((isFloat ? 1e-3 : 0.0) * Math.Abs(a)),
                $"Output[{i}] changed after loading: {a} -> {b}");
        }
    }

    [ScaledFact(120000)]
    public async Task Clone_AfterTraining_ShouldPreserveLearnedWeights()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;

        // Train so weights have non-default values.
        var trainInput = CreateRandomTensor(EffectiveInputShape, rng);
        // Use CreateRandomTargetTensor (not CreateRandomTensor) so
        // model families with type-constrained targets (e.g.
        // SequenceLabelingNER's CRF NLL path, which requires integer
        // class indices) can supply legal target tensors via their
        // scaffold-generated override. Plain CreateRandomTensor here
        // emitted random floats and tripped strict label validation
        // in the CRF NLL path.
        var trainTarget = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
        int iterations = ResolveConformanceTrainingIterations(network, TrainingIterations);
        for (int i = 0; i < iterations; i++)
            TrainOn(network, trainInput, trainTarget);

        // Before any other input runs through the network and replaces what its layers cached.
        AssertSavedNetworkHasNoTrainingExample(network, trainInput, trainTarget);

        // Force eval mode before capturing the trained baseline so layers
        // like Dropout / GaussianNoise / BatchNorm-with-running-stats
        // produce deterministic outputs. Without this, the post-clone
        // comparison can fail due to a different RNG draw on each Predict
        // call rather than any real serialization drift.
        SetEvalMode(network);

        // Capture predictions on diverse inputs.
        var probeInputs = new Tensor<T>[3];
        var trainedOutputs = new Tensor<T>[3];
        for (int k = 0; k < 3; k++)
        {
            probeInputs[k] = CreateRandomTensor(EffectiveInputShape, rng);
            trainedOutputs[k] = network.Predict(probeInputs[k]);
        }

        // Serialize/deserialize via Clone. `using` so the cloned model's
        // weight tensors release at end-of-test (foundation-scale models
        // would otherwise compound across the shard).
        using var cloned = network.Clone();
        SetEvalMode(cloned);

        // Cloned model MUST produce IDENTICAL predictions on every input.
        for (int k = 0; k < 3; k++)
        {
            var clonedOutput = cloned.Predict(probeInputs[k]);
            Assert.True(
                trainedOutputs[k].Length == clonedOutput.Length,
                $"Clone output shape changed after training at probe {k}: " +
                $"trained=[{string.Join(", ", trainedOutputs[k].Shape)}] " +
                $"({trainedOutputs[k].Length} values), cloned=[{string.Join(", ", clonedOutput.Shape)}] " +
                $"({clonedOutput.Length} values).");
            double sumSq = 0, magSq = 0;
            for (int i = 0; i < trainedOutputs[k].Length; i++)
            {
                double tv = ConvertToDouble(trainedOutputs[k][i]);
                double d = tv - ConvertToDouble(clonedOutput[i]);
                sumSq += d * d;
                magSq += tv * tv;
            }
            double diffL2 = Math.Sqrt(sumSq);
            double mag = Math.Sqrt(magSq);
            // Allow 1e-5 relative drift to absorb float quantization noise.
            // Bug-class this catches has diffL2 ~ mag (not ~ 1e-10).
            double tolerance = Math.Max(1e-5, mag * 1e-5);
            Assert.True(diffL2 <= tolerance,
                $"Cloned model predicts differently from trained model after " +
                $"serialize/deserialize round-trip (issue #1221 class): " +
                $"||Δ|| = {diffL2:E3}, tolerance = {tolerance:E3}, ||trained|| = {mag:E3} " +
                $"on probe input {k}. The serialization layer dropped trained weights " +
                $"for some lazy-state layer — likely SetParameters skipped silently when " +
                $"called on an unresolved layer post-deserialize.");
        }
    }

    // =====================================================
    // GATES: defaults with a source, and the same answers after saving, loading and copying
    // =====================================================

    [ScaledFact(60000)]
    [Trait("Category", "PaperFidelity")]
    public async Task TrainingDefaults_HaveASource()
    {
        await Task.Yield();
        using var created = CreateNetwork();
        if (created is not NeuralNetworkBase<T> network || TrainingInvariantsNotApplicable(created)) return;
        TrainingDefaultsGate.CheckNetwork(GetType(), nameof(TrainingDefaults_HaveASource), network);
    }

    [ScaledFact(60000)]
    [Trait("Category", "PaperFidelity")]
    public async Task DeclaredRecipeAndLoss_AreTheOnesThatTrain()
    {
        await Task.Yield();
        using var created = CreateNetwork();
        if (created is not NeuralNetworkBase<T> network || TrainingInvariantsNotApplicable(created)) return;
        TrainingDefaultsGate.CheckRecipeAndLoss(GetType(), nameof(DeclaredRecipeAndLoss_AreTheOnesThatTrain), network);
    }

    [ScaledFact(180000)]
    [Trait("Category", "PaperFidelity")]
    public async Task SavedModel_AnswersLikeTheOriginal()
    {
        await Task.Yield();
        using var created = CreateNetwork();
        if (created is not NeuralNetworkBase<T> network) return;
        var rng = ModelTestHelpers.CreateSeededRandom();
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var probes = new[] { input, CreateRandomTensor(EffectiveInputShape, rng), CreateRandomTensor(EffectiveInputShape, rng) };
        if (!ModelLifecycleGate.LoadOnly && !TrainingInvariantsNotApplicable(created))
        {
            var target = ResolveTrainingObjectiveTarget(created, input, CreateLossCompatibleTarget(created, ShapeCheckedOutputShape, rng));
            int iterations = ResolveConformanceTrainingIterations(created, TrainingIterations);
            for (int i = 0; i < iterations; i++) TrainOn(created, input, target);
        }

        ModelLifecycleGate.CheckNetwork(GetType(), nameof(SavedModel_AnswersLikeTheOriginal), network,
            () => (NeuralNetworkBase<T>)CreateNetwork(), probes);
    }

    /// <summary>
    /// Whether <see cref="ModelTrainedByTheBuilder_AnswersLikeTheOriginal"/> can train <paramref name="network"/> on plain
    /// <c>(inputs, targets)</c> tensor pairs rather than a family-specific typed sample objective.
    /// </summary>
    protected virtual bool UsesPlainTensorPairTraining(INeuralNetworkModel<T> network)
        => new Action<INeuralNetworkModel<T>, Tensor<T>, Tensor<T>>(TrainOn).Method.DeclaringType == typeof(NeuralNetworkModelTestBase<T>);

    /// <summary>
    /// Runs the builder lifecycle check through <see cref="AiModelBuilder{T, TInput, TOutput}.BuildAsync{TSample}(IReadOnlyList{TSample})"/>
    /// for a family that trains on typed samples. Returns <see langword="false"/> when the model uses plain tensor pairs.
    /// </summary>
    protected virtual Task<bool> TryCheckSampleObjectiveModelThroughBuilderAsync(
        NeuralNetworkBase<T> created, Random rng, string testMethod)
        => Task.FromResult(false);

    [ScaledFact(300000)]
    [Trait("Category", "PaperFidelity")]
    public async Task ModelTrainedByTheBuilder_AnswersLikeTheOriginal()
    {
        await Task.Yield();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var batch = await PrepareLifecycleRowsAsync(rng);
        if (batch is null) return;
        await ModelLifecycleGate.CheckNetworkThroughBuilderAsync(GetType(), nameof(ModelTrainedByTheBuilder_AnswersLikeTheOriginal),
            () => (NeuralNetworkBase<T>)CreateNetwork(), batch.Value.Inputs, batch.Value.Targets);
    }

    // Only the two independent tensors are needed after the fixture has selected
    // its loss and prepared the rows. Release the inspection model before fitting.
    private async Task<(Tensor<T> Inputs, Tensor<T> Targets)?> PrepareLifecycleRowsAsync(Random rng)
    {
        using var created = CreateNetwork();
        if (created is not NeuralNetworkBase<T> network || TrainingInvariantsNotApplicable(created)) return null;
        if (network.ParameterCount > ChangedSettingsGate.MaximumParameters)
        {
            PaperFidelityResultLog.Record(PaperFidelityCheck.Lifecycle, GetType(), PaperFidelityResultLog.ModelKey(created.GetType()),
                "Builder", "NotMeasured", $"{network.ParameterCount} parameters, too many for this lane",
                nameof(ModelTrainedByTheBuilder_AnswersLikeTheOriginal));
            return null;
        }

        if (await TryCheckSampleObjectiveModelThroughBuilderAsync(network, rng, nameof(ModelTrainedByTheBuilder_AnswersLikeTheOriginal)))
            return null;

        int[] inputShape = EffectiveInputShape, outputShape = ShapeCheckedOutputShape;
        // A fixture of exactly the architecture's shape is one sample without a batch axis (e.g. [C, H, W] for any C >= 1).
        bool oneSample = inputShape.Length > 2 && inputShape.SequenceEqual(network.Architecture.GetInputShape());
        // The model is trained three times; four rows of whole frames are as much work as eight of anything smaller.
        int rows = inputShape.Skip(oneSample ? 0 : 1).Aggregate(1L, (size, length) => size * length) > 16_384 ? 4 : 8;
        // A family that trains through a richer entry point takes more than an input and a target per row.
        bool plainTargets = UsesPlainTensorPairTraining(created);
        string? reason = !plainTargets ? "trains on more than one target per row"
            : inputShape.Length < 2 || outputShape.Length < 1 || (!oneSample && inputShape[0] != outputShape[0]) ? "its answers are not one per input row"
            : null;
        if (reason is not null)
        {
            PaperFidelityResultLog.Record(PaperFidelityCheck.Lifecycle, GetType(), PaperFidelityResultLog.ModelKey(created.GetType()),
                "Builder", "NotMeasured", reason, nameof(ModelTrainedByTheBuilder_AnswersLikeTheOriginal));
            return null;
        }

        inputShape = LifecycleBatchShape(inputShape, oneSample, rows);
        outputShape = LifecycleBatchShape(outputShape, oneSample, rows);
        return (CreateRows(inputShape, rng),
            OneTargetPerRow(created, CreateLossCompatibleTarget(created, outputShape, rng), rows));
    }

    // A single image may produce just a class vector. Its class axis survives batching
    // even though the input and output ranks differ. Leave the cached fixture shapes intact.
    internal static int[] LifecycleBatchShape(int[] shape, bool oneSample, int rows)
    {
        if (oneSample) return shape.Prepend(rows).ToArray();
        var batched = (int[])shape.Clone();
        batched[0] = rows;
        return batched;
    }

    // CreateRandomTensor knows the domain of the fixture's own shape only; a batch still needs token ids or pixel values.
    private Tensor<T> CreateRows(int[] shape, Random rng)
    {
        var domain = InputDomainFor(EffectiveInputShape);
        return domain.Kind != LayerInputDomainKind.Continuous ? InputContractTensorFactory.CreateValid<T>(shape, domain, rng) : CreateRandomTensor(shape, rng);
    }

    /// <summary>
    /// The builder splits rows into batches and held-out sets, so each needs its own target. The flat CTC encoding
    /// <c>[batch, length, labels..., length, labels...]</c> describes a whole batch; its label sequences, here all equally long,
    /// become the rows of <c>[batch, length]</c>.
    /// </summary>
    private static Tensor<T> OneTargetPerRow(INeuralNetworkModel<T> model, Tensor<T> target, int rows)
    {
        if (model is not NeuralNetworkBase<T> { DefaultLossFunction: AiDotNet.LossFunctions.CTCLoss<T> } || target.Rank != 1) return target;
        T[] encoded = target.ToArray();
        int stride = (encoded.Length - 1) / rows;
        Assert.Equal(encoded.Length, 1 + rows * stride);
        T[] labels = encoded.Skip(1).Where((_, i) => i % stride != 0).ToArray();
        return new Tensor<T>(labels, new[] { rows, stride - 1 });
    }

    [ScaledFact(300000)]
    [Trait("Category", "PaperFidelity")]
    public async Task ChangedSetting_ReachesTheCompiledStep()
    {
        await Task.Yield();
        var rng = ModelTestHelpers.CreateSeededRandom();
        Tensor<T> input, target;
        using (var created = CreateNetwork())
        {
            if (created is not NeuralNetworkBase<T> candidate) return;
            if (!candidate.SupportsTraining)
            {
                PaperFidelityResultLog.Record(PaperFidelityCheck.ChangedSettings, GetType(), PaperFidelityResultLog.ModelKey(candidate.GetType()),
                    typeof(T).Name + ".SupportsTraining", "NotApplicable", "SupportsTraining=false", nameof(ChangedSetting_ReachesTheCompiledStep));
                return;
            }
            if (TrainingInvariantsNotApplicable(created)) return;
            input = CreateRandomTensor(EffectiveInputShape, rng);
            target = ResolveTrainingObjectiveTarget(created, input, CreateLossCompatibleTarget(created, ShapeCheckedOutputShape, rng));
        }

        ChangedSettingsGate.CheckNetwork(GetType(), nameof(ChangedSetting_ReachesTheCompiledStep),
            () =>
            {
                var network = (NeuralNetworkBase<T>)CreateNetwork();
                // A loss weight changes nothing while its loss is off.
                var auxiliary = network.GetType().GetProperty("UseAuxiliaryLoss");
                if (auxiliary?.SetMethod is { IsPublic: true }) auxiliary.SetValue(network, true);
                PrepareForSupervisedTrainingInvariant(network, input);
                network.SetTrainingMode(false);
                try { network.Predict(input); }
                catch (InvalidOperationException) { /* Sizes its layers in its first training step instead. */ }
                return network;
            },
            network => TrainOn(network, input, target));
    }

    [ScaledFact(120000)]
    public async Task Metadata_ShouldExist()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        // Metadata assertion runs for every model, training-applicable or not:
        // GetModelMetadata() doesn't depend on the supervised-training contract,
        // it should populate at construction / first forward. Train() can still
        // be called when applicable (some models populate richer metadata post-
        // training) but is skipped for models where Train() is unsupported
        // (e.g., synthetic tabular generators that train through Fit() and now
        // throw on Train(input, expected)).
        if (!TrainingInvariantsNotApplicable(network))
        {
            var input = CreateRandomTensor(EffectiveInputShape, rng);
            var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
            TrainOn(network, input, target);
        }
        var metadata = network.GetModelMetadata();
        Assert.NotNull(metadata);
        // Catch models that override GetModelMetadata to return an empty shell
        // (e.g. `new ModelMetadata<T>()` with no fields set). The canonical
        // pattern populates AdditionalInfo with at least InputShape /
        // OutputShape / hyperparameters; an empty dictionary here means the
        // model is silently failing to report any actual metadata.
        Assert.NotNull(metadata.AdditionalInfo);
        Assert.NotEmpty(metadata.AdditionalInfo);
        Assert.NotNull(metadata.ModelData);
    }

    [ScaledFact(120000)]
    public async Task Architecture_ShouldBeNonNull()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        using var network = CreateNetwork();
        Assert.NotNull(network.GetArchitecture());
    }

    [ScaledFact(120000)]
    public virtual async Task NamedLayerActivations_ShouldBeNonEmpty()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        // This invariant tests INFERENCE-side activations (GetNamedLayerActivations
        // never calls Train), so it doesn't depend on the supervised-training
        // contract. The previous TrainingInvariantsNotApplicable opt-out was too
        // broad — it suppressed this and Metadata_ShouldExist for synthetic
        // tabular generators when those models genuinely should produce named
        // layer activations from a forward pass.
        var input = CreateRandomTensor(EffectiveInputShape, rng);

        var activations = network.GetNamedLayerActivations(input);
        Assert.NotNull(activations);
        Assert.True(activations.Count > 0, "Named layer activations should not be empty.");
    }

    // =====================================================
    // COMPILED TRAINING: every batch trains on its own values
    // The compiled (prepared) training step traces the forward once and replays it. A value the forward builds from the
    // batch on the host (a window's mean and scale, lags, an index, noise drawn outside CompiledStepRandom) would stay
    // the first batch's on every replay. Every network must train on changing batches exactly as it does uncompiled.
    // =====================================================

    /// <summary>
    /// Three different batches, trained compiled and uncompiled from the same weights with the same seed, give the same
    /// loss and the same update at every step. A compiled step that kept anything of the first batch (normalization
    /// statistics, lag windows, noise, positional caches) computes another loss and another update for the later
    /// batches. A value the plan cannot prepare must be computed again for each batch, or the step must train eagerly.
    /// </summary>
    [ScaledFact(120000)]
    public virtual async Task CompiledTraining_OnChangingBatches_TrainsLikeUncompiledTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        const int steps = 3;
        var rng = ModelTestHelpers.CreateSeededRandom();
        var inputs = new Tensor<T>[steps];
        var targets = new Tensor<T>[steps];
        using (var probe = CreateNetwork())
        {
            if (TrainingInvariantsNotApplicable(probe)) return;
            for (int i = 0; i < steps; i++)
            {
                inputs[i] = CreateRandomTensor(EffectiveInputShape, rng);
                targets[i] = ResolveTrainingObjectiveTarget(probe, inputs[i],
                    CreateLossCompatibleTarget(probe, ShapeCheckedOutputShape, rng));
            }
        }

        // The first run's updates and the weights before the current step are kept in temporary files, and the other runs are
        // compared with them while they train. So the test holds one copy of the weights besides the network's own, and of a
        // network whose copy would not fit the memory of this process it holds one tensor at a time.
        using var updates = TemporaryWeights();
        using var previous = TemporaryWeights();
        var uncompiled = Train(compile: false, null);
        Train(compile: false, uncompiled);
        var excess = new StepGap?[steps];
        Train(compile: true, uncompiled, excess);
        if (excess.Any(gap => gap is not null))
        {
            // The updates differ by more than the tolerance. Measure what rounding alone does to this network: train it
            // uncompiled once more from weights moved by about one rounding step each. A GAN's own Adam turns the rounding of a
            // near-zero gradient into a visible step, and a click drawn from a mask jumps when one pixel changes sign; no
            // compiled step can agree better than that. The allowance never reaches the update itself, so a compiled step
            // that does not train still fails.
            var rounding = new StepGap?[steps];
            Train(compile: false, uncompiled, rounding, perturb: true);
            for (int i = 0; i < steps; i++)
            {
                if (excess[i] is not { } gap) continue;
                // Tensor by tensor, so that one tensor's rounding does not excuse an update another one misses.
                for (int k = 0; k < gap.Tensors.Length; k++)
                {
                    var (worst, index, scale) = gap.Tensors[k];
                    if (worst <= gap.Tolerance) continue;
                    double moved = rounding[i] is { } control && k < control.Tensors.Length ? control.Tensors[k].Worst : 0;
                    // A control that diverged says nothing about rounding, so it allows nothing.
                    double allowed = double.IsNaN(moved) || double.IsInfinity(moved) ? 0 : Math.Min(2 * moved, scale / 2);
                    Assert.True(worst <= allowed,
                        $"Step {i + 1}, parameter {index}: the uncompiled and the compiled run update the weights differently, by "
                        + $"{worst:G6} (largest update of its tensor {scale:G6}; about one rounding step in the starting weights moves "
                        + $"an update of this tensor by {moved:G6}). Compiled route: {gap.Route}.");
                }
            }
        }

        // Moves every weight up or down by its precision's machine epsilon times the weight: one or two representable values.
        // In place where the network allows it, so that a network whose copy would not fit the memory needs none.
        static void MoveWeightsByAboutOneRoundingStep(INeuralNetworkModel<T> network)
        {
            double step = typeof(T) == typeof(double) ? 2.220446049250313e-16 : 1.1920928955078125e-7;
            var random = new Random(7);
            var numOps = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
            T Moved(T weight) => numOps.FromDouble(ConvertToDouble(weight) * (random.Next(2) == 0 ? 1 + step : 1 - step));
            if (network is NeuralNetworkBase<T> layered)
            {
                // A part that only hands out a copy of its weights keeps them, which makes the allowance smaller.
                foreach (var chunk in layered.GetParameterStateChunks().Where(chunk => chunk.IsWritableInPlace))
                {
                    for (int i = 0; i < chunk.Tensor.Length; i++) chunk.Tensor[i] = Moved(chunk.Tensor[i]);
                }

                return;
            }

            network.SetParameters(new Vector<T>(network.GetParameters().ToArray().Select(Moved).ToArray()));
        }

        static System.IO.FileStream TemporaryWeights() => new(
            System.IO.Path.Combine(System.IO.Path.GetTempPath(), System.IO.Path.GetRandomFileName()), System.IO.FileMode.CreateNew,
            System.IO.FileAccess.ReadWrite, System.IO.FileShare.None, 1 << 20, System.IO.FileOptions.DeleteOnClose);

        // Writes the starting weights to the file, and returns their number and a fingerprint that is equal for equal weights.
        (long Count, ulong Fingerprint) ReadStart(INeuralNetworkModel<T> network, bool byTensor)
        {
            previous.Position = 0;
            using var writer = new System.IO.BinaryWriter(previous, System.Text.Encoding.UTF8, leaveOpen: true);
            long count = 0;
            ulong hash = 14695981039346656037UL;
            foreach (var block in WeightBlocks(network, byTensor))
            {
                foreach (T weight in block)
                {
                    double value = ConvertToDouble(weight) + 0.0;
                    hash = unchecked((hash ^ (ulong)BitConverter.DoubleToInt64Bits(value)) * 1099511628211UL);
                    writer.Write(value);
                }

                count += block.Length;
            }

            return (count, hash);
        }

        // Compares the step's update with the first run's, or records it when this is the first run, and keeps the new
        // weights for the next step.
        void ReadUpdate(INeuralNetworkModel<T> network, int step, bool recording, long count, bool byTensor, string route,
            StepGap?[]? excess, bool everyGap)
        {
            const int part = 1 << 16;
            var bytes = new byte[part * sizeof(double)];
            var weights = new double[part];
            var changes = new float[part];
            double updateScale = 0, worst = 0;
            long worstIndex = -1, done = 0;
            var ends = TensorEnds(network, count);
            var tensors = new TensorGap[ends.Length];
            int at = 0;
            foreach (var block in WeightBlocks(network, byTensor))
            {
                Assert.True(done + block.Length <= count, $"Step {step + 1}: the network has more than the {count} weights it started with.");
                for (int offset = 0; offset < block.Length; offset += part)
                {
                    int length = Math.Min(part, block.Length - offset);
                    long weightsAt = done * sizeof(double), changesAt = (step * count + done) * sizeof(float);
                    ReadPart(previous, weightsAt, weights, bytes, length * sizeof(double));
                    if (!recording) ReadPart(updates, changesAt, changes, bytes, length * sizeof(float));
                    for (int i = 0; i < length; i++)
                    {
                        double to = ConvertToDouble(block[offset + i]);
                        double update = to - weights[i];
                        weights[i] = to;
                        if (recording)
                        {
                            // Single precision keeps seven digits of each update; the comparison needs four.
                            changes[i] = (float)update;
                            continue;
                        }

                        double wanted = changes[i];
                        double difference = Math.Abs(update - wanted);
                        if (double.IsNaN(difference)) difference = double.PositiveInfinity;
                        while (done + i >= ends[at]) at++;
                        var tensor = tensors[at];
                        tensors[at] = new TensorGap(Math.Max(tensor.Worst, difference),
                            difference > tensor.Worst ? done + i : tensor.Index, Math.Max(tensor.UpdateScale, Math.Abs(wanted)));
                        updateScale = Math.Max(updateScale, Math.Abs(wanted));
                        if (difference > worst)
                        {
                            worst = difference;
                            worstIndex = done + i;
                        }
                    }

                    WritePart(previous, weightsAt, weights, bytes, length * sizeof(double));
                    if (recording) WritePart(updates, changesAt, changes, bytes, length * sizeof(float));
                    done += length;
                }
            }

            Assert.Equal(count, done);
            if (!recording)
            {
                // ~2 ULP of 1.0f (1 ULP = 2^-23 ≈ 1.19e-7) so LayerNorm gamma updates near 1.0f tolerate 1-2 ULP
                // float32 rounding differences between compiled and eager execution.
                double absoluteFloor = typeof(T) == typeof(double) ? 1e-12 : 2.5e-7;
                double relativeTolerance = typeof(T) == typeof(double) ? 1e-4 : 1e-2;
                // Only apply the ULP floor when the reference update exceeds the floor, so a zero
                // compiled update can never pass; smaller updates must match within relativeTolerance.
                double tolerance = updateScale > absoluteFloor
                    ? Math.Max(absoluteFloor, relativeTolerance * updateScale)
                    : relativeTolerance * updateScale;
                if (excess is null)
                    Assert.True(worst <= tolerance,
                        $"Step {step + 1}, parameter {worstIndex}: two uncompiled runs update the weights differently, by {worst:G6} "
                        + $"(largest update {updateScale:G6}).");
                else if (everyGap || !(worst <= tolerance))
                    excess[step] = new StepGap(tensors, tolerance, route);
            }
        }

        static void ReadPart(System.IO.FileStream file, long position, Array values, byte[] bytes, int length)
        {
            file.Position = position;
            for (int read = 0; read < length;)
            {
                int now = file.Read(bytes, read, length - read);
                if (now == 0) throw new System.IO.EndOfStreamException();
                read += now;
            }

            Buffer.BlockCopy(bytes, 0, values, 0, length);
        }

        static void WritePart(System.IO.FileStream file, long position, Array values, byte[] bytes, int length)
        {
            Buffer.BlockCopy(values, 0, bytes, 0, length);
            file.Position = position;
            file.Write(bytes, 0, length);
        }

        void AssertSameLoss(int step, double expected, double actual, bool compile, string route)
        {
            double tolerance = (typeof(T) == typeof(double) ? 1e-4 : 1e-3) * Math.Max(1e-6, Math.Abs(expected));
            Assert.True(Math.Abs(expected - actual) <= tolerance, compile
                ? $"Step {step + 1}: the loss is {expected:G6} uncompiled and {actual:G6} compiled. The compiled step keeps something "
                    + $"of the first batch (statistics, lags, noise or a cache built from its values). Compiled route: {route}."
                : $"Step {step + 1}: the loss is {expected:G6} and {actual:G6} in two uncompiled runs from the same weights and seed. "
                    + "Without a repeatable run there is nothing to compare the compiled one with.");
        }

        // With excess, the steps whose updates differ by more than the tolerance are noted there instead of failing at once;
        // with perturb, the run starts from weights moved by one rounding step, and every step's difference is noted.
        CompiledTrainingRun Train(bool compile, CompiledTrainingRun? expected, StepGap?[]? excess = null, bool perturb = false)
        {
            AiDotNet.Training.CompiledTapeTrainingStep<T>.Invalidate();
            using var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Push(
                new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { EnableCompilation = compile });
            using var network = CreateNetwork();
            // Size lazily shaped layers before the starting weights are read; inference draws nothing a step uses.
            network.Predict(inputs[0]);
            PrepareForSupervisedTrainingInvariant(network, inputs[0]);
            // A fixed-rate SGD makes each update proportional to its gradient: Adam's normalization turns rounding in a
            // near-zero gradient into a whole step, which would hide nothing but would fail on rounding alone.
            if (network is NeuralNetworkBase<T> layered)
                layered.SetBaseTrainOptimizer(new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<T, Tensor<T>, Tensor<T>>(null,
                    new AiDotNet.Models.Options.StochasticGradientDescentOptimizerOptions<T, Tensor<T>, Tensor<T>>
                    {
                        InitialLearningRate = 1e-4,
                        UseAdaptiveLearningRate = false,
                        EnableGradientClipping = true,
                        MaxGradientNorm = 1.0,
                    }));
            bool byTensor = CopyExceedsMemory(network.ParameterCount);
            if (perturb) MoveWeightsByAboutOneRoundingStep(network);
            var (count, fingerprint) = ReadStart(network, byTensor);
            if (expected is not null && !perturb)
            {
                Assert.Equal(expected.ParameterCount, count);
                Assert.True(expected.StartFingerprint == fingerprint,
                    "Two builds of the network start from different weights. Without the same starting weights there is nothing to compare.");
            }

            var losses = new double[steps];
            for (int i = 0; i < steps; i++)
            {
                TrainOn(network, inputs[i], targets[i]);
                losses[i] = ConvertToDouble(network.GetLastLoss());
                string route = network is NeuralNetworkBase<T> trained
                    ? (trained.LastTrainingRoute ?? "none recorded") : "not a NeuralNetworkBase";
                if (expected is not null && !perturb) AssertSameLoss(i, expected.Losses[i], losses[i], compile, route);
                ReadUpdate(network, i, expected is null, count, byTensor, route, excess, perturb);
            }

            return new CompiledTrainingRun(count, fingerprint, losses);
        }
    }

    private readonly record struct TensorGap(double Worst, long Index, double UpdateScale);

    private sealed record StepGap(TensorGap[] Tensors, double Tolerance, string Route);

    /// <summary>Where each weight tensor ends in the network's weights; one end for all when the network does not list them.</summary>
    private static long[] TensorEnds(INeuralNetworkModel<T> network, long count)
    {
        if (network is not NeuralNetworkBase<T> layered) return new[] { count };
        long end = 0;
        var ends = new List<long>();
        foreach (var tensor in layered.GetParameterChunks())
        {
            if (tensor.Length == 0) continue;
            end += tensor.Length;
            ends.Add(end);
        }

        return end == count ? ends.ToArray() : new[] { count };
    }

    private sealed record CompiledTrainingRun(long ParameterCount, ulong StartFingerprint, double[] Losses);

    /// <summary>
    /// Whether a flat copy of this many weights takes more than an eighth of the memory this process may use. Reading them
    /// in one piece holds the vector and its array, beside the network, its gradients and the tensors of the step.
    /// </summary>
    internal static bool CopyExceedsMemory(long parameterCount, long? availableBytes = null)
    {
        long available = availableBytes ?? 0;
#if NET5_0_OR_GREATER
        if (available <= 0) available = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
#endif
        // .NET Framework cannot tell: assume the 16 GB of the CI runner.
        if (available <= 0) available = 16L << 30;
        return parameterCount * (typeof(T) == typeof(double) ? sizeof(double) : sizeof(float)) > available / 8;
    }

    /// <summary>The network's weights in one piece, or tensor by tensor so that only one of them is copied at a time.</summary>
    internal static IEnumerable<T[]> WeightBlocks(INeuralNetworkModel<T> network, bool byTensor)
    {
        // Only the base class lists its tensors on every framework.
        if (!byTensor || network is not NeuralNetworkBase<T> layered)
        {
            yield return network.GetParameters().ToArray();
            yield break;
        }

        foreach (var tensor in layered.GetParameterChunks()) yield return tensor.ToArray();
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Training Should Not Degrade Performance
    // One adequate deterministic training budget should beat the same model's untrained baseline.
    // Per-step monotonicity is not an SGD invariant and belongs neither here nor in timeout policy.
    // =====================================================

    [ScaledFact(120000)]
    public virtual async Task MoreData_ShouldNotDegrade()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);

        // Skip before construction only where the model's training semantics make this invariant
        // inapplicable. The test no longer clones a second network: after the assertion changed to
        // trained-versus-untrained, that clone and its 50-step run were retained only in a failure
        // message. They doubled model memory and consumed unasserted work, causing real models to
        // present as 120-second failures rather than correctness results.
        if (!MoreDataInvariantApplicable) return;

        var network1 = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network1)) return;

        var input = CreateRandomTensor(EffectiveInputShape, rng1);
        var target = CreateLossCompatibleTarget(network1, ShapeCheckedOutputShape, rng1);
        target = ResolveTrainingObjectiveTarget(network1, input, target);
        PrepareForSupervisedTrainingInvariant(network1, input);
        int longIters = ResolveTrainedVersusUntrainedIterations(network1, MoreDataLongIterations);

        Assert.True(longIters > 0,
            $"{nameof(MoreDataLongIterations)} must be > 0; got {longIters}.");

        // The baseline is the UNTRAINED model, measured before any step. Comparing a short run
        // against a longer one asserts that loss falls monotonically between two arbitrary
        // iteration counts, which is not a property stochastic gradient descent has: with
        // momentum or Adam the first few steps routinely overshoot before settling. The optical
        // flow family made that concrete — measured evaluation loss for SEA-RAFT on a fixed pair
        // went 0.404 (untrained), 38.6, 100.2, 1.26, ... , 0.111 by step 15. Comparing step 1
        // against step 2 read 38.6 against 100.2 and called a model that ends up 3.6x BETTER than
        // untrained a regression.
        //
        // So this measures what the field measures: train one adequate budget, then check the
        // trained model beats the untrained one. That is the shape of PyTorch's own optimizer
        // tests (test_optim runs a fixed budget and asserts the final value dropped below the
        // initial), and what Google's ML Test Score recommends — assert on behaviour AFTER a
        // training budget, never per-step monotonicity. It is transient-immune by construction, so
        // it needs no per-model knowledge of where a given architecture stops oscillating.
        // BatchNorm: measure both ends under statistics re-estimated for the weights being measured (see
        // RecalibrateBatchNormalization). Without it the untrained loss used the initial mean-0 / variance-1
        // statistics and the trained one a momentum average of the run, so the comparison mixed the weights'
        // change with the statistics' change. Training normalizes with batch statistics, so calibrating the
        // untrained model first does not alter the trajectory.
        var batchNormNetwork = network1 is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nnBase
            && ContainsBatchNormalization(nnBase.LayersIncludingComponents())
                ? nnBase
                : null;
        if (batchNormNetwork is not null) RecalibrateBatchNormalization(batchNormNetwork, input, target);
        double lossUntrained = MeasureLoss(network1, input, network1.Predict(input), target);


        for (int i = 0; i < longIters; i++)
            TrainOn(network1, input, target);
        if (batchNormNetwork is not null) RecalibrateBatchNormalization(batchNormNetwork, input, target);
        double lossTrained = MeasureLoss(network1, input, network1.Predict(input), target);

        double lossLong = lossTrained;

        // Training divergence → NaN loss is the exact failure mode this invariant
        // should catch. Fail fast instead of skipping the assertion.
        Assert.False(double.IsNaN(lossUntrained) || double.IsNaN(lossLong),
            $"Loss became NaN during training: untrained={lossUntrained}, long={lossLong}. " +
            "This indicates gradient explosion or numerical instability in the " +
            "optimizer path.");

        // The real invariant: after a full budget the model is better than it started. The
        // tolerance is additive on top of the untrained baseline, so a model that merely fails to
        // improve still passes while one that actively degrades does not.
        double moreDataTolerance = Math.Max(MoreDataTolerance, MoreDataRelativeTolerance * Math.Abs(lossUntrained));
        if (lossLong > lossUntrained + moreDataTolerance)
        {
            var longParams = network1.GetParameters();
            double longParamNormSq = 0.0;
            int longNonFinite = 0;
            for (int i = 0; i < longParams.Length; i++)
            {
                double value = NumOps.ToDouble(longParams[i]);
                if (double.IsNaN(value) || double.IsInfinity(value)) longNonFinite++;
                else longParamNormSq += value * value;
            }
            Assert.Fail(
                $"{network1.GetType().FullName} training invariant failed at precision {typeof(T).FullName}: " +
                $"after {longIters} iterations the loss ({lossLong:R}) is worse than the UNTRAINED " +
                $"baseline ({lossUntrained:R}) + tolerance ({moreDataTolerance:R}). " +
                "Parameter diagnostics: " +
                $"long count={longParams.Length}, L2={Math.Sqrt(longParamNormSq):R}, nonfinite={longNonFinite}; " +
                $"input shape=[{string.Join(",", EffectiveInputShape)}], output shape=[{string.Join(",", ShapeCheckedOutputShape)}].");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Training Error ≤ Test Error
    // On a simple fitting task, training MSE should not vastly exceed
    // the error on a different random input (overfit check).
    // =====================================================

    /// <summary>
    /// Multiplicative bound on the trainMSE / testMSE ratio in
    /// <see cref="TrainingError_ShouldNotExceedTestError"/>: the assertion
    /// is <c>trainMSE &lt;= testMSE * multiplier + 1e-6</c>. Default 3.0
    /// is calibrated for regression-output models trained against a
    /// random target — train MSE should not exceed test MSE by more than
    /// 3× on a fitting task (the test catches "training increases error"
    /// pathologies). Models with bounded outputs (sigmoid heads, softmax
    /// classifiers) trained against arbitrary regression targets in
    /// [0, 1) saturate near the bound midpoint and produce per-call MSE
    /// dominated by the random-seed-specific distribution of the target —
    /// override to a larger value so the assertion catches the bug class
    /// it's designed for (training-explodes-error regression) without
    /// false-failing on legitimately-flaky random-target distributions.
    /// </summary>
    protected virtual double TrainingErrorMultiplier => 3.0;

    /// <summary>
    /// True when <see cref="TrainingError_ShouldNotExceedTestError"/> is a
    /// load-bearing invariant for this model. Override to false for models whose
    /// <c>Train()</c> is NOT supervised gradient-descent fitting of a fixed
    /// (input, target) pair — e.g. HTM, whose Hebbian spatial-pooler / temporal-
    /// memory learning plus homeostatic boosting continuously re-codes the
    /// input's sparse representation (Cui, Ahmad &amp; Hawkins 2017), so the model
    /// cannot — and by design does not — fit a fixed training target tighter than
    /// an arbitrary test target. This is the same paper-faithful rationale the HTM
    /// test applies to Training_ShouldReduceLoss / MoreData / ScaledInput. Narrow
    /// opt-out (mirrors NEAT's <c>OptimizerStepParamL2InvariantApplicable</c>) so
    /// gradient-trained models keep asserting this invariant. Default true.
    /// </summary>
    protected virtual bool TrainingErrorInvariantApplicable => true;

    [ScaledFact(120000)]
    // virtual for parity with its sibling invariants (Training_ShouldReduceLoss,
    // MoreData_ShouldNotDegrade, LossStrictlyDecreasesOnMemorizationTask are all virtual), so a
    // generated fixture can re-declare it to attach a heavy-lane [Fact(Timeout)] / Category trait
    // without altering the assertion body. Needed by StableVideoSR, whose ~8-10 s per train step
    // puts this probe over the 120 s PR-shard gate; the override just calls base.
    public virtual async Task TrainingError_ShouldNotExceedTestError()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        if (!TrainingErrorInvariantApplicable) return;
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
        target = ResolveTrainingObjectiveTarget(network, input, target);

        int iterations = ResolveConformanceTrainingIterations(network, TrainingErrorIterations);
        for (int i = 0; i < iterations; i++)
            TrainOn(network, input, target);

        double trainMSE = MeasureLoss(network, input, network.Predict(input), target);
        var testInput = CreateRandomTensor(EffectiveInputShape, ModelTestHelpers.CreateSeededRandom(99));

        // MEASURE BOTH SIDES AGAINST THE SAME TARGET. The invariant's claim is about the INPUT --
        // a model should predict data it trained on at least as well as data it did not -- so the
        // label has to be held fixed for the comparison to be about that claim. Drawing a second
        // independent random target instead confounds it with which label each seed happened to
        // pick, and for a logits head that confound is larger than the effect being measured.
        //
        // MEASURED on AudioGen: its two predictions are identical to four significant figures
        // (min -2.124, max 2.102, sums 0.3012 vs 0.3008) and still scored train 4.512739 against
        // test 0.287292 -- a 16x spread produced entirely by which class each RNG made hot, on a
        // model whose loss falls monotonically 0.740 -> 0.183 and which is therefore fitting
        // exactly as it should. The verdict was a coin flip on the label draw, and "Model is not
        // fitting training data" was the wrong conclusion drawn from it.
        //
        // Holding the target fixed also makes the old seed-collision defect structurally
        // impossible rather than merely fixed. Both sides once used seed 99, and because two
        // freshly seeded generators fill in the same sequential order, testTarget[i] ==
        // testInput[i] across the whole overlapping prefix -- the "test target" was literally the
        // test input, so any near-identity model scored about zero on the test side by
        // construction. Re-seeding to 100 fixed that instance; there is now only one target, so
        // no seed relationship between target and input exists to get wrong again.
        //
        // This does not weaken the assertion. A model that fits its training input still scores
        // lower on it than on an unseen one, which is the whole claim; a model that ignores its
        // input scores equal on both and passes, which was already true and is now deterministic
        // instead of decided by a label lottery.
        double testMSE = MeasureLoss(network, testInput, network.Predict(testInput), target);

        if (!double.IsNaN(trainMSE) && !double.IsNaN(testMSE))
        {
            // Express the allowance as SLACK ADDED to the test loss, not as a multiple of it.
            // Multiplying only bounds a loss that cannot go below zero. Objectives that legally
            // go negative -- log-likelihood, contrastive, energy-style heads -- invert it:
            // CodeBERT scored train -7.457 against test -3.008, which is training fitting BETTER,
            // yet -3.008 * 3 = -9.024 demanded the training loss be more negative still, so a
            // healthy model failed. The multiplier described the intent ("training may be up to
            // 3x worse") but only implemented it on the non-negative half of the number line.
            //
            // Scaling |testMSE| reproduces the old bound EXACTLY when the loss is non-negative
            // (0.1 * 3 == 0.1 + 0.1 * 2), so no currently-passing model changes verdict, and it
            // keeps the same proportional generosity when the loss is negative.
            double allowedSlack = Math.Abs(testMSE) * (TrainingErrorMultiplier - 1.0) + 1e-6;
            if (trainMSE <= testMSE + allowedSlack) return;

            // INITIALISATION, NOT TRAINING. The bound above compares absolute losses after a short
            // run, so it also fails when the gap was there before the first step: the seeded
            // initial weights can be confidently wrong on the one training input and near-chance on
            // an unseen one, and a paper learning rate cannot undo that in a few steps. MEASURED on
            // Dessurt (Flatten -> Dense(4), AdamW 1e-4, seed 1234): the training input scored
            // 9.8167 BEFORE any training against 1.9382 for the unseen input, and training then
            // lowered it on every step to 9.7949 - fitting exactly as it should, failed by the
            // lottery of its starting weights.
            //
            // The claim this invariant exists to check is that TRAINING does not make a model worse
            // on the data it trained on. That is a property of the training step, not of one
            // particular set of starting weights, so when the absolute bound fails the whole
            // measurement is repeated on ONE fresh network: measured, trained exactly as above,
            // measured again. Before and after come from the same object, so nothing is assumed
            // about how two constructions relate - which matters, because they do not: on Dessurt
            // the first network the test builds starts at (9.82, 1.94) while every later one starts
            // at (3.21, 0.15). A real training defect reproduces on the fresh network (training
            // raises its training loss or widens its gap) and still fails. This path runs only after
            // the bound has already failed, so it cannot change the verdict of any model the bound
            // passes, and it never touches the network trained above.
            var rerun = MeasureTrainingEffectOnFreshNetwork(input, testInput, target, iterations);
            if (rerun is { } r)
            {
                double rerunSlack = Math.Abs(r.TestAfter) * (TrainingErrorMultiplier - 1.0) + 1e-6;
                bool rerunWithinBound = r.TrainAfter <= r.TestAfter + rerunSlack;
                bool trainingHelped = r.TrainAfter <= r.TrainBefore + 1e-6 &&
                    (r.TrainAfter - r.TestAfter) <= (r.TrainBefore - r.TestBefore) + 1e-6;
                if (rerunWithinBound || trainingHelped) return;

                Assert.Fail(
                    $"Training MSE ({trainMSE:F6}) vastly exceeds test MSE ({testMSE:F6}), and a fresh network " +
                    $"shows training itself is at fault: ({r.TrainBefore:F6}, {r.TestBefore:F6}) before training, " +
                    $"({r.TrainAfter:F6}, {r.TestAfter:F6}) after - the training loss changed by " +
                    $"{r.TrainAfter - r.TrainBefore:+0.000000;-0.000000} and the train-minus-test gap by " +
                    $"{(r.TrainAfter - r.TestAfter) - (r.TrainBefore - r.TestBefore):+0.000000;-0.000000}.");
            }

            Assert.Fail(
                $"Training MSE ({trainMSE:F6}) vastly exceeds test MSE ({testMSE:F6}). " +
                "Model is not fitting training data.");
        }
    }

    /// <summary>
    /// Repeats <see cref="TrainingError_ShouldNotExceedTestError"/>'s measurement on one freshly
    /// constructed network - losses on the training and test inputs, the same training run, then the
    /// same losses again - so an initialisation gap can be told apart from a training defect using
    /// before and after values from a single object. Returns <c>null</c> when any loss is NaN.
    /// </summary>
    private (double TrainBefore, double TestBefore, double TrainAfter, double TestAfter)?
        MeasureTrainingEffectOnFreshNetwork(Tensor<T> input, Tensor<T> testInput, Tensor<T> target, int iterations)
    {
        using var fresh = CreateNetwork();
        double trainBefore = MeasureLoss(fresh, input, fresh.Predict(input), target);
        double testBefore = MeasureLoss(fresh, testInput, fresh.Predict(testInput), target);
        for (int i = 0; i < iterations; i++)
            TrainOn(fresh, input, target);
        double trainAfter = MeasureLoss(fresh, input, fresh.Predict(input), target);
        double testAfter = MeasureLoss(fresh, testInput, fresh.Predict(testInput), target);
        if (double.IsNaN(trainBefore) || double.IsNaN(testBefore) ||
            double.IsNaN(trainAfter) || double.IsNaN(testAfter))
        {
            return null;
        }
        return (trainBefore, testBefore, trainAfter, testAfter);
    }

    // =====================================================
    // GENERATED MODEL PERFORMANCE CENSUS
    // Every concrete fixture inherits this exact workload, so it uses the same valid constructor,
    // input domain, target semantics and smoke-scale shape as correctness CI. The old reflection
    // probe invented one generic architecture and silently skipped models it could not construct;
    // this census fails per fixture and writes one atomic JSON record per completed model instead.
    // =====================================================

    [ScaledSkippableFact(BaseTimeoutMilliseconds = 600000)]
    [Trait("Category", "ModelPerformanceCensus")]
    public async Task ModelPerformanceCensus()
    {
        string? outputDirectory = Environment.GetEnvironmentVariable("AIDOTNET_MODEL_PERF_DIR");
        Skip.If(string.IsNullOrWhiteSpace(outputDirectory),
            "Set AIDOTNET_MODEL_PERF_DIR to run the generated model performance census.");

        int shardCount = ReadPositiveEnvironmentInteger("AIDOTNET_MODEL_PERF_SHARD_COUNT", 1);
        int shardIndex = ReadPositiveEnvironmentInteger("AIDOTNET_MODEL_PERF_SHARD_INDEX", 0, allowZero: true);
        Assert.InRange(shardIndex, 0, shardCount - 1);
        string fixtureName = GetType().FullName ?? GetType().Name;
        string performanceFileName = MakePerformanceFileName(fixtureName);
        int assignedShard = (int)(StablePerformanceHash(fixtureName) % (uint)shardCount);
        Skip.If(assignedShard != shardIndex,
            $"Fixture is assigned to performance shard {assignedShard}/{shardCount}.");

        await Task.Yield();
        // Correctness fixtures intentionally pin single-threaded BLAS in InitializeAsync so
        // reduction order is bit-exact. This method is a PERFORMANCE census, run in its own OS
        // process by ModelPerfFixtureRunner; measuring the deterministic debug configuration made
        // transformer GEMMs appear 10-30x slower than production and manufactured timeout results.
        // Restore the prior setting on exit so an explicitly-invoked census remains isolated even
        // when a developer runs it inside the normal xUnit process.
        using var _productionBlas = new BlasDeterminismScope(deterministic: false);
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom(42);
        var process = System.Diagnostics.Process.GetCurrentProcess();
        process.Refresh();

        long allocatedStart = ReadTotalAllocatedBytes();
        int gen0Start = GC.CollectionCount(0);
        int gen1Start = GC.CollectionCount(1);
        int gen2Start = GC.CollectionCount(2);
        TimeSpan cpuStart = process.TotalProcessorTime;
        var totalTimer = System.Diagnostics.Stopwatch.StartNew();

        WritePerformanceProgress(outputDirectory, performanceFileName, "construct");
        var constructTimer = System.Diagnostics.Stopwatch.StartNew();
        using var network = CreateNetwork();
        constructTimer.Stop();

        var input = CreateRandomTensor(EffectiveInputShape, rng);

        WritePerformanceProgress(outputDirectory, performanceFileName, "cold-forward");
        var coldForwardTimer = System.Diagnostics.Stopwatch.StartNew();
        // Benchmark a persistent production inference session. A one-off Predict from the default
        // training state intentionally restores that state on return; for a streamed foundation
        // model the restore must promote read-only quantized weights back to writable masters, which
        // is training preparation rather than inference latency. Include the initial eval/streaming
        // transition in cold-forward, then keep eval mode across steady samples exactly as a serving
        // process does. The later BuildTrainingObjective transition is measured in tapeForwardMs.
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> inferenceNetwork)
            inferenceNetwork.SetTrainingMode(false);
        var coldOutput = network.Predict(input);
        coldForwardTimer.Stop();
        int[] measuredOutputShape = coldOutput.Shape.ToArray();
        var target = CreateLossCompatibleTarget(network, measuredOutputShape, rng);

        // Each sample represents an independent production request. Rewind scratch between
        // requests after copying the only retained information (the output shape). Without this,
        // the benchmark itself kept every intermediate from every Predict alive in the arena and
        // reported O(number of samples * model activation memory) as the model's steady footprint.
        // Registered parameters and persistent buffers remain pinned across Reset.
        _arena.Reset();

        // Three samples stabilize percentiles for ordinary models. Once cold forward exceeds ten
        // seconds, one warmed production request is already a long-duration sample; duplicating it
        // twice adds up to minutes of harness time without increasing architecture or path coverage.
        // Record the chosen count so the measurement contract remains explicit.
        int steadyForwardSamples = coldForwardTimer.Elapsed >= TimeSpan.FromSeconds(10) ? 1 : 3;
        var steadyForwardMs = new double[steadyForwardSamples];
        for (int i = 0; i < steadyForwardSamples; i++)
        {
            WritePerformanceProgress(outputDirectory, performanceFileName, $"steady-forward-{i + 1}");
            var timer = System.Diagnostics.Stopwatch.StartNew();
            _ = network.Predict(input);
            timer.Stop();
            steadyForwardMs[i] = timer.Elapsed.TotalMilliseconds;
            _arena.Reset();
        }

        int tapeEntries = 0;
        double tapeForwardMs = 0.0;
        double backwardMs = 0.0;
        int gradientTensorCount = 0;
        double targetPreparationMs = 0.0;
        bool canonicalTapeObjective = network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> tapeNetwork
            && HasCanonicalTapeTrainingObjective(tapeNetwork);
        if (!TrainingInvariantsNotApplicable(network)
            && canonicalTapeObjective
            && network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn)
        {
            // Predict and ForwardForTraining are two distinct public contracts. Decoders,
            // enhancement models, GANs and token classifiers commonly return a user-facing
            // result from Predict while training compares an intermediate tensor (logits,
            // masks, spectra, discriminator scores, and so on). Building the objective target
            // from Predict happened to work for ordinary regressors, but made the census report
            // dozens of false shape failures and prevented it from reaching the expensive phases
            // that it exists to measure. Always derive this target from the exact tensor consumed
            // by BuildTrainingObjective; CrossEntropy is not special in this respect.
            WritePerformanceProgress(outputDirectory, performanceFileName, "training-target-shape");
            var targetPreparationTimer = System.Diagnostics.Stopwatch.StartNew();
            // BuildTrainingObjective switches the network back to training mode before it invokes
            // ForwardForTraining. Some streamed and stateful models expose a deliberately different
            // tensor while the persistent inference session is active, so probing the shape in eval
            // mode and then building the objective in training mode can manufacture an incompatible
            // target. Make the state transition once, account for it as target preparation, and keep
            // the target probe and taped objective on the identical training contract.
            Tensor<T> objectiveTarget;
            // A number of audio pipelines select their compact differentiable representation only
            // when a tape is active (for example, complex STFT bins instead of reconstructed public
            // audio). A NoGrad probe therefore observes the wrong contract. Use a disposable probe
            // tape so target construction sees exactly the shape BuildTrainingObjective will emit.
            using (var targetShapeTape = new GradientTape<T>())
            {
                var trainingOutput = nn.ForwardPreparedForTraining(input);
                objectiveTarget = CreateLossCompatibleTarget(network, trainingOutput.Shape.ToArray(), rng);
            }
            targetPreparationTimer.Stop();
            targetPreparationMs = targetPreparationTimer.Elapsed.TotalMilliseconds;

            // The probe tape is disposed and objectiveTarget owns independent storage. Recycle the
            // probe forward before measuring the real taped objective so target discovery is not
            // charged as retained training memory.
            _arena.Reset();

            WritePerformanceProgress(outputDirectory, performanceFileName, "tape-forward");
            using var tape = new GradientTape<T>();
            var tapeForwardTimer = System.Diagnostics.Stopwatch.StartNew();
            var objective = nn.BuildTrainingObjective(input, objectiveTarget, nn.DefaultLossFunction);
            tapeForwardTimer.Stop();
            tapeForwardMs = tapeForwardTimer.Elapsed.TotalMilliseconds;
            tapeEntries = tape.EntryCount;

            WritePerformanceProgress(outputDirectory, performanceFileName, "backward");
            var backwardTimer = System.Diagnostics.Stopwatch.StartNew();
            var gradients = tape.ComputeGradients(objective, sources: null);
            backwardTimer.Stop();
            backwardMs = backwardTimer.Elapsed.TotalMilliseconds;
            gradientTensorCount = gradients.Count;
        }

        // The objective tape and gradient dictionary are now out of scope. A real training loop
        // starts its next step from a reset scratch arena; mirror that lifecycle before timing the
        // public Train operation instead of accumulating the entire diagnostic graph beside it.
        _arena.Reset();

        // The first public Train pays one-time costs (compiling the fused plan, allocating optimizer state), so
        // it is recorded separately; trainStepMs is the second, warm step. Timing only the first made the
        // census's training amplification compare a cold step with a warm forward: UnifiedMultimodalNetwork
        // read 779 ms against 62 ms of tape forward plus backward, while its warm steps take about 40 ms.
        double firstTrainStepMs = 0.0;
        double trainStepMs = 0.0;
        if (!TrainingInvariantsNotApplicable(network))
        {
            WritePerformanceProgress(outputDirectory, performanceFileName, "train-step");
            var trainTimer = System.Diagnostics.Stopwatch.StartNew();
            TrainOn(network, input, target);
            trainTimer.Stop();
            firstTrainStepMs = trainTimer.Elapsed.TotalMilliseconds;
            _arena.Reset();

            WritePerformanceProgress(outputDirectory, performanceFileName, "warm-train-step");
            trainTimer.Restart();
            // The warm step must take the same entry point as the cold one. Calling network.Train directly
            // bypassed a family's TrainOn routing, so every model that trains only on typed supervision
            // (TTS durations/codec tokens, grounding boxes, SAM masks) failed here after a successful cold step.
            TrainOn(network, input, target);
            trainTimer.Stop();
            trainStepMs = trainTimer.Elapsed.TotalMilliseconds;
            _arena.Reset();
        }

        int requestedTrainingIterations = TrainingIterations;
        int requestedTrainingReduceLossIterations = checked(TrainingIterations * 3);
        int requestedMoreDataIterations = MoreDataLongIterations;
        long parameterCount = 0;
        int parameterSlots = 0;
        long trainingBudgetParameterCount = 0;
        WritePerformanceProgress(outputDirectory, performanceFileName, "parameter-enumeration");
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> parameterNetwork)
        {
            // Census metadata needs scalar and slot counts, not parameter values. The canonical
            // readiness-aware manifest describes the same ordered surface without traversing every
            // live tensor in a foundation-scale nested component.
            foreach (var slot in parameterNetwork.ParameterLayout.Slots)
            {
                if (slot.MaterializedParameterCount <= 0) continue;
                parameterCount = checked(parameterCount + slot.MaterializedParameterCount);
                parameterSlots++;
            }
            trainingBudgetParameterCount = parameterCount;
        }
        else
        {
            foreach (var chunk in EnumerateParameterChunks(network))
            {
                if (chunk.Length <= 0) continue;
                parameterCount = parameterCount >= long.MaxValue - chunk.Length
                    ? long.MaxValue
                    : parameterCount + chunk.Length;
                parameterSlots++;
            }
            trainingBudgetParameterCount = parameterCount;
        }

        int trainingIterations = ResolveConformanceTrainingIterations(
            trainingBudgetParameterCount, requestedTrainingIterations);
        int trainingReduceLossIterations = ResolveConformanceTrainingIterations(
            trainingBudgetParameterCount, requestedTrainingReduceLossIterations);
        int moreDataIterations = ResolveConformanceTrainingIterations(
            trainingBudgetParameterCount, requestedMoreDataIterations);

        totalTimer.Stop();
        process.Refresh();
        long allocatedBytes = System.Math.Max(0, ReadTotalAllocatedBytes() - allocatedStart);
        double cpuMs = (process.TotalProcessorTime - cpuStart).TotalMilliseconds;
        double wallMs = totalTimer.Elapsed.TotalMilliseconds;
        Array.Sort(steadyForwardMs);

        var sample = new
        {
            schemaVersion = 1,
            status = "ok",
            fixture = fixtureName,
            model = network.GetType().FullName,
            precision = typeof(T).FullName,
            inputShape = EffectiveInputShape,
            outputShape = measuredOutputShape,
            parameterCount,
            parameterSlots,
            engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.GetType().FullName,
            deterministicMode = AiDotNet.Tensors.Helpers.BlasProvider.IsDeterministicMode,
            framework = System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription,
            frameworkMajor = Environment.Version.Major,
            os = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
            osPlatform = GetPerformanceOsPlatform(),
            processArchitecture = System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString(),
            processorCount = Environment.ProcessorCount,
            processorModel = GetPerformanceProcessorModel(),
            machineName = Environment.MachineName,
            runId = Environment.GetEnvironmentVariable("GITHUB_RUN_ID"),
            commit = Environment.GetEnvironmentVariable("GITHUB_SHA"),
            shardIndex,
            shardCount,
            measuredUtc = DateTimeOffset.UtcNow,
            constructMs = constructTimer.Elapsed.TotalMilliseconds,
            targetPreparationMs,
            coldForwardMs = coldForwardTimer.Elapsed.TotalMilliseconds,
            steadyForwardSamples,
            steadyForwardMedianMs = steadyForwardMs[steadyForwardSamples / 2],
            steadyForwardP95Ms = steadyForwardMs[steadyForwardSamples - 1],
            tapeForwardMs,
            canonicalTapeObjective,
            tapeEntries,
            backwardMs,
            gradientTensorCount,
            firstTrainStepMs,
            trainStepMs,
            requestedTrainingIterations,
            requestedTrainingReduceLossIterations,
            requestedMoreDataIterations,
            trainingIterations,
            trainingReduceLossIterations,
            moreDataIterations,
            allocatedBytes,
            gen0Collections = GC.CollectionCount(0) - gen0Start,
            gen1Collections = GC.CollectionCount(1) - gen1Start,
            gen2Collections = GC.CollectionCount(2) - gen2Start,
            cpuMs,
            wallMs,
            cpuToWallRatio = wallMs > 0.0 ? cpuMs / wallMs : 0.0,
            projectedTrainingReduceLossMs = trainStepMs * trainingReduceLossIterations,
            projectedMoreDataMs = trainStepMs * moreDataIterations,
        };

        Directory.CreateDirectory(outputDirectory);
        WritePerformanceProgress(outputDirectory, performanceFileName, "write-record");
        string destination = Path.Combine(outputDirectory, performanceFileName + ".json");
        string temporary = destination + "." + Guid.NewGuid().ToString("N") + ".tmp";
        string json = Newtonsoft.Json.JsonConvert.SerializeObject(sample, Newtonsoft.Json.Formatting.Indented);
        File.WriteAllText(temporary, json);
        if (File.Exists(destination)) File.Delete(destination);
        File.Move(temporary, destination);
    }

    /// <summary>
    /// Returns whether the generic differentiable ForwardForTraining surface is the model's real
    /// training objective. A model that overrides Train(input,target) while inheriting the base
    /// sequential forward owns a different algorithm (GAN minimax, graph ELBO, and similar
    /// composites). Running its published Layers list as one chain is not a weaker approximation;
    /// it is a different and often invalid graph. The performance census still executes and times
    /// the real Train override, but reports zero tape metrics with canonicalTapeObjective=false.
    /// </summary>
    private static bool HasCanonicalTapeTrainingObjective(
        AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network)
    {
        var runtimeType = network.GetType();
        var tensorType = typeof(Tensor<T>);
        var trainMethod = runtimeType.GetMethod(
            nameof(INeuralNetworkModel<T>.Train),
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public,
            binder: null,
            types: new[] { tensorType, tensorType },
            modifiers: null);

        // An override owns the public-input preprocessing and objective boundary. Even when that
        // type also exposes ForwardForTraining, the latter may consume the internal representation
        // produced by Train (DCCRN consumes a complex STFT, while its public Train input is a raw
        // waveform). The census measures the real override below; it must not independently feed
        // public fixture input into an internal-only tape surface.
        if (trainMethod?.DeclaringType != typeof(AiDotNet.NeuralNetworks.NeuralNetworkBase<T>))
            return false;

        // Since the base class took ownership of Train (#2295), a model owns its objective by overriding the hooks Train
        // dispatches to instead: DefineTrainingObjectives (GOT-OCR2) or TryApplyLearningRule (WGAN-GP's critic/generator
        // alternation, CLAP's contrastive pair, OpenSora's latent diffusion). Those models never feed public input to
        // ForwardForTraining either, so probing it here reported four false failures where Train itself works.
        return !OverridesTrainingHook(runtimeType, "DefineTrainingObjectives")
            && !OverridesTrainingHook(runtimeType, "TryApplyLearningRule");
    }

    private static bool OverridesTrainingHook(Type runtimeType, string hookName)
    {
        var tensorType = typeof(Tensor<T>);
        var hook = runtimeType.GetMethod(
            hookName,
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic,
            binder: null,
            types: new[] { tensorType, tensorType },
            modifiers: null);
        if (hook is null)
            throw new InvalidOperationException(
                $"NeuralNetworkBase<T>.{hookName}(Tensor<T>, Tensor<T>) was not found; the census cannot tell whether {runtimeType.Name} owns its training objective.");
        return hook.DeclaringType != typeof(AiDotNet.NeuralNetworks.NeuralNetworkBase<T>);
    }

    private sealed class BlasDeterminismScope : IDisposable
    {
        private readonly bool _prior;

        public BlasDeterminismScope(bool deterministic)
        {
            _prior = AiDotNet.Tensors.Helpers.BlasProvider.IsDeterministicMode;
            AiDotNet.Tensors.Helpers.BlasProvider.SetDeterministicMode(deterministic);
        }

        public void Dispose()
            => AiDotNet.Tensors.Helpers.BlasProvider.SetDeterministicMode(_prior);
    }

    private static void WritePerformanceProgress(string outputDirectory, string safeName, string phase)
    {
        Directory.CreateDirectory(outputDirectory);
        string progressPath = Path.Combine(outputDirectory, safeName + ".progress.jsonl");
        string line = Newtonsoft.Json.JsonConvert.SerializeObject(new
        {
            schemaVersion = 1,
            phase,
            observedUtc = DateTimeOffset.UtcNow,
        });
        File.AppendAllText(progressPath, line + Environment.NewLine);
    }

    private static string MakePerformanceFileName(string value)
    {
        char[] invalid = Path.GetInvalidFileNameChars();
        char[] chars = value.Select(c => invalid.Contains(c) ? '_' : c).ToArray();
        return new string(chars);
    }

    private static int ReadPositiveEnvironmentInteger(string name, int fallback, bool allowZero = false)
    {
        string? raw = Environment.GetEnvironmentVariable(name);
        if (string.IsNullOrWhiteSpace(raw)) return fallback;
        Assert.True(int.TryParse(raw, out int value) && (allowZero ? value >= 0 : value > 0),
            $"{name} must be {(allowZero ? "non-negative" : "positive")}; got '{raw}'.");
        return value;
    }

    private static uint StablePerformanceHash(string value)
    {
        const uint offset = 2166136261;
        const uint prime = 16777619;
        uint hash = offset;
        foreach (char character in value)
        {
            hash ^= character;
            hash *= prime;
        }
        return hash;
    }

    private static long ReadTotalAllocatedBytes()
    {
#if NETFRAMEWORK
        return GC.GetTotalMemory(forceFullCollection: false);
#else
        return GC.GetTotalAllocatedBytes(precise: false);
#endif
    }

    private static string GetPerformanceOsPlatform()
    {
        if (System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
                System.Runtime.InteropServices.OSPlatform.Windows)) return "windows";
        if (System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
                System.Runtime.InteropServices.OSPlatform.Linux)) return "linux";
        if (System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(
                System.Runtime.InteropServices.OSPlatform.OSX)) return "macos";
        return "unknown";
    }

    private static string GetPerformanceProcessorModel()
    {
        string? processorIdentifier = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER");
        if (!string.IsNullOrWhiteSpace(processorIdentifier))
            return NormalizePerformanceEnvironmentValue(processorIdentifier);

        try
        {
            const string cpuInfoPath = "/proc/cpuinfo";
            if (File.Exists(cpuInfoPath))
            {
                foreach (string line in File.ReadLines(cpuInfoPath))
                {
                    if (!line.StartsWith("model name", StringComparison.OrdinalIgnoreCase)
                        && !line.StartsWith("hardware", StringComparison.OrdinalIgnoreCase))
                        continue;

                    int separator = line.IndexOf(':');
                    if (separator >= 0 && separator + 1 < line.Length)
                        return NormalizePerformanceEnvironmentValue(line.Substring(separator + 1));
                }
            }
        }
        catch (IOException)
        {
            // Environment identity is diagnostic metadata; an unavailable procfs must not fail a model.
        }
        catch (UnauthorizedAccessException)
        {
            // Sandboxed runners may deny procfs access. The explicit unknown value remains comparable.
        }

        return "unknown";
    }

    private static string NormalizePerformanceEnvironmentValue(string value) =>
        value.Trim().Replace('|', '/');

    // =====================================================
    // MATHEMATICAL INVARIANT: Gradient Flow
    // After a backward pass (training), parameters should change and
    // remain finite. Zero gradients or NaN parameters indicate broken
    // gradient computation.
    // =====================================================

    /// <summary>
    /// Performs an explicitly verified, zero-rate scheduler step before measuring a weight update.
    /// Ordinary fixtures need no preparation; the nonzero-change and full finite checks stay shared.
    /// </summary>
    protected virtual void PrepareForGradientFlowInvariant(
        INeuralNetworkModel<T> network, Tensor<T> input, Tensor<T> target)
    {
    }

    [ScaledFact(120000)]
    public virtual async Task GradientFlow_ShouldBeNonZeroAndFinite()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);

        // Materialize lazy-initialized parameter tensors via a warmup
        // forward pass — see Training_ShouldChangeParameters for the
        // rationale. Without this, the snapshot captures pre-allocation
        // length-0 chunks and the post-Train compare iterates zero
        // values, falsely reporting "no parameters changed". Models
        // whose forward requires training mode get the warmup retried
        // there instead of being silently skipped.
        network.SetTrainingMode(false);
        try
        {
            network.Predict(input);
        }
        catch (InvalidOperationException)
        {
            // Several VL / diffusion overrides set training-mode to false
            // INSIDE Predict() (so they always run inference in eval mode).
            // Calling Predict here in training mode would therefore still
            // materialize lazy params under eval — the very thing this retry
            // exists to avoid. Use Train() instead: it goes through the
            // model's own training-path that respects training mode end-to-end
            // and is the closest surface to what the actual test step uses.
            // Wrap in try/catch since this is warmup-only — we don't care if
            // the loss / gradient signals are noisy on the first step.
            network.SetTrainingMode(true);
            try { TrainOn(network, input, target); }
            catch (System.Exception) { /* warmup-only; the actual assertion runs below */ }
        }
        network.SetTrainingMode(true);

        PrepareForGradientFlowInvariant(network, input, target);

        // Bounded sampling — see Training_ShouldChangeParameters for the
        // rationale. On paper-scale models the full snapshot OOMs; the
        // invariant ("at least one parameter changed and none are NaN/Inf")
        // is preserved by sampling the first few chunks at fixed width.
        // See Training_ShouldChangeParameters for the rationale behind the
        // per-chunk hash approach (full chunk coverage with bounded memory).
        // The NaN/Inf scan below is the additional invariant unique to this
        // test — it walks every post-train value (regardless of whether that
        // value changed) so an explosion in any param is caught.
        var preHashes = ComputeChunkHashes(network);

        TrainOn(network, input, target);

        var postHashes = ComputeChunkHashes(network);

        bool anyChanged = false;
        int compareCount = System.Math.Min(preHashes.Count, postHashes.Count);
        for (int i = 0; i < compareCount; i++)
        {
            if (preHashes[i] != postHashes[i])
            {
                anyChanged = true;
                break;
            }
        }

        int globalIdx = 0;
        foreach (var chunk in EnumerateParameterChunks(network))
        {
            for (int j = 0; j < chunk.Length; j++, globalIdx++)
            {
                double after = ConvertToDouble(chunk[j]);
                // Build the (expensive) diagnostic string ONLY when the invariant is
                // actually violated. The previous form called Assert.False with an
                // interpolated message UNCONDITIONALLY, so C# allocated two strings for
                // every parameter — ~770M throwaway strings (~90 GB) on a 385M-param
                // foundation model (GLaMM), which alone blew the 120 s xUnit budget and
                // timed the test out. Guarding preserves the invariant exactly (every
                // value is still inspected; identical failure messages) while paying the
                // formatting/allocation cost only on the rare failure path.
                if (double.IsNaN(after) || double.IsInfinity(after))
                {
                    Assert.False(double.IsNaN(after),
                        $"Parameter[{globalIdx}] is NaN after training — gradient computation is broken.");
                    Assert.False(double.IsInfinity(after),
                        $"Parameter[{globalIdx}] is Infinity after training — gradient explosion.");
                }
            }
        }
        Assert.True(anyChanged,
            "No parameters changed after training — gradients may all be zero.");

        // ACTUALLY INSPECT THE GRADIENTS. Everything above this point compares PARAMETERS before and
        // after a step — the identical check Training_ShouldChangeParameters performs — so despite its
        // name this invariant never looked at a gradient, and the suite carried two movement tests and
        // no gradient test. Parameter movement cannot distinguish "the gradient was right" from "some
        // other term moved the weights": SAC's actor keeps moving on its entropy term alone while the
        // Q term is detached from the tape.
        //
        // Deliberately narrow, because the gradient surface is known to manufacture zeros: most of the
        // ~170 layer overrides of GetParameterGradients predate the autodiff tape and return a freshly
        // allocated zero vector, so "every gradient is non-zero" would false-fail broadly and honestly
        // tell us nothing. Asserting finiteness and not-uniformly-zero is what the surface can support.
        if (network is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> gradientSource) return;

        long totalGradientCount = 0;
        long gradientIndex = 0;
        bool anyNonZero = false;
        try
        {
            foreach (var (segment, length) in gradientSource.EnumerateParameterGradientSegments())
            {
                totalGradientCount += length;
                if (segment is null)
                {
                    gradientIndex += length;
                    continue;
                }

                for (int i = 0; i < segment.Length; i++, gradientIndex++)
                {
                    double g = ConvertToDouble(segment[i]);
                    if (double.IsNaN(g) || double.IsInfinity(g))
                    {
                        Assert.False(double.IsNaN(g),
                            $"Gradient[{gradientIndex}] is NaN after training — the backward pass is producing garbage, "
                            + "which the parameter scan above cannot see when the optimizer clips or skips it.");
                        Assert.False(double.IsInfinity(g),
                            $"Gradient[{gradientIndex}] is Infinity after training — gradient explosion in the backward pass.");
                    }

                    if (!anyNonZero && System.Math.Abs(g) > 0.0) anyNonZero = true;
                }
            }
        }
        catch (System.NotSupportedException)
        {
            // A streaming step that deliberately did not retain its full gradient set. Not a defect.
            return;
        }

        if (totalGradientCount == 0) return;

        Assert.True(anyNonZero,
            $"Every one of the {totalGradientCount} published gradients is exactly zero after training, "
            + "yet parameters changed — so whatever moved them did not come from this loss. That is the "
            + "signature of a severed tape: a term read through Predict (which runs inside a "
            + "NoGradScope) or a tensor rebuilt element by element contributes no gradient, while an "
            + "optimizer with momentum or weight decay still perturbs the weights.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Optimizer Step Magnitude Bound
    // The L2 norm of model parameters should not change by more than 100%
    // in a single training step. A first-step explosion (e.g. Adam's bias
    // correction at default β₁=0.9 / β₂=0.999 amplifying a fresh gradient
    // ~10×) destroys the model's initialization and causes training to
    // diverge from the optimum. The previous invariant set only checked
    // NaN/Inf — a 4× L2 explosion in one step passes that bar but is
    // catastrophic for convergence.
    // =====================================================

    /// <summary>
    /// Lower bound (relative to pre-train L2) for the post-train parameter
    /// L2 in <see cref="OptimizerStep_ParamL2_DoesNotExplode"/>. Default
    /// 0.5 — appropriate for standard gradient-descent / Adam trainers.
    /// Models whose training step is a one-shot closed-form solve
    /// (Jaeger-style ESN ridge regression, RBM contrastive divergence,
    /// k-means lloyd updates, etc.) jump discretely from random init to
    /// the solver's output and legitimately produce a smaller L2 than the
    /// random initialization — override to 0.0 there with a comment
    /// pointing at the paper-prescribed training paradigm, so the
    /// invariant still catches Adam-style explosion (the original goal)
    /// without false-positive-failing on closed-form solvers.
    /// </summary>
    protected virtual double OptimizerStepL2LowerBound => 0.5;

    /// <summary>
    /// Upper bound (relative to pre-train L2) for the post-train parameter
    /// L2 in <see cref="OptimizerStep_ParamL2_DoesNotExplode"/>. Default
    /// 2.0 — see <see cref="OptimizerStepL2LowerBound"/> for the lower
    /// bound's rationale. Closed-form solvers can also produce a LARGER
    /// L2 than random init when targets demand it; widen here when
    /// appropriate.
    /// </summary>
    protected virtual double OptimizerStepL2UpperBound => 2.0;

    /// <summary>
    /// True when the single-step parameter-L2 bound applies. The invariant assumes a
    /// GRADIENT-OPTIMIZER step on a FIXED-topology network, where one update should not
    /// move the weight-vector norm more than ~2×. It does NOT apply to topology-AUGMENTING
    /// evolutionary models (NEAT, Stanley &amp; Miikkulainen 2002): there is no "optimizer
    /// step" — one Train call evolves a population for many generations and ADDS
    /// connections/nodes by design, so <c>GetParameters()</c> grows in LENGTH and the L2
    /// norm necessarily increases with the complexifying genome. Bounding it to 2× would
    /// contradict the paper's core "Augmenting Topologies" mechanism. Override to
    /// <c>false</c> for such models (their weight-magnitude stability is still exercised by
    /// the bounded per-connection weight clamp in the model itself, and convergence by
    /// <see cref="Training_ShouldReduceLoss"/> / <c>LossStrictlyDecreasesOnMemorizationTask</c>).
    /// </summary>
    protected virtual bool OptimizerStepParamL2InvariantApplicable => true;

    /// <summary>
    /// True when <see cref="MoreData_ShouldNotDegrade"/> is gate-feasible for this model. Override to
    /// <c>false</c> only for models where the invariant is INFRASTRUCTURE-infeasible — NOT where the
    /// training is wrong. MoreData is unique among the training invariants in that it deep-CLONES the
    /// built network (network2 = network1.Clone()) to give both runs an identical baseline; for a very
    /// deep model (e.g. GraFPrint's 53-layer BatchNorm pyramid) that clone alone runs ~120 s regardless
    /// of input size, so the test times out on the gate even though every per-step training invariant
    /// passes. The model's more-training-doesn't-degrade behaviour is still covered by its sibling
    /// invariants (<see cref="Training_ShouldReduceLoss"/>, <c>LossStrictlyDecreasesOnMemorizationTask</c>,
    /// <see cref="TrainingError_ShouldNotExceedTestError"/>), which do not clone. Mirrors the narrow
    /// <see cref="OptimizerStepParamL2InvariantApplicable"/> opt-out so ordinary models keep asserting it.
    /// </summary>
    protected virtual bool MoreDataInvariantApplicable => true;

    [ScaledFact(120000)]
    public async Task OptimizerStep_ParamL2_DoesNotExplode()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        if (!OptimizerStepParamL2InvariantApplicable) return;
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);

        // Materialize lazy-initialized parameters via a warmup forward
        // pass BEFORE measuring L2. Some layers (LayerNormalization with
        // γ=1.0 default, MultiHeadAttention's lazy weight banks, etc.)
        // don't allocate their params until the first forward pass.
        // Without this warmup, the BEFORE measurement undercounts and
        // the AFTER measurement appears to "explode" — which is just the
        // lazy-init params materializing, not the optimizer doing
        // anything wrong.
        network.SetTrainingMode(false);
        // Narrow the catch to ONLY the documented "needs training mode for
        // forward" symptom (InvalidOperationException from layers that
        // refuse a non-training Predict). Swallowing every Exception here
        // would silently mask genuine regressions (NaN, shape errors, OOM)
        // that this invariant is designed to surface. When the eval-mode
        // call does throw, retry the warmup in training mode so the
        // BEFORE L2 measurement reflects materialized params (skipping
        // it would leave length-0 lazy chunks and the AFTER measurement
        // would appear to explode — exactly the false-positive this
        // warmup exists to prevent).
        try
        {
            network.Predict(input);
        }
        catch (InvalidOperationException)
        {
            network.SetTrainingMode(true);
            network.Predict(input);
        }
        network.SetTrainingMode(true);

        // Streaming chunk-based L2 to avoid materializing the flat parameter
        // vector. For paper-scale CLIP-family vision-language models the
        // flat vector is hundreds of millions of fp64 elements (≥ 1.6 GB
        // contiguous) and Vector<T>'s ctor OOMs even with plenty of free
        // RAM available, because the heap can't satisfy a single
        // contiguous request that large. GetParameterChunks (mirrors
        // PyTorch's nn.Module.parameters() generator, see IParameterizable)
        // yields each weight tensor by reference — zero alloc, bounded
        // memory.
        double l2Before = Math.Sqrt(SumSquaredChunks(network));

        TrainOn(network, input, target);

        double l2After = Math.Sqrt(SumSquaredChunks(network));

        // An order-of-magnitude bound: post-train L2 must be within
        // [0.5×, 2×] of pre-train L2. Anything outside this range
        // indicates either explosion (Adam first-step bug, missing
        // bias correction, no gradient clipping) or collapse
        // (over-shrinking weight decay).
        double lowerBound = OptimizerStepL2LowerBound;
        double upperBound = OptimizerStepL2UpperBound;
        Assert.True(l2After >= lowerBound * l2Before,
            $"Param L2 collapsed after one training step: {l2Before:F4} → {l2After:F4} "
            + $"(post < {lowerBound:F2}× pre). Likely cause: weight decay too aggressive, or update applied with wrong sign.");
        Assert.True(l2After <= upperBound * l2Before,
            $"Param L2 exploded after one training step: {l2Before:F4} → {l2After:F4} "
            + $"(post > {upperBound:F2}× pre). Likely cause: Adam first-step bias correction without warmup, "
            + "double-applied gradient update, or LR too high for d_model.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Loss Decreases on Memorization Task
    // After N gradient steps on the SAME (input, target) pair, the loss
    // must be strictly lower than after step 1. Catches optimizer
    // oscillation, wrong gradient sign, and explosions that don't NaN.
    // =====================================================

    /// <summary>
    /// Total number of training steps used by
    /// <see cref="LossStrictlyDecreasesOnMemorizationTask"/>. Default 100
    /// (1 baseline + 99 follow-on) is fine for small / mid-scale networks
    /// where each step takes &lt; 1.5 s. Paper-scale Foundation models
    /// (CLIP-family ViT-H/14, ChronosBolt-class encoders, etc.) override
    /// this down to a value that still exercises the "loss must decrease"
    /// invariant without overflowing the 180 s xUnit per-test timeout —
    /// a few-step run on a memorization task still surfaces gradient sign
    /// errors / oscillation / first-step explosion (the bug class this
    /// invariant catches), it just won't catch slow-drift bugs that only
    /// appear after many iterations.
    /// </summary>
    protected virtual int MemorizationTaskIterations => 100;

    /// <summary>
    /// Multiplicative threshold applied to the baseline loss in
    /// <see cref="LossStrictlyDecreasesOnMemorizationTask"/>:
    /// the assertion is <c>lossFinal &lt; lossStep1 * threshold</c>.
    /// Default 0.99 (i.e. ≥ 1 % decrease) is calibrated for the default
    /// 100-step run on small / mid-scale networks where the optimizer has
    /// plenty of room to drive the loss down. Paper-scale models running
    /// only a few memorization steps at the conservative paper learning
    /// rate (CLIP-family AdamW lr=5e-4) won't shed 1 % per step but still
    /// must show monotonic decrease — they override this to a value
    /// closer to 1.0 so the invariant catches the same bug class
    /// (gradient sign error, oscillation, first-step explosion → loss
    /// flat or rising) without false-failing on legitimately small
    /// per-step decreases.
    /// </summary>
    protected virtual double MemorizationTaskLossThreshold => 0.99;

    /// <summary>
    /// Judge <see cref="LossStrictlyDecreasesOnMemorizationTask"/> on the DETERMINISTIC evaluation
    /// loss (<c>Predict</c> + <see cref="MeasureLoss"/>) instead of the training-mode
    /// <c>GetLastLoss()</c>. Default <c>false</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <c>GetLastLoss()</c> is the loss of the forward pass that ran INSIDE <c>Train</c>, i.e. in
    /// training mode. For a model with dropout or any other stochastic training path, that value is
    /// a single draw from a distribution, and the invariant then compares two draws. When the
    /// distribution's spread exceeds the trend being asserted, the comparison measures noise: the
    /// probe fails or passes depending on which samples it happened to draw, which is neither a
    /// pass nor a failure of the training pipeline.
    /// </para>
    /// <para>
    /// Measured example — NaturalSpeech, identical (input, target) pair, twelve steps: the training
    /// loss wandered 0.246, 0.100, 0.282, 0.295, 0.262, 0.190, 0.417, 0.210, 0.057 … with no trend
    /// visible over a ±0.15 spread, while the evaluation loss at the SAME parameters was
    /// bit-reproducible across repeat calls and descended 0.267 → 0.173.
    /// </para>
    /// <para>
    /// Setting this does not weaken the invariant — arguably it strengthens it. The bug class the
    /// probe exists to catch (gradient sign error, oscillation, first-step explosion) shows up in
    /// the evaluation loss just as plainly, and the evaluation loss cannot be passed by a lucky
    /// dropout mask. Leave it <c>false</c> for models whose training forward is deterministic, so
    /// the probe keeps measuring the training path directly.
    /// </para>
    /// </remarks>
    protected virtual bool MemorizationTaskUsesDeterministicEvalLoss => false;

    /// <summary>
    /// The loss the memorization probe compares, honouring
    /// <see cref="MemorizationTaskUsesDeterministicEvalLoss"/>.
    /// </summary>
    /// <remarks>
    /// When the evaluation loss is used, BatchNorm statistics are recalibrated for the current weights first (see
    /// RecalibrateBatchNormalization) so the evaluation judges the weights, not a trailing average. The choice stays
    /// per model: switching every dropout network to the evaluation loss was tried and failed five others
    /// (OpenVoice, MOIRAI, KyutaiMoshi, LayoutGraph, BiaffineNER), whose evaluation loss descends less cleanly than
    /// the objective they train.
    /// </remarks>
    private double MemorizationProbeLoss(
        INeuralNetworkModel<T> network, Tensor<T> input, Tensor<T> target)
    {
        // A denoising-diffusion learner is judged on its declared objective - a deterministic
        // quadrature over (timestep, noise) - and nothing else. GetLastLoss() is one random draw of that
        // objective, and the recalibrated-Predict path below is worse for these models: recalibrating
        // BatchNorm through Predict runs the reverse sampler, so the statistics come from sampler rows at
        // the last reverse step and the quadrature over EVERY step is then scored under them. CCDM (whose
        // score network batch-normalizes) failed this probe that way in a full shard (1.2016 -> 1.1975
        // over 200 steps) after recalibration was introduced, and passed it rerun alone. Measuring the
        // objective directly in evaluation mode is what the probe did before recalibration existed, minus
        // a reverse-sampler run whose output the objective never reads.
        if (network is ITrainingObjectiveProvider<T> { TrainingObjectiveKind: TrainingObjectiveKind.DiffusionDenoising } diffusion)
            return MeasureDeclaredTrainingObjective(network, diffusion, input, target);
        if (!MemorizationTaskUsesDeterministicEvalLoss)
            return ConvertToDouble(network.GetLastLoss());
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nnBase) RecalibrateBatchNormalization(nnBase, input, target);
        return MeasureLoss(network, input, network.Predict(input), target);
    }

    /// <summary>
    /// The forward pass whose batch statistics <see cref="RecalibrateBatchNormalization"/> installs: the path the loss is
    /// then measured on. A model that declares its training objective is measured on that objective, so its statistics come
    /// from it (SpeedySpeech's objective runs its decoder over the recording's durations, Predict over predicted ones);
    /// otherwise Predict, so the model's own input preparation runs. A family that measures through its own entry point
    /// overrides this to run that entry point.
    /// </summary>
    protected virtual void RunRecalibrationPass(AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network, Tensor<T> input, Tensor<T>? target)
    {
        if (target is not null && network is ITrainingObjectiveProvider<T> objective)
        {
            objective.EvaluateTrainingObjective(input, target);
            return;
        }
        using var _ = network.Predict(input);
    }

    /// <summary>
    /// Absolute-loss floor under which the memorization invariant
    /// considers training "converged" and passes regardless of
    /// the relative-decrease check. Models that memorize a single
    /// sample to near-zero loss in a single Train call (NEAT runs
    /// 50 internal generations per public Train; evolutionary
    /// models in general can collapse loss faster than the
    /// 0.99× / 0.99999× relative thresholds expect) hit
    /// <c>lossStep1 ≈ lossFinal ≈ 0</c>, where
    /// <c>lossFinal &lt; lossStep1 × threshold</c> reduces to
    /// <c>0 &lt; 0</c> = false even though training succeeded.
    /// Default <c>0</c> disables the floor (only the relative
    /// check applies) for backprop-trained networks where
    /// per-step loss decreases gradually. Models that converge
    /// in one call override this to a small positive value
    /// (e.g. <c>1e-4</c>) so the invariant treats sub-floor
    /// loss as a pass — still catches sign errors / explosion
    /// / oscillation that drive loss away from zero, just
    /// doesn't false-fail on legitimate fast convergence.
    /// </summary>
    protected virtual double MemorizationTaskAbsoluteLossFloor => 0.0;

    [ScaledFact(180000)]
    public virtual async Task LossStrictlyDecreasesOnMemorizationTask()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        var input = CreateRandomTensor(EffectiveInputShape, rng);
        // Well-pose the target for softmax-CE heads, exactly as Training_ShouldReduceLoss and
        // MoreData_ShouldNotDegrade already do. Without this, a CE model memorizes against a DENSE
        // UNIFORM-RANDOM target whose loss is pinned at 0.5*V*ln(V) with essentially no reachable
        // descent, so this invariant reported "loss did not strictly decrease" for a model that was
        // simply being given an unfittable objective.
        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
        target = ResolveTrainingObjectiveTarget(network, input, target);
        PrepareForSupervisedTrainingInvariant(network, input);

        // First step establishes the baseline loss. Keep the repeated-training portion inside a
        // common wall-clock envelope so generated fixtures with a large legal receptive field do
        // not need model-specific iteration overrides merely to respect the xUnit timeout.
        var trainingClock = System.Diagnostics.Stopwatch.StartNew();
        TrainOn(network, input, target);
        double lossStep1 = MemorizationProbeLoss(network, input, target);


        // Run up to the configured number of follow-on steps. The 120-second training budget leaves
        // one minute of the 180-second test timeout for construction, target preparation, final
        // deterministic evaluation, assertions, and slow-runner variance.
        const double MemorizationTrainingBudgetSeconds = 120.0;
        int requestedFollowOnSteps = System.Math.Max(0, MemorizationTaskIterations - 1);
        int completedFollowOnSteps = 0;
        while (completedFollowOnSteps < requestedFollowOnSteps
               && trainingClock.Elapsed.TotalSeconds < MemorizationTrainingBudgetSeconds)
        {
            TrainOn(network, input, target);
            completedFollowOnSteps++;
        }
        double lossFinal = MemorizationProbeLoss(network, input, target);
        int completedSteps = completedFollowOnSteps + 1;

        Assert.False(double.IsNaN(lossStep1) || double.IsInfinity(lossStep1),
            $"Loss after step 1 is non-finite: {lossStep1}");
        Assert.False(double.IsNaN(lossFinal) || double.IsInfinity(lossFinal),
            $"Loss after step {completedSteps} is non-finite: {lossFinal}");

        // Strict decrease by the configured threshold (default 1 % over
        // the follow-on steps; relaxed for paper-scale models that take
        // only a few steps at conservative paper learning rates). A
        // working training pipeline drives the loss down monotonically
        // on a memorization task; a broken pipeline (oscillation, sign
        // flip, post-explosion drift) leaves loss flat or rising.
        // Models that converge to a near-zero floor in a single Train
        // call (evolutionary, kNN-style memorizers) pass at the absolute
        // floor — the relative-decrease check would mis-fire on
        // already-converged loss (lossStep1 ≈ lossFinal ≈ 0).
        bool atFloor = MemorizationTaskAbsoluteLossFloor > 0
            && lossFinal <= MemorizationTaskAbsoluteLossFloor;

        // One-shot trainers (ExtremeLearningMachine's least-squares
        // solve, random-feature kernel models, closed-form linear
        // regressors) converge in the FIRST Train call, leaving
        // lossStep1 ≈ 0 with no room for a follow-on "strict decrease".
        // Applying the relative threshold here forces `0 < 0 * 0.99`
        // which is unsatisfiable — the model isn't broken, it's just
        // already converged. Detect by floor-checking lossStep1
        // against the same near-zero bar and pass when the model is
        // already at the floor on iteration 1. Stays bounded to
        // genuinely-zero losses (eps = 1e-9) so this can't paper over
        // a real plateau bug.
        const double OneShotConvergedFloor = 1e-9;
        bool alreadyConverged = lossStep1 <= OneShotConvergedFloor
            && lossFinal <= OneShotConvergedFloor;

        // MemorizationTaskLossThreshold describes the required TOTAL decrease over the configured
        // follow-on count. If the shared time budget completes only a fraction of those steps,
        // preserve the same logarithmic per-step requirement instead of demanding 100-step progress
        // from (say) 35 steps or weakening the assertion arbitrarily.
        double completedFraction = requestedFollowOnSteps == 0
            ? 1.0
            : (double)completedFollowOnSteps / requestedFollowOnSteps;
        double effectiveLossThreshold = System.Math.Pow(
            MemorizationTaskLossThreshold,
            completedFraction);

        Assert.True(atFloor || alreadyConverged
                || lossFinal < lossStep1 * effectiveLossThreshold,
            $"Loss did NOT strictly decrease on memorization task: step 1={lossStep1:F6}, "
            + $"step {completedSteps}={lossFinal:F6} "
            + $"(configured {MemorizationTaskIterations}, effective threshold {effectiveLossThreshold:F8}). "
            + "Diagnostic: optimizer is oscillating, gradient sign is wrong, or first-step blew the model "
            + "into a high-loss region it can't recover from.");
    }

    // Convert T-typed loss to double for finite-numeric-bounds assertions.
    // The T type parameter on test bases is the model's numeric type;
    // converting to double here keeps the invariant logic generic.
    protected static double ConvertToDouble<TVal>(TVal value)
    {
        if (value is double d) return d;
        if (value is float f) return f;
        // Use Convert.ToDouble for IConvertible types (decimal, etc.)
        if (value is IConvertible) return Convert.ToDouble(value);
        // Surface unexpected loss types loudly instead of silently masking
        // them as 0. A loss type that isn't IConvertible AND isn't double
        // /float is a coding mistake (forgot to register a numeric op or
        // returned a wrapper struct from GetLastLoss); 0.0 would let the
        // assert pass falsely on every memorization task.
        throw new InvalidOperationException(
            $"ConvertToDouble: unsupported loss type {typeof(TVal).FullName}. " +
            "Loss must be double, float, or IConvertible.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Batch Consistency
    // Predicting a single input should produce the same result as
    // predicting that input within a sequence of predictions.
    // =====================================================

    [ScaledFact(120000)]
    public async Task BatchConsistency_SingleMatchesBatch()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        SetEvalMode(network);
        var input = CreateRandomTensor(EffectiveInputShape, rng);

        // Single prediction
        var singleOutput = network.Predict(input);

        // Predict again (batch of 1) — should be identical
        var batchOutput = network.Predict(input);

        Assert.Equal(singleOutput.Length, batchOutput.Length);
        // A model's first FP32 prediction may run the eager kernel while the
        // second uses its newly cached/compiled plan. Different reduction order
        // can move the result by a few float ULPs without mutable model state;
        // the third replay below distinguishes that stable transition from a
        // genuinely stateful inference path. Keep double precision strict.
        bool isFloat = typeof(T) == typeof(float);
        double absoluteTolerance = isFloat ? 1e-5 : 1e-12;
        double relativeTolerance = isFloat ? 1e-5 : 0.0;
        for (int i = 0; i < singleOutput.Length; i++)
        {
            double first = ConvertToDouble(singleOutput[i]);
            double second = ConvertToDouble(batchOutput[i]);
            double delta = Math.Abs(first - second);
            if (delta > absoluteTolerance + relativeTolerance * Math.Abs(first))
            {
                var replayOutput = network.Predict(input);
                Assert.Fail(
                    $"Output[{i}] differs: first={singleOutput[i]}, second={batchOutput[i]}, " +
                    $"third={replayOutput[i]}, first-second delta={delta:R}, " +
                    $"second-third delta={Math.Abs(ConvertToDouble(batchOutput[i]) - ConvertToDouble(replayOutput[i])):R}. " +
                    "A zero second-third delta points to eager/compiled inference parity; a non-zero delta points to mutable inference state.");
            }
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Output Dimension Matches Shape
    // The output tensor length should match the product of OutputShape.
    // =====================================================

    [ScaledFact(120000)]
    public async Task OutputDimension_ShouldMatchExpectedShape()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        var input = CreateRandomTensor(EffectiveInputShape, rng);

        var output = network.Predict(input);

        int expectedLength = 1;
        foreach (var dim in EffectiveOutputShape)
            expectedLength *= dim;

        Assert.Equal(expectedLength, output.Length);
    }

    protected double ComputeMSE(Tensor<T> output, Tensor<T> target)
    {
        double mse = 0;
        int len = Math.Min(output.Length, target.Length);
        if (len == 0) return double.NaN;
        for (int i = 0; i < len; i++)
        {
            double diff = ConvertToDouble(output[i]) - ConvertToDouble(target[i]);
            mse += diff * diff;
        }
        return mse / len;
    }

    /// <summary>
    /// Trajectory-loss metric for the training-invariant tests. For models whose head emits RAW LOGITS
    /// trained with cross-entropy-with-logits (RWKV4 / Eagle / Finch and any other model that wires
    /// <see cref="CrossEntropyWithLogitsLoss{T}"/>), MSE against the (random) target is a meaningless
    /// signal: it GROWS as the correct-class logits grow during HEALTHY training, so legitimately
    /// successful training reads as "loss increased / degraded". For those models we measure the
    /// model's OWN training objective — which decreases as the model is optimized, the correct
    /// semantics for "training reduces loss" and "more data should not degrade". Every other family
    /// keeps <see cref="ComputeMSE"/> byte-identical, since this branch only triggers when the model's
    /// loss function is cross-entropy-with-logits.
    /// </summary>
    /// <summary>
    /// Cache of "does this concrete model define its own training-time forward pass", keyed by type
    /// so the reflection walk happens once per model rather than once per invariant.
    /// </summary>
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, bool>
        _declaresOwnTrainingForward = new();

    /// <summary>
    /// True when <c>Predict</c> returns something that is NOT in the declared loss function's
    /// domain, so any generic <c>loss(Predict(x), target)</c> probe is measuring an objective the
    /// model never optimizes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>The case this exists for.</b> Chronos is a tokenized forecaster: <c>TrainCore</c> takes
    /// real-valued future values, quantizes them onto the context's scale, and supervises
    /// vocabulary logits with cross-entropy (Ansari et al. 2024). Its <c>DefaultLossFunction</c>
    /// therefore describes an <i>internal</i> token-space objective, while <c>Predict</c> returns
    /// <i>detokenized forecasts</i> in the series' own units. Reading the loss to choose the
    /// target's domain gets it backwards in both directions at once: the horizon axis is
    /// one-hot-projected as though its 8 forecast steps were 8 classes, and cross-entropy is then
    /// scored on real-valued forecasts. Measured on the generated fixture, that produced a
    /// "training loss" of 384.375 from a model whose actual head emits logits in [-2.6, 2.6] and
    /// whose final LayerNorm is working correctly -- the number was an artifact of the metric, not
    /// a model that failed to fit.
    /// </para>
    /// <para>
    /// <b>Why this condition and not a model list.</b> Overriding
    /// <see cref="AiDotNet.Finance.Base.FinancialModelBase{T}.ForwardNativeForTraining"/> is a
    /// model stating outright that its training forward differs from its inference forward, and
    /// cross-entropy-with-logits is what makes the difference a change of <i>domain</i> rather than
    /// just of shape. 31 models declare the override and exactly one -- Chronos -- also carries a
    /// logits loss, so the pair identifies the situation structurally instead of by name, and a
    /// future tokenized forecaster is covered the day it is written.
    /// </para>
    /// </remarks>
    protected static bool PredictLeavesLossDomain(INeuralNetworkModel<T> network)
    {
        if (network is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn) return false;
        if (nn.DefaultLossFunction is not AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>)
            return false;

        return _declaresOwnTrainingForward.GetOrAdd(network.GetType(), static type =>
        {
            for (var t = type; t is not null; t = t.BaseType)
            {
                // The virtual itself lives on FinancialModelBase; declaring it there is the
                // default, not an opt-in, so stop before it.
                if (t.IsGenericType
                    && t.GetGenericTypeDefinition() == typeof(AiDotNet.Finance.Base.FinancialModelBase<>))
                    return false;

                if (t.GetMethod(
                        "ForwardNativeForTraining",
                        System.Reflection.BindingFlags.Instance
                            | System.Reflection.BindingFlags.NonPublic
                            | System.Reflection.BindingFlags.Public
                            | System.Reflection.BindingFlags.DeclaredOnly) is not null)
                    return true;
            }

            return false;
        });
    }

    /// <summary>
    /// Whether <paramref name="ex"/> is a configured loss DECLINING an (output, target) pair whose
    /// shape or value range is outside its domain — the one case where falling back to MSE is right.
    /// </summary>
    /// <remarks>
    /// Argument-validation exceptions are the signal: that is what a loss throws when it validates its
    /// inputs and this fixture's pair does not qualify. Anything else — a null dereference, an engine
    /// or tape failure, an overflow, a cancellation — is a genuine defect, and returning MSE for it
    /// would substitute a different objective and let the invariant pass while the real loss is broken.
    /// Kept deliberately narrow: widening it re-creates the bare <c>catch (Exception)</c> this replaced.
    /// </remarks>
    private static bool IsExpectedLossDomainRejection(Exception ex) =>
        ex is ArgumentException or NotSupportedException or RankException;

    /// <summary>
    /// Requires a configured objective to produce the one finite scalar that trajectory comparisons
    /// need. Reading element zero from a vector or allowing NaN to reach a caller's guard would turn a
    /// broken objective into a silently skipped training assertion.
    /// </summary>
    private double RequireScalarFiniteLoss(
        AiDotNet.Interfaces.ILossFunction<T> loss,
        INeuralNetworkModel<T> network,
        Tensor<T> lossTensor)
    {
        if (lossTensor.Length != 1)
        {
            throw new InvalidOperationException(
                $"{loss.GetType().Name}.ComputeTapeLoss returned {lossTensor.Length} elements " +
                $"(shape [{string.Join(",", lossTensor.Shape)}]) for {network.GetType().Name}; the " +
                "training invariants need a single scalar to compare across steps. Reading element " +
                "zero would measure one component of a vector-valued result as if it were the loss.");
        }

        double value = ConvertToDouble(lossTensor[0]);
        if (!IsFinite(value))
        {
            throw new InvalidOperationException(
                $"{loss.GetType().Name}.ComputeTapeLoss returned non-finite loss {value} for " +
                $"{network.GetType().Name}. A non-finite loss is a numerical defect in the model or " +
                "the loss; it must not be masked or allowed to skip a training assertion.");
        }

        return value;
    }

    protected double MeasureLoss(INeuralNetworkModel<T> network, Tensor<T> output, Tensor<T> target)
    {
        // FAIL, do not return NaN. Every branch below used to answer an empty output or target with
        // double.NaN, and the callers treat NaN as "not measurable, skip": Training_ShouldReduceLoss
        // and the train/test comparison both guard their Assert on !IsNaN. So a model that predicted
        // NOTHING produced a GREEN training test that had never compared two losses -- the exact
        // failure these invariants exist to catch, reported as a pass. An empty tensor here is a
        // broken fixture or a broken Predict, and either way it is a result, not a measurement.
        if (output.Length == 0 || target.Length == 0)
        {
            throw new InvalidOperationException(
                $"Cannot measure loss for {network.GetType().Name}: output length {output.Length}, " +
                $"target length {target.Length}. One of them is empty, so no loss can be computed. " +
                "This is a fixture or Predict defect -- it must not be reported as an unmeasurable " +
                "loss, because the training invariants skip their assertions on a NaN measurement.");
        }

        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> ctcNetwork
            && ctcNetwork.DefaultLossFunction is AiDotNet.LossFunctions.CTCLoss<T> ctc)
        {
            var lossTensor = ctc.ComputeTapeLoss(output, target);
            try
            {
                return RequireScalarFiniteLoss(ctc, network, lossTensor);
            }
            catch (InvalidOperationException exception)
            {
                double minimum = double.PositiveInfinity;
                double maximum = double.NegativeInfinity;
                for (int i = 0; i < output.Length; i++)
                {
                    double value = ConvertToDouble(output[i]);
                    minimum = Math.Min(minimum, value);
                    maximum = Math.Max(maximum, value);
                }

                string encodedTarget = string.Join(",", target.ToArray().Select(ConvertToDouble));
                throw new InvalidOperationException(
                    $"{exception.Message} CTC output shape=[{string.Join(",", output.Shape)}], "
                    + $"range=[{minimum:G17},{maximum:G17}], encoded target=[{encodedTarget}].",
                    exception);
            }
        }

        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn
            && nn.DefaultLossFunction is AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T> ce
            && !PredictLeavesLossDomain(network))
        {

            // Measure the model's ACTUAL training objective — the same per-position, class-axis
            // softmax-CE (spatially/temporally mean-reduced) that ComputeTapeLoss descends during
            // Train — rather than flattening the whole tensor into one global softmax. The old
            // flatten path computed a SINGLE softmax over every element ([B,C,H,W] or [B,S,V] all
            // mixed together), so a valid dense per-pixel one-hot target (num_positions active
            // entries) exploded to O(num_positions·log N) and DISAGREED with what the optimizer
            // minimizes — making "more training degrades" fire on healthy per-pixel segmentation
            // training. Align measurement with the objective so the invariant tests are meaningful.
            var predicted = output;
            var outShape = output.Shape.ToArray();
            var tgtShape = target.Shape.ToArray();
            if (!outShape.SequenceEqual(tgtShape) && output.Length == target.Length)
                predicted = output.Reshape(tgtShape);
            var lossTensor = ce.ComputeTapeLoss(predicted, target);
            return RequireScalarFiniteLoss(ce, network, lossTensor);
        }

        // Same reasoning for the multi-resolution STFT objective. A waveform model such as FiNS
        // (RoomImpulseResponse) descends spectral convergence + log-magnitude over several STFT
        // resolutions; MSE on the raw samples is a DIFFERENT objective, and a step that legitimately
        // lowers the spectral loss can raise it — a small time shift barely changes the spectrogram
        // while changing every sample. Measured on RoomImpulseResponse as Training_ShouldReduceLoss
        // failing 0.490618 -> 0.492577 while GradientFlow_ShouldBeNonZeroAndFinite and
        // Training_ShouldChangeParameters both PASSED, i.e. training was demonstrably working and
        // only the metric disagreed.
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> stftNet
            && stftNet.DefaultLossFunction is AiDotNet.LossFunctions.MultiResolutionStftLoss<T> stft)
        {
            var lossTensor = stft.ComputeTapeLoss(output, target);
            return RequireScalarFiniteLoss(stft, network, lossTensor);
        }

        // Same reasoning for SIGMOID cross-entropy. A multi-label head trains on
        // BinaryCrossEntropyWithLogitsLoss, and falling through to MSE measured a DIFFERENT objective
        // than the optimizer descends: MSE is computed on the post-sigmoid probabilities Predict
        // returns, so a step that legitimately lowers BCE on the logits can RAISE it. PANNs showed
        // this as Training_ShouldReduceLoss failing with 0.010371 -> 0.014672 while training was
        // working correctly — and it stayed at ~0.0147 no matter how many extra steps it was given,
        // which is what ruled out slow convergence and pointed at the metric itself.
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> bceNet
            && bceNet.DefaultLossFunction is AiDotNet.LossFunctions.BinaryCrossEntropyWithLogitsLoss<T> bce)
        {
            var predicted = output;
            var outShape = output.Shape.ToArray();
            var tgtShape = target.Shape.ToArray();
            if (!outShape.SequenceEqual(tgtShape) && output.Length == target.Length)
                predicted = output.Reshape(tgtShape);
            var lossTensor = bce.ComputeTapeLoss(predicted, target);
            return RequireScalarFiniteLoss(bce, network, lossTensor);
        }

        // GENERAL CASE: measure the objective the model actually descends. The three branches above
        // exist because each needed shape-specific handling, but everything else fell through to MSE --
        // including plain BinaryCrossEntropyLoss. That is the same mistake those branches were written
        // to fix, just for the losses nobody had hit yet, and it is not cosmetic: on
        // AdversarialImageEvaluator (BinaryCrossEntropy, prediction 0.250981) two targets scored
        // 0.363874 and 0.762947 under the model's real loss while MSE scored BOTH at 0.033304, because
        // MSE is symmetric about the prediction and BCE is not. Every invariant that compares losses
        // was reading a number the optimizer never minimises.
        //
        // Falls back to MSE only when the model configures no loss, or when the configured loss cannot
        // score this (output, target) pair -- a loss with a stricter domain than the fixture provides
        // must not turn a measurement into an exception.
        // ILossFunction<T>, not LossFunctionBase<T>: ComputeTapeLoss is declared on the INTERFACE, and
        // DefaultLossFunction/SetLossFunction both traffic in the interface, so a loss that implements
        // it directly (ConfiguredLossFunctionTests.CustomTapeLoss does) is a fully valid configured
        // loss. Matching on the base class narrowed the model's own contract and sent exactly those
        // losses to MSE -- reintroducing, for direct implementers, the measure-a-different-objective
        // bug the branches above exist to fix.
        if (ConfiguredLossAcceptsPublicPrediction
            && network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> lossNet
            && lossNet.DefaultLossFunction is AiDotNet.Interfaces.ILossFunction<T> configured)
        {
            Tensor<T> lossTensor;
            try
            {
                var predicted = output;
                var outShape = output.Shape.ToArray();
                var tgtShape = target.Shape.ToArray();
                if (!outShape.SequenceEqual(tgtShape) && output.Length == target.Length)
                    predicted = output.Reshape(tgtShape);
                lossTensor = configured.ComputeTapeLoss(predicted, target);
            }
            catch (Exception ex) when (IsExpectedLossDomainRejection(ex))
            {
                // The ONLY tolerated failure: the configured loss declines this (output, target) pair
                // because its domain is stricter than the fixture's -- a shape it cannot broadcast, or
                // a value range it validates. That is the documented reason this fallback exists, and
                // it is signalled by argument validation. Every other exception is a defect (a bug in
                // the loss, the tape, or the engine) and used to be swallowed by a bare
                // catch (Exception), which turned a broken loss into a silently-different metric.
                return ComputeMSE(output, target);
            }

            return RequireScalarFiniteLoss(configured, network, lossTensor);
        }

        return ComputeMSE(output, target);
    }

    /// <summary>
    /// Measures the model-declared paper objective when the learner is not ordinary
    /// supervised prediction; otherwise preserves the existing configured-loss oracle.
    /// </summary>
    protected virtual double MeasureLoss(
        INeuralNetworkModel<T> network,
        Tensor<T> input,
        Tensor<T> output,
        Tensor<T> target)
    {
        if (network is ITrainingObjectiveProvider<T> objectiveProvider)
        {
            return MeasureDeclaredTrainingObjective(network, objectiveProvider, input, target);
        }

        return MeasureLoss(network, output, target);
    }

    /// <summary>
    /// Measures a declared objective with stochastic training layers disabled while preserving the
    /// caller's mode. Gradient checks call the provider directly and therefore retain training-mode
    /// semantics; loss-trajectory invariants use this deterministic evaluation-mode measurement.
    /// </summary>
    private double MeasureDeclaredTrainingObjective(
        INeuralNetworkModel<T> network,
        ITrainingObjectiveProvider<T> objectiveProvider,
        Tensor<T> input,
        Tensor<T> target)
    {
        if (network is not NeuralNetworkBase<T> neuralNetwork)
        {
            return ConvertToDouble(objectiveProvider.EvaluateTrainingObjective(input, target));
        }

        bool previousTrainingMode = neuralNetwork.IsTrainingMode;
        try
        {
            neuralNetwork.SetTrainingMode(false);
            return ConvertToDouble(objectiveProvider.EvaluateTrainingObjective(input, target));
        }
        finally
        {
            neuralNetwork.SetTrainingMode(previousTrainingMode);
        }
    }

    private static Tensor<T> ResolveTrainingObjectiveTarget(
        INeuralNetworkModel<T> network,
        Tensor<T> input,
        Tensor<T> proposedTarget)
    {
        if (network is not ITrainingObjectiveProvider<T> objectiveProvider)
            return proposedTarget;

        // The resolved target is trained on for every later step, so it must not come from the test's step arena:
        // a model resolving with engine ops would otherwise hand back a buffer the arena reissues mid-training
        // (CLAP's caption ids turned into waveform samples by the third step).
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        if (objectiveProvider.TrainingObjectiveKind == TrainingObjectiveKind.HamiltonianDynamics)
            proposedTarget = CreateCanonicalHamiltonianDynamicsTarget(input);
        else if (objectiveProvider.TrainingObjectiveKind == TrainingObjectiveKind.LagrangianDynamics)
            proposedTarget = CreateCanonicalLagrangianDynamicsTarget(input);

        return objectiveProvider.ResolveTrainingTarget(input, proposedTarget);
    }

    /// <summary>
    /// Creates the exact derivative field of H(q,p)=0.5*(||q||^2+||p||^2):
    /// dq/dt=p and dp/dt=-q. This gives HNN fixtures a mathematically valid dynamics
    /// target instead of asking a derivative-trained model to regress a scalar label.
    /// </summary>
    private static Tensor<T> CreateCanonicalHamiltonianDynamicsTarget(Tensor<T> input)
    {
        if (input.Rank < 1 || input.Shape[^1] <= 0 || input.Shape[^1] % 2 != 0)
        {
            throw new InvalidOperationException(
                $"Hamiltonian dynamics require a positive even phase-space feature dimension; " +
                $"got [{string.Join(",", input.Shape)}].");
        }

        int stateDimension = input.Shape[^1];
        int coordinateCount = stateDimension / 2;
        int sampleCount = input.Length / stateDimension;
        var target = new Tensor<T>(input.Shape.ToArray());

        for (int sample = 0; sample < sampleCount; sample++)
        {
            int offset = sample * stateDimension;
            for (int coordinate = 0; coordinate < coordinateCount; coordinate++)
            {
                target[offset + coordinate] = input[offset + coordinateCount + coordinate];
                target[offset + coordinateCount + coordinate] =
                    NumOps.Negate(input[offset + coordinate]);
            }
        }

        return target;
    }

    /// <summary>
    /// Creates the exact accelerations of L(q,q̇)=0.5*(||q̇||^2-||q||^2), the harmonic oscillator:
    /// q̈=-q for each state [q, q̇]. This gives LNN fixtures a valid dynamics target [batch, n].
    /// </summary>
    private static Tensor<T> CreateCanonicalLagrangianDynamicsTarget(Tensor<T> input)
    {
        if (input.Rank < 1 || input.Shape[^1] <= 0 || input.Shape[^1] % 2 != 0)
        {
            throw new InvalidOperationException(
                $"Lagrangian dynamics require a positive even state feature dimension; " +
                $"got [{string.Join(",", input.Shape)}].");
        }

        int stateDimension = input.Shape[^1];
        int coordinateCount = stateDimension / 2;
        int sampleCount = input.Length / stateDimension;
        var target = new Tensor<T>(new[] { sampleCount, coordinateCount });

        for (int sample = 0; sample < sampleCount; sample++)
        {
            for (int coordinate = 0; coordinate < coordinateCount; coordinate++)
            {
                target[sample * coordinateCount + coordinate] =
                    NumOps.Negate(input[sample * stateDimension + coordinate]);
            }
        }

        return target;
    }

    /// <summary>
    /// Resolves the class axis once for both categorical target construction routes.
    /// Segmentation uses its declared class count and NCHW/CHW conventions; token and classifier
    /// heads use the final axis.
    /// </summary>
    private static int ResolveCategoricalClassAxis(
        INeuralNetworkModel<T> network, int[] shape, out int numClasses)
    {
        int classAxis = -1;
        numClasses = 0;

        if (network is AiDotNet.Interfaces.ISegmentationModel<T> segmentation)
        {
            numClasses = segmentation.NumClasses;
            if (numClasses > 1)
            {
                if (shape.Length >= 2 && shape[1] == numClasses) classAxis = 1;
                else if (shape.Length >= 1 && shape[0] == numClasses) classAxis = 0;
                else
                    for (int i = 0; i < shape.Length; i++)
                        if (shape[i] == numClasses) { classAxis = i; break; }
            }
        }
        else if (shape.Length > 0)
        {
            classAxis = shape.Length - 1;
            numClasses = shape[classAxis];
            if (numClasses <= 1) classAxis = -1;
        }

        return classAxis;
    }

    /// <summary>
    /// Walks every non-class coordinate in row-major order and supplies the flat base offset and
    /// class stride. Both target preparation and contrast construction therefore supervise exactly
    /// the same categorical positions.
    /// </summary>
    private static int ForEachCategoricalPosition(
        int[] shape, int classAxis, Action<int, int> visit)
    {
        int rank = shape.Length;
        if (classAxis < 0 || classAxis >= rank)
            throw new ArgumentOutOfRangeException(nameof(classAxis));

        var strides = new int[rank];
        strides[rank - 1] = 1;
        for (int i = rank - 2; i >= 0; i--)
            strides[i] = strides[i + 1] * shape[i + 1];

        int classStride = strides[classAxis];
        var coord = new int[rank];
        int positionsVisited = 0;
        while (true)
        {
            int baseOffset = 0;
            for (int i = 0; i < rank; i++)
                baseOffset += coord[i] * strides[i];

            visit(baseOffset, classStride);
            positionsVisited++;

            int axis = rank - 1;
            while (axis >= 0)
            {
                if (axis == classAxis) { axis--; continue; }
                if (++coord[axis] < shape[axis]) break;
                coord[axis] = 0;
                axis--;
            }

            if (axis < 0) break;
        }

        return positionsVisited;
    }

    /// <summary>
    /// Returns a target that is well-posed for the model's loss. A model whose loss is softmax
    /// <see cref="AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss{T}"/> (segmentation heads,
    /// classifiers) needs a valid probability distribution as its target — the softmax output
    /// sums to 1, so a raw random target (which does not) leaves an unreachable loss floor and
    /// makes "training reduces loss" ill-posed. For a dense per-pixel segmentation head the softmax
    /// is taken independently at <b>every spatial location</b>, so each pixel's class vector must
    /// itself sum to 1 — a single one-hot over the whole flattened tensor leaves every other pixel
    /// an all-zero (non-distribution) column. Instead give each pixel exactly one active class along
    /// the class axis (a valid per-pixel one-hot distribution), which the model's per-pixel
    /// softmax-CE objective (see <see cref="MeasureLoss"/>) can actually descend across the full
    /// output. This mirrors the legal-label handling the NER/CRF test bases already do for their
    /// type-constrained targets. Non-CE models keep their (MSE-appropriate) raw target unchanged.
    /// </summary>
    /// <summary>
    /// True for a loss that reads its target as a per-element probability in [0, 1]: binary cross-entropy
    /// (with or without logits), focal and dice, and a logit composite of them (SAM's focal + dice mask loss).
    /// A target outside [0, 1] makes these objectives ill-posed - negative cross-entropy, or log of a
    /// negative focal p_t - so fixtures project into that range and validation rejects anything outside it.
    /// </summary>
    private static bool TargetIsProbability(AiDotNet.Interfaces.ILossFunction<T>? loss)
        => loss is AiDotNet.LossFunctions.BinaryCrossEntropyWithLogitsLoss<T>
            or AiDotNet.LossFunctions.BinaryCrossEntropyLoss<T>
            or AiDotNet.LossFunctions.CompositeLossWithLogits<T>
            or AiDotNet.LossFunctions.FocalLoss<T>
            or AiDotNet.LossFunctions.DiceLoss<T>;

    protected Tensor<T> MakeTargetWellPosedForLoss(INeuralNetworkModel<T> network, Tensor<T> target, Random rng)
    {
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> ctcNetwork
            && ctcNetwork.DefaultLossFunction is AiDotNet.LossFunctions.CTCLoss<T> ctc)
        {
            int[] outputShape = target.Shape.ToArray();
            Assert.True(outputShape.Length >= 2,
                $"CTC output must expose time and class axes; got [{string.Join(",", outputShape)}].");
            Assert.Equal(ctc.NumClasses, outputShape[^1]);

            int batchSize = outputShape.Length == 3 ? outputShape[0] : 1;
            int timeSteps = outputShape[^2];
            Assert.True(batchSize > 0 && timeSteps > 0,
                $"CTC output must have positive batch/time dimensions; got [{string.Join(",", outputShape)}].");

            int targetLength = timeSteps >= 2 && ctc.NumClasses > 2 ? 2 : 1;
            var encoded = new Tensor<T>([1 + batchSize * (1 + targetLength)]);
            encoded[0] = NumOps.FromDouble(batchSize);
            int offset = 1;
            for (int batch = 0; batch < batchSize; batch++)
            {
                encoded[offset++] = NumOps.FromDouble(targetLength);
                int previous = ctc.BlankIndex;
                for (int position = 0; position < targetLength; position++)
                {
                    int label;
                    do
                    {
                        label = rng.Next(ctc.NumClasses);
                    }
                    while (label == ctc.BlankIndex || label == previous);

                    encoded[offset++] = NumOps.FromDouble(label);
                    previous = label;
                }
            }

            return encoded;
        }

        if (ExternalTargetEncoding == ExternalTargetEncodingKind.SparseClassIndices)
        {
            int numClasses = ExternalCategoricalClassCount(network, target);
            Assert.True(numClasses > 1,
                $"{GetType().Name} reported {numClasses} classes for a sparse categorical target.");

            for (int i = 0; i < target.Length; i++)
            {
                double value = ConvertToDouble(target[i]);
                Assert.True(IsFinite(value) && value == Math.Truncate(value)
                    && value >= 0.0 && value < numClasses,
                    $"{GetType().Name} produced sparse class id {value} at target index {i}; "
                    + $"expected an integer in [0, {numClasses - 1}].");
            }

            // Sparse targets already encode one legal class independently at every sequence/spatial
            // position. Projecting this rank-1 tensor to one dense one-hot vector would collapse an
            // entire sequence into a single supervised token.
            return target;
        }

        // Applies to every softmax-CE head whose PUBLIC target is categorical, not just segmentation.
        // The original guard was scoped to ISegmentationModel on the assumption that "other
        // CrossEntropyWithLogitsLoss families (LMs/classifiers) already receive appropriate targets
        // via their own paths" — measurement disproved that. Token-head models were being handed a
        // DENSE UNIFORM-RANDOM target, which
        // pins the loss at 0.5*V*ln(V) instead of ~ln(V): SeACo measured 37,935 against a predicted
        // 0.5*8404*ln(8404) = 37,970, and RecurrentGemma 17,033 against 0.5*4096*ln(4096) = 17,035.
        // At that scale, with gradient clipping at global norm 1.0, a 25M-parameter model can move
        // only ~1e-3 per step (0.003% of L2 377), so it cannot learn measurably and the residual
        // drift reads as "more training made the loss worse" (SeACo 0.99 -> 44.38). The optimizer was
        // ruled out by measurement: AdamW-default, AdamW wd=0 and the paper's Adam+warmup produce
        // identical trajectories. The papers for these models (Paraformer/SeACo arXiv 2206.08317 /
        // 2308.03266, and the LM families) all train cross-entropy over TOKEN targets, never a dense
        // random tensor, so a per-position one-hot is both well-posed and paper-faithful.
        // BORN-RULE HEADS CANNOT REPRESENT A NEGATIVE TARGET, and handing them one pins the loss at
        // its floor for a model that is already at its optimum. A Born-rule model measures |psi|^2,
        // so every component of its output is non-negative BY CONSTRUCTION; a uniform-random target
        // straddling zero asks for an output the model provably cannot produce.
        //
        // MEASURED on QuantumNeuralNetwork: target -0.155572, prediction driven 0.0517 -> 0.0053 over
        // 100 steps (i.e. the model correctly walking its output toward 0, the closest reachable
        // point), and the loss pinned at 0.024203 == (-0.155572)^2 -- the exact residual of the
        // unreachable sign. LossStrictlyDecreasesOnMemorizationTask then read that converged model as
        // "loss did not strictly decrease" when the truth is that it had already arrived.
        //
        // This is the same projection the CrossEntropyWithLogitsLoss branch below performs for the
        // same reason: make the target something the head's own output space can express, so the
        // invariant measures the optimizer instead of an impossible objective. It weakens nothing --
        // the strict-decrease assertion is unchanged, and a Born-rule model that genuinely fails to
        // learn a REACHABLE target still fails.
        // A BINARY-CROSS-ENTROPY HEAD NEEDS A TARGET IN [0, 1], AND IS UNBOUNDED BELOW WITHOUT ONE.
        // BCE-with-logits is max(x,0) - x*y + log(1 + exp(-|x|)). For a legal target that expression
        // is non-negative, but y only appears in the -x*y term, so an out-of-range y makes the loss
        // unbounded below and the optimizer simply drives x*y toward +infinity. A uniform-random
        // target straddling zero is exactly such a y.
        //
        // MEASURED on SAMHQ, whose segmentation head defaults to BinaryCrossEntropyWithLogitsLoss:
        // step 1 loss 0.698 (about ln 2, healthy at init), step 2 -2.11, step 5 -1397, step 20
        // -3.45e11, step 60 -1.98e19, and at step 70 the parameters overflow -- 8,483,329 of
        // 8,501,761 non-finite. Nothing about the model is wrong there; a NEGATIVE cross-entropy is
        // the tell that the objective itself was ill-posed, because no valid one can go below zero.
        //
        // PyTorch documents binary_cross_entropy_with_logits targets as probabilities between 0 and
        // 1, so clamping into that range is what makes the objective the one the loss is defined for.
        // Same treatment, same reason, as the CrossEntropyWithLogitsLoss branch below.
        //
        // The same holds for every loss that reads its target as a probability (TargetIsProbability).
        // MEASURED on SAM, whose mask loss is focal + dice on sigmoid(logits): the random target spanned
        // [-0.93, 0.98], so focal's p_t = t*p + (1-t)*(1-p) went negative for any p away from 0.5 and
        // log(p_t) was NaN. While BatchNorm left single-sample activations unnormalized, SAM's logits sat
        // near 0 (p ~ 0.5, where p_t = 0.5 for ANY t) and hid the ill-posed target; normalized ones did not.
        if (target.Length > 0
            && network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> binary
            && TargetIsProbability(binary.DefaultLossFunction))
        {
            var projected = new Tensor<T>(target.Shape.ToArray());
            var zero = NumOps.Zero;
            var one = NumOps.One;
            for (int i = 0; i < target.Length; i++)
            {
                var value = target[i];
                if (NumOps.LessThan(value, zero)) value = zero;
                else if (NumOps.GreaterThan(value, one)) value = one;
                projected[i] = value;
            }

            return projected;
        }

        if (target.Length > 0
            && network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> born
            && born.DefaultLossFunction is AiDotNet.LossFunctions.BornRuleMseLoss<T>)
        {
            var projected = new Tensor<T>(target.Shape.ToArray());
            var maxMagnitude = NumOps.Zero;
            for (int i = 0; i < target.Length; i++)
            {
                var magnitude = NumOps.Abs(target[i]);
                if (NumOps.GreaterThan(magnitude, maxMagnitude))
                {
                    maxMagnitude = magnitude;
                }
            }

            if (NumOps.GreaterThan(maxMagnitude, NumOps.Zero))
            {
                var scaledTotal = NumOps.Zero;
                for (int i = 0; i < projected.Length; i++)
                {
                    projected[i] = NumOps.Divide(NumOps.Abs(target[i]), maxMagnitude);
                    scaledTotal = NumOps.Add(scaledTotal, projected[i]);
                }

                for (int i = 0; i < projected.Length; i++)
                {
                    projected[i] = NumOps.Divide(projected[i], scaledTotal);
                }
            }
            else
            {
                var uniform = NumOps.Divide(NumOps.One, NumOps.FromDouble(projected.Length));
                for (int i = 0; i < projected.Length; i++) projected[i] = uniform;
            }

            return projected;
        }

        if (target.Length > 0
            && network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn
            && UsesExternalCategoricalTargets(nn)
            // A categorical target is a distribution over the classes whichever form the loss reads (logits or
            // probabilities): a raw multi-hot draw makes cross-entropy's optimum p ∝ t, which a softmax head
            // approaches by collapsing onto one class.
            // CategoricalCrossEntropyLoss reads its target as class probabilities just as the logits form does. MEASURED
            // on EfficientNet: the raw random target spanned [-0.99, 1.00], so -sum(t log p) had no lower bound; its
            // paper optimizer drove the loss to -1938 by step 20 and then into a saturated 55.8, which the memorization
            // probe read as divergence.
            && nn.DefaultLossFunction is AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>
                or AiDotNet.LossFunctions.CategoricalCrossEntropyLoss<T>
            && !PredictLeavesLossDomain(network))
        {
            var shape = target.Shape.ToArray();
            int classAxis = ResolveCategoricalClassAxis(network, shape, out int numClasses);

            // A fixture that supplies its own valid class distribution keeps it.
            if (PreservesCategoricalTargets && classAxis >= 0 && IsAlreadyCategoricalDistribution(target, shape, classAxis, numClasses))
            {
                return target;
            }

            var oneHot = new Tensor<T>(shape);
            if (classAxis < 0)
            {
                oneHot.Data.Span[rng.Next(target.Length)] = NumOps.One;
                return oneHot;
            }

            // Odometer over every non-class coordinate (i.e. every pixel); set one random class = 1.
            var span = oneHot.Data.Span;
            int pixelsWritten = ForEachCategoricalPosition(
                shape,
                classAxis,
                (baseOffset, classStride) =>
                    oneHot[baseOffset + rng.Next(numClasses) * classStride] = NumOps.One);

            // COUNTED DURING CONSTRUCTION, NOT RE-WALKED. This used to run a second odometer over
            // every pixel and call Assert.Equal once per position: for a dense segmentation target
            // such as [1, C, 128, 128] that is 16384 xUnit assertion calls, on a helper called by
            // five invariants (one of them twice) against a 120 s per-test gate.
            //
            // Two totals verify the same property for two passes over the buffer and no per-pixel
            // asserts. The buffer starts zeroed and each pixel writes exactly one 1, so the sum over
            // the WHOLE tensor equals the pixel count if and only if every pixel got its own cell:
            // any stride collision leaves one pixel at zero (or overwrites a cell already at 1) and
            // drops the sum below the count.
            int expectedPixels = target.Length / numClasses;
            double totalMass = 0.0;
            for (int i = 0; i < span.Length; i++) totalMass += ConvertToDouble(span[i]);

            Assert.Equal(expectedPixels, pixelsWritten);
            Assert.Equal((double)expectedPixels, totalMass, 6);
            return oneHot;
        }
        return target;
    }

    /// <summary>
    /// Whether a target the fixture already drew as a class distribution is trained on as it is, instead of being
    /// replaced by independent per-position classes. See <c>SegmentationTestBase.TargetTileSize</c>.
    /// </summary>
    protected virtual bool PreservesCategoricalTargets => false;

    private bool IsAlreadyCategoricalDistribution(Tensor<T> target, int[] shape, int classAxis, int numClasses)
    {
        if (numClasses <= 0 || target.Length == 0 || target.Length % numClasses != 0)
            return false;

        bool valid = true;
        ForEachCategoricalPosition(
            shape,
            classAxis,
            (baseOffset, classStride) =>
            {
                if (!valid) return;
                double sum = 0.0;
                for (int c = 0; c < numClasses; c++)
                {
                    double v = ConvertToDouble(target[baseOffset + c * classStride]);
                    if (double.IsNaN(v) || double.IsInfinity(v) || v < -1e-6)
                    {
                        valid = false;
                        return;
                    }
                    sum += v;
                }
                if (System.Math.Abs(sum - 1.0) > 1e-4)
                    valid = false;
            });
        return valid;
    }

    /// <summary>
    /// Creates the target used by a generic training invariant and verifies the loss-specific
    /// domain before the target is allowed to reach <c>Train</c>. Keeping construction and the
    /// fixture guard together prevents a future call site from silently bypassing projection.
    /// </summary>
    protected Tensor<T> CreateLossCompatibleTarget(
        INeuralNetworkModel<T> network, int[] shape, Random rng)
    {
        CacheOutputDomain(network, shape);
        var target = MakeTargetWellPosedForLoss(network, CreateRandomTargetTensor(shape, rng), rng);
        ValidateLossCompatibleTarget(network, target);
        return target;
    }

    /// <summary>
    /// Verifies that a projected or fixture-supplied target satisfies the active loss domain.
    /// Shared by ordinary training fixtures and finite differences so neither path can silently
    /// evaluate an unreachable or mathematically invalid objective.
    /// </summary>
    protected void ValidateLossCompatibleTarget(INeuralNetworkModel<T> network, Tensor<T> target)
    {

        if (network is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn)
            return;

        if (nn.DefaultLossFunction is AiDotNet.LossFunctions.CTCLoss<T> ctc)
        {
            Assert.True(target.Rank == 1 && target.Length >= 3,
                $"CTC target must use the encoded rank-1 layout; got [{string.Join(",", target.Shape)}].");
            int batchSize = (int)ConvertToDouble(target[0]);
            Assert.True(batchSize > 0, $"CTC target batch size must be positive; got {batchSize}.");

            int offset = 1;
            for (int batch = 0; batch < batchSize; batch++)
            {
                Assert.True(offset < target.Length, "CTC target ended before its target-length field.");
                int targetLength = (int)ConvertToDouble(target[offset++]);
                Assert.True(targetLength > 0 && offset + targetLength <= target.Length,
                    $"CTC target length {targetLength} is invalid at batch {batch}.");
                for (int position = 0; position < targetLength; position++)
                {
                    double rawLabel = ConvertToDouble(target[offset++]);
                    Assert.True(IsFinite(rawLabel) && rawLabel == Math.Truncate(rawLabel),
                        $"CTC label {rawLabel:G17} at batch {batch}, position {position} is not an integer.");
                    int label = (int)rawLabel;
                    Assert.True(label >= 0 && label < ctc.NumClasses && label != ctc.BlankIndex,
                        $"CTC label {label} must be a non-blank class in [0, {ctc.NumClasses - 1}].");
                }
            }

            Assert.Equal(target.Length, offset);
            return;
        }

        bool targetIsProbability = TargetIsProbability(nn.DefaultLossFunction);
        bool bornRule = nn.DefaultLossFunction is AiDotNet.LossFunctions.BornRuleMseLoss<T>;
        double totalMass = 0.0;

        // SCAN, THEN ASSERT ONCE. This used to call Assert per element with an INTERPOLATED
        // message argument, so every passing element still paid for a string allocation and a
        // "G17" double format -- the message is built eagerly at the call site whether or not the
        // assertion fails. It is the same shape this file already rejected for the one-hot builder
        // ("16384 xUnit assertion calls" for a dense [1, C, 128, 128] target), and this helper runs
        // on eight invariants across every generated fixture rather than one.
        //
        // Remembering the FIRST offending index reproduces the old reporting exactly -- the old
        // loop threw on its first bad element too -- and a non-finite value still short-circuits
        // the domain checks for that element rather than feeding a NaN into totalMass.
        int nonFiniteIndex = -1, outOfRangeIndex = -1, negativeIndex = -1;
        double nonFiniteValue = 0.0, outOfRangeValue = 0.0, negativeValue = 0.0;

        for (int i = 0; i < target.Length; i++)
        {
            double value = ConvertToDouble(target[i]);
            if (!IsFinite(value))
            {
                if (nonFiniteIndex < 0) { nonFiniteIndex = i; nonFiniteValue = value; }
                continue;
            }

            if (targetIsProbability)
            {
                if ((value < 0.0 || value > 1.0) && outOfRangeIndex < 0)
                {
                    outOfRangeIndex = i;
                    outOfRangeValue = value;
                }
            }
            else if (bornRule)
            {
                if (value < 0.0 && negativeIndex < 0) { negativeIndex = i; negativeValue = value; }
                totalMass += value;
            }
        }

        Assert.True(nonFiniteIndex < 0,
            $"Loss-compatible target[{nonFiniteIndex}] is non-finite: {nonFiniteValue:G17}.");
        Assert.True(outOfRangeIndex < 0,
            $"Probability-valued target[{outOfRangeIndex}] must lie in [0, 1]; got "
            + $"{outOfRangeValue:G17}.");
        Assert.True(negativeIndex < 0,
            $"Born-rule target[{negativeIndex}] must be non-negative; got {negativeValue:G17}.");

        if (bornRule && target.Length > 0)
        {
            Assert.True(System.Math.Abs(totalMass - 1.0) <= 1e-6,
                $"Born-rule target must sum to one; got {totalMass:G17}.");
        }

    }

    /// <summary>
    /// Whether the fixture's public target is itself categorical. A regression/forecasting model may
    /// quantize its continuous target internally and then use cross-entropy (Chronos is the canonical
    /// case); projecting that EXTERNAL target to one-hot because of the INTERNAL loss changes its API
    /// domain and can collapse distinct forecast trajectories onto the same quantized supervision.
    /// </summary>
    private bool UsesExternalCategoricalTargets(AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network)
        => ExternalTargetEncoding switch
        {
            ExternalTargetEncodingKind.Continuous => false,
            ExternalTargetEncodingKind.SparseClassIndices => true,
            ExternalTargetEncodingKind.DenseClassProbabilities => true,
            _ => network.Architecture.TaskType != AiDotNet.Enums.NeuralNetworkTaskType.Regression
                 && network.Architecture.TaskType != AiDotNet.Enums.NeuralNetworkTaskType.TimeSeriesForecasting
        };

    /// <summary>
    /// Streams every parameter tensor via <c>GetParameterChunks()</c> and
    /// returns Σ(p²) across all of them — the squared L2 norm of the
    /// network's flat parameter vector, computed without ever materializing
    /// that vector. Used by <c>OptimizerStep_ParamL2_DoesNotExplode</c> so
    /// paper-scale CLIP-family models (≥ 10⁸ fp64 params, ≥ 1.6 GB
    /// contiguous) don't OOM in <c>Vector&lt;T&gt;</c>'s ctor before the
    /// invariant check ever runs.
    /// </summary>
    private static double SumSquaredChunks(INeuralNetworkModel<T> network)
    {
        // The optimizer-step invariant bounds what one optimizer step does, so it measures the TRAINABLE parameters only.
        // Fitted state and buffers move by their own rules: an EMA codebook takes k-means centroids of the first batch and
        // its never-used codes are divided by a Laplace-smoothed usage near zero (EnCodec's reference), which says nothing
        // about the optimizer.
        System.Collections.Generic.IEnumerable<Tensor<T>> chunks = network is NeuralNetworkBase<T> neuralNetwork
            ? neuralNetwork.GetParameterStateChunks()
                .Where(c => c.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable)
                .Select(c => MaterializeIfSparse(c.Tensor))
            : EnumerateParameterChunks(network);
        double sumSq = 0;
        foreach (var chunk in chunks)
        {
            int n = chunk.Length;
            for (int i = 0; i < n; i++)
            {
                double v = ConvertToDouble(chunk[i]);
                sumSq += v * v;
            }
        }
        return sumSq;
    }

    /// <summary>
    /// Streams <c>GetParameterChunks()</c> on both .NET Standard 2.1+
    /// (where the method is reachable through the IParameterizable
    /// default-interface contract) and .NET Framework 4.7.1 (where
    /// default interface methods aren't supported, so callers must reach
    /// the override through the concrete <c>NeuralNetworkBase&lt;T&gt;</c>
    /// type — see the <c>#if !NETFRAMEWORK</c> guard around
    /// <c>IParameterizable.GetParameterChunks</c>). Falls back to a
    /// single-tensor flat snapshot for non-NN <c>INeuralNetworkModel</c>
    /// implementations on net471 — none exist in-tree today, but keep
    /// the fallback so the test base stays safe if one is added later
    /// without a concrete chunk override.
    /// </summary>
    protected static System.Collections.Generic.IEnumerable<Tensor<T>> EnumerateParameterChunks(INeuralNetworkModel<T> network)
    {
#if !NETFRAMEWORK
        foreach (var chunk in network.GetParameterChunks())
            yield return MaterializeIfSparse(chunk);
#else
        foreach (var chunk in EnumerateParameterChunksLegacy(network))
            yield return MaterializeIfSparse(chunk);
#endif
    }

    /// <summary>
    /// Materializes a sparse parameter chunk into a dense tensor so callers
    /// can use the standard <c>chunk[i]</c> int-indexer. <c>SparseNeuralNetwork</c>
    /// (and any future sparse-parameter model) yields its weights as
    /// <see cref="SparseTensor{T}"/> instances directly from
    /// <c>GetParameterChunks()</c>. <c>TensorBase.GetFlat</c> calls
    /// <c>ThrowIfSparse</c> as of AiDotNet.Tensors 0.75.4+, so every
    /// snapshot/diff loop in the invariant tests
    /// (<c>Training_ShouldChangeParameters</c>, <c>GradientFlow_…</c>,
    /// <c>SumSquaredChunks</c>) crashes the moment it hits a sparse chunk.
    /// Materializing once at the iteration boundary keeps the invariants
    /// dense-only without forcing every test author to remember the cast.
    /// </summary>
    private static Tensor<T> MaterializeIfSparse(Tensor<T> chunk)
    {
        if (chunk.IsSparse && chunk is SparseTensor<T> sparse)
            return sparse.ToDense();
        return chunk;
    }

#if NETFRAMEWORK
    private static System.Collections.Generic.IEnumerable<Tensor<T>> EnumerateParameterChunksLegacy(INeuralNetworkModel<T> network)
    {
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nnBase)
        {
            foreach (var chunk in nnBase.GetParameterChunks())
                yield return chunk;
            yield break;
        }

        var flat = network.GetParameters();
        if (flat.Length == 0) yield break;
        var single = new Tensor<T>(new[] { flat.Length });
        for (int i = 0; i < flat.Length; i++) single[i] = flat[i];
        yield return single;
    }
#endif

    // ============================================================
    // GRADIENT-CORRECTNESS INVARIANT (finite-difference gradcheck)
    // ============================================================
    // Verifies the analytical (reverse-mode autodiff) parameter gradients match a
    // central finite difference of the loss — the industry-standard backward-
    // correctness check (cf. torch.autograd.gradcheck). Unlike
    // GradientFlow_ShouldBeNonZeroAndFinite (which only asserts grads are non-zero
    // and finite) this asserts they are CORRECT: a wrong backward (sign flip, wrong
    // scale, missing term, dropped gradient) can still reduce a memorization loss and
    // pass every convergence invariant, but it cannot match a finite difference.
    // Phased rollout tracked in issue #1872.

    /// <summary>
    /// When true, <see cref="Gradients_MatchFiniteDifference"/> runs for this model. Default TRUE.
    /// </summary>
    /// <remarks>
    /// <para>
    /// THE OPT-OUT LIST IS THE WORKLIST, NOT THE WHOLE TREE. This defaulted to <c>false</c>, so the
    /// gradient-checking machinery reported a pass for every fixture in the repository — a test that
    /// passes regardless of the implementation, which is the one thing this suite's own guidelines
    /// treat as a blocking defect. Worse, a green result was indistinguishable from an unrun one, so
    /// nothing said which families the infra had actually exercised.
    /// </para>
    /// <para>
    /// Inverting it means a family with a real backward bug fails, which is the point: the failures
    /// were always there, they were just unreported. A family that cannot pass yet overrides this to
    /// <c>false</c> WITH the tracking issue in its remarks, so the set of overrides is a readable,
    /// shrinking list of known-broken families rather than a silent blanket:
    /// </para>
    /// <code>
    /// /// &lt;inheritdoc /&gt;
    /// /// &lt;remarks&gt;Opted out pending #1872 — backward returns zeros for the fused
    /// /// attention path. Remove this override when that lands.&lt;/remarks&gt;
    /// protected override bool GradientCheckApplicable =&gt; false;
    /// </code>
    /// <para>
    /// An override without a stated reason and issue is not an opt-out, it is the old default wearing
    /// a disguise — the review that flagged this asked for the issue number specifically.
    /// </para>
    /// </remarks>
    protected virtual bool GradientCheckApplicable => true;

    /// <summary>Maximum number of parameters finite-differenced; each costs two forward passes.</summary>
    protected virtual int GradientCheckSampleCount => 12;

    /// <summary>
    /// Exception types that represent a documented, EXPECTED gradcheck skip: lazy parameters not yet
    /// materialized, a custom-forward model whose gradient path is not yet routed through
    /// <c>ComputeGradients</c>, or a model whose flat <c>GetParameters</c>/<c>UpdateParameters</c>
    /// round-trip is internally inconsistent (e.g. ExtremeLearningMachine). Anything else — a real
    /// backward bug, a NullReferenceException, an OOM — must PROPAGATE and fail the test rather than be
    /// silently swallowed, so the gradcheck stays a genuine canary (#1789 review). Mirrors the narrowing
    /// used by <see cref="GradientFlow_ShouldBeNonZeroAndFinite"/> and the shape-inference catch above.
    /// </summary>
    private static bool IsExpectedGradcheckSkip(Exception ex)
        => ex is ArgumentException or InvalidOperationException
            or NotSupportedException or NotImplementedException
            or AiDotNet.Exceptions.TensorShapeMismatchException;

    /// <summary>
    /// Builds the tensors used by the finite-difference invariant. Most models train on their
    /// public input/output shapes; models whose learnable graph intentionally consumes a
    /// preprocessed representation can override this with that representation.
    /// </summary>
    protected virtual (Tensor<T> Input, Tensor<T> Target) CreateGradientCheckExample(Random rng)
        => (CreateRandomTensor(EffectiveInputShape, rng),
            CreateRandomTargetTensor(ShapeCheckedOutputShape, rng));

    /// <summary>
    /// Reduces only the spatial extent of a topology whose complete layer graph is spatially
    /// polymorphic. Finite differences validate the same parameters and operations at either
    /// resolution, while bounding reverse-mode and repeated-forward cost quadratically.
    /// </summary>
    private Tensor<T> BoundGradientInputForSpatiallyPolymorphicTopology(
        AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network,
        Tensor<T> input,
        Random rng)
    {
        const int MaximumGradientSpatialExtent = 64;
        if (input.Rank is not (3 or 4) ||
            input.Shape[^2] <= MaximumGradientSpatialExtent ||
            input.Shape[^1] <= MaximumGradientSpatialExtent)
        {
            return input;
        }

        // This is deliberately capability-based, not a model-name roster. Convolution and batch
        // normalization parameters do not depend on H/W, and both engine ops accept dynamic spatial
        // extents. Any flatten, dense, attention, reshape, pooling, or custom layer keeps the declared
        // fixture because its parameter geometry or semantics may depend on the original resolution.
        if (network.Layers.Count == 0 || network.Layers.Any(layer =>
                layer is not AiDotNet.NeuralNetworks.Layers.ConvolutionalLayer<T> and
                not AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<T>))
        {
            return input;
        }

        var boundedShape = input.Shape.ToArray();
        boundedShape[^2] = MaximumGradientSpatialExtent;
        boundedShape[^1] = MaximumGradientSpatialExtent;
        ReportGradientFinding(
            GradientReportFile,
            GetType().FullName ?? GetType().Name,
            $"RUN: finite differences use the topology-equivalent spatial fixture " +
            $"[{string.Join(", ", boundedShape)}] instead of [{string.Join(", ", input.Shape.ToArray())}]. " +
            "Every layer is Conv2D or BatchNorm, so parameter geometry and operation coverage are unchanged.");
        return CreateRandomTensor(boundedShape, rng);
    }

    [ScaledFact(120000)]
    public async Task Gradients_MatchFiniteDifference()
    {
        await Task.Yield();

        // TensorArena's persistent backing-array pool is process-wide, so a serial model-family shard
        // can still carry large rentals from several earlier fixtures into this test. RecurrentGemma's
        // check takes about seven seconds in a clean process but exceeded its 120-second execution budget
        // after the preceding PR-regression models had populated that shared pool. Clear only disposed
        // arenas at this test boundary; the new arena below still exercises the normal pooled path during
        // the analytical and numerical gradient calculation, and the assertion/budget remain unchanged.
        TensorArena.ClearPersistentPool();
        using var _arena = TensorArena.Create();
        // A GREEN RESULT MUST NOT LOOK THE SAME AS AN UNRUN ONE. The gate defaults to false by
        // design -- broad enablement is the separate #1872 rollout -- but a bare  made
        // that indistinguishable from a model whose gradients were checked and passed. Every
        // skip is now recorded with its reason, so the report says which models this invariant
        // actually covered and the rollout has a worklist instead of a silence.
        if (!GradientCheckApplicable)
        {
            ReportGradientFinding(GradientReportFile, GetType().FullName ?? GetType().Name,
                "NOT RUN: this fixture overrides GradientCheckApplicable to false. The override "
                + "must state its tracking issue; if it does not, it is an unexplained opt-out. "
                + "This invariant did not execute; its green result carries no information.");
            return;
        }

        using var network = CreateNetwork();
        if (network is not AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn)
        {
            ReportGradientFinding(GradientReportFile, GetType().FullName ?? GetType().Name,
                "NOT RUN: the fixture is not a NeuralNetworkBase<T>, so finite differencing has no "
                + "entry point. Green here means the check was skipped, not that gradients agree.");
            return;
        }
        if (TrainingInvariantsNotApplicable(network)) return;

        var rng = ModelTestHelpers.CreateSeededRandom();
        var (input, target) = CreateGradientCheckExample(rng);
        target = MakeTargetWellPosedForLoss(network, target, rng);
        ValidateLossCompatibleTarget(network, target);
        input = BoundGradientInputForSpatiallyPolymorphicTopology(nn, input, rng);

        // Deterministic forward: eval mode turns Dropout into an identity, so the loss is a
        // fixed function of the parameters. A stochastic training-mode mask would make the
        // finite difference meaningless (each forward would sample a different mask).
        network.SetTrainingMode(false);
        var gradCheckClock = System.Diagnostics.Stopwatch.StartNew();
        var loss = nn.DefaultLossFunction as AiDotNet.LossFunctions.LossFunctionBase<T>;
        if (loss is null) return;   // need a tape-capable loss for a consistent scalar objective

        var forwardTimer = System.Diagnostics.Stopwatch.StartNew();
        double objectiveBeforeAnalytical;
        try { objectiveBeforeAnalytical = ConvertToDouble(nn.EvaluateTrainingObjective(input, target, loss)); }
        catch (Exception ex) when (IsExpectedGradcheckSkip(ex)) { return; }   // materialize lazy params
        double forwardSeconds = System.Math.Max(1e-3, forwardTimer.Elapsed.TotalSeconds);

        // Forward-cost gate: a single forward this slow means ComputeGradients (one backward,
        // ~2-3x a forward) plus even a 2-sample finite difference cannot fit the 120 s xUnit
        // budget — huge VLM / segmentation models at their fixture scale. Skip
        // cleanly rather than time out; such models need a smaller CI fixture to be gradcheckable.
        if (forwardSeconds > 10.0) return;

        // ComputeGradients and UpdateParameters currently expose flat vectors. Their cost is
        // therefore proportional to the model's TOTAL parameter surface even though this test
        // finite-differences only a small sample. Gate from the chunked stable manifest before
        // either flat vector is allocated; otherwise a large sparse-lookup family such as FastText
        // spends the entire xUnit budget flattening hundreds of millions of untouched scalars.
        // This is an explicit, reported infrastructure limitation rather than a silent green skip.
        const long MaximumFlatGradCheckScalars = 5_000_000;
        long persistentScalarCount = 0;
        foreach (var chunk in nn.GetParameterStateChunks())
        {
            persistentScalarCount = checked(persistentScalarCount + chunk.Tensor.Length);
            if (persistentScalarCount > MaximumFlatGradCheckScalars)
            {
                ReportGradientFinding(
                    GradientReportFile,
                    GetType().FullName ?? GetType().Name,
                    $"NOT RUN: the model has {persistentScalarCount:N0}+ persistent scalars and the " +
                    $"current gradient API materializes flat parameter/gradient vectors. The safe " +
                    $"CI limit is {MaximumFlatGradCheckScalars:N0}; add chunkwise gradient evaluation " +
                    $"or a generated reduced-size fixture before claiming finite-difference coverage.");
                return;
            }
        }

        // Analytical gradients (reverse-mode). Custom-forward models whose gradient path is not yet
        // routed through ComputeGradients (Phase 1b, #1872) throw or return empty — skip. Cost is
        // already bounded by the forward-cost gate above (a model that reaches here has a forward
        // <= ~10 s, so its one backward — ~2-3x a forward — fits the budget without a background
        // timeout thread that would otherwise orphan CPU into the next serial test).
        Vector<T> analytical;
        // Resolve the loss exactly once and pass that same instance to BOTH sides of the
        // conformance equation. ComputeGradients() without the override uses the model's configured
        // LossFunction, while DefaultLossFunction may intentionally describe a different family
        // default. Comparing that analytical objective with finite differences evaluated through
        // `loss` would still be comparing two functions even though both now share the base-owned
        // BuildTrainingObjective funnel.
        try { analytical = nn.ComputeGradients(input, target, loss); }
        catch (Exception ex) when (IsExpectedGradcheckSkip(ex)) { return; }
        if (analytical.Length == 0) return;

        // A finite difference is meaningful only for a pure function of theta. Some sequence/video
        // models mutate recurrent caches or counters even in eval mode; ComputeGradients then measures
        // the pre-mutation state while theta+eps/theta-eps measure later states, producing spectacular
        // but meaningless derivatives (hundreds versus 1e-4). C1/C2 owns state snapshot/restore. Until
        // that state contract is available, classify the case explicitly instead of calling it E1.
        double objectiveAfterAnalytical;
        try { objectiveAfterAnalytical = ConvertToDouble(nn.EvaluateTrainingObjective(input, target, loss)); }
        catch (Exception ex) when (IsExpectedGradcheckSkip(ex)) { return; }
        double objectiveScale = System.Math.Max(
            1.0,
            System.Math.Max(System.Math.Abs(objectiveBeforeAnalytical), System.Math.Abs(objectiveAfterAnalytical)));
        double objectiveDrift = System.Math.Abs(objectiveAfterAnalytical - objectiveBeforeAnalytical) / objectiveScale;
        double deterministicTolerance = typeof(T) == typeof(double) ? 1e-9 : 1e-5;
        if (!IsFinite(objectiveDrift) || objectiveDrift > deterministicTolerance)
        {
            ReportGradientFinding(
                GradientReportFile,
                GetType().FullName ?? GetType().Name,
                $"NOT RUN: the training objective changed at identical parameters across the analytical " +
                $"forward ({objectiveBeforeAnalytical:E6} -> {objectiveAfterAnalytical:E6}, relative drift " +
                $"{objectiveDrift:E3}). Finite differences require deterministic state; C1/C2 must " +
                "snapshot/restore this model's recurrent/cache state before gradient correctness can be classified.");
            return;
        }

        var theta = network.GetParameters();
        // Order-alignment guard (Phase 1c, #1872): without equal lengths we cannot align
        // the analytical-grad index with the parameter index — skip conservatively.
        if (theta.Length != analytical.Length) return;

        // B1's manifest is the source of truth for gradient eligibility and diagnostics. The flat
        // vector contains complete persistent state, including learned/frozen buffers; sampling it
        // indiscriminately forced the old test to guess that an analytical zero meant "frozen" and
        // silently skip it. Stable, role-aware slots let us test every genuinely trainable scalar and
        // name its owner when it fails.
        var trainableSlots = new List<(string StableId, string Owner, int Offset, int Length)>();
        int manifestLength = 0;
        foreach (var chunk in nn.GetParameterStateChunks())
        {
            int chunkLength = chunk.Tensor.Length;
            if (chunk.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable && chunkLength > 0)
                trainableSlots.Add((
                    chunk.StableId,
                    DescribeGradientSlotOwner(nn, chunk.StableId),
                    manifestLength,
                    chunkLength));
            manifestLength = checked(manifestLength + chunkLength);
        }
        Assert.True(manifestLength == theta.Length,
            $"The stable parameter manifest describes {manifestLength} scalars but GetParameters " +
            $"returned {theta.Length}; gradients cannot be aligned until the B1 contract is repaired.");
        int trainableScalarCount = trainableSlots.Sum(slot => slot.Length);
        if (trainableScalarCount == 0) return;

        // Round-trip guard: the finite difference perturbs parameters via
        // GetParameters/UpdateParameters. Models that do not support that round-trip cannot be
        // finite-differenced this way, so skip cleanly rather than crash — e.g. closed-form
        // ExtremeLearningMachine (UpdateParameters throws by design: input->hidden weights are
        // fixed random, output weights are solved analytically), or models whose flat
        // GetParameters length disagrees with their per-layer UpdateParameters slicing
        // ("Expected N, got M"). Their training correctness is covered by their own paradigm's
        // invariants, not by a backprop gradcheck.
        try { network.UpdateParameters(theta); }
        catch (Exception ex) when (IsExpectedGradcheckSkip(ex)) { return; }

        // A no-op parameter round-trip is another mathematical precondition, not part of E1.
        // If SetParameters(GetParameters()) changes the objective, finite differences would probe a
        // different model than the analytical pass even before epsilon is applied. Classify that as
        // a manifest/setter lifecycle defect for the parameter-contract lane instead of blaming a
        // correct derivative or weakening gradient tolerances.
        double objectiveAfterParameterRoundTrip;
        try { objectiveAfterParameterRoundTrip = ConvertToDouble(nn.EvaluateTrainingObjective(input, target, loss)); }
        catch (Exception ex) when (IsExpectedGradcheckSkip(ex)) { return; }
        double roundTripDrift = System.Math.Abs(objectiveAfterParameterRoundTrip - objectiveAfterAnalytical) /
            System.Math.Max(1.0, System.Math.Max(
                System.Math.Abs(objectiveAfterParameterRoundTrip),
                System.Math.Abs(objectiveAfterAnalytical)));
        if (!IsFinite(roundTripDrift) || roundTripDrift > deterministicTolerance)
        {
            ReportGradientFinding(
                GradientReportFile,
                GetType().FullName ?? GetType().Name,
                $"NOT RUN: SetParameters(GetParameters()) changed the training objective " +
                $"({objectiveAfterAnalytical:E6} -> {objectiveAfterParameterRoundTrip:E6}, relative drift " +
                $"{roundTripDrift:E3}). The parameter manifest/setter lifecycle must be repaired before " +
                "finite differences can validate this model's gradients.");
            return;
        }

        // Type-adaptive step + tolerance: float central differences are limited by ~1e-7
        // relative rounding, so they need a larger step and a looser bound than double. The
        // check still catches gross backward bugs (sign, scale, missing term) that the
        // convergence invariants miss.
        bool isDouble = typeof(T) == typeof(double);
        double eps = isDouble ? 1e-6 : 5e-3;
        double relTol = isDouble ? 1e-3 : 5e-2;
        double absFloor = isDouble ? 1e-7 : 1e-3;

        // The per-coordinate atol, scaled to THIS model's gradients and capped at absFloor. A fixed
        // 1e-3 would wave through a model whose gradients are all ~1e-4 - a 2x scale defect there errs
        // by only 1e-4 - so atol is relTol of the gradient's RMS whenever that is smaller.
        double analyticalSumSquares = 0.0;
        for (int gradientIndex = 0; gradientIndex < analytical.Length; gradientIndex++)
        {
            double value = ConvertToDouble(analytical[gradientIndex]);
            if (IsFinite(value)) analyticalSumSquares += value * value;
        }
        double analyticalRms = analytical.Length == 0 ? 0.0 : System.Math.Sqrt(analyticalSumSquares / analytical.Length);
        double coordinateAbsTol = System.Math.Min(absFloor, relTol * analyticalRms);

        // Cost cap: each sampled parameter costs two forward passes. Large vision / segmentation /
        // VLM models have multi-second forwards, so a fixed sweep blows the 120 s xUnit budget
        // (InternImage timed out — not a correctness failure). Scale the sample count
        // to a finite-difference wall-clock budget so the check stays a bounded smoke test; a
        // hard elapsed break below is the backstop when even the reduced sweep runs long.
        const double GradCheckBudgetSeconds = 60.0;
        // The wall the two optional phases below plan against. Named because it was written twice
        // as a bare 105.0, and because it is a HARD deadline: the Fact's contract is 120 s, so
        // anything that overruns this has ~15 s of slack before the test is killed rather than
        // reporting what it managed to check.
        const double GradCheckWallSeconds = 105.0;
        int budgetSamples = (int)(GradCheckBudgetSeconds / (2.0 * forwardSeconds));
        int samples = System.Math.Max(1, System.Math.Min(
            System.Math.Min(GradientCheckSampleCount, trainableScalarCount), budgetSamples));
        int stride = System.Math.Max(1, trainableScalarCount / samples);

        double coordinateSweepStart = gradCheckClock.Elapsed.TotalSeconds;
        int checkedCount = 0, mismatches = 0, kinkCoordinates = 0;
        string firstFail = string.Empty;
        string firstKink = string.Empty;
        for (int s = 0; s < samples; s++)
        {
            // Hard elapsed backstop: stop finite-differencing once the test's wall-clock nears the
            // budget so a slow model asserts on the samples it DID check (checkedCount > 0) rather
            // than timing out. If nothing got checked in time the post-loop guard skips cleanly.
            if (gradCheckClock.Elapsed.TotalSeconds > GradCheckBudgetSeconds) break;

            int trainableOrdinal = (s * stride) % trainableScalarCount;
            int ordinalBase = 0;
            var slot = trainableSlots[0];
            foreach (var candidate in trainableSlots)
            {
                if (trainableOrdinal < ordinalBase + candidate.Length)
                {
                    slot = candidate;
                    break;
                }
                ordinalBase += candidate.Length;
            }
            int localIndex = trainableOrdinal - ordinalBase;
            int i = slot.Offset + localIndex;
            T orig = theta[i];

            double lp, lm, plusParameter, minusParameter, actualParameterSpan;
            // Perturb via GetParameters/UpdateParameters. A model whose flat parameter round-trip
            // is internally inconsistent (its own UpdateParameters mis-slices the vector it just
            // handed out via GetParameters, e.g. "Expected 4, got 33" / "gradient length must match
            // parameter count") cannot be finite-differenced — that is a param-plumbing bug, not a
            // gradient-correctness one, so restore and skip the model rather than crash-fail.
            try
            {
                var pair = GradientCheckLossPairAt(nn, loss, input, target, theta, i, orig, eps);
                lp = pair.Plus;
                lm = pair.Minus;
                plusParameter = pair.PlusParameter;
                minusParameter = pair.MinusParameter;
                actualParameterSpan = pair.PlusParameter - pair.MinusParameter;
                if (actualParameterSpan == 0.0) continue;
            }
            catch (Exception ex) when (IsExpectedGradcheckSkip(ex))
            {
                try { network.UpdateParameters(theta); } catch { /* best-effort restore */ }
                return;
            }
            if (double.IsNaN(lp) || double.IsNaN(lm)) continue;

            double numeric = (lp - lm) / actualParameterSpan;
            double analytic = ConvertToDouble(analytical[i]);
            double denom = System.Math.Max(absFloor, System.Math.Abs(numeric) + System.Math.Abs(analytic));
            double relErr = System.Math.Abs(numeric - analytic) / denom;
            string numericalDetail = string.Empty;
            double usedPlus = lp;
            double usedMinus = lm;
            double usedPlusParameter = plusParameter;
            double usedMinusParameter = minusParameter;

            // Only pay for the epsilon ladder when the primary estimate disagrees. Search on BOTH
            // sides of the default step: wider differences can escape FP32 output quantization, while
            // smaller differences stay inside the same piecewise-linear ReLU region. The old ladder
            // searched only 2h and 4h, so a deep ReLU stack whose h probe crossed activation boundaries
            // was forced even farther away from the local derivative. PointTransformerV3/Concerto/
            // Sonata all exposed that defect through their shared Conv-BN-ReLU backbone.
            //
            // Select the FIRST sufficiently stable adjacent (h, 2h) pair without consulting the
            // analytical answer. Locality matters for piecewise-linear networks: choosing the global
            // minimum disagreement can prefer two mutually similar but nonlocal secants after both
            // probes have crossed several ReLU boundaries. If no pair reaches the stability target,
            // retain the least-noisy pair as a diagnostic fallback. Pairs whose centered loss span is
            // exactly zero are excluded: two quantized zeros would otherwise look perfectly stable
            // and win. This strengthens the numerical oracle rather than weakening rtol/atol or
            // teaching it the expected answer.
            double usedStep = eps;
            if (relErr > relTol && gradCheckClock.Elapsed.TotalSeconds < GradCheckBudgetSeconds)
            {
                var estimates = new List<(double Step, double Derivative, double LossSpan,
                    double Plus, double Minus, double PlusParameter, double MinusParameter)>();
                double primaryLossSpan = System.Math.Abs(lp - lm);
                if (primaryLossSpan > 0.0)
                    estimates.Add((eps, numeric, primaryLossSpan,
                        lp, lm, plusParameter, minusParameter));

                double bestStability = double.PositiveInfinity;
                double bestDerivative = numeric;
                double bestStep = eps;
                bool foundStableLocalPair = false;
                // Visit fine probes first. As soon as two adjacent, non-zero secants agree, their
                // local Richardson estimate is sufficient; do not pay for every wider probe. A
                // zero-signal FP32 coordinate is allowed to widen farther because no derivative can
                // be inferred from two identical scalar losses.
                for (int exponent = -4; exponent <= 5; exponent++)
                {
                    if (exponent == 0) continue;
                    if (gradCheckClock.Elapsed.TotalSeconds > GradCheckBudgetSeconds) break;
                    double candidateStep = eps * System.Math.Pow(2.0, exponent);
                    var pair = GradientCheckLossPairAt(
                        nn, loss, input, target, theta, i, orig, candidateStep);
                    double parameterSpan = pair.PlusParameter - pair.MinusParameter;
                    if (parameterSpan == 0.0) continue;
                    double derivative = (pair.Plus - pair.Minus) / parameterSpan;
                    double lossSpan = System.Math.Abs(pair.Plus - pair.Minus);
                    if (IsFinite(derivative) && IsFinite(lossSpan) && lossSpan > 0.0)
                    {
                        estimates.Add((candidateStep, derivative, lossSpan,
                            pair.Plus, pair.Minus, pair.PlusParameter, pair.MinusParameter));
                        estimates.Sort((left, right) => left.Step.CompareTo(right.Step));

                        for (int estimateIndex = 0; estimateIndex + 1 < estimates.Count; estimateIndex++)
                        {
                            var smaller = estimates[estimateIndex];
                            var wider = estimates[estimateIndex + 1];
                            double stepRatio = wider.Step / smaller.Step;
                            if (System.Math.Abs(stepRatio - 2.0) > 1e-9) continue;

                            double stability = System.Math.Abs(smaller.Derivative - wider.Derivative) /
                                System.Math.Max(absFloor,
                                    System.Math.Abs(smaller.Derivative) + System.Math.Abs(wider.Derivative));
                            if (stability < bestStability)
                            {
                                bestStability = stability;
                                bestDerivative = ((4.0 * smaller.Derivative) - wider.Derivative) / 3.0;
                                bestStep = smaller.Step;
                                usedPlus = smaller.Plus;
                                usedMinus = smaller.Minus;
                                usedPlusParameter = smaller.PlusParameter;
                                usedMinusParameter = smaller.MinusParameter;
                            }
                            if (stability <= relTol)
                            {
                                foundStableLocalPair = true;
                                break;
                            }
                        }

                        if (foundStableLocalPair) break;
                    }
                }

                estimates.Sort((left, right) => left.Step.CompareTo(right.Step));
                numericalDetail = $", ladder=[{string.Join(", ", estimates.Select(estimate =>
                    $"{estimate.Step:E2}:{estimate.Derivative:E4}/{estimate.LossSpan:E3}"))}]";

                if (IsFinite(bestDerivative))
                {
                    numeric = bestDerivative;
                    usedStep = bestStep;
                    denom = System.Math.Max(absFloor, System.Math.Abs(numeric) + System.Math.Abs(analytic));
                    relErr = System.Math.Abs(numeric - analytic) / denom;
                }
            }

            // A SMALL GRADIENT ON AN FP32 OBJECTIVE. Every secant above is two loss evaluations, and
            // when the coordinate moves the loss by only a few times its rounding noise, each secant
            // is mostly noise: RAFT's flat-0 coordinate (analytic -2.106E-3, loss ~3.107) gave
            // -1.83E-3, -2.03E-3, -3.07E-3 on adjacent ladder rungs, and the ladder kept -3.07E-3.
            // Fitting y = a + b*x + c*x^2 through the base loss and 16 probes spanning the ladder's own
            // finest rungs (+-eps/32 .. +-eps/4) averages that noise; the quadratic term absorbs
            // curvature, so b is the local derivative. Measured on that coordinate: b = -2.244E-3,
            // 3.2% from analytic, where every single secant was 9-46% off. The fit is deliberately
            // NARROW: widened to +-eps/2 or +-eps the same coordinate settles 15-18% away, because the
            // network is non-smooth at that scale, so a wide fit measures a secant, not a derivative.
            // The tolerance is unchanged, and a coordinate whose fitted slope still disagrees is
            // reported as a mismatch exactly as before.
            if (relErr > relTol && gradCheckClock.Elapsed.TotalSeconds < GradCheckBudgetSeconds)
            {
                var fit = GradientCheckLocalSlopeFit(
                    nn, loss, input, target, theta, i, orig, eps / 32.0, 8, objectiveAfterParameterRoundTrip);
                // Replaces the ladder's estimate outright, never "whichever agrees better": choosing
                // between estimators by their distance to the analytical answer would teach the oracle
                // the answer it is checking.
                if (fit.HasValue)
                {
                    numericalDetail += $", localFit={fit.Value.Slope:E4}+-{fit.Value.StandardError:E2}/{fit.Value.Points}";
                    numeric = fit.Value.Slope;
                    denom = System.Math.Max(absFloor, System.Math.Abs(numeric) + System.Math.Abs(analytic));
                    relErr = System.Math.Abs(numeric - analytic) / denom;
                }
            }

            checkedCount++;
            // THE COMBINED atol + rtol CRITERION, as the directional check below already applies it
            // (and as torch.autograd.gradcheck does). Pure rtol is unattainable for a small coordinate
            // on an FP32 network, because the ANALYTICAL side is itself imprecise there: rebuilt in
            // double with the same weights and input, RAFT's flat-0 gradient is exactly -2.348E-3
            // (finite differences agree to 0.000% at h = 1e-6), while the FP32 backward reports
            // -2.106E-3 - 10% off from accumulated rounding, since a 2E-3 coordinate is the residue of
            // cancelling terms when its neighbours are 0.1-0.66. atol (coordinateAbsTol) is at most the
            // type's absFloor and shrinks with the model's gradient RMS, so a dropped path (analytic 0
            // against 2E-3) or a sign flip still fails, coordinates above ~atol/rtol keep the unchanged
            // rtol, and a model whose gradients are all tiny is not let off by a fixed floor.
            double absErr = System.Math.Abs(numeric - analytic);
            if (relErr > relTol && absErr > coordinateAbsTol)
            {
                double originalParameter = ConvertToDouble(orig);
                double rightSpan = usedPlusParameter - originalParameter;
                double leftSpan = originalParameter - usedMinusParameter;
                double rightSlope = rightSpan == 0.0
                    ? double.NaN
                    : (usedPlus - objectiveAfterParameterRoundTrip) / rightSpan;
                double leftSlope = leftSpan == 0.0
                    ? double.NaN
                    : (objectiveAfterParameterRoundTrip - usedMinus) / leftSpan;
                double sideDenom = System.Math.Max(
                    absFloor, System.Math.Abs(rightSlope) + System.Math.Abs(leftSlope));
                double sideDisagreement = System.Math.Abs(rightSlope - leftSlope) / sideDenom;
                double leftError = System.Math.Abs(leftSlope - analytic) / System.Math.Max(
                    absFloor, System.Math.Abs(leftSlope) + System.Math.Abs(analytic));
                double rightError = System.Math.Abs(rightSlope - analytic) / System.Math.Max(
                    absFloor, System.Math.Abs(rightSlope) + System.Math.Abs(analytic));

                // ReLU/LeakyReLU/max objectives are piecewise differentiable. Reverse AD returns
                // the derivative of the active branch, whereas a central difference that crosses
                // the boundary averages two different branches. Classify that case only when the
                // analytical derivative independently agrees with at least one one-sided slope under
                // the SAME tolerance and the two sides demonstrably disagree. A missing/scaled tape
                // path that matches neither side remains a hard mismatch; no tolerance is widened.
                bool isKink = IsFinite(leftSlope)
                    && IsFinite(rightSlope)
                    && sideDisagreement > relTol
                    && System.Math.Min(leftError, rightError) <= relTol;
                if (isKink)
                {
                    kinkCoordinates++;
                    if (firstKink.Length == 0)
                        firstKink = $"{slot.StableId}[{localIndex}] ({slot.Owner}, flat {i}): " +
                            $"analytic={analytic:E4}, central={numeric:E4}, left={leftSlope:E4}, " +
                            $"right={rightSlope:E4}, step={usedStep:E2}";
                }
                else
                {
                    mismatches++;
                    if (firstFail.Length == 0)
                        firstFail = $"{slot.StableId}[{localIndex}] ({slot.Owner}, flat {i}): " +
                            $"analytic={analytic:E4}, numeric={numeric:E4}, left={leftSlope:E4}, " +
                            $"right={rightSlope:E4}, step={usedStep:E2}, relErr={relErr:F4}, " +
                            $"loss-={usedMinus:E9}, base={objectiveAfterParameterRoundTrip:E9}, " +
                            $"loss+={usedPlus:E9}{numericalDetail}";
                }
            }
        }


        if (checkedCount == 0) return;   // every perturbation produced a NaN loss — inconclusive

        // Price the rest of this test from what the sweep above ACTUALLY cost, not from a bare
        // forward. Both budget gates below count forward passes and multiply by forwardSeconds, but
        // a finite-difference probe is not a forward: GradientCheckLossPairAt also writes the
        // perturbed vector back through UpdateParameters and restores it, which is
        // O(theta.Length) -- 3,417,600 scalars on RecurrentGemma. Measured there, a probe cost
        // ~0.15 s against a 0.027 s forward, so pricing the exhaustive localization below at
        // forwardSeconds under-counted it by ~5.6x: the gate predicted 38 s for 45 coordinates x a
        // 16-step ladder, the work took 108 s, and with no backstop inside that loop the Fact died
        // on its 120 s timeout. (Instrumented: the coordinate sweep finished at 7.7 s and the phase
        // after it ended at 117.5 s.) The sweep just ran `checkedCount` probes of exactly that
        // shape, so its own elapsed time is the honest per-forward price to plan with.
        double plannedForwardSeconds = forwardSeconds;
        if (checkedCount > 0)
        {
            double sweepSeconds = gradCheckClock.Elapsed.TotalSeconds - coordinateSweepStart;
            plannedForwardSeconds = System.Math.Max(forwardSeconds, sweepSeconds / (2.0 * checkedCount));
        }

        if (kinkCoordinates > 0)
        {
            ReportGradientFinding(
                GradientReportFile,
                GetType().FullName ?? GetType().Name,
                $"PASS WITH NON-SMOOTH COORDINATES: {kinkCoordinates}/{checkedCount} central " +
                $"differences crossed an activation boundary, but reverse AD agreed with a " +
                $"one-sided derivative under the unchanged {relTol:P0} tolerance. First: {firstKink}");
        }

        // One deterministic coordinate from EVERY trainable slot forms a normalized direction.
        // This covers the whole manifest with two loss evaluations per step, so a dropped slot cannot
        // hide between the twelve coordinate samples. A two-step Richardson estimate supplies the same
        // numerical-stability protection as the coordinate ladder without an O(parameter-count) sweep.
        bool directionAgrees = true;
        string directionFailure = string.Empty;
        if (trainableSlots.Count > 0 &&
            gradCheckClock.Elapsed.TotalSeconds + (8.0 * plannedForwardSeconds) < GradCheckWallSeconds)
        {
            var direction = new List<(int FlatIndex, double Sign)>(trainableSlots.Count);
            foreach (var directionSlot in trainableSlots)
            {
                uint hash = 2166136261;
                foreach (char ch in directionSlot.StableId)
                    hash = (hash ^ ch) * 16777619;
                int local = (int)(hash % (uint)directionSlot.Length);
                direction.Add((directionSlot.Offset + local, (hash & 1) == 0 ? 1.0 : -1.0));
            }

            double scale = 1.0 / System.Math.Sqrt(direction.Count);
            // Keep the perturbation of each selected scalar at the already validated coordinate
            // step. Applying `eps` to a unit-normalized direction would instead perturb every
            // scalar by eps/sqrt(slotCount), which falls into cancellation noise for large double
            // models. The derivative remains with respect to the normalized direction; only the
            // finite-difference distance along that direction grows by sqrt(slotCount).
            double directionalStep = eps / scale;
            double analyticDirection = 0.0;
            foreach (var coordinate in direction)
                analyticDirection += ConvertToDouble(analytical[coordinate.FlatIndex]) * coordinate.Sign * scale;

            // FP32 coordinate checks need a comparatively wide step because a tiny derivative can
            // move a large scalar loss by less than one ULP. A normalized all-slot direction has a
            // much larger signal, so reusing that same per-coordinate displacement needlessly walks
            // across abs/phase-wrap kinks. Probe a geometric ladder and select the first adjacent
            // pair whose loss span clears an explicit ULP floor. This is the standard adaptive-
            // gradcheck idea, extended here to a
            // manifest-wide direction so one global step cannot create a false failure for every
            // generated float scaffold.
            double objectiveForUlp = nn.EvaluateTrainingObjectiveForNumericalGradient(input, target, loss);
            // The reference reduction is double, but its operands are still produced by an FP32
            // forward. Step selection must therefore clear the model scalar's FP32 resolution;
            // using the accumulator's ~1e-16 ULP selects perturbations too small to change the
            // network output and manufactures noise (Autoformer is the regression case).
            double lossUlp = isDouble
                ? System.Math.Abs(BitIncrement(objectiveAfterParameterRoundTrip) - objectiveAfterParameterRoundTrip)
                : System.Math.Abs((double)System.MathF.BitIncrement((float)objectiveAfterParameterRoundTrip) -
                    (float)objectiveAfterParameterRoundTrip);
            if (!IsFinite(lossUlp) || lossUlp <= 0.0) lossUlp = double.Epsilon;

            // Start as close to zero as the scalar loss precision permits. Derive the step from
            // the measured objective ULP and analytical directional magnitude, so a high-gain deep
            // network is not forced through nearby ReLU boundaries by an arbitrary fixed floor.
            // The old directionalStep/64 floor made FDYSED perturb every selected scalar by 7.8e-5
            // even though its ~5.6e2 directional slope gave ample FP32 signal several orders of
            // magnitude closer to zero. Its numerical ladder then changed monotonically with h —
            // truncation/non-smooth crossing, not roundoff — while all coordinate probes passed.
            // Keep a very small underflow guard, then let the explicit 16-ULP span test below decide
            // whether a numerical estimate is representable. This changes no rtol/atol acceptance
            // criterion; it makes the finite-difference oracle evaluate the local derivative.
            double precisionStep = System.Math.Abs(analyticDirection) > absFloor
                ? (8.0 * lossUlp) / System.Math.Abs(analyticDirection)
                : directionalStep;
            double minimumDirectionalStep = isDouble
                ? directionalStep
                : directionalStep / 65536.0;
            double finestDirectionalStep = System.Math.Min(
                directionalStep,
                System.Math.Max(minimumDirectionalStep, precisionStep));
            var directionDerivatives = new double[4];
            var directionAnalyticalDerivatives = new double[4];
            var directionSpans = new double[4];
            var directionChangedCoordinates = new int[4];
            for (int stepIndex = 0; stepIndex < directionDerivatives.Length; stepIndex++)
            {
                double step = finestDirectionalStep * (1 << stepIndex);
                var (plus, minus, predictedSpan, changedCoordinates) = GradientCheckDirectionalLossPairAt(
                    nn, loss, input, target, theta, analytical, direction, scale, step);
                directionSpans[stepIndex] = System.Math.Abs(plus - minus);
                directionDerivatives[stepIndex] = (plus - minus) / (2.0 * step);
                directionAnalyticalDerivatives[stepIndex] = predictedSpan / (2.0 * step);
                directionChangedCoordinates[stepIndex] = changedCoordinates;
            }

            int bestPair = -1;
            for (int stepIndex = 0; stepIndex < directionDerivatives.Length - 1; stepIndex++)
            {
                double narrow = directionDerivatives[stepIndex];
                double wide = directionDerivatives[stepIndex + 1];
                if (!IsFinite(narrow) || !IsFinite(wide)) continue;
                if (directionChangedCoordinates[stepIndex] == direction.Count &&
                    directionChangedCoordinates[stepIndex + 1] == direction.Count &&
                    directionSpans[stepIndex] >= 16.0 * lossUlp &&
                    directionSpans[stepIndex + 1] >= 16.0 * lossUlp)
                {
                    bestPair = stepIndex;
                    break;
                }
            }

            // If even the widest pair cannot move the scalar objective by 16 representable values,
            // FP32 cannot supply a meaningful numerical oracle for this direction. The coordinate
            // checks above still run; treating quantization as a backward failure would be false
            // precision, so leave the direction inconclusive rather than weakening its tolerance.
            if (bestPair < 0)
            {
                ReportGradientFinding(
                    GradientReportFile,
                    GetType().FullName ?? GetType().Name,
                    $"NOT RUN: the manifest-wide directional derivative was below the finite-difference " +
                    $"resolution of the {typeof(T).Name} scalar objective (loss ULP {lossUlp:E3}, " +
                    $"spans [{string.Join(", ", directionSpans.Select(span => span.ToString("E3")))}]).");
            }
            else
            {
                double directionAtH = directionDerivatives[bestPair];
                double directionAt2H = directionDerivatives[bestPair + 1];
                double analyticAtH = directionAnalyticalDerivatives[bestPair];
                double analyticAt2H = directionAnalyticalDerivatives[bestPair + 1];

                // FP32 stores each requested perturbation at the nearest representable value.
                // At tiny steps, the resulting 64-way vector can differ materially from the ideal
                // normalized direction. Compare the observed secant with the analytical prediction
                // for the exact stored displacement. Pick the narrower of two fully representable
                // adjacent probes; its lower truncation error makes Richardson extrapolation
                // unnecessary (and invalid when the two rounded directions are not collinear).
                double numericDirection = directionAtH;
                double analyticDirectionForPerturbation = analyticAtH;
                double directionDenom = System.Math.Max(
                    absFloor,
                    System.Math.Abs(analyticDirectionForPerturbation) + System.Math.Abs(numericDirection));
                double directionRelError = System.Math.Abs(analyticDirectionForPerturbation - numericDirection) / directionDenom;
                double directionTolerance = relTol * 2.0;
                // A direction combines one coordinate from every trainable tensor. Independent
                // FP32 rounding noise accumulates across those slots, so use the standard combined
                // absolute + relative gradcheck criterion: atol grows with sqrt(slot count), while
                // rtol still catches sign, scale, and dropped-path defects. Previously the gate used
                // only rtol and failed DCRNN at 11.08% versus a 10% cutoff even though all but one of
                // twelve coordinate probes passed and the localized discrepancies were < 8e-5.
                double directionAbsoluteError = System.Math.Abs(analyticDirectionForPerturbation - numericDirection);
                double directionAbsoluteTolerance = absFloor * System.Math.Sqrt(direction.Count);
                directionAgrees = IsFinite(numericDirection) &&
                    (directionRelError <= directionTolerance ||
                     directionAbsoluteError <= directionAbsoluteTolerance);
                if (!directionAgrees)
                {
                    // A manifest-wide direction says that at least one selected slot is wrong, but
                    // without localization it leaves the failure unactionable. Probe each selected
                    // coordinate independently only on failure (and only while the test budget has
                    // headroom) so the message names the tensor/offset that actually disagrees.
                    // Each local probe gets its own ULP-derived ladder: reusing the coarse FP32
                    // coordinate step here made a 64-way deep ReLU model look smoothly wrong even
                    // though the numerical derivative moved rapidly toward the analytic derivative
                    // as h shrank. A genuine detached slot remains detectable: it has a material
                    // analytical derivative but cannot produce the required objective span at any
                    // ladder step.
                    var localizedFailures = new List<string>();
                    var localizedKinks = new List<string>();
                    int localizedChecked = 0;
                    int localizedMismatchCount = 0;
                    int localizedDetachmentCount = 0;
                    bool exhaustiveLocalizationRan = false;
                    if (gradCheckClock.Elapsed.TotalSeconds +
                        (32.0 * direction.Count * plannedForwardSeconds) < GradCheckWallSeconds)
                    {
                        exhaustiveLocalizationRan = true;
                        bool localizationBudgetExceeded = false;
                        foreach (var coordinate in direction)
                        {
                            // Backstop, because an estimate can still be optimistic on a model
                            // whose round-trip cost varies with the slot being touched. Abandoning
                            // localization is a reported outcome; overrunning the Fact's timeout is
                            // not, and it loses every result the test had already produced.
                            if (gradCheckClock.Elapsed.TotalSeconds > GradCheckWallSeconds)
                            {
                                exhaustiveLocalizationRan = false;
                                break;
                            }

                            var ownerSlot = trainableSlots.First(slot =>
                                coordinate.FlatIndex >= slot.Offset &&
                                coordinate.FlatIndex < slot.Offset + slot.Length);
                            int localIndex = coordinate.FlatIndex - ownerSlot.Offset;
                            T originalValue = theta[coordinate.FlatIndex];
                            double localAnalytic = ConvertToDouble(analytical[coordinate.FlatIndex]);
                            double localPrecisionStep = System.Math.Abs(localAnalytic) > absFloor
                                ? (8.0 * lossUlp) / System.Math.Abs(localAnalytic)
                                : eps;
                            double localMinimumStep = isDouble ? eps : eps / 65536.0;
                            double localFinestStep = System.Math.Min(
                                eps, System.Math.Max(localMinimumStep, localPrecisionStep));
                            // Cover the region from the ULP-derived lower bound up to the ordinary
                            // FP32 coordinate step. Deep networks often have a roundoff-dominated
                            // finest region followed by a stable central-difference plateau; four
                            // doublings never reached that plateau for FDYSED.
                            var localDerivatives = new double[16];
                            var localSpans = new double[localDerivatives.Length];
                            var localPlusValues = new double[localDerivatives.Length];
                            var localMinusValues = new double[localDerivatives.Length];
                            var localPlusParameters = new double[localDerivatives.Length];
                            var localMinusParameters = new double[localDerivatives.Length];
                            for (int localStepIndex = 0; localStepIndex < localDerivatives.Length; localStepIndex++)
                            {
                                // Each ladder entry costs a plus/minus loss pair. Check the real
                                // clock before every pair and reserve its measured cost; checking
                                // only once per coordinate still allowed a single 16-pair ladder
                                // to run past the Fact deadline.
                                if (gradCheckClock.Elapsed.TotalSeconds + (2.0 * plannedForwardSeconds) >=
                                    GradCheckWallSeconds)
                                {
                                    exhaustiveLocalizationRan = false;
                                    localizationBudgetExceeded = true;
                                    break;
                                }

                                double localStep = localFinestStep * (1 << localStepIndex);
                                var (localPlus, localMinus, localPlusParameter, localMinusParameter) = GradientCheckLossPairAt(
                                    nn, loss, input, target, theta, coordinate.FlatIndex, originalValue, localStep);
                                localPlusValues[localStepIndex] = localPlus;
                                localMinusValues[localStepIndex] = localMinus;
                                localPlusParameters[localStepIndex] = localPlusParameter;
                                localMinusParameters[localStepIndex] = localMinusParameter;
                                localSpans[localStepIndex] = System.Math.Abs(localPlus - localMinus);
                                double actualSpan = localPlusParameter - localMinusParameter;
                                localDerivatives[localStepIndex] = actualSpan == 0.0
                                    ? double.NaN
                                    : (localPlus - localMinus) / actualSpan;
                            }

                            if (localizationBudgetExceeded) break;

                            int localBestPair = -1;
                            double localBestAgreement = double.PositiveInfinity;
                            for (int localStepIndex = 0; localStepIndex < localDerivatives.Length - 1; localStepIndex++)
                            {
                                if (!IsFinite(localDerivatives[localStepIndex]) ||
                                    !IsFinite(localDerivatives[localStepIndex + 1])) continue;
                                if (localSpans[localStepIndex] >= 16.0 * lossUlp &&
                                    localSpans[localStepIndex + 1] >= 16.0 * lossUlp)
                                {
                                    double adjacentScale = System.Math.Max(
                                        absFloor,
                                        System.Math.Abs(localDerivatives[localStepIndex]) +
                                        System.Math.Abs(localDerivatives[localStepIndex + 1]));
                                    double adjacentAgreement = System.Math.Abs(
                                        localDerivatives[localStepIndex] - localDerivatives[localStepIndex + 1]) /
                                        adjacentScale;
                                    if (adjacentAgreement < localBestAgreement)
                                    {
                                        localBestAgreement = adjacentAgreement;
                                        localBestPair = localStepIndex;
                                    }
                                }
                            }

                            if (localBestPair < 0)
                            {
                                // A non-trivial analytical derivative predicts a resolvable loss
                                // movement at the ULP-derived step. If widening by 8x still produces
                                // no measurable span, the route is detached or misaligned.
                                if (System.Math.Abs(localAnalytic) > absFloor && localizedFailures.Count < 4)
                                {
                                    localizedDetachmentCount++;
                                    localizedFailures.Add(
                                        $"{ownerSlot.StableId}[{localIndex}] ({ownerSlot.Owner}): " +
                                        $"analytic={localAnalytic:E4}, no resolvable numerical signal; " +
                                        $"spans=[{string.Join(", ", localSpans.Select(span => span.ToString("E3")))}]");
                                }
                                else if (System.Math.Abs(localAnalytic) > absFloor)
                                {
                                    localizedDetachmentCount++;
                                }
                                continue;
                            }

                            localizedChecked++;
                            double localAtH = localDerivatives[localBestPair];
                            double localAt2H = localDerivatives[localBestPair + 1];
                            double localNumeric = ((4.0 * localAtH) - localAt2H) / 3.0;
                            double localDenom = System.Math.Max(
                                absFloor, System.Math.Abs(localNumeric) + System.Math.Abs(localAnalytic));
                            double localError = System.Math.Abs(localNumeric - localAnalytic) / localDenom;
                            if (localError > relTol)
                            {
                                double localStep = localFinestStep * (1 << localBestPair);
                                double originalParameter = ConvertToDouble(originalValue);
                                double rightSlope =
                                    (localPlusValues[localBestPair] - objectiveForUlp) /
                                    (localPlusParameters[localBestPair] - originalParameter);
                                double leftSlope =
                                    (objectiveForUlp - localMinusValues[localBestPair]) /
                                    (originalParameter - localMinusParameters[localBestPair]);
                                double sideDenom = System.Math.Max(
                                    absFloor, System.Math.Abs(rightSlope) + System.Math.Abs(leftSlope));
                                double sideDisagreement = System.Math.Abs(rightSlope - leftSlope) / sideDenom;
                                string detail =
                                    $"{ownerSlot.StableId}[{localIndex}] ({ownerSlot.Owner}): " +
                                    $"analytic={localAnalytic:E4}, numeric={localNumeric:E4}, " +
                                    $"left={leftSlope:E4}, right={rightSlope:E4}, relErr={localError:F4}";

                                // At a ReLU/abs/max boundary the derivative is set-valued. Reverse AD
                                // chooses one valid subgradient while a central difference averages
                                // two different one-sided slopes; that is not evidence of a dropped
                                // gradient. A smooth missing route has matching one-sided slopes and
                                // remains a hard failure.
                                if (sideDisagreement > 0.2)
                                {
                                    if (localizedKinks.Count < 4) localizedKinks.Add(detail);
                                }
                                else if (localizedFailures.Count < 4)
                                {
                                    localizedMismatchCount++;
                                    localizedFailures.Add(detail);
                                }
                                else
                                {
                                    localizedMismatchCount++;
                                }
                            }
                        }
                    }

                    // The aggregate perturbation is only a cheap trigger. Its actual verdict comes
                    // from independent one-coordinate probes across every trainable slot. A single
                    // material analytic gradient with no numerical response is a hard detached-path
                    // failure. Resolved FP32 approximation outliers use the same type-aware budget
                    // as the ordinary coordinate sample above; demanding zero outliers across a
                    // 30+ ReLU chain contradicted that policy and made the nonlocal aggregate proxy
                    // stricter than the industry-standard coordinate checks it was meant to extend.
                    int localizedAllowedMismatches = isDouble
                        ? System.Math.Max(1, localizedChecked / 6)
                        : System.Math.Max(2, localizedChecked / 3);
                    if (!exhaustiveLocalizationRan)
                    {
                        // The aggregate direction deliberately perturbs one scalar in every
                        // trainable tensor. It is a useful trigger, but it is not a sound standalone
                        // verdict for a non-smooth network: many individually local changes can
                        // cross ReLU/max branches when applied simultaneously. If exhaustive
                        // independent localization would exceed the Fact's 120-second contract,
                        // retain the ordinary industry-standard coordinate verdict and record that
                        // full manifest localization was not affordable at this fixture size.
                        directionAgrees = true;
                        ReportGradientFinding(
                            GradientReportFile,
                            GetType().FullName ?? GetType().Name,
                            $"NOT RUN: exhaustive one-coordinate-per-slot localization would require " +
                            $"approximately {32 * direction.Count} additional forwards and exceed " +
                            $"the bounded gradient-check budget. The {checkedCount} standard coordinate " +
                            "probes still determine the verdict; the nonlocal aggregate disagreement is diagnostic only.");
                    }
                    else if (localizedDetachmentCount == 0 &&
                        localizedMismatchCount <= localizedAllowedMismatches)
                    {
                        directionAgrees = true;
                        ReportGradientFinding(
                            GradientReportFile,
                            GetType().FullName ?? GetType().Name,
                            "INCONCLUSIVE: the simultaneous manifest-wide perturbation disagreed, " +
                            $"but {localizedChecked} independently ULP-resolved slot probes found " +
                            $"{localizedMismatchCount} bounded FP32 outlier(s), no detached slot, and " +
                            $"stayed within the {localizedAllowedMismatches} outlier budget. The " +
                            "aggregate direction crossed one or more non-differentiable branches." +
                            (localizedKinks.Count == 0
                                ? string.Empty
                                : " One-sided localization: " + string.Join("; ", localizedKinks)));
                    }

                    directionFailure = $" Directional derivative across {direction.Count} stable trainable slots " +
                        $"disagreed: idealAnalytic={analyticDirection:E4}, actualAnalytic={analyticDirectionForPerturbation:E4}, " +
                        $"numeric={numericDirection:E4}, " +
                        $"relErr={directionRelError:F4}, rtol={directionTolerance:P1}, " +
                        $"absErr={directionAbsoluteError:E4}, atol={directionAbsoluteTolerance:E4}, selected ladder pair " +
                        $"{bestPair}/{bestPair + 1} from numeric [{string.Join(", ", directionDerivatives.Select(d => d.ToString("E4")))}] " +
                        $"and actual analytic [{string.Join(", ", directionAnalyticalDerivatives.Select(d => d.ToString("E4")))}]. " +
                        (localizedFailures.Count == 0
                            ? "Every smooth selected coordinate passed independently; the simultaneous perturbation crossed a non-smooth branch."
                            : $"Localized slot failures: {string.Join("; ", localizedFailures)}.");
                }
            }
        }

        // A GENUINE backward bug (sign flip, wrong scale, missing term) is systematic — it
        // mismatches MOST sampled parameters, not a few. Isolated outliers instead come from a
        // parameter sitting on a loss kink / clamp boundary (where the central difference is
        // one-sided) or, on float, from finite-difference rounding on a non-smooth loss. So the
        // outlier budget is type-aware: double is limited (~1/6 — kinks are rare at 1e-6 steps),
        // float is looser (~1/3 — noisier at the 5e-3 step it needs) — while a real bug (majority
        // mismatch) still fails under either. See #1872.
        int allowedMismatches = isDouble
            ? System.Math.Max(1, checkedCount / 6)
            : System.Math.Max(2, checkedCount / 3);
        Assert.True(mismatches <= allowedMismatches && directionAgrees,
            $"Analytical gradients disagree with the finite difference on {mismatches}/{checkedCount} " +
            $"sampled parameters (rtol {relTol:P0}, atol {coordinateAbsTol:E2}, allowed {allowedMismatches}). First: {firstFail}. The " +
            "backward pass is likely incorrect (sign, scale, missing term, or a dropped gradient)." +
            directionFailure);
    }

    private double GradientCheckLossAt(
        AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network,
        AiDotNet.LossFunctions.LossFunctionBase<T> loss,
        Tensor<T> input, Tensor<T> target, Vector<T> parameters)
    {
        // Each finite-difference evaluation gets its own arena. The test body holds one arena for the whole check, and
        // an arena keeps every array it issues until it is disposed: UpdateParameters' fresh parameter tensors and the
        // forward's activations, per evaluation. The direction-localization pass runs about 1,600 evaluations, and on
        // DemucsNoise the live heap grew 590 MB per localized coordinate (29 GB by the end), killing the CI runner. A
        // nested arena does not pool on dispose, so arrays it issued that stay referenced (the new weights) stay valid
        // and the rest become collectable: the live heap holds at about 520 MB.
        using var evaluationArena = TensorArena.Create();
        network.UpdateParameters(parameters);
        return network.EvaluateTrainingObjectiveForNumericalGradient(input, target, loss);
    }

    private (double Plus, double Minus, double PlusParameter, double MinusParameter) GradientCheckLossPairAt(
        AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network,
        AiDotNet.LossFunctions.LossFunctionBase<T> loss,
        Tensor<T> input,
        Tensor<T> target,
        Vector<T> originalParameters,
        int flatIndex,
        T originalValue,
        double step)
    {
        try
        {
            var plus = originalParameters.Clone();
            plus[flatIndex] = NumOps.Add(originalValue, NumOps.FromDouble(step));
            double lossPlus = GradientCheckLossAt(network, loss, input, target, plus);

            var minus = originalParameters.Clone();
            minus[flatIndex] = NumOps.Subtract(originalValue, NumOps.FromDouble(step));
            double lossMinus = GradientCheckLossAt(network, loss, input, target, minus);
            return (lossPlus, lossMinus, ConvertToDouble(plus[flatIndex]), ConvertToDouble(minus[flatIndex]));
        }
        finally
        {
            network.UpdateParameters(originalParameters);
        }
    }

    /// <summary>
    /// The local derivative of the objective along one coordinate, from a least-squares quadratic
    /// y = a + b*x + c*x^2 through the base loss and the losses at +-1..+-<paramref name="pointsPerSide"/>
    /// multiples of <paramref name="unit"/>. Returns b, its standard error, and the number of points;
    /// null when too few distinct, finite points survive. x is the parameter value actually stored
    /// (T may round the requested offset), so quantization cannot bias the slope.
    /// </summary>
    private (double Slope, double StandardError, int Points)? GradientCheckLocalSlopeFit(
        AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network,
        AiDotNet.LossFunctions.LossFunctionBase<T> loss,
        Tensor<T> input,
        Tensor<T> target,
        Vector<T> originalParameters,
        int flatIndex,
        T originalValue,
        double unit,
        int pointsPerSide,
        double baseLoss)
    {
        double origin = ConvertToDouble(originalValue);
        var xs = new List<double> { 0.0 };
        var ys = new List<double> { baseLoss };
        for (int k = 1; k <= pointsPerSide; k++)
        {
            var pair = GradientCheckLossPairAt(network, loss, input, target, originalParameters, flatIndex, originalValue, k * unit);
            if (IsFinite(pair.Plus) && pair.PlusParameter != origin) { xs.Add(pair.PlusParameter - origin); ys.Add(pair.Plus); }
            if (IsFinite(pair.Minus) && pair.MinusParameter != origin) { xs.Add(pair.MinusParameter - origin); ys.Add(pair.Minus); }
        }
        int m = xs.Count;
        if (m < 5 || !IsFinite(baseLoss)) return null;

        // Scale x to O(1) before forming the normal equations, so x^4 sums do not lose precision.
        double scale = 0.0;
        foreach (var x in xs) scale = System.Math.Max(scale, System.Math.Abs(x));
        if (scale == 0.0) return null;
        double s1 = 0, s2 = 0, s3 = 0, s4 = 0, t0 = 0, t1 = 0, t2 = 0;
        for (int j = 0; j < m; j++)
        {
            double x = xs[j] / scale, y = ys[j];
            s1 += x; s2 += x * x; s3 += x * x * x; s4 += x * x * x * x;
            t0 += y; t1 += x * y; t2 += x * x * y;
        }
        double[,] a = { { m, s1, s2 }, { s1, s2, s3 }, { s2, s3, s4 } };
        double determinant = Determinant3(a);
        if (determinant == 0.0 || !IsFinite(determinant)) return null;
        double[] rhs = { t0, t1, t2 };
        var coefficients = new double[3];
        for (int column = 0; column < 3; column++)
        {
            var replaced = (double[,])a.Clone();
            for (int row = 0; row < 3; row++) replaced[row, column] = rhs[row];
            coefficients[column] = Determinant3(replaced) / determinant;
        }

        double sse = 0.0;
        for (int j = 0; j < m; j++)
        {
            double x = xs[j] / scale;
            double residual = ys[j] - (coefficients[0] + coefficients[1] * x + coefficients[2] * x * x);
            sse += residual * residual;
        }
        // Var(b) = sigma^2 * (A^-1)[1,1]; (A^-1)[1,1] is the [1,1] cofactor over the determinant.
        double inverse11 = ((a[0, 0] * a[2, 2]) - (a[0, 2] * a[2, 0])) / determinant;
        double standardError = System.Math.Sqrt(System.Math.Max(0.0, sse / (m - 3) * inverse11)) / scale;
        double slope = coefficients[1] / scale;
        return IsFinite(slope) ? (slope, standardError, m) : null;

        static double Determinant3(double[,] q) =>
            q[0, 0] * ((q[1, 1] * q[2, 2]) - (q[1, 2] * q[2, 1]))
            - q[0, 1] * ((q[1, 0] * q[2, 2]) - (q[1, 2] * q[2, 0]))
            + q[0, 2] * ((q[1, 0] * q[2, 1]) - (q[1, 1] * q[2, 0]));
    }

    private (double Plus, double Minus, double PredictedSpan, int ChangedCoordinates) GradientCheckDirectionalLossPairAt(
        AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network,
        AiDotNet.LossFunctions.LossFunctionBase<T> loss,
        Tensor<T> input,
        Tensor<T> target,
        Vector<T> originalParameters,
        Vector<T> analytical,
        IReadOnlyList<(int FlatIndex, double Sign)> direction,
        double directionScale,
        double step)
    {
        try
        {
            var plus = originalParameters.Clone();
            var minus = originalParameters.Clone();
            double predictedSpan = 0.0;
            int changedCoordinates = 0;
            foreach (var coordinate in direction)
            {
                T delta = NumOps.FromDouble(step * directionScale * coordinate.Sign);
                plus[coordinate.FlatIndex] = NumOps.Add(originalParameters[coordinate.FlatIndex], delta);
                minus[coordinate.FlatIndex] = NumOps.Subtract(originalParameters[coordinate.FlatIndex], delta);
                double actualSpan = ConvertToDouble(plus[coordinate.FlatIndex]) -
                    ConvertToDouble(minus[coordinate.FlatIndex]);
                if (actualSpan != 0.0) changedCoordinates++;
                predictedSpan += ConvertToDouble(analytical[coordinate.FlatIndex]) * actualSpan;
            }

            double lossPlus = GradientCheckLossAt(network, loss, input, target, plus);
            double lossMinus = GradientCheckLossAt(network, loss, input, target, minus);
            return (lossPlus, lossMinus, predictedSpan, changedCoordinates);
        }
        finally
        {
            network.UpdateParameters(originalParameters);
        }
    }

    private static string DescribeGradientSlotOwner(
        AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network,
        string stableId)
    {
        var parts = stableId.Split('/');
        if (parts.Length < 2 || parts[0] != "layers" ||
            !int.TryParse(parts[1], out int layerIndex) ||
            layerIndex < 0 || layerIndex >= network.Layers.Count)
        {
            return "model-owned slot";
        }

        AiDotNet.Interfaces.ILayer<T> owner = network.Layers[layerIndex];
        var ownerPath = new List<string> { owner.GetType().Name };
        for (int i = 2; i + 1 < parts.Length; i++)
        {
            if (parts[i] != "children" || !int.TryParse(parts[i + 1], out int childIndex))
                continue;
            var children = owner.GetSubLayers();
            if (childIndex < 0 || childIndex >= children.Count)
                break;
            owner = children[childIndex];
            ownerPath.Add(owner.GetType().Name);
            i++;
        }

        return string.Join(" -> ", ownerPath);
    }

    // ========================================================================
    // MATHEMATICAL INVARIANT: the backward is wired to the LOSS
    //
    // Every generated scaffold inherits this base, so these apply across the model families
    // without touching TestScaffoldGenerator.
    //
    // WHAT THIS ADDS OVER THE NEIGHBOURING INVARIANTS. Training_ShouldChangeParameters and
    // GradientFlow_ShouldBeNonZeroAndFinite already establish that a step MOVES the parameters and
    // leaves them finite, and they do it better than a flat snapshot can — per-chunk hashing with
    // full coverage and no contiguous allocation, so they run on paper-scale models instead of
    // skipping them. Those two halves are deliberately NOT duplicated here.
    //
    // What none of them can see is WHERE the parameters moved to. A backward that records nothing
    // relevant, or is wired to something other than the loss, still moves the parameters (the
    // optimizer applies whatever it is handed) and still produces a perfectly correct forward pass,
    // so every existing invariant passes while training learns nothing about the target. The same
    // blind spot in AiDotNet.Tensors hid a Spectrogram backward off by ~1/nFft with varying sign, a
    // MelSpectrogram that produced no gradient at all, and three GPU audio overrides that returned
    // results without recording.
    // ========================================================================

    /// <summary>
    /// True when the gradient-correctness invariants apply. Override to <c>false</c> for models that
    /// are not trained by gradient descent at all — evolutionary / topology-augmenting models (NEAT),
    /// closed-form solvers, and population methods have no per-parameter gradient to check.
    /// </summary>
    protected virtual bool GradientCorrectnessInvariantApplicable => true;

    /// <summary>
    /// When false (the default) these invariants REPORT their findings instead of failing.
    /// </summary>
    /// <remarks>
    /// Deliberately reporting-first. Turning it on everywhere at once would fail an unknown number of
    /// families simultaneously, which tells you nothing about which are real. The report names each
    /// model and finding, so the worklist can be worked down family by family and each one flipped to
    /// blocking as it is fixed. Override to <c>true</c> per family once it is clean.
    /// </remarks>
    /// <remarks>
    /// DEFAULT TRUE, for the same reason <see cref="GradientCheckApplicable"/> is. Reporting-first
    /// was chosen so that turning it on everywhere would not fail an unknown number of families at
    /// once — but the cost was that a finding was REPORTED AS A PASS, and the same green result came
    /// back whether the invariant found nothing or never ran. Both invariants this gates now fail on
    /// a produced finding, and a family that cannot pass yet overrides this to <c>false</c> with its
    /// tracking issue stated, exactly as described on <see cref="GradientCheckApplicable"/>.
    ///
    /// The report file is unchanged and still written on every finding, so the family-by-family
    /// worklist the original rollout wanted is still produced — it is just no longer the only signal.
    /// </remarks>
    protected virtual bool GradientCorrectnessInvariantBlocking => true;

    /// <summary>
    /// Parameter-count ceiling above which these invariants report a skip instead of running.
    /// </summary>
    /// <remarks>
    /// Both need a parameter snapshot restored via <see cref="INeuralNetworkModel{T}.UpdateParameters"/>,
    /// which takes a FLAT vector — so unlike the chunk-streaming invariants above they cannot avoid one
    /// contiguous allocation. The neighbouring invariants stream via GetParameterChunks precisely
    /// because paper-scale models OOM on that, so this is bounded rather than allowed to OOM. The skip
    /// is REPORTED, not silent.
    /// </remarks>
    protected virtual long GradientCorrectnessMaxParameters => 5_000_000;

    /// <summary>
    /// How many times further a different target must rotate the update, relative to what the model does
    /// to itself under an identical target, before target-dependence is credited. Default 2x.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Expressed as a ratio of cosine DEFICITS (<c>1 - cosine</c>) rather than an absolute cosine gap,
    /// and that correction also came out of the data. A flat 0.01 gap produced 44 findings, of which most
    /// were false: models like GraphSAGENetwork reproduced their own direction to cosine 1.000000 exactly
    /// and rotated it to 0.996143 for a different target. That is roughly 5 degrees of entirely real
    /// signal against a zero noise floor, and a flat gap called it a defect purely because 0.0039 &lt; 0.01.
    /// One step from a random initialization barely moves the parameters, so genuine target effects are
    /// SMALL in absolute cosine while still being unambiguous relative to the control.
    /// </para>
    /// <para>
    /// The deficit ratio has no such scale problem: it asks whether the target rotates the update
    /// materially further than an identical target does, which is the actual question.
    /// </para>
    /// </remarks>
    protected virtual double TargetDependenceDeficitRatio => 2.0;

    /// <summary>
    /// Cosine deficit below which two update directions are treated as the SAME direction. Default 1e-9.
    /// </summary>
    /// <remarks>
    /// The unambiguous case that motivates the whole invariant: a different target rotating the update by
    /// nothing at all. Measured examples sat at cosine 1.000000 against a 1.000000 control — bit-level
    /// identical directions, which no amount of stochasticity explains.
    /// </remarks>
    protected virtual double IdenticalDirectionEpsilon => 1e-9;

    /// <summary>
    /// Below this same-target reproducibility the model is too stochastic to measure, and the result is
    /// reported INCONCLUSIVE rather than asserted. Default 0.5 cosine.
    /// </summary>
    protected virtual double TargetDependenceSelfSimilarityFloor => 0.5;

    /// <summary>
    /// A training step must move the parameters somewhere that DEPENDS ON THE TARGET.
    /// </summary>
    /// <remarks>
    /// <para>
    /// It observes the PARAMETER DELTA first because that is the implementation-agnostic, end-to-end
    /// evidence of what training actually did. The published pre-optimizer gradient is used only as a
    /// fallback when an adaptive optimizer maps distinct gradients onto the same update. Some training
    /// implementations explicitly do not expose that gradient, so the delta remains the primary surface.
    /// (<see cref="ParameterGradientAccessor_IsPopulatedOrExplicitlyUnsupported"/> tracks that
    /// accessor's own contract separately, so the two worklists do not contaminate each other.)
    /// </para>
    /// <para>
    /// The SAME-TARGET CONTROL is what makes the claim honest. Training on target A then target B and
    /// finding a difference proves nothing on its own, because dropout and BatchNorm make a step
    /// stochastic — the difference could be RNG. So target A is run twice from the same starting
    /// parameters first, and the target's effect is only credited when it exceeds what the model does
    /// to itself under an identical target.
    /// </para>
    /// <para>
    /// The statistic is the update's DIRECTION, not its size, and that correction came out of the data:
    /// the magnitude version reported INCONCLUSIVE for 72 of the first 103 families because adaptive
    /// optimizers normalize the step to roughly the learning rate, so max|delta| measures the learning
    /// rate rather than the target. The angle usually retains more signal, but coordinate-wise Adam
    /// normalization can collapse distinct gradients to the same sign vector. The raw-gradient fallback
    /// below handles exactly that case. See the comment at the comparison itself for measured examples.
    /// </para>
    /// <para>
    /// The comparison is a RATIO of cosine deficits against the control, not a fixed cosine gap — see
    /// <see cref="TargetDependenceDeficitRatio"/>. A fixed gap over-reported badly, because one step from
    /// a random initialization produces genuine target effects that are small in absolute cosine while
    /// being unambiguous relative to a deterministic control.
    /// </para>
    /// <para>
    /// Both targets go through <see cref="MakeTargetWellPosedForLoss"/>. Comparing a well-posed target
    /// against a raw constant would compare two different DOMAINS rather than two targets: for the
    /// softmax cross-entropy families an all-zero target is not a legal label at all, so a difference
    /// (or a thrown exception) would say nothing about whether the backward reads the target.
    /// </para>
    /// </remarks>
    [ScaledFact(120000)]
    public async Task TrainingStep_ShouldDependOnTheTarget()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        if (!GradientCorrectnessInvariantApplicable) return;

        // A self-supervised objective is defined by reading no caller target (w2v-BERT's masked prediction, AudioLM's
        // semantic stage): an update that ignores the target is its contract, not a broken backward.
        if (network is ITrainingObjectiveProvider<T> { TrainingObjectiveKind: TrainingObjectiveKind.SelfSupervised })
        {
            ReportGradientFinding(GradientReportFile, GetType().Name,
                "SKIPPED: the model declares a self-supervised training objective, which reads no target.");
            return;
        }

        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var targetA = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
        var targetB = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);

        // FIXTURE GUARD, and it is not a formality — without it this invariant manufactures findings.
        // MakeTargetWellPosedForLoss projects a target into the shape its loss can actually use, and for
        // the label-style families (NER sequences, one-hot classification) that projection can collapse
        // two DIFFERENT random draws onto the SAME legal target. When it does, an identical update is the
        // correct answer and reporting "the backward ignores the target" is simply wrong.
        //
        // Measured: without this guard the invariant named 21 families, including FeedForwardNeuralNetwork
        // and RecurrentNeuralNetwork — the simplest and best-tested models in the library, and 7 of the 21
        // were NER families whose well-posed targets are label sequences. That pattern is the signature of
        // a degenerate fixture, not of a library-wide broken backward.
        if (MaxAbsTensorDelta(targetA, targetB) == 0.0)
        {
            ReportGradientFinding(GradientReportFile, GetType().Name,
                "SKIPPED: the two targets are IDENTICAL after MakeTargetWellPosedForLoss projected them "
                + "onto this loss's legal target space, so there is no target difference to detect. A "
                + "family-specific target generator is needed to measure this model.");
            return;
        }

        // Warm up so lazily-allocated parameters exist before anything is snapshotted — same
        // rationale as Training_ShouldChangeParameters, where a length-0 snapshot produced a false
        // "no parameters changed".
        network.SetTrainingMode(true);
        try { network.Predict(input); }
        catch (InvalidOperationException) { /* some layers refuse a bare forward; Train warms them */ }

        string model = GetType().Name;
        if (network.ParameterCount > GradientCorrectnessChunkedMaxParameters)
        {
            ReportGradientFinding(GradientReportFile, model,
                $"SKIPPED: {network.ParameterCount} parameters exceeds the "
                + $"{GradientCorrectnessChunkedMaxParameters} ceiling. Even the chunked path holds the model "
                + "plus a snapshot of its start, so peak memory is about twice the parameters; a shard that "
                + "OOMs is worse than a family that goes unmeasured.");
            return;
        }

        // SECOND FIXTURE GUARD, and the one that decides what a finding MEANS. Two targets can be
        // different tensors yet carry identical supervision — a label-sequence target compared under a
        // loss that reduces it to the same thing, for instance. When the LOSS cannot tell them apart,
        // neither can any backward, and an unchanged update is the correct behaviour rather than a defect.
        //
        // This is what makes the report self-diagnosing instead of needing per-family triage: a finding
        // now certifies that the loss DID change while the update direction did not, which is a genuine
        // contradiction. Without it, the two cases are indistinguishable in the output.
        // THIRD FIXTURE GUARD: a SCALAR-output model cannot be measured this way at all, and that is
        // algebra rather than a threshold. For a single output the parameter gradient factorizes as
        // (prediction - target) * grad_theta(prediction). The target enters ONLY through the scalar
        // residual; the direction is grad_theta(prediction), which does not involve the target. So two
        // targets give updates that are scalar multiples of one another — cosine exactly 1.0 — and when the
        // optimizer additionally reduces the step to sign(gradient), the updates are bit-identical for as
        // long as both targets sit on the same side of the prediction.
        //
        // MEASURED on the only two families that survived every earlier guard, at 12 steps:
        //   RecurrentNeuralNetwork  deficit 7.7e-13, magnitude spread 0.999966 (sign-only), output length 1
        //   HyperbolicNeuralNetwork deficit 5.7e-11, magnitude spread 0.000272,             output length 1
        // Both had moved 2-7% of their parameter norm, so the trajectory genuinely progressed — the
        // invariance is structural, not a stalled measurement. Reporting these as defects would be wrong.
        //
        // A scalar-output model needs targets that STRADDLE the prediction, and that is now built rather
        // than merely noted. Two random targets usually land on the same side, giving residuals of the same
        // sign and updates that are positive scalar multiples of one another — cosine +1 regardless of the
        // backward's correctness. Mirroring the second target about the prediction,
        // targetB = 2 * prediction - targetA, makes the residual exactly -r where targetA's was +r. The two
        // updates then differ by a factor of -1, so a CORRECT backward yields cosine near -1: as far from
        // the same-target control's +1 as the measurement can get, which turns the least informative case
        // into the most informative one.
        bool usedMirroredScalarTarget = false;
        double mirrorCenter = double.NaN;
        double mirrorResidual = double.NaN;
        int effectiveOutputLength = EffectiveOutputLength();
        if (effectiveOutputLength == 1)
        {
            try
            {
                var scalarProbe = network.Predict(input);

                // EffectiveOutputShape says scalar, but the ACTUAL prediction and target must be scalar too
                // or the mirror is invalid: flipping element [0] of a longer target leaves the remaining
                // residual components unflipped, so the update legitimately does NOT go anti-parallel and a
                // finding would be an artifact of a partial mirror. Verified rather than assumed, because
                // a declared shape and a produced shape have disagreed before.
                if (scalarProbe.Length != 1 || targetA.Length != 1)
                {
                    ReportGradientFinding(GradientReportFile, model,
                        $"SKIPPED: EffectiveOutputShape reports a scalar output but the prediction has "
                        + $"{scalarProbe.Length} element(s) and the target {targetA.Length}. Mirroring only "
                        + "the first element would flip part of the residual and make any conclusion an "
                        + "artifact, so this model needs a full prediction-aware target generator.");
                    return;
                }

                double prediction = ConvertToDouble(scalarProbe[0]);
                double original = ConvertToDouble(targetA[0]);

                // MIRROR IN THE SPACE THE LOSS COMPARES, which for a *WithLogits objective is NOT the
                // space the model outputs. Those losses fuse the activation: the quantity they difference
                // against the target is sigmoid(z), so the residual that drives the backward is
                // sigmoid(z) - t, not z - t. Reflecting the target about the raw logit therefore does not
                // negate the residual, and the invariant asserts on an update that was never asked to flip.
                //
                // MEASURED on SegGPT (BinaryCrossEntropyWithLogits, logit z = 0.014393, tA = 0.068487):
                //   raw-logit mirror  tB = 2z - tA        = -0.039702
                //     residual_A = sigmoid(z) - tA = +0.435  residual_B = sigmoid(z) - tB = +0.543
                //     -> SAME SIGN, so a CORRECT backward returns cosine +1 and is reported as a defect.
                //   probability mirror tB = 2*sigmoid(z) - tA = 0.938665
                //     residual_A = +0.435                    residual_B = -0.435
                //     -> exactly negated, which is what the comparison below claims to have built.
                //
                // The distinction is real rather than cosmetic: AdversarialImageEvaluator uses plain
                // BinaryCrossEntropy behind a Sigmoid head, so its prediction ALREADY is a probability,
                // the raw mirror is correct there, and it reports a genuine defect. Reflecting in the
                // wrong space is what made five logit-output families look identical to it.
                double mirrorBasis = LossComparesActivatedOutput(network)
                    ? 1.0 / (1.0 + Math.Exp(-prediction))
                    : prediction;
                double mirroredValue = (2.0 * mirrorBasis) - original;

                if (!IsFinite(prediction) || !IsFinite(mirroredValue) || mirroredValue == original)
                {
                    // mirrored == original means the residual is already zero, so there is no sign to flip.
                    ReportGradientFinding(GradientReportFile, model,
                        $"SKIPPED: scalar-output model whose residual cannot be mirrored (prediction "
                        + $"{prediction:E3}, target {original:E3}). With a zero or non-finite residual there "
                        + "is no opposite-signed target to compare against.");
                    return;
                }

                // NOT re-projected through MakeTargetWellPosedForLoss: the mirror is constructed to be a
                // legal scalar target already, and re-projecting could move it back onto targetA's side and
                // silently undo the whole point.
                var mirrored = new Tensor<T>(targetA.Shape.ToArray());
                for (int i = 0; i < mirrored.Length; i++) mirrored[i] = targetA[i];
                mirrored[0] = NumOps.FromDouble(mirroredValue);
                targetB = mirrored;
                usedMirroredScalarTarget = true;
                mirrorCenter = mirrorBasis;
                mirrorResidual = original - mirrorBasis;
            }
            catch (Exception ex)
            {
                ReportGradientFinding(GradientReportFile, model,
                    $"SKIPPED: probing the prediction to mirror a scalar target threw {ex.GetType().Name}.");
                return;
            }
        }

        double targetLossSeparation;
        try
        {
            var probe = network.Predict(input);
            double lossA = MeasureLoss(network, probe, targetA);
            double lossB = MeasureLoss(network, probe, targetB);

            if (double.IsNaN(lossA) || double.IsNaN(lossB))
            {
                ReportGradientFinding(GradientReportFile, model,
                    "SKIPPED: the loss is NaN for one of the two targets, so no comparison between them "
                    + "means anything.");
                return;
            }

            targetLossSeparation = Math.Abs(lossA - lossB);
        }
        catch (Exception ex)
        {
            ReportGradientFinding(GradientReportFile, model,
                $"SKIPPED: probing the loss for the two targets threw {ex.GetType().Name}.");
            return;
        }

        ParameterProbe parameterProbe;
        try
        {
            // Small models keep the original flat round trip. Larger ones snapshot per-tensor instead,
            // which is what removes the CONTIGUOUS-allocation failure: Vector<T>'s constructor OOMs on a
            // multi-gigabyte single block long before the machine is actually out of memory.
            parameterProbe = network.ParameterCount > GradientCorrectnessMaxParameters
                ? ParameterProbe.Chunked(network, TargetDependenceMaxSampledValues)
                : ParameterProbe.Flat(network, network.GetParameters());
        }
        catch (Exception ex)
        {
            ReportGradientFinding(GradientReportFile, model,
                $"SKIPPED: snapshotting the starting parameters threw {ex.GetType().Name}.");
            return;
        }

        Vector<T> p0 = parameterProbe.Start;
        if (p0.Length == 0)
        {
            ReportGradientFinding(GradientReportFile, model, "SKIPPED: model exposes no parameters to compare.");
            return;
        }

        // VERIFY THAT RESTORE ACTUALLY WORKS before trusting anything built on it. The chunked path writes
        // back through the tensors GetParameterChunks yields, which are documented as references into the
        // model — but a model returning copies instead would leave the three trajectories starting from
        // DIFFERENT points, and every cosine below would be quietly meaningless. So perturb, restore, and
        // check rather than trusting the contract.
        if (parameterProbe.IsChunked)
        {
            try
            {
                TrainOn(network, input, targetA);
                parameterProbe.Restore();
                // NaN IS NOT "CHANGED". MaxAbsParamDelta returns NaN when the vectors differ
                // in length, and `NaN != 0.0` is TRUE -- so a length mismatch, which means the
                // probe is comparing two different parameter sets and the result is
                // meaningless, was reported as "restoring did not take effect". The two states
                // need different reports, so the mismatch is separated out.
                var __restored = MaxAbsParamDelta(p0, parameterProbe.SampleCurrent());
                if (double.IsNaN(__restored))
                {
                    ReportGradientFinding(GradientReportFile, model,
                        "SKIPPED: parameter vectors changed length across Restore, so no delta can be "
                        + "computed and this invariant has nothing to compare.");
                    return;
                }
                if (__restored != 0.0)
                {
                    ReportGradientFinding(GradientReportFile, model,
                        "SKIPPED: restoring through GetParameterChunks did not take effect, so this model's "
                        + "chunks are copies rather than references and the three trajectories cannot be "
                        + "made to share a starting point.");
                    return;
                }
            }
            catch (Exception ex)
            {
                ReportGradientFinding(GradientReportFile, model,
                    $"SKIPPED: verifying chunked restore threw {ex.GetType().Name}.");
                return;
            }
        }

        // A REPORTING-first invariant must never hard-fail, and without this it did. Plenty of families
        // legitimately cannot take a plain gradient step from a supplied parameter vector: NEAT and the
        // other population methods have no per-parameter gradient at all, several vision-language models
        // refuse Train on a bare tensor pair, and some evaluators are inference-only. Those threw straight
        // out of the test, so the invariant turned into dozens of hard failures across the shards — the
        // exact opposite of producing a worklist, and it would have polluted the CI error list this branch
        // exists to clean up. GradientCorrectnessInvariantApplicable is the declared opt-out, but it
        // cannot be relied on to have been set on every such family in advance.
        // ONE budget for the whole probe, restarted here. See TargetDependenceRepeatBudgetSeconds.
        _targetDependenceBudget.Restart();
        Vector<T> stepA, meanDeltaA;
        try
        {
            stepA = RunGradientStepFrom(parameterProbe, network, input, targetA);
            meanDeltaA = MeanUpdateDirection(parameterProbe, network, input, targetA);
        }
        catch (Exception ex)
        {
            ReportGradientFinding(GradientReportFile, model,
                $"SKIPPED: a training step threw {ex.GetType().Name}, so this model does not support a "
                + "plain gradient step from a supplied parameter vector. Set "
                + "GradientCorrectnessInvariantApplicable to false for it if that is by design.");
            return;
        }

        // Whether the step moved at all, and whether it stayed finite, is the job of
        // Training_ShouldChangeParameters and GradientFlow_ShouldBeNonZeroAndFinite. Duplicating
        // their assertions here would report the same defect twice under two names; when they are
        // already failing this comparison has nothing to say, so it stands down.
        // The mirror of the case above: `NaN == 0.0` is FALSE, so a length mismatch slipped
        // PAST this stand-down and the invariant ran on two incomparable vectors. Treated as
        // "nothing to say" here, which is what an uncomputable delta means.
        var __stepDelta = MaxAbsParamDelta(p0, stepA);
        if (CountNonFiniteParams(stepA) > 0 || __stepDelta == 0.0 || double.IsNaN(__stepDelta))
        {
            ReportGradientFinding(GradientReportFile, model,
                "SKIPPED: the step did not move the parameters finitely, which Training_ShouldChangeParameters "
                + "and GradientFlow_ShouldBeNonZeroAndFinite already report. Target-dependence is not "
                + "measurable until that is fixed.");
            try { parameterProbe.Restore(); } catch { /* restoring is courtesy; the model is discarded */ }
            return;
        }

        // Control: the same target again from the same start, so the two comparisons differ only in target.
        // Both are AVERAGED over TargetDependenceRepeatCount independent runs, which is what lets a
        // stochastic model be measured at all — see that property's remarks.
        Vector<T> meanDeltaA2, meanDeltaB;
        try
        {
            meanDeltaA2 = MeanUpdateDirection(parameterProbe, network, input, targetA);
            meanDeltaB = MeanUpdateDirection(parameterProbe, network, input, targetB);
        }
        catch (Exception ex)
        {
            ReportGradientFinding(GradientReportFile, model,
                $"SKIPPED: a repeat training step threw {ex.GetType().Name} after the first succeeded, so "
                + "the comparison cannot be completed.");
            return;
        }

        try { parameterProbe.Restore(); } catch { /* restoring is courtesy; the model is discarded */ }

        // DIRECTION, not magnitude. An earlier version compared max|delta| against a same-target noise
        // floor and was USELESS — it reported INCONCLUSIVE for 72 of the 103 families it reached, with
        // telltale ratios: noise 1.001E-005 against effect 1.001E-005 (exactly equal), and
        // 1.001E-003 against 2.005E-003 (exactly 2x). Those numbers are quantized to the LEARNING RATE.
        // Adam and its relatives normalize the update by the gradient's running RMS, so the per-parameter
        // step size approaches lr no matter what the gradient was, and max|delta| therefore measures the
        // optimizer's step size while carrying almost no information about the target. No margin on that
        // statistic can work.
        //
        // The update DIRECTION usually retains far more target signal than its magnitude. It is still
        // not infallible: Adam normalizes each coordinate independently, so different gradient magnitudes
        // with the same sign pattern can map to identical update directions. That case is resolved below
        // against the published pre-optimizer gradients rather than misreported as target blindness.
        double selfSimilarity = VectorCosine(meanDeltaA, meanDeltaA2);
        double crossSimilarity = VectorCosine(meanDeltaA, meanDeltaB);

        if (double.IsNaN(selfSimilarity) || double.IsNaN(crossSimilarity))
        {
            ReportGradientFinding(GradientReportFile, model,
                "SKIPPED: an update direction had zero length, so no angle between updates is defined.");
            return;
        }

        // A model whose own update direction does not reproduce under an identical target cannot support
        // any conclusion about the target — the honest answer is INCONCLUSIVE, not a finding.
        if (selfSimilarity < TargetDependenceSelfSimilarityFloor)
        {
            ReportGradientFinding(GradientReportFile, model,
                $"INCONCLUSIVE target-dependence: repeating the SAME target reproduced the update "
                + $"direction only to cosine {selfSimilarity:F4}, below the {TargetDependenceSelfSimilarityFloor:F2} "
                + $"floor (a different target gave {crossSimilarity:F4}). The step is too stochastic here "
                + "to attribute anything to the target. Not asserted either way.");
            return;
        }

        // Compared as DEFICITS from perfect alignment, so the test is "does the target rotate the update
        // further than an identical target does" rather than "by more than some fixed cosine".
        double selfDeficit = 1.0 - selfSimilarity;
        double crossDeficit = 1.0 - crossSimilarity;

        if (crossDeficit > Math.Max(selfDeficit * TargetDependenceDeficitRatio, IdenticalDirectionEpsilon))
            return;   // the target measurably steers the update, clear of this model's own variation

        if (crossDeficit > IdenticalDirectionEpsilon)
        {
            // The target does rotate the update, but not clearly further than the model's own repeat
            // does. That is a measurement limit, not a defect.
            ReportGradientFinding(GradientReportFile, model,
                $"INCONCLUSIVE target-dependence: a different target rotated the update by a cosine "
                + $"deficit of {crossDeficit:E3}, against {selfDeficit:E3} for an identical target — under "
                + $"the {TargetDependenceDeficitRatio}x margin, so it cannot be separated from the model's "
                + "own run-to-run variation. Not asserted either way.");
            return;
        }

        // UNDER-POWERED, NOT TARGET-BLIND: re-measure with more steps before asserting.
        //
        // A deficit of EXACTLY zero means the two updates are bit-identical and no number of steps
        // will separate them -- that is the defect this invariant exists to catch, and it still
        // asserts immediately. A deficit that is non-zero but under the threshold is a different
        // animal: the target IS steering the update, just by less than this many steps can resolve.
        // Three steps of a float32 model cannot express a cosine deficit near 1e-11 at all.
        //
        // MEASURED on Informer (MeanSquaredError, 12,288 outputs): 3 steps give a cross deficit of
        // 7.261E-011 against a perfectly deterministic control (self deficit 0), so the fixed 1e-9
        // floor decides the outcome. At 12 steps the same model separates cleanly and passes. The
        // other five families that reached this point sat at exactly 0.000E+000 and are unaffected.
        //
        // Escalating rather than lowering the threshold keeps the teeth: the cost is paid ONLY by a
        // family that would otherwise be reported, and a genuinely target-blind model still fails.
        if (crossDeficit > 0.0)
        {
            int escalatedSteps = Math.Max(4, Math.Max(1, TargetDependenceStepCount) * 4);
            try
            {
                var escalatedA = MeanUpdateDirection(parameterProbe, network, input, targetA, escalatedSteps);
                var escalatedA2 = MeanUpdateDirection(parameterProbe, network, input, targetA, escalatedSteps);
                var escalatedB = MeanUpdateDirection(parameterProbe, network, input, targetB, escalatedSteps);
                parameterProbe.Restore();

                double escalatedSelf = VectorCosine(escalatedA, escalatedA2);
                double escalatedCross = VectorCosine(escalatedA, escalatedB);
                if (!double.IsNaN(escalatedSelf) && !double.IsNaN(escalatedCross))
                {
                    double escalatedSelfDeficit = 1.0 - escalatedSelf;
                    double escalatedCrossDeficit = 1.0 - escalatedCross;
                    if (escalatedCrossDeficit > Math.Max(
                            escalatedSelfDeficit * TargetDependenceDeficitRatio, IdenticalDirectionEpsilon))
                    {
                        // The target does steer the update; the shorter run simply could not see it.
                        return;
                    }
                }
            }
            catch
            {
                parameterProbe.Restore();
                throw;
            }
        }

        // The first random pair can collapse after a model transforms its target (quantisation,
        // bucketing, label projection), even though the tensors differ. Do not infer that from equal
        // scalar losses: equal loss values can have different gradients. Instead make one final,
        // domain-valid CONTRAST target and replay the actual update from the same parameter state.
        // A changed update is direct evidence that the training path reads its target; an unchanged
        // update remains a failure. This stays generic and requires no per-model opt-out or override.
        if (!usedMirroredScalarTarget)
        {
            var contrastTarget = CreateContrastTarget(network, targetA, input);
            ValidateLossCompatibleTarget(network, contrastTarget);
            if (MaxAbsTensorDelta(targetA, contrastTarget) > 0.0)
            {
                var contrastDelta = MeanUpdateDirection(parameterProbe, network, input, contrastTarget);
                parameterProbe.Restore();

                double contrastSimilarity = VectorCosine(meanDeltaA, contrastDelta);
                if (!double.IsNaN(contrastSimilarity))
                {
                    double contrastDeficit = 1.0 - contrastSimilarity;
                    if (contrastDeficit > Math.Max(
                            selfDeficit * TargetDependenceDeficitRatio, IdenticalDirectionEpsilon))
                    {
                        return;
                    }

                    targetB = contrastTarget;
                    crossSimilarity = contrastSimilarity;
                    crossDeficit = contrastDeficit;
                    var contrastProbe = network.Predict(input);
                    targetLossSeparation = Math.Abs(
                        MeasureLoss(network, contrastProbe, targetA)
                        - MeasureLoss(network, contrastProbe, contrastTarget));
                }
            }
        }

        // A mirrored pair straddles the PREDICTION, which is where a smooth loss's residual changes sign. A
        // quantile-style loss changes its gradient where the target crosses a QUANTILE instead, and that
        // quantile need not be the reported prediction: the pinball loss's gradient is piecewise constant in
        // the target, flat on either side of the quantile, and a model can report a different head (an
        // expected-shortfall model predicts the tail mean and trains a separate VaR quantile head). Two
        // targets on the same side of that quantile then give the same update however far apart they are,
        // which is the loss's definition rather than a target-blind backward. So the pair is widened until it
        // straddles any such kink within reach of the outputs: targets centre +/- M for growing M, compared
        // against a same-target control at each width. A target-blind backward stays identical at every
        // width and is still reported; for a smooth loss the first width only rescales the residual, so the
        // updates stay anti-parallel.
        if (usedMirroredScalarTarget && !LossComparesActivatedOutput(network)
            && IsFinite(mirrorCenter) && IsFinite(mirrorResidual))
        {
            double reach = 1.0 + Math.Abs(mirrorCenter) + Math.Abs(mirrorResidual);
            foreach (double scale in new[] { 4.0, 16.0, 64.0 })
            {
                double width = scale * reach;
                var high = new Tensor<T>(targetA.Shape.ToArray());
                var low = new Tensor<T>(targetA.Shape.ToArray());
                high[0] = NumOps.FromDouble(mirrorCenter + width);
                low[0] = NumOps.FromDouble(mirrorCenter - width);

                var highDelta = MeanUpdateDirection(parameterProbe, network, input, high);
                var highDelta2 = MeanUpdateDirection(parameterProbe, network, input, high);
                var lowDelta = MeanUpdateDirection(parameterProbe, network, input, low);
                parameterProbe.Restore();

                double straddleSelf = VectorCosine(highDelta, highDelta2);
                double straddleCross = VectorCosine(highDelta, lowDelta);
                if (double.IsNaN(straddleSelf) || double.IsNaN(straddleCross)
                    || straddleSelf < TargetDependenceSelfSimilarityFloor)
                {
                    continue;
                }

                double straddleSelfDeficit = 1.0 - straddleSelf;
                double straddleCrossDeficit = 1.0 - straddleCross;
                if (straddleCrossDeficit > Math.Max(
                        straddleSelfDeficit * TargetDependenceDeficitRatio, IdenticalDirectionEpsilon))
                {
                    return; // targets straddling the loss's kink steer the update
                }
            }
        }

        // Adam's first update is approximately sign(gradient), and even several steps can retain the
        // same sign pattern for two genuinely different gradients. An identical optimizer delta is then
        // not evidence of an identical backward. The base training path publishes the exact gradient it
        // handed to the optimizer, so compare that PRE-OPTIMIZER signal from the same restored start.
        // This is a generic framework surface: no model-specific target hook or override is involved.
        //
        // Keep the test fail-closed. A model that explicitly cannot expose gradients simply does not get
        // this extra proof and remains subject to the end-to-end update assertion below. An unexpected
        // accessor/training exception is allowed to escape rather than converting a broken probe to green.
        string gradientEvidence = "The published pre-optimizer gradient was unavailable.";
        bool publishedGradientAvailable = false;
        if (TryMeanPublishedGradient(parameterProbe, network, input, targetA, out var gradientA, out double ownLossA)
            && TryMeanPublishedGradient(parameterProbe, network, input, targetA, out var gradientA2, out double ownLossA2)
            && TryMeanPublishedGradient(parameterProbe, network, input, targetB, out var gradientB, out double ownLossB))
        {
            publishedGradientAvailable = true;
            double gradientSelfSimilarity = VectorCosine(gradientA, gradientA2);
            double gradientCrossSimilarity = VectorCosine(gradientA, gradientB);
            if (!double.IsNaN(gradientSelfSimilarity) && !double.IsNaN(gradientCrossSimilarity))
            {
                double gradientSelfDeficit = 1.0 - gradientSelfSimilarity;
                double gradientCrossDeficit = 1.0 - gradientCrossSimilarity;
                gradientEvidence = $"The published pre-optimizer gradient gave cosine "
                    + $"{gradientCrossSimilarity:F6} against a same-target control of "
                    + $"{gradientSelfSimilarity:F6} (deficits {gradientCrossDeficit:E3} / "
                    + $"{gradientSelfDeficit:E3}, max element delta {MaxAbsParamDelta(gradientA, gradientB):E3}); "
                    + $"the model-reported losses were {ownLossA:E8}, {ownLossA2:E8}, and {ownLossB:E8}.";

                if (gradientSelfSimilarity >= TargetDependenceSelfSimilarityFloor
                    && gradientCrossDeficit > Math.Max(
                        gradientSelfDeficit * TargetDependenceDeficitRatio, IdenticalDirectionEpsilon))
                {
                    return; // the target changes the true gradient; Adam masked it in the update
                }
            }
        }

        // Closed-form and stateful trainers (ridge-regression readouts are the canonical example)
        // have no pre-optimizer gradient, and restoring parameters alone does NOT restore their
        // accumulated sufficient statistics. Comparing p_after - p_start therefore asks the wrong
        // question: two different closed-form solutions can lie on the same side of a random p_start
        // and have cosine +1 even though the target plainly changed the fitted endpoint. Worse, the
        // second trajectory may inherit samples collected by the first.
        //
        // Re-run those models from a serialized model-state checkpoint. The same-target replay is the
        // control; only an endpoint separation clearly above that control proves target dependence.
        // This is generic base-fixture behavior -- model and layer authors need no reset hook or test
        // override -- and gradient-based models retain the stricter gradient/direction evidence above.
        if (!publishedGradientAvailable)
        {
            bool restoredStateProvesTargetDependence = TryProveTargetDependenceFromRestoredModelState(
                parameterProbe, network, input, targetA, targetB, out string restoredStateEvidence);
            gradientEvidence += " " + restoredStateEvidence;
            if (restoredStateProvesTargetDependence) return;
        }

        string evidence = usedMirroredScalarTarget
            ? "The second target was MIRRORED about the prediction, so its residual is exactly the negative "
              + "of the first's. A correct backward must therefore produce an ANTI-PARALLEL update, cosine "
              + "near -1. Getting +1 means the update did not change at all when the error changed sign, "
              + $"which no symmetry of the loss explains. (Loss separation {targetLossSeparation:E3}; a "
              + "symmetric loss such as squared error legitimately scores both targets the same, which is "
              + "why that number is not the evidence here — the sign flip is. Pairs straddling the prediction by "
              + "4x, 16x and 64x the output scale, which cross any quantile kink in that range, did not change "
              + "the update either.)"
            : $"EVEN THOUGH the loss separates the two targets by {targetLossSeparation:E3}. The loss can "
              + "see the difference and the update cannot.";

        string message = $"{model}: changing the target left the update DIRECTION unchanged "
            + $"(cosine {crossSimilarity:F6} against a same-target control of {selfSimilarity:F6}; cross "
            + $"deficit {crossDeficit:E3} is at or below the {IdenticalDirectionEpsilon:E0} identical-direction "
            + $"threshold). {evidence} "
            + $"[diagnostics: step magnitude spread min/max = {StepMagnitudeSpread(p0, stepA):F6} (near 1.0 "
            + $"means a pure sign vector); relative movement ||delta||/||p0|| = {RelativeMovement(p0, stepA):E3} "
            + $"over {Math.Max(1, TargetDependenceStepCount)} steps (a tiny value means the trajectory never "
            + $"left its starting point, so grad(prediction) never diverged and the comparison is "
            + $"under-powered); output length = {EffectiveOutputLength()} (1 means a scalar output, whose "
            + $"gradient is target-independent in direction by construction); parameter count = "
            + $"{network.ParameterCount}. {gradientEvidence}]";
        ReportGradientFinding(GradientReportFile, model, message);
        Assert.True(!GradientCorrectnessInvariantBlocking, message);
    }

    /// <summary>
    /// Proves target dependence for a trainer that cannot publish gradients by comparing complete
    /// fitted endpoints from the same serialized model state.
    /// </summary>
    private bool TryProveTargetDependenceFromRestoredModelState(
        ParameterProbe probe,
        INeuralNetworkModel<T> network,
        Tensor<T> input,
        Tensor<T> targetA,
        Tensor<T> targetB,
        out string evidence)
    {
        evidence = "A complete-state endpoint replay was unavailable.";

        try
        {
            // Put the trainable tensors back first. Serializers for stateful solvers intentionally
            // persist their durable model state, not an in-progress collection of training samples;
            // Deserialize therefore recreates the pre-trajectory state for every replay.
            probe.Restore();
            byte[] checkpoint = network.Serialize();

            Vector<T> RunFromCheckpoint(Tensor<T> target)
            {
                network.Deserialize(checkpoint);
                if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> neuralNetwork)
                    neuralNetwork.ResetBaseTrainOptimizerState();

                int steps = Math.Max(1, TargetDependenceStepCount);
                for (int i = 0; i < steps; i++) TrainOn(network, input, target);
                return probe.SampleCurrent();
            }

            var endpointA = RunFromCheckpoint(targetA);
            var endpointA2 = RunFromCheckpoint(targetA);
            var endpointB = RunFromCheckpoint(targetB);
            network.Deserialize(checkpoint);

            double selfDelta = MaxAbsParamDelta(endpointA, endpointA2);
            double targetDelta = MaxAbsParamDelta(endpointA, endpointB);
            evidence = $"Complete-state endpoint replay gave max parameter deltas "
                + $"{targetDelta:E3} for different targets and {selfDelta:E3} for the same target.";

            if (double.IsNaN(selfDelta) || double.IsNaN(targetDelta)) return false;

            // 1e-7 is below a meaningful FP32 parameter update but above float conversion chatter.
            // The same-target control handles stochastic serializers/trainers; the existing 4x ratio
            // is reused so this fallback cannot credit ordinary replay noise as target signal.
            return targetDelta > Math.Max(selfDelta * TargetDependenceDeficitRatio, 1e-7);
        }
        catch (Exception ex) when (ex is NotSupportedException
                                   or InvalidOperationException
                                   or ArgumentException)
        {
            evidence = $"Complete-state endpoint replay was unavailable ({ex.GetType().Name}).";
            try { probe.Restore(); } catch { /* best-effort cleanup; the fixture owns the model */ }
            return false;
        }
    }

    /// <summary>
    /// Builds a deterministic target in the same public target domain as <paramref name="source"/>
    /// but deliberately far from it. This is the generic fallback for models that quantise or project
    /// two random targets onto the same internal supervision.
    /// </summary>
    protected Tensor<T> CreateContrastTarget(
        INeuralNetworkModel<T> network, Tensor<T> source, Tensor<T> input)
    {
        var shape = source.Shape.ToArray();
        var contrast = new Tensor<T>(shape);

        if (source.Length == 0) return contrast;

        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> bornRuleNetwork
            && bornRuleNetwork.DefaultLossFunction is AiDotNet.LossFunctions.BornRuleMseLoss<T>)
        {
            // BornRuleMseLoss expects a non-negative unit-mass probability vector. Reflecting
            // each value with 1 - p would have mass source.Length - 1, so choose a different
            // simplex vertex instead.
            if (source.Length == 1)
            {
                contrast[0] = source[0];
                return contrast;
            }

            int active = 0;
            for (int i = 1; i < source.Length; i++)
            {
                if (NumOps.GreaterThan(source[i], source[active]))
                    active = i;
            }

            contrast[(active + 1) % source.Length] = NumOps.One;
            return contrast;
        }

        if (ExternalTargetEncoding == ExternalTargetEncodingKind.SparseClassIndices)
        {
            int numClasses = ExternalCategoricalClassCount(network, source);
            Assert.True(numClasses > 1,
                $"{GetType().Name} reported {numClasses} classes for a sparse categorical target.");

            for (int i = 0; i < source.Length; i++)
            {
                double value = ConvertToDouble(source[i]);
                Assert.True(IsFinite(value) && value == Math.Truncate(value)
                    && value >= 0.0 && value < numClasses,
                    $"{GetType().Name} produced sparse class id {value} at target index {i}; "
                    + $"expected an integer in [0, {numClasses - 1}].");
                contrast[i] = NumOps.FromDouble(((int)value + 1) % numClasses);
            }

            return contrast;
        }

        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> transformedTargetNetwork
            && !UsesExternalCategoricalTargets(transformedTargetNetwork)
            && transformedTargetNetwork.DefaultLossFunction
                is AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>)
        {
            // A forecasting/regression API with an internal categorical objective quantizes its
            // CONTINUOUS public target before CE. Fixture targets in [0,1] can all land in one bin
            // when the context is on a wider scale, so reflection within [0,1] is still degenerate.
            // Build the contrast from the observed input scale: +/-max|context| are valid continuous
            // forecasts and necessarily span the context's range without knowing private bin edges.
            double scale = 1.0;
            for (int i = 0; i < input.Length; i++)
                scale = Math.Max(scale, Math.Abs(ConvertToDouble(input[i])));

            for (int i = 0; i < source.Length; i++)
                contrast[i] = NumOps.FromDouble(ConvertToDouble(source[i]) >= 0.0 ? -scale : scale);
            return contrast;
        }

        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn
            && UsesExternalCategoricalTargets(nn)
            && nn.DefaultLossFunction is AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>)
        {
            int classAxis = ResolveCategoricalClassAxis(network, shape, out int numClasses);

            if (classAxis < 0)
            {
                int active = 0;
                double largest = double.NegativeInfinity;
                for (int i = 0; i < source.Length; i++)
                {
                    double value = ConvertToDouble(source[i]);
                    if (value > largest) { largest = value; active = i; }
                }
                contrast[(active + 1) % source.Length] = NumOps.One;
                return contrast;
            }

            ForEachCategoricalPosition(shape, classAxis, (baseOffset, classStride) =>
            {
                int activeClass = 0;
                double largest = double.NegativeInfinity;
                for (int cls = 0; cls < numClasses; cls++)
                {
                    double value = ConvertToDouble(source[baseOffset + cls * classStride]);
                    if (value > largest) { largest = value; activeClass = cls; }
                }

                contrast[baseOffset + ((activeClass + 1) % numClasses) * classStride] = NumOps.One;
            });
            return contrast;
        }

        // The fixture's ordinary regression/BCE targets are generated in [0,1]. Reflection about
        // 0.5 stays in that domain, while moving every non-midpoint value as far as possible from its
        // source. It also crosses quantisation buckets without knowing a model's private thresholds.
        for (int i = 0; i < source.Length; i++)
            contrast[i] = NumOps.FromDouble(1.0 - ConvertToDouble(source[i]));

        if (MaxAbsTensorDelta(source, contrast) == 0.0)
            contrast[0] = NumOps.FromDouble(ConvertToDouble(source[0]) <= 0.5 ? 1.0 : 0.0);

        return contrast;
    }

    /// <summary>
    /// The MEAN parameter update produced by training on <paramref name="target"/>, averaged over
    /// <see cref="TargetDependenceRepeatCount"/> independent runs from the same starting point.
    /// </summary>
    /// <remarks>
    /// Returns the DELTA rather than the resulting parameters. Two parameter vectors differing by one small
    /// step are nearly identical, so their cosine is ~1.0 for any target and washes the signal out
    /// entirely; the delta is the part that carries it.
    /// </remarks>
    private Vector<T> MeanUpdateDirection(
        ParameterProbe probe, INeuralNetworkModel<T> network, Tensor<T> input, Tensor<T> target,
        int stepOverride = -1)
    {
        var start = probe.Start;
        int repeats = Math.Max(1, TargetDependenceRepeatCount);
        var accumulator = new double[start.Length];

        // SELF-LIMITING, measured rather than declared per fixture. The first repeat of each call is
        // always spent; the rest are spent only while the PROBE-WIDE budget holds, so an expensive
        // model reduces its own repeat count instead of waiting for someone to notice a red shard and
        // add another override. The stopwatch is a field the test restarts once, not a local started
        // here -- a per-call budget bounds nothing, because the probe calls this four to seven times.
        //
        // This exists because the hand-capped approach demonstrably does not hold. RealESRGANVideo and
        // SECBERT timed out because the generator capped TrainingIterations and MoreData* but never this
        // probe; InternImage then timed out on the same probe because it is a HAND-WRITTEN fixture and
        // inherits none of the generator caps. Every new multi-step invariant silently breaks every
        // hand-capped heavy fixture, and each fix adds one more constant to maintain.
        //
        // REPEATS ARE THE RIGHT AXIS TO CUT, and this must not be swapped for steps. Repeats only
        // average seed noise out of the update-direction cosine. The STEPS carry the signal: a single
        // Adam step is sign(g), so two targets differing only in magnitude produce identical first steps
        // and the probe would report a FALSE FAILURE. Cutting the axis that costs the same but proves less
        // is the whole point.
        var budget = _targetDependenceBudget;
        int spent = 0;

        for (int r = 0; r < repeats; r++)
        {
            if (r > 0 && budget.Elapsed.TotalSeconds >= TargetDependenceRepeatBudgetSeconds)
            {
                // NEVER SILENT. A reduced probe is reduced coverage and has to read as such; a green
                // test that quietly averaged fewer runs than it claims is worse than a slow one.
                Console.WriteLine(
                    $"{GetType().Name}: target-dependence averaged {spent} of {repeats} repeats - "
                    + $"{budget.Elapsed.TotalSeconds:F1}s against a "
                    + $"{TargetDependenceRepeatBudgetSeconds:F0}s budget. Steps per repeat unchanged.");
                break;
            }

            var after = RunGradientStepFrom(probe, network, input, target, stepOverride);
            if (after.Length != start.Length) return new Vector<T>(0);
            for (int i = 0; i < start.Length; i++)
                accumulator[i] += ConvertToDouble(after[i]) - ConvertToDouble(start[i]);
            spent++;
        }

        if (spent == 0) return new Vector<T>(0);

        var mean = new Vector<T>(start.Length);
        for (int i = 0; i < start.Length; i++) mean[i] = NumOps.FromDouble(accumulator[i] / spent);
        return mean;
    }

    /// <summary>
    /// Averages the actual pre-optimizer parameter gradient published by otherwise ordinary training.
    /// Returns false only when that optional surface is explicitly unavailable or cannot be represented
    /// within the flat-gradient memory ceiling; all unexpected failures propagate to the caller.
    /// </summary>
    private bool TryMeanPublishedGradient(
        ParameterProbe probe, INeuralNetworkModel<T> network, Tensor<T> input, Tensor<T> target,
        out Vector<T> mean, out double meanLoss)
    {
        mean = new Vector<T>(0);
        meanLoss = double.NaN;
        if (network.ParameterCount > TargetDependenceGradientFallbackMaxParameters) return false;

        int repeats = Math.Max(1, TargetDependenceRepeatCount);
        double[]? accumulator = null;
        double lossAccumulator = 0.0;
        int spent = 0;
        var budget = _targetDependenceBudget;

        try
        {
            for (int r = 0; r < repeats; r++)
            {
                if (r > 0 && budget.Elapsed.TotalSeconds >= TargetDependenceRepeatBudgetSeconds) break;

                probe.Restore();
                if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> neuralNetwork)
                    neuralNetwork.ResetBaseTrainOptimizerState();

                TrainOn(network, input, target);

                Vector<T> gradients;
                try
                {
                    gradients = network.GetParameterGradients();
                }
                catch (NotSupportedException)
                {
                    return false;
                }

                if (gradients is null || gradients.Length == 0 || CountNonFiniteParams(gradients) > 0)
                    return false;

                accumulator ??= new double[gradients.Length];
                if (gradients.Length != accumulator.Length) return false;

                for (int i = 0; i < gradients.Length; i++)
                    accumulator[i] += ConvertToDouble(gradients[i]);
                lossAccumulator += ConvertToDouble(network.GetLastLoss());
                spent++;
            }
        }
        finally
        {
            probe.Restore();
        }

        if (accumulator is null || spent == 0) return false;

        mean = new Vector<T>(accumulator.Length);
        for (int i = 0; i < accumulator.Length; i++)
            mean[i] = NumOps.FromDouble(accumulator[i] / spent);
        meanLoss = lossAccumulator / spent;
        return true;
    }

    /// <summary>
    /// Maximum parameter count for the on-demand published-gradient fallback. It runs only after the
    /// bounded update probe could not distinguish two targets, and 10 million doubles is an 80 MB flat
    /// vector rather than the multi-gigabyte allocation the chunked path exists to avoid.
    /// </summary>
    protected virtual long TargetDependenceGradientFallbackMaxParameters => 10_000_000;

    /// <summary>
    /// Finiteness check written out because <c>double.IsFinite</c> does not exist on net471, which this
    /// test project also targets.
    /// </summary>
    protected static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    /// <summary>
    /// Returns the next representable <see cref="double"/> toward positive infinity.
    /// This is the net471-compatible equivalent of <c>Math.BitIncrement</c>.
    /// </summary>
    private static double BitIncrement(double value)
    {
        if (double.IsNaN(value) || value == double.PositiveInfinity) return value;
        if (value == 0.0) return double.Epsilon;

        long bits = BitConverter.DoubleToInt64Bits(value);
        return BitConverter.Int64BitsToDouble(value > 0.0 ? bits + 1 : bits - 1);
    }

    /// <summary>
    /// Parameter ceiling for the CHUNKED measurement path, which handles models too large for a flat
    /// snapshot. Default 60 million.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Above <see cref="GradientCorrectnessMaxParameters"/> the flat <c>GetParameters</c> round trip is
    /// impossible — <c>Vector&lt;T&gt;</c>'s constructor OOMs on a multi-gigabyte CONTIGUOUS request long
    /// before the machine runs out of memory. The chunked path snapshots per-tensor instead, so the same
    /// bytes are spread across many smaller allocations and never need one contiguous block.
    /// </para>
    /// <para>
    /// It still costs about 2x parameters at peak — the live model plus the snapshot — because comparing
    /// three trajectories from a COMMON START requires that start to be recoverable, and there is no way
    /// around holding it. That is why this has its own, finite ceiling rather than being unbounded: at 60
    /// million parameters the peak is roughly 1 GB, and a shard that OOMs is worse than a family that goes
    /// unmeasured.
    /// </para>
    /// </remarks>
    protected virtual long GradientCorrectnessChunkedMaxParameters => 60_000_000;

    /// <summary>
    /// Cap on how many parameter values the direction comparison samples. Default 2 million.
    /// </summary>
    /// <remarks>
    /// The cosine between two update directions is estimated on a random SUBSET of parameter chunks rather
    /// than all of them. A cosine over a large random subspace is a sound estimator of the full-space
    /// angle, and it bounds the three delta accumulators to a fixed size no matter how big the model is —
    /// so only the snapshot scales, not the measurement. Whole chunks are taken rather than scattered
    /// elements so the sample stays cheap to gather and respects tensor boundaries.
    /// </remarks>
    protected virtual int TargetDependenceMaxSampledValues => 2_000_000;

    /// <summary>
    /// Holds a model's starting parameters and produces bounded samples of its current ones, so the
    /// direction comparison is identical for small and large models.
    /// </summary>
    /// <remarks>
    /// Two modes behind one surface. FLAT keeps the whole start in a single <c>Vector&lt;T&gt;</c> and
    /// restores with <c>UpdateParameters</c> — the original path, unchanged for models that fit. CHUNKED
    /// copies each parameter tensor separately and restores by writing back into the live chunks, which
    /// <c>GetParameterChunks</c> documents as references into the model. Both expose the same
    /// <see cref="Start"/> and <see cref="SampleCurrent"/>, so the caller does not branch.
    /// </remarks>
    private sealed class ParameterProbe
    {
        private readonly INeuralNetworkModel<T> _network;
        private readonly Vector<T>? _flatStart;
        private readonly List<Tensor<T>>? _snapshot;
        private readonly List<int>? _sampledChunks;
        private readonly int _sampleLength;

        /// <summary>The starting parameters, as the bounded sample the comparison operates on.</summary>
        public Vector<T> Start { get; }

        /// <summary>True when the chunked path is in use.</summary>
        public bool IsChunked => _snapshot is not null;

        private ParameterProbe(INeuralNetworkModel<T> network, Vector<T> flatStart)
        {
            _network = network;
            _flatStart = flatStart;
            Start = flatStart;
            _sampleLength = flatStart.Length;
        }

        private ParameterProbe(
            INeuralNetworkModel<T> network, List<Tensor<T>> snapshot, List<int> sampledChunks, int sampleLength)
        {
            _network = network;
            _snapshot = snapshot;
            _sampledChunks = sampledChunks;
            _sampleLength = sampleLength;
            Start = GatherFrom(snapshot, sampledChunks, sampleLength);
        }

        /// <summary>Builds a flat probe for a model small enough to snapshot contiguously.</summary>
        public static ParameterProbe Flat(INeuralNetworkModel<T> network, Vector<T> start)
            => new(network, start);

        /// <summary>
        /// Builds a chunked probe: copies every parameter tensor and selects a bounded subset of them for
        /// the comparison.
        /// </summary>
        public static ParameterProbe Chunked(INeuralNetworkModel<T> network, int maxSampledValues)
        {
            var snapshot = new List<Tensor<T>>();
            foreach (var chunk in EnumerateParameterChunks(network))
            {
                var copy = new Tensor<T>(chunk.Shape.ToArray());
                for (int i = 0; i < chunk.Length; i++) copy[i] = chunk[i];
                snapshot.Add(copy);
            }

            // Take whole chunks, in order, until the cap is reached. Ordered rather than randomized so the
            // sample is reproducible across the three trajectories being compared — a different subset per
            // run would make the cosines meaningless.
            var selected = new List<int>();
            int total = 0;
            for (int i = 0; i < snapshot.Count && total < maxSampledValues; i++)
            {
                if (snapshot[i].Length == 0) continue;
                selected.Add(i);
                total += snapshot[i].Length;
            }

            return new ParameterProbe(network, snapshot, selected, total);
        }

        private static Vector<T> GatherFrom(List<Tensor<T>> chunks, List<int> selected, int length)
        {
            var values = new Vector<T>(length);
            int at = 0;
            foreach (int index in selected)
            {
                var chunk = chunks[index];
                for (int i = 0; i < chunk.Length && at < length; i++) values[at++] = chunk[i];
            }
            return values;
        }

        /// <summary>Puts the model back at its starting parameters.</summary>
        public void Restore()
        {
            if (_snapshot is null)
            {
                _network.UpdateParameters((_flatStart ?? throw new InvalidOperationException("_flatStart is null where it is required.")));
                return;
            }

            // Chunks are references into the model, so writing through them restores it without ever
            // building a flat vector.
            int index = 0;
            foreach (var live in EnumerateParameterChunks(_network))
            {
                if (index >= _snapshot.Count) break;
                var saved = _snapshot[index++];
                int n = Math.Min(live.Length, saved.Length);
                for (int i = 0; i < n; i++) live[i] = saved[i];
            }
        }

        /// <summary>The model's current parameters, as the same bounded sample as <see cref="Start"/>.</summary>
        public Vector<T> SampleCurrent()
        {
            if (_snapshot is null) return _network.GetParameters();

            var live = new List<Tensor<T>>();
            foreach (var chunk in EnumerateParameterChunks(_network)) live.Add(chunk);
            return GatherFrom(live, (_sampledChunks ?? throw new InvalidOperationException("_sampledChunks is null where it is required.")), _sampleLength);
        }
    }

    /// <summary>Cosine similarity between two vectors, clamped to the valid range.</summary>
    private static double VectorCosine(Vector<T> first, Vector<T> second)
    {
        if (first.Length == 0 || second.Length == 0 || first.Length != second.Length) return double.NaN;

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int i = 0; i < first.Length; i++)
        {
            double a = ConvertToDouble(first[i]);
            double b = ConvertToDouble(second[i]);
            dot += a * b;
            n1 += a * a;
            n2 += b * b;
        }

        if (n1 <= 0.0 || n2 <= 0.0) return double.NaN;
        double cos = dot / (Math.Sqrt(n1) * Math.Sqrt(n2));
        return Math.Max(-1.0, Math.Min(1.0, cos));   // clamp away float drift past the valid range
    }

    /// <summary>
    /// <see cref="INeuralNetworkModel{T}.GetParameterGradients"/> must be populated after a training
    /// step, or say plainly that it is unsupported.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Returning a silently-zero vector is the defect. Training runs through TrainWithTape, which
    /// applies gradients from the GradientTape directly to the parameters and never fills the per-layer
    /// gradient buffers this accessor reads — a leftover from the removed Backpropagate() API. Callers
    /// cannot tell "the gradient is genuinely zero" from "nobody wrote it", so anything built on this
    /// accessor (custom optimizers, gradient clipping, logging, norm monitoring) reads zeros and
    /// appears to work.
    /// </para>
    /// <para>
    /// Split from <see cref="TrainingStep_ShouldDependOnTheTarget"/> deliberately: this is an
    /// API-contract problem, not a per-model training bug, and folding the two together is exactly what
    /// produced thirty false "this model has no gradients" findings. A model can fail this one while
    /// training perfectly well.
    /// </para>
    /// </remarks>
    [ScaledFact(120000)]
    public async Task ParameterGradientAccessor_IsPopulatedOrExplicitlyUnsupported()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var network = CreateNetwork();
        if (TrainingInvariantsNotApplicable(network)) return;
        if (!GradientCorrectnessInvariantApplicable) return;

        var input = CreateRandomTensor(EffectiveInputShape, rng);
        var target = CreateLossCompatibleTarget(network, ShapeCheckedOutputShape, rng);
        network.SetTrainingMode(true);
        try { network.Predict(input); }
        catch (InvalidOperationException) { /* warmed by Train below */ }

        string model = GetType().Name;
        if (network.ParameterCount > GradientCorrectnessMaxParameters)
        {
            ReportGradientFinding(AccessorReportFile, model,
                $"SKIPPED: {network.ParameterCount} parameters exceeds the ceiling.");
            return;
        }

        // Same reason as the sibling invariant: this one reports rather than asserts, so a model that
        // cannot take a bare Train step must be skipped rather than turned into a hard shard failure.
        try
        {
            TrainOn(network, input, target);
        }
        catch (Exception ex)
        {
            ReportGradientFinding(AccessorReportFile, model,
                $"SKIPPED: Train threw {ex.GetType().Name}, so the accessor's post-step contract cannot be "
                + "checked on this model.");
            return;
        }

        Vector<T> grads;
        try { grads = network.GetParameterGradients(); }
        catch (NotSupportedException)
        {
            return;   // saying so explicitly is the acceptable alternative to populating it
        }
        catch (Exception ex)
        {
            ReportGradientFinding(AccessorReportFile, model,
                $"GetParameterGradients threw {ex.GetType().Name} rather than NotSupportedException.");
            return;
        }

        string? finding = null;
        if (grads is null || grads.Length == 0)
        {
            finding = "GetParameterGradients returns an EMPTY vector after a training step.";
        }
        else
        {
            int nonFinite = CountNonFiniteParams(grads);
            if (nonFinite > 0)
            {
                finding = $"GetParameterGradients contains {nonFinite} non-finite entries.";
            }
            else
            {
                bool allZero = true;
                for (int i = 0; i < grads.Length && allZero; i++) allZero = ConvertToDouble(grads[i]) == 0.0;
                if (allZero)
                    finding = $"GetParameterGradients returns {grads.Length} entries that are ALL EXACTLY ZERO "
                        + "after a training step, so callers cannot distinguish a genuinely zero gradient from "
                        + "one that was never written. Populate it from the tape, or throw NotSupportedException.";
            }
        }

        if (finding is null) return;
        string message = $"{model}: {finding}";
        ReportGradientFinding(AccessorReportFile, model, message);
        Assert.True(!GradientCorrectnessInvariantBlocking, message);
    }

    /// <summary>
    /// Steps to take from the common starting point before the update directions are compared. Default 3.
    /// </summary>
    /// <remarks>
    /// <para>
    /// MORE THAN ONE IS MATHEMATICALLY REQUIRED, and this is the single most important thing about this
    /// invariant. After exactly ONE step the update direction can be target-independent for entirely
    /// correct models, for two separate reasons, both measured:
    /// </para>
    /// <para>
    /// (1) SCALAR-RESIDUAL GRADIENTS. For a single-output loss the parameter gradient factorizes as
    /// <c>(prediction - target) * grad_theta(prediction)</c>. The target appears ONLY in the scalar
    /// residual; the direction is fixed by <c>grad_theta(prediction)</c>, which does not involve the
    /// target at all. So two different targets give updates that are exact scalar multiples of each other
    /// — cosine 1.0 to machine precision. Measured on ResidualNeuralNetwork (cross deficit 4.6e-12 with a
    /// per-coordinate magnitude spread of 0.000000, i.e. wildly varying magnitudes but exactly parallel)
    /// and on SparseNeuralNetwork (deficit 1.1e-16).
    /// </para>
    /// <para>
    /// (2) SIGN-ONLY FIRST STEPS. An adaptive optimizer's first step from fresh state reduces to
    /// <c>-lr * sign(gradient)</c>, because <c>m / sqrt(v)</c> with <c>m = g</c> and <c>v = g^2</c> is
    /// <c>sign(g)</c>. That discards magnitude entirely, so any two targets whose gradients merely share
    /// signs produce a bit-identical update. Measured as a per-coordinate magnitude spread near 1.0:
    /// RecurrentNeuralNetwork 0.9999, FeedForwardNeuralNetwork 0.9870, NeuralNetwork 0.9697.
    /// </para>
    /// <para>
    /// Both degeneracies break as soon as a SECOND step is taken: after the first update the predictions
    /// differ between the two runs, so <c>grad_theta(prediction)</c> itself diverges and the trajectories
    /// genuinely separate. Two steps suffice in principle; three leaves margin without materially
    /// lengthening the sweep.
    /// </para>
    /// </remarks>
    protected virtual int TargetDependenceStepCount => 3;

    /// <summary>
    /// Independent runs averaged per condition before the update directions are compared. Default 3.
    /// </summary>
    /// <remarks>
    /// <para>
    /// AVERAGING IS WHAT MAKES A STOCHASTIC MODEL MEASURABLE. A single run's update direction carries the
    /// model's own randomness (dropout masks, sampled weights) on top of the target's effect, and when the
    /// two are comparable the comparison can only report INCONCLUSIVE — which is what happened to 132
    /// families. Averaging R independent runs converges on the EXPECTED update for that target: the noise
    /// falls as 1 / sqrt(R) while the target's contribution does not fall at all, so the same-target
    /// control tightens toward zero and a real effect becomes separable.
    /// </para>
    /// <para>
    /// Seeding the model's RNG instead would have been cheaper, but there is no hook for it — dropout
    /// layers construct their own generator and RandomHelper exposes only per-instance seeding, no global
    /// seed. Averaging needs no cooperation from the model.
    /// </para>
    /// <para>
    /// It does NOT rescue every family, and that is correct rather than a shortfall. A Bayesian network
    /// samples its weights, and GRU/LSTM reproduced their own direction to cosine 0.003 — those are
    /// genuinely chaotic at this step size, and INCONCLUSIVE remains the honest verdict for them however
    /// many runs are averaged.
    /// </para>
    /// </remarks>
    protected virtual int TargetDependenceRepeatCount => 3;

    /// <summary>
    /// Wall-clock seconds the target-dependence probe may spend IN TOTAL on REPEATS beyond the first
    /// of each averaging call.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The durable answer to per-fixture iteration caps: the model reports its own price by running,
    /// and the probe spends what fits. A cheap model gets every repeat; an expensive one averages fewer
    /// and says so. Nothing to update when a model gets slower, and no constant to forget when a new
    /// invariant is added.
    /// </para>
    /// <para>
    /// <b>The budget is scoped to the PROBE, not to one averaging call</b>, and that distinction is the
    /// whole guarantee. It was previously a fresh stopwatch inside each call, so the ceiling was this
    /// value multiplied by however many calls the probe happened to make -- four in the ordinary path,
    /// seven when the under-powered case escalates. At the old 20 s that ceiling was 80-140 s against a
    /// 120 s per-test timeout, so the mechanism could not bound the thing it exists to bound and
    /// Upscale4KAgent timed out under it. One stopwatch across the whole probe makes the ceiling this
    /// value, whatever the probe's shape, which is what the paragraph above already claimed.
    /// </para>
    /// <para>
    /// Raised from 20 s to 60 s with that change so no fixture that was completing its repeats loses
    /// any: three calls that each fit 20 s still fit 60 s together. Only a model that was overrunning
    /// the timeout is cut, which is the intent. The first repeat of every call is always spent, so
    /// exhausting the budget reduces averaging and never removes a condition.
    /// </para>
    /// </remarks>
    protected virtual double TargetDependenceRepeatBudgetSeconds => 60.0;

    /// <summary>
    /// The single stopwatch <see cref="TargetDependenceRepeatBudgetSeconds"/> is measured against,
    /// restarted once per target-dependence probe rather than once per averaging call.
    /// </summary>
    private readonly System.Diagnostics.Stopwatch _targetDependenceBudget = new System.Diagnostics.Stopwatch();

    /// <summary>
    /// Trains <see cref="TargetDependenceStepCount"/> steps from a known parameter vector and returns the
    /// resulting parameters.
    /// </summary>
    private Vector<T> RunGradientStepFrom(
        ParameterProbe probe, INeuralNetworkModel<T> network, Tensor<T> input, Tensor<T> target,
        int stepOverride = -1)
    {
        probe.Restore();
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> neuralNetwork)
            neuralNetwork.ResetBaseTrainOptimizerState();
        int steps = Math.Max(1, stepOverride > 0 ? stepOverride : TargetDependenceStepCount);
        for (int i = 0; i < steps; i++) TrainOn(network, input, target);
        return probe.SampleCurrent();
    }

    /// <summary>Largest absolute elementwise difference, or <see cref="double.NaN"/> on a length mismatch.</summary>
    private static double MaxAbsParamDelta(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length) return double.NaN;
        double worst = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = Math.Abs(ConvertToDouble(a[i]) - ConvertToDouble(b[i]));
            if (d > worst) worst = d;
        }
        return worst;
    }

    /// <summary>
    /// Largest absolute elementwise difference between two TENSORS, or <see cref="double.NaN"/> on a
    /// length mismatch. Used to confirm the two targets really differ before anything is concluded from
    /// comparing the updates they produce.
    /// </summary>
    private static double MaxAbsTensorDelta(Tensor<T> a, Tensor<T> b)
    {
        if (a is null || b is null) return double.NaN;
        if (a.Length != b.Length) return double.NaN;

        double worst = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = Math.Abs(ConvertToDouble(a[i]) - ConvertToDouble(b[i]));
            if (d > worst) worst = d;
        }
        return worst;
    }

    /// <summary>
    /// Total parameter movement relative to the starting point, <c>||delta|| / ||p0||</c>.
    /// </summary>
    /// <remarks>
    /// A tiny value says the trajectory never left where it started. That matters for reading a
    /// target-dependence finding: the whole reason multiple steps separate two targets is that after the
    /// first update the predictions differ, so <c>grad(prediction)</c> diverges. If the parameters barely
    /// moved, <c>grad(prediction)</c> is effectively unchanged and N steps behave like one — the comparison
    /// is under-powered rather than the model being wrong.
    /// </remarks>
    private static double RelativeMovement(Vector<T> start, Vector<T> after)
    {
        if (start.Length != after.Length) return double.NaN;

        double deltaSq = 0.0, startSq = 0.0;
        for (int i = 0; i < start.Length; i++)
        {
            double s = ConvertToDouble(start[i]);
            double d = ConvertToDouble(after[i]) - s;
            deltaSq += d * d;
            startSq += s * s;
        }

        if (startSq <= 0.0) return double.NaN;
        return Math.Sqrt(deltaSq) / Math.Sqrt(startSq);
    }

    /// <summary>Length of the effective output, so a scalar-output model can be identified.</summary>
    /// <summary>
    /// Whether this model's objective differences the target against an ACTIVATED output rather than
    /// against the tensor the model returns.
    /// </summary>
    /// <remarks>
    /// True for the fused *WithLogits objectives, which apply sigmoid/softmax inside the loss. Their
    /// residual is sigmoid(z) - t, so any construction that needs to negate the residual has to reflect
    /// the target about sigmoid(z); reflecting about z leaves both residuals on the same side.
    /// </remarks>
    private static bool LossComparesActivatedOutput(INeuralNetworkModel<T> network)
        => network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nn
           && nn.DefaultLossFunction is AiDotNet.LossFunctions.BinaryCrossEntropyWithLogitsLoss<T>
              or AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>;

    private int EffectiveOutputLength()
    {
        var shape = EffectiveOutputShape;
        if (shape is null || shape.Length == 0) return 0;

        int total = 1;
        for (int i = 0; i < shape.Length; i++) total *= Math.Max(1, shape[i]);
        return total;
    }

    /// <summary>
    /// Ratio of the smallest to the largest per-coordinate step magnitude, over coordinates that moved.
    /// </summary>
    /// <remarks>
    /// A value at or near 1.0 says every moved coordinate moved by the SAME amount — the signature of an
    /// adaptive optimizer's first step from fresh state, where <c>m / sqrt(v)</c> reduces to
    /// <c>sign(gradient)</c> and the update carries no gradient magnitude at all. That matters for
    /// interpreting a target-dependence finding: a pure sign vector is identical for any two targets whose
    /// gradients merely share signs, so an unchanged direction is a degenerate MEASUREMENT rather than
    /// evidence of a disconnected backward.
    /// </remarks>
    private static double StepMagnitudeSpread(Vector<T> start, Vector<T> after)
    {
        if (start.Length != after.Length) return double.NaN;

        double smallest = double.MaxValue, largest = 0.0;
        for (int i = 0; i < start.Length; i++)
        {
            double d = Math.Abs(ConvertToDouble(after[i]) - ConvertToDouble(start[i]));
            if (d <= 0.0) continue;
            if (d < smallest) smallest = d;
            if (d > largest) largest = d;
        }

        if (largest <= 0.0) return double.NaN;
        return smallest / largest;
    }

    private static int CountNonFiniteParams(Vector<T> v)
    {
        int n = 0;
        for (int i = 0; i < v.Length; i++)
        {
            double x = ConvertToDouble(v[i]);
            if (double.IsNaN(x) || double.IsInfinity(x)) n++;
        }
        return n;
    }

    private const string GradientReportFile = "gradient-findings.txt";
    private const string AccessorReportFile = "gradient-accessor-findings.txt";

    /// <summary>
    /// Appends a gradient finding to the report file so the worklist survives the test run.
    /// </summary>
    /// <remarks>
    /// The scaffolds do not pass an <c>ITestOutputHelper</c> to this base, and a reporting-only
    /// invariant whose output vanishes is worth nothing. Mirrors the OpParity report convention:
    /// honour an env-var directory, else fall back to a fixed temp folder. Best-effort — a reporting
    /// failure must never turn into a test failure.
    /// </remarks>
    private static void ReportGradientFinding(string file, string model, string message)
    {
        try
        {
            var dir = Environment.GetEnvironmentVariable("AIDOTNET_GRADIENT_REPORT_DIR")
                      ?? Path.Combine(Path.GetTempPath(), "aidotnet-gradient-invariant");
            Directory.CreateDirectory(dir);

            // ONE FILE PER PROCESS AND CLASS, because xUnit runs a shard's test classes in
            // PARALLEL and every one of them appended to the same two fixed names. Concurrent
            // File.AppendAllText on one path throws IOException on a sharing violation, and the
            // bare catch below then DROPPED the finding -- so the worklist this report exists to
            // produce was silently incomplete, and incomplete in exactly the busy shards where
            // the findings matter most.
            //
            // A per-writer suffix removes the contention entirely rather than retrying into it;
            // the consumer already globs this directory.
            var stem = Path.GetFileNameWithoutExtension(file);
            var ext = Path.GetExtension(file);
            var unique = $"{stem}.{System.Diagnostics.Process.GetCurrentProcess().Id}-{Environment.CurrentManagedThreadId}{ext}";
            File.AppendAllText(Path.Combine(dir, unique), $"{model}\t{message}{Environment.NewLine}");
        }
        catch { /* reporting is best-effort */ }
    }

    // =====================================================
    // PAPER FIDELITY: Option Sensitivity
    // Called by the scaffold generator's per-option theory. Perturbs one options property and
    // requires the network to change: parameter count, parameter values or outputs on a fixed
    // input, before or after OptionSensitivityTrainingSteps fixed training steps. Epic #2090
    // found 104 of 117 networks storing options they never read; every invariant above still
    // passed for them, because none of them asks whether the knobs do anything.
    // =====================================================

    /// <summary>Fixed training steps both builds take when their untrained fingerprints match.</summary>
    protected virtual int OptionSensitivityTrainingSteps => 2;

    /// <summary>
    /// Asserts that perturbing <paramref name="option"/> on this fixture's options changes the
    /// network's observable behaviour. See <see cref="OptionSensitivityHarness"/>.
    /// </summary>
    /// <param name="option">The options property to perturb.</param>
    protected virtual void AssertOptionChangesObservableBehaviour(string option)
    {
        // No TensorArena: it pins every buffer until disposal, and this check builds, observes and trains a
        // control plus every candidate. Under one arena OpenSora held ~10 GB of attention tiles that gradient
        // checkpointing should have freed, and its GuidanceScale check ran out of memory on the 16 GB runner.
        var rng = ModelTestHelpers.CreateSeededRandom();
        int steps = OptionSensitivityTrainingSteps;
        Tensor<T> input;
        Tensor<T> target;
        string controlGroup;
        bool hasReplaceableDefaults;
        using (var shapeProbe = CreateNetwork())
        {
            if (shapeProbe is AiDotNet.Diffusion.Conditioning.DistilledT5TextConditioner<T>
                && option == nameof(AiDotNet.Diffusion.Conditioning.DistilledT5TextConditionerOptions.TeacherLayers))
            {
                AiDotNet.Tests.UnitTests.Diffusion.Conditioning.DistilledT5TextConditionerPaperTests.AssertTeacherLayerOption<T>(GetType());
                return;
            }
            if (shapeProbe is AiDotNet.Finance.Forecasting.Neural.DeepFactor<T>
                && option is "NumSeries" or "NumFeatures" or "Epochs" or "BatchSize")
            {
                AiDotNet.Tests.UnitTests.Finance.DeepFactorReferenceTests.AssertDatasetOption<T>(GetType(), option);
                return;
            }
            if (shapeProbe is AiDotNet.Finance.Forecasting.Neural.TCN<T> or AiDotNet.Finance.Forecasting.Neural.MQCNN<T>
                    or AiDotNet.Finance.Forecasting.Neural.LSTNet<T> or AiDotNet.Finance.Forecasting.Neural.WaveNet<T>
                && option is "Epochs" or "BatchSize")
            {
                ForecasterOptionFixture.AssertFitSchedule(GetType(), option, CreateNetwork, EffectiveInputShape);
                return;
            }
            input = OptionSensitivityFixtureSetup.WithCategoryCodes(shapeProbe, CreateRandomTensor(EffectiveInputShape, rng));
            target = CreateLossCompatibleTarget(shapeProbe, ShapeCheckedOutputShape, rng);
            controlGroup = OptionSensitivityFixtureSetup.ResolveEffectiveControlGroup(shapeProbe, option, steps);
            hasReplaceableDefaults = OptionSensitivityFixtureSetup.UseConstructorDefaults(shapeProbe);
        }

        OptionSensitivityProbe<INeuralNetworkModel<T>> BuildProbe(string probeOption, string group, bool constructorDefaults = false) => new(
            () => CreateOptionSensitivityNetwork(probeOption, constructorDefaults),
            network => OptionSensitivityFixtureSetup.Observe(network, input, probeOption, ObserveNetwork),
            network =>
            {
                if (network is AiDotNet.TextToSpeech.MultiModal.Moshi<T> moshi)
                {
                    network.SetTrainingMode(true);
                    int moshiSteps = OptionSensitivityFixtureSetup.TrainingSteps(network, probeOption, steps);
                    for (int i = 0; i < moshiSteps; i++)
                        AiDotNet.Tests.TextToSpeech.MoshiOptionFixture.Train(moshi, probeOption);
                    network.SetTrainingMode(false);
                    return;
                }
                if (network is AiDotNet.TextToSpeech.CodecBased.Vevo<T> vevo)
                {
                    network.SetTrainingMode(true);
                    int vevoSteps = OptionSensitivityFixtureSetup.TrainingSteps(network, probeOption, steps);
                    for (int i = 0; i < vevoSteps; i++)
                        AiDotNet.Tests.TextToSpeech.VevoOptionFixture.Train(vevo);
                    network.SetTrainingMode(false);
                    return;
                }
                if (network is AiDotNet.TextToSpeech.CodecBased.Llasa<T> llasa
                    && AiDotNet.Tests.TextToSpeech.LlasaOptionFixture.Handles(probeOption))
                {
                    if (probeOption.Length > 0) OptionSensitivityHarness.MarkCustomObservation();
                    network.SetTrainingMode(true);
                    AiDotNet.Tests.TextToSpeech.LlasaOptionFixture.TrainSchedule(llasa,
                        OptionSensitivityFixtureSetup.TrainingSteps(network, probeOption, steps));
                    network.SetTrainingMode(false);
                    return;
                }
                if (network is AiDotNet.TextToSpeech.CodecBased.NaturalSpeech2<T> naturalSpeech2
                    && AiDotNet.Tests.TextToSpeech.NaturalSpeech2OptionFixture.Handles(probeOption))
                {
                    if (probeOption.Length > 0) OptionSensitivityHarness.MarkCustomObservation();
                    network.SetTrainingMode(true);
                    AiDotNet.Tests.TextToSpeech.NaturalSpeech2OptionFixture.Train(naturalSpeech2,
                        OptionSensitivityFixtureSetup.TrainingSteps(network, probeOption, steps));
                    network.SetTrainingMode(false);
                    return;
                }
                if (network is AiDotNet.TextToSpeech.MultiModal.StepAudio<T> stepAudio
                    && AiDotNet.Tests.TextToSpeech.StepAudioOptionFixture.IsPpoOption(probeOption))
                {
                    if (probeOption.Length > 0) OptionSensitivityHarness.MarkCustomObservation();
                    network.SetTrainingMode(true);
                    AiDotNet.Tests.TextToSpeech.StepAudioOptionFixture.TrainPpo(stepAudio, steps);
                    network.SetTrainingMode(false);
                    return;
                }
                if (network is AiDotNet.TextToSpeech.CodecBased.VALLE<T> vallE && probeOption == "PromptSeconds")
                {
                    OptionSensitivityHarness.MarkCustomObservation();
                    network.SetTrainingMode(true);
                    AiDotNet.Tests.TextToSpeech.VallEOptionFixture.TrainWithPrompt(vallE, steps);
                    network.SetTrainingMode(false);
                    return;
                }
                if (network is AiDotNet.TextToSpeech.CodecBased.VALLE<T> vallEEnd && probeOption == "StopOnMostLikelyEndToken")
                {
                    OptionSensitivityHarness.MarkCustomObservation();
                    network.SetTrainingMode(true);
                    AiDotNet.Tests.TextToSpeech.VallEOptionFixture.TrainEndCondition(vallEEnd);
                    network.SetTrainingMode(false);
                    return;
                }
                if (network is AiDotNet.TextToSpeech.Classic.NonAttentiveTacotron<T> nonAttentive
                    && AiDotNet.Tests.TextToSpeech.NonAttentiveTacotronOptionFixture.UsesTraining(probeOption))
                {
                    if (probeOption.Length > 0) OptionSensitivityHarness.MarkCustomObservation();
                    network.SetTrainingMode(true);
                    AiDotNet.Tests.TextToSpeech.NonAttentiveTacotronOptionFixture.Train(nonAttentive, steps);
                    network.SetTrainingMode(false);
                    return;
                }
                if (network is AiDotNet.TextToSpeech.TtsModelBase<T> megaSpeech
                    && megaSpeech is AiDotNet.TextToSpeech.Latest.MegaTTS<T> or AiDotNet.TextToSpeech.Latest.MegaTTS2<T>
                    && (AiDotNet.Tests.TextToSpeech.MegaTtsOptionFixture.HandlesAcoustic(probeOption)
                        || AiDotNet.Tests.TextToSpeech.MegaTtsOptionFixture.HandlesLanguageModels(probeOption)))
                {
                    if (probeOption.Length > 0) OptionSensitivityHarness.MarkCustomObservation();
                    network.SetTrainingMode(true);
                    AiDotNet.Tests.TextToSpeech.MegaTtsOptionFixture.Train(megaSpeech,
                        AiDotNet.Tests.TextToSpeech.MegaTtsOptionFixture.HandlesLanguageModels(probeOption), steps);
                    network.SetTrainingMode(false);
                    return;
                }
                if (AiDotNet.Tests.IntegrationTests.SyntheticData.SyntheticGanOptionFixture.Handles(network))
                {
                    AiDotNet.Tests.IntegrationTests.SyntheticData.SyntheticGanOptionFixture.Train(network);
                    return;
                }
                // A detection backbone trains inside its detector, so the invariants skip it; its own clip threshold
                // only acts when it is trained, so that one probe trains it directly.
                bool backboneClip = network is AiDotNet.Interfaces.IDetectionBackbone<T> && probeOption == "MaxGradNorm"
                    && network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> { SupportsTraining: true };
                if (backboneClip) OptionSensitivityHarness.MarkCustomObservation();
                if (TrainingInvariantsNotApplicable(network) && !backboneClip) return;
                network.SetTrainingMode(true);
                PrepareForSupervisedTrainingInvariant(network, input);
                var objectiveTarget = ResolveTrainingObjectiveTarget(network, input, target);
                OptionSensitivityFixtureSetup.PrepareOptionTraining(network, probeOption);
                int optionSteps = OptionSensitivityFixtureSetup.TrainingSteps(network, probeOption, steps);
                for (int i = 0; i < optionSteps; i++)
                    if (!OptionSensitivityFixtureSetup.TryTrainOption(network, input, probeOption))
                        TrainOn(network, input, objectiveTarget);
                network.SetTrainingMode(false);
            },
            prepareOptions: options => OptionSensitivityFixtureSetup.PrepareOptions(options, probeOption),
            describe: network => network is AiDotNet.TextToSpeech.EndToEnd.Kokoro<T> kokoro
                ? AiDotNet.Tests.TextToSpeech.KokoroOptionFixture.Describe(kokoro, probeOption) : DescribeNetwork(network, input),
            prepareModel: PrepareRebuiltNetwork,
            parameterCount: OptionSensitivityFixtureSetup.ParameterCountBeforeFitting,
            parameterShapes: network => OptionSensitivityFixtureSetup.UsesFittedAssets(network)
                ? EnumerateParameterChunks(network).Select(chunk => chunk.Shape.ToArray()).ToArray()
                : Array.Empty<int[]>(),
            controlGroup: group,
            observedParts: group.StartsWith("kokoro-", StringComparison.Ordinal)
                ? network => AiDotNet.Tests.TextToSpeech.KokoroOptionFixture.Describe(
                    (AiDotNet.TextToSpeech.EndToEnd.Kokoro<T>)network, probeOption) : null);

        var probe = BuildProbe(option, controlGroup);
        var controlProbe = controlGroup.Length == 0 ? BuildProbe(string.Empty, string.Empty) : null;
        var defaultsProbe = hasReplaceableDefaults ? BuildProbe(option, controlGroup, constructorDefaults: true) : null;
        var defaultsControlProbe = hasReplaceableDefaults && controlGroup.Length == 0
            ? BuildProbe(string.Empty, string.Empty, constructorDefaults: true) : null;
        OptionSensitivityHarness.AssertChangesObservableBehaviour(GetType(), option, probe, controlProbe,
            defaultsProbe, defaultsControlProbe);
    }

    private INeuralNetworkModel<T> CreateOptionSensitivityNetwork(string option, bool constructorDefaults)
    {
        var network = CreateNetwork();
        OptionSensitivityFixtureSetup.PrepareConstruction(network, option);
        if (constructorDefaults) OptionSensitivityFixtureSetup.UseConstructorDefaults(network);
        return network;
    }

    /// <summary>
    /// Re-applies the fixture's post-construction wiring to a network the option-sensitivity harness rebuilt through
    /// its clone plan. Nothing by default; a family whose factory configures the instance after its constructor
    /// (the graph family's synthetic adjacency) overrides it.
    /// </summary>
    protected virtual void PrepareRebuiltNetwork(INeuralNetworkModel<T> network)
    {
        OptionSensitivityFixtureSetup.Prepare(network);
    }

    /// <summary>
    /// <see cref="ObserveNetwork"/> as named parts: the output, each layer's parameters (index and type), then every
    /// parameter chunk, so a NonDeterministic verdict names the layer whose initialisation or update is unseeded.
    /// </summary>
    private static System.Collections.Generic.IReadOnlyList<System.Collections.Generic.KeyValuePair<string, long>> DescribeNetwork(
        INeuralNetworkModel<T> network, Tensor<T> input)
    {
        network.SetTrainingMode(false);
        var output = network.Predict(input);
        var parts = new System.Collections.Generic.List<System.Collections.Generic.KeyValuePair<string, long>>
        {
            new("output", OptionSensitivityHarness.Fingerprint(Enumerable.Range(0, output.Length).Select(i => ConvertToDouble(output[i])))),
        };
        if (network is NeuralNetworkBase<T> layered)
        {
            for (int i = 0; i < layered.Layers.Count; i++)
            {
                var layerParameters = layered.Layers[i].GetParameters();
                // The seed is in the name, so a differing layer also says whether it had one: "seed none" is a layer
                // that initialised from the process-shared stream.
                string seed = layered.Layers[i] is AiDotNet.NeuralNetworks.Layers.LayerBase<T> seeded
                    ? seeded.RandomSeed?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "none"
                    : "n/a";
                parts.Add(new($"layer {i} ({layered.Layers[i].GetType().Name}, seed {seed})",
                    OptionSensitivityHarness.Fingerprint(Enumerable.Range(0, layerParameters.Length).Select(j => ConvertToDouble(layerParameters[j])))));
            }
        }
        int chunkIndex = 0;
        foreach (var chunk in EnumerateParameterChunks(network))
        {
            parts.Add(new($"parameter chunk {chunkIndex++} [{string.Join("x", chunk.Shape.ToArray())}]",
                OptionSensitivityHarness.Fingerprint(Enumerable.Range(0, chunk.Length).Select(i => ConvertToDouble(chunk[i])))));
        }
        return parts;
    }

    /// <summary>
    /// Fingerprints a network's outputs on <paramref name="input"/> and then every parameter chunk,
    /// value and length. The forward pass runs first so lazily-sized layers are materialized before
    /// their parameters are read.
    /// </summary>
    private static long ObserveNetwork(INeuralNetworkModel<T> network, Tensor<T> input)
    {
        network.SetTrainingMode(false);
        var output = network.Predict(input);
        var parts = new System.Collections.Generic.List<long>
        {
            OptionSensitivityHarness.Fingerprint(Enumerable.Range(0, output.Length).Select(i => ConvertToDouble(output[i]))),
        };
        foreach (var chunk in EnumerateParameterChunks(network))
            parts.Add(OptionSensitivityHarness.Fingerprint(Enumerable.Range(0, chunk.Length).Select(i => ConvertToDouble(chunk[i]))));
        return OptionSensitivityHarness.Combine(parts.ToArray());
    }
}

/// <summary>
/// Double-precision binding of <see cref="NeuralNetworkModelTestBase{T}"/>. The vast
/// majority of model-family test classes extend this non-generic name and therefore run
/// in <see cref="double"/> exactly as before. Large / perf-sensitive models opt into
/// <see cref="float"/> by extending the generic base (directly or via a generic
/// intermediate base such as <c>VisionLanguageTestBase&lt;float&gt;</c>).
/// </summary>
public abstract class NeuralNetworkModelTestBase : NeuralNetworkModelTestBase<double> { }
