using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.CreditAssignment;

/// <summary>
/// Public, extensible base class for <b>credit-assignment (learning) rules</b> in the Direct-Feedback-Alignment
/// family. Subclass this to author your own rule with minimal code: the base owns all the shared machinery — the
/// per-layer feedback-matrix cache (lazily built and re-initialized when the network shape changes), the
/// error/target projection and teaching-signal shaping helpers, feedback normalization/sign helpers, seeded random
/// generation, and an overridable per-step feedback-update hook — so a subclass usually only implements
/// <see cref="ComputeTeachingSignals"/> (and, for a learned-feedback rule, <see cref="UpdateFeedback"/>).
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g. <see cref="float"/>, <see cref="double"/>).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> when a neural network is wrong, every layer needs a message that says "here's how your
/// output should change." Standard back-propagation computes that message exactly by chaining backwards through
/// all later layers. The rules in this family instead hand each layer a cheaper <i>shortcut</i> message — usually
/// the final output error pushed through a small random (or learned) matrix — and the network still learns. This
/// base class already contains the plumbing those shortcuts need; to invent your own rule you mostly just decide
/// how to turn the output error into each layer's teaching signal.
/// </para>
/// <para>
/// <b>Writing a custom rule.</b> A minimal Direct-Feedback-Alignment-style rule looks like this:
/// <code>
/// public sealed class MyRule&lt;T&gt; : CreditRuleBase&lt;T&gt;
/// {
///     public MyRule(int? seed = null) : base(seed) { }
///     public override string Name =&gt; "MyRule";
///
///     public override void ComputeTeachingSignals(ICreditAssignmentContext&lt;T&gt; context)
///     {
///         // One fixed random [outputs, features_i] matrix per hidden layer, cached and shape-aware:
///         var feedback = EnsureFeedback(context, (layers, i) =&gt;
///             layers[i].IsOutputLayer ? null : (context.OutputError.Shape[1], layers[i].FlatFeatureSize));
///         var error = ErrorMatrix(context); // [batch, outputs]
///         foreach (var layer in context.Layers)
///         {
///             if (layer.IsOutputLayer) continue; // the engine trains the output layer with the exact loss gradient
///             var projected = ProjectThrough(error, feedback[layer.Index]!); // [batch, features_i]
///             layer.TeachingSignal = ToTeachingSignal(projected, layer.OutputShape);
///         }
///     }
/// }
/// // Plug it in without touching the library:  builder.ConfigureCreditRule(new MyRule&lt;float&gt;(seed: 42));
/// </code>
/// For a rule whose feedback is <i>learned</i> (e.g. Kolen-Pollack), also override <see cref="UpdateFeedback"/>.
/// </para>
/// </remarks>
public abstract class CreditRuleBase<T> : IFeedbackLearningRule<T>
{
    /// <summary>Optional explicit RNG seed for reproducible feedback matrices (set via the factory or constructor).</summary>
    protected readonly int? Seed;

    // Shared per-layer feedback-matrix cache. Indexed by trainable-layer position; null entries have no matrix
    // (e.g. the output layer, or the first layer for a sequential rule). Rebuilt when the layer shapes change.
    private Matrix<T>?[]? _feedback;
    private int[]? _signature;

    /// <summary>Creates the rule with an optional RNG seed for reproducible feedback matrices.</summary>
    /// <param name="seed">Optional RNG seed; when null the context's shared random source is used.</param>
    protected CreditRuleBase(int? seed = null) => Seed = seed;

    /// <inheritdoc />
    public abstract string Name { get; }

    /// <inheritdoc />
    public virtual bool IsExactBackprop => false;

    /// <inheritdoc />
    public virtual void Initialize(ICreditAssignmentContext<T> context) { }

    /// <inheritdoc />
    public abstract void ComputeTeachingSignals(ICreditAssignmentContext<T> context);

    /// <summary>
    /// The cached per-layer feedback matrices (may contain null entries). Populated by <see cref="EnsureFeedback"/>.
    /// </summary>
    protected IReadOnlyList<Matrix<T>?> Feedback => _feedback ?? System.Array.Empty<Matrix<T>?>();

    void IFeedbackLearningRule<T>.OnParametersUpdated(ICreditAssignmentContext<T> context) => UpdateFeedback(context);

    /// <summary>
    /// Overridable per-step hook for rules whose feedback is <b>learned</b>. Called once per training step, after
    /// the step's teaching signals and gradients were produced and while the per-layer activations are still on the
    /// context. The default is a no-op, so fixed-feedback rules need not override it. Learned-feedback rules
    /// (Kolen-Pollack, Direct Kolen-Pollack) override it to nudge their feedback matrices toward the forward weights.
    /// </summary>
    /// <param name="context">The credit-assignment context for the just-computed step.</param>
    protected virtual void UpdateFeedback(ICreditAssignmentContext<T> context) { }

    /// <summary>Returns the RNG this rule should use: its own seeded generator if a seed was supplied, else the context's.</summary>
    protected Random ResolveRandom(ICreditAssignmentContext<T> context)
        => Seed.HasValue ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Seed.Value) : context.Random;

    // ---- feedback cache -----------------------------------------------------------------------

    /// <summary>
    /// Lazily builds and caches one feedback matrix per trainable layer, sized by <paramref name="size"/>. The
    /// cache is rebuilt automatically whenever the network's per-layer shapes change (so the same rule instance can
    /// be reused across architectures). <paramref name="size"/> receives the ordered trainable layers and an index
    /// and returns the <c>(rows, cols)</c> of that layer's matrix, or <c>null</c> for layers that have no matrix.
    /// </summary>
    /// <param name="context">The credit-assignment context.</param>
    /// <param name="size">Per-layer matrix sizing; return null for layers without a feedback matrix.</param>
    /// <param name="normalizeColumns">When true, each built matrix has its columns L2-normalized (for magnitude-stable variants).</param>
    protected Matrix<T>?[] EnsureFeedback(
        ICreditAssignmentContext<T> context,
        Func<IReadOnlyList<ICreditLayer<T>>, int, (int rows, int cols)?> size,
        bool normalizeColumns = false)
    {
        var layers = context.Layers;
        if (_feedback is not null && _signature is not null && SignatureMatches(_signature, layers))
            return _feedback;

        var sig = BuildSignature(layers);
        var random = ResolveRandom(context);
        var fb = new Matrix<T>?[layers.Count];
        for (int i = 0; i < layers.Count; i++)
        {
            var s = size(layers, i);
            if (s is null) { fb[i] = null; continue; }
            var m = RandomGaussian(s.Value.rows, s.Value.cols, s.Value.rows, random, context.NumOps);
            if (normalizeColumns) NormalizeColumns(m, context.NumOps);
            fb[i] = m;
        }
        _feedback = fb;
        _signature = sig;
        return fb;
    }

    private static bool SignatureMatches(int[] sig, IReadOnlyList<ICreditLayer<T>> layers)
    {
        if (sig.Length != layers.Count * 2) return false;
        for (int i = 0; i < layers.Count; i++)
        {
            if (sig[2 * i] != layers[i].FlatFeatureSize || sig[2 * i + 1] != InFeatures(layers[i]))
                return false;
        }
        return true;
    }

    private static int[] BuildSignature(IReadOnlyList<ICreditLayer<T>> layers)
    {
        var sig = new int[layers.Count * 2];
        for (int i = 0; i < layers.Count; i++)
        {
            sig[2 * i] = layers[i].FlatFeatureSize;
            sig[2 * i + 1] = InFeatures(layers[i]);
        }
        return sig;
    }

    private static bool SignatureEquals(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++) if (a[i] != b[i]) return false;
        return true;
    }

    /// <summary>The flattened feature count of a layer's forward <see cref="ICreditLayer{T}.Input"/> (product of the non-batch axes).</summary>
    protected static int InFeatures(ICreditLayer<T> layer)
    {
        var shape = layer.Input.Shape;
        int flat = 1;
        for (int i = 1; i < shape.Length; i++) flat *= shape[i];
        return flat;
    }

    // ---- projection / shaping ----------------------------------------------------------------

    /// <summary>The output error as a <c>[batch, features]</c> matrix (prediction − target).</summary>
    protected static Matrix<T> ErrorMatrix(ICreditAssignmentContext<T> context) => FlatMatrix(context.OutputError);

    /// <summary>The one-hot / regression target as a <c>[batch, features]</c> matrix.</summary>
    protected static Matrix<T> TargetMatrix(ICreditAssignmentContext<T> context) => FlatMatrix(context.Target);

    /// <summary>Projects a <c>[batch, C]</c> signal (error or target) through a <c>[C, M]</c> feedback matrix, giving <c>[batch, M]</c>.</summary>
    protected static Matrix<T> ProjectThrough(Matrix<T> signal, Matrix<T> feedback)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AiDotNetEngine.Current.MatrixMultiply(signal, feedback);
    }

    /// <summary>Flattens a <c>[batch, …]</c> tensor to a <c>[batch, flatFeatures]</c> matrix (row-major over the non-batch axes).</summary>
    protected static Matrix<T> FlatMatrix(Tensor<T> t)
    {
        int batch = t.Shape[0];
        int flat = 1;
        for (int i = 1; i < t.Shape.Length; i++) flat *= t.Shape[i];
        return new Tensor<T>(new[] { batch, flat }, t.ToVector()).ToMatrix();
    }

    /// <summary>
    /// Builds a constant teaching-signal tensor of shape <paramref name="outputShape"/> from a
    /// <c>[batch, flatFeatures]</c> matrix (row-major over the non-batch axes).
    /// </summary>
    protected static Tensor<T> ToTeachingSignal(Matrix<T> flat, int[] outputShape)
    {
        return new Tensor<T>(outputShape, Tensor<T>.FromMatrix(flat).ToVector());
    }

    // ---- feedback math helpers ---------------------------------------------------------------

    /// <summary>Element-wise sign matrix (−1 / 0 / +1) of <paramref name="w"/>.</summary>
    protected static Matrix<T> SignMatrix(Matrix<T> w, INumericOperations<T> ops)
    {
        // SignOrZero as (w > 0) - (w < 0): NaN gives 0, as SignOrZero does.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var wt = Tensor<T>.FromMatrix(w);
        return engine.TensorSubtract(engine.TensorGreaterThan(wt, ops.Zero), engine.TensorLessThan(wt, ops.Zero)).ToMatrix();
    }

    /// <summary>Scales each column to unit L2 norm, retaining tiny columns unchanged.</summary>
    protected static void NormalizeColumns(Matrix<T> m, INumericOperations<T> ops)
    {
        if (m.Rows == 0 || m.Columns == 0) return;

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var original = Tensor<T>.FromMatrix(m);
        var values = original.Cast<double>();
        var norms = engine.TensorNorm(values, 0, true);
        var ones = new Tensor<double>(norms._shape);
        ones.Fill(1.0);
        var scale = DivideUnlessTiny(engine, ones, norms);
        var normalized = engine.TensorMultiply(values, engine.TensorBroadcastTo(scale, values._shape)).Cast<T>();
        var tiny = engine.TensorBroadcastTo(TinyNormMask(engine, norms).Cast<T>(), original._shape);
        engine.TensorWhere(tiny, original, normalized).ToMatrix().AsSpan().CopyTo(m.AsWritableSpan());
    }

    /// <summary>Rescales each signal row to the reference row's L2 norm, retaining tiny signal rows unchanged.</summary>
    protected static void RescaleRowsToMatch(Matrix<T> signal, Matrix<T> reference, INumericOperations<T> ops)
    {
        if (signal.Rows == 0 || signal.Columns == 0) return;

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var original = Tensor<T>.FromMatrix(signal);
        var values = original.Cast<double>();
        var norms = engine.TensorNorm(values, 1, true);
        var referenceNorms = reference.Columns == 0
            ? new Tensor<double>(new[] { signal.Rows, 1 })
            : engine.TensorNorm(
                engine.TensorSlice(Tensor<T>.FromMatrix(reference).Cast<double>(), new[] { 0, 0 },
                    new[] { signal.Rows, reference.Columns }), 1, true);
        var scale = DivideUnlessTiny(engine, referenceNorms, norms);
        var rescaled = engine.TensorMultiply(values, engine.TensorBroadcastTo(scale, values._shape)).Cast<T>();
        var tiny = engine.TensorBroadcastTo(TinyNormMask(engine, norms).Cast<T>(), original._shape);
        engine.TensorWhere(tiny, original, rescaled).ToMatrix().AsSpan().CopyTo(signal.AsWritableSpan());
    }

    /// <summary>Forms a wide ratio, selecting a safe denominator before division for tiny norms.</summary>
    private static Tensor<double> DivideUnlessTiny(IEngine engine, Tensor<double> numerator, Tensor<double> norms)
    {
        var tiny = TinyNormMask(engine, norms);
        var ones = new Tensor<double>(norms._shape);
        ones.Fill(1.0);
        var denominator = engine.TensorWhere(tiny, ones, norms);
        return engine.TensorWhere(tiny, ones, engine.TensorDivide(numerator, denominator));
    }

    private static Tensor<double> TinyNormMask(IEngine engine, Tensor<double> norms)
    {
        var threshold = new Tensor<double>(norms._shape);
        threshold.Fill(1e-12);
        return engine.TensorLessEqual(norms, threshold);
    }

    /// <summary>
    /// Mean per-sample outer product <c>result[i,j] = (1/batch) · Σ_b a[b,i]·b[b,j]</c> (i.e. <c>aᵀ·b / batch</c>) —
    /// the increment used to form Kolen-Pollack feedback updates.
    /// </summary>
    protected static Matrix<T> MeanOuter(Matrix<T> a, Matrix<T> b, INumericOperations<T> ops)
    {
        int rows = a.Columns, cols = b.Columns, batch = a.Rows;
        T invBatch = ops.FromDouble(1.0 / Math.Max(1, batch));
        if (rows == 0 || cols == 0 || batch == 0) return new Matrix<T>(rows, cols);

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        // The scan read the first batch rows of b; take the same rows.
        var bRows = b.Rows == batch ? b : b.GetSubMatrix(0, 0, batch, cols);
        return engine.MatrixMultiplyScalar(engine.MatrixMultiply(engine.MatrixTranspose(a), bRows), invBatch);
    }

    /// <summary>In-place Kolen-Pollack update of a feedback matrix: <c>B ← (1−decay)·B − lr·grad</c>.</summary>
    protected static void KpUpdate(Matrix<T> b, Matrix<T> grad, double lr, double decay, INumericOperations<T> ops)
    {
        T keep = ops.FromDouble(1.0 - decay);
        T rate = ops.FromDouble(lr);
        if (b.Rows == 0 || b.Columns == 0) return;

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var updated = engine.MatrixSubtract(engine.MatrixMultiplyScalar(b, keep), engine.MatrixMultiplyScalar(grad, rate));
        updated.AsSpan().CopyTo(b.AsWritableSpan());
    }

    /// <summary>
    /// Draws an <c>[rows, cols]</c> matrix of i.i.d. Gaussian entries with standard deviation
    /// <c>1/sqrt(fanForScale)</c> (a stable default for feedback matrices), using the supplied RNG.
    /// </summary>
    protected static Matrix<T> RandomGaussian(int rows, int cols, int fanForScale, Random random, INumericOperations<T> ops)
    {
        double std = 1.0 / Math.Sqrt(Math.Max(1, fanForScale));
        var raw = new double[rows * cols];
        for (int i = 0; i < raw.Length; i++)
            raw[i] = NextGaussian(random) * std;
        var m = new Matrix<T>(rows, cols);
        Array.ConvertAll(raw, ops.FromDouble).AsSpan().CopyTo(m.AsWritableSpan());
        return m;
    }

    /// <summary>Standard-normal sample via Box–Muller.</summary>
    protected static double NextGaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = 1.0 - random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}
