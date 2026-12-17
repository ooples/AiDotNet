using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// Entmoid activation function for NODE architecture.
/// </summary>
/// <remarks>
/// <para>
/// Entmoid is the two-class alpha-entmax (Peters et al., 2019): entmoid(x) = entmax_alpha([x, 0])[0], the
/// probability alpha-entmax gives the first of two scores x and 0. Like the logistic sigmoid (the alpha = 1
/// limit) it is symmetric, entmoid(x) + entmoid(-x) = 1 and entmoid(0) = 1/2, but it reaches exactly 0 and 1
/// for finite inputs. For alpha = 1.5 it is NODE's entmoid15 (Popov et al., 2019): 1 for x >= 2, 0 for x &lt;= -2;
/// for alpha = 2 it is the two-class sparsemax, clip((x + 1) / 2, 0, 1).
/// </para>
/// <para>
/// The derivative is the two-class entmax Jacobian entry s1 s2 / (s1 + s2), with s1 = p^(2-alpha) and
/// s2 = (1-p)^(2-alpha) where p = entmoid(x) is strictly inside (0, 1), and 0 elsewhere.
/// </para>
/// <para>
/// <b>For Beginners:</b> Entmoid is like a "smart sigmoid":
/// - Regular sigmoid smoothly goes from 0 to 1 but never reaches either
/// - Entmoid reaches exactly 0 and 1 (sparse output)
/// - This helps the model focus on important features and ignore noise
///
/// The alpha parameter controls sparsity:
/// - alpha = 1.5 (default): moderately sparse
/// - alpha = 2: sparsemax
/// - alpha → 1: approaches the logistic sigmoid (no sparsity)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public class EntmoidActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>Bisection steps for a general alpha; the same count <see cref="EntmaxAttention{T}"/> uses.</summary>
    private const int BisectionIterations = 50;

    private readonly double _alpha;

    /// <summary>
    /// Gets the alpha parameter controlling sparsity.
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Initializes the entmoid activation.
    /// </summary>
    /// <param name="alpha">
    /// Alpha parameter controlling sparsity (default 1.5).
    /// - alpha = 1.5: moderately sparse (good default for NODE)
    /// - alpha = 2.0: sparsemax behavior
    /// - alpha closer to 1: less sparse, more like the logistic sigmoid
    /// </param>
    public EntmoidActivation(double alpha = 1.5)
    {
        if (!(alpha > 1.0) || double.IsInfinity(alpha))
        {
            throw new ArgumentException("Alpha must be a finite value greater than 1", nameof(alpha));
        }

        _alpha = alpha;
    }

    /// <summary>
    /// Indicates whether this activation function supports scalar operations.
    /// </summary>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>
    /// Applies the entmoid activation function to a single input value.
    /// </summary>
    /// <param name="input">The input value to activate.</param>
    /// <returns>The activated output value.</returns>
    public override T Activate(T input) => NumOps.FromDouble(EntmoidValue(NumOps.ToDouble(input), _alpha));

    /// <summary>
    /// Computes the derivative of the entmoid activation.
    /// </summary>
    /// <param name="input">Input value.</param>
    /// <returns>Derivative value.</returns>
    public override T Derivative(T input)
    {
        double p = EntmoidValue(NumOps.ToDouble(input), _alpha);
        if (!(p > 0.0 && p < 1.0)) return NumOps.Zero;
        double s1 = Math.Pow(p, 2.0 - _alpha);
        double s2 = Math.Pow(1.0 - p, 2.0 - _alpha);
        return NumOps.FromDouble(s1 * s2 / (s1 + s2));
    }

    /// <summary>
    /// entmax_alpha([x, 0])[0] in double precision: the closed forms for alpha = 1.5 (NODE's entmoid15) and
    /// alpha = 2 (two-class sparsemax), otherwise the threshold bisection of <see cref="EntmaxAttention{T}"/>.
    /// NaN maps to 0, as before.
    /// </summary>
    private static double EntmoidValue(double x, double alpha)
    {
        if (double.IsNaN(x)) return 0.0;

        // Saturation, checked before (alpha - 1) * x can overflow: the threshold lies in [-1, 0] for the shifted
        // scores, so once the smaller score is at least 1 below the larger its probability is exactly 0. That is
        // |x| >= 1 / (alpha - 1): 2 for alpha = 1.5, 1 for alpha = 2.
        double saturation = 1.0 / (alpha - 1.0);
        if (x >= saturation) return 1.0;
        if (x <= -saturation) return 0.0;

        if (alpha == 1.5)
        {
            // entmoid15 (Popov et al., NODE): tau = (|x| + sqrt(max(0, 8 - x^2))) / 2, y = (tau - |x|)_+^2 / 4.
            double a = Math.Abs(x);
            double tau = (a + Math.Sqrt(Math.Max(0.0, 8.0 - a * a))) / 2.0;
            if (tau <= a) tau = 2.0;
            double gap = Math.Max(0.0, tau - a);
            double small = 0.25 * gap * gap;
            return x >= 0 ? 1.0 - small : small;
        }

        if (alpha == 2.0)
            return Math.Min(1.0, Math.Max(0.0, (x + 1.0) / 2.0));

        // entmax_alpha(z) = [(alpha - 1) z - tau]_+^(1/(alpha-1)) with the scores shifted so the larger is 0;
        // the threshold lies in [-1, 0] and is found by bisection so the two probabilities sum to 1.
        double z1 = (alpha - 1.0) * x;
        double z2 = 0.0;
        double max = Math.Max(z1, z2);
        z1 -= max;
        z2 -= max;
        double exponent = 1.0 / (alpha - 1.0);
        double low = -1.0, high = 0.0;
        for (int iter = 0; iter < BisectionIterations; iter++)
        {
            double mid = 0.5 * (low + high);
            double sum = Math.Pow(Math.Max(0.0, z1 - mid), exponent) + Math.Pow(Math.Max(0.0, z2 - mid), exponent);
            if (sum > 1.0) low = mid;
            else high = mid;
        }

        return Math.Pow(Math.Max(0.0, z1 - 0.5 * (low + high)), exponent);
    }

    /// <summary>
    /// Applies the entmoid activation function to a vector.
    /// </summary>
    /// <param name="input">Input vector.</param>
    /// <returns>Activated vector.</returns>
    public override Vector<T> Activate(Vector<T> input)
    {
        return Activate(Tensor<T>.FromVector(input)).ToVector();
    }

    /// <summary>
    /// Computes the Jacobian matrix of entmoid for a vector.
    /// </summary>
    /// <param name="input">Input vector.</param>
    /// <returns>Diagonal Jacobian matrix.</returns>
    public override Matrix<T> Derivative(Vector<T> input)
    {
        // Entmoid is element-wise, so its Jacobian is diagonal.
        return Matrix<T>.CreateDiagonal(Derivative(Tensor<T>.FromVector(input)).ToVector());
    }

    /// <summary>
    /// Applies the entmoid activation function to a tensor.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Activated tensor.</returns>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        var engine = AiDotNetEngine.Current;

        // Fresh, detached output as before: the first entry of alpha-entmax over each pair [x, 0].
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // NaN maps to 0, as before (entmax would propagate it).
            // Every ordered comparison with NaN is false, so x > 0 or x < 1 holds exactly for the non-NaN entries.
            var finite = engine.TensorGreaterThan(
                engine.TensorAdd(engine.TensorGreaterThan(input, NumOps.Zero), engine.TensorLessThan(input, NumOps.One)),
                NumOps.FromDouble(0.5));
            var safe = engine.TensorWhere(finite, input, new Tensor<T>(input._shape));
            // Entmoid is constant (0 or 1) beyond |x| = 1 / (alpha - 1), so clamping there is exact and keeps
            // (alpha - 1) * x from overflowing for huge inputs.
            T saturation = NumOps.FromDouble(1.0 / (_alpha - 1.0));
            safe = engine.TensorClamp(safe, NumOps.Negate(saturation), saturation);
            Tensor<T> result;
            if (_alpha == 1.5)
            {
                result = Entmax15<T>.Entmoid(engine, safe);
            }
            else
            {
                int count = safe.Length;
                var flat = engine.Reshape(safe, new[] { count });
                var pairs = engine.TensorStack(new[] { flat, new Tensor<T>(new[] { count }) }, 1);
                var probabilities = new EntmaxAttention<T>(_alpha).Forward(pairs);
                result = engine.Reshape(engine.TensorNarrow(probabilities, 1, 0, 1), input._shape);
            }

            return engine.TensorWhere(finite, result, new Tensor<T>(input._shape));
        }
    }

    /// <summary>
    /// Computes the derivative of entmoid for a tensor.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Derivative tensor.</returns>
    public override Tensor<T> Derivative(Tensor<T> input)
    {
        var engine = AiDotNetEngine.Current;

        // Fresh, detached output as before: s1 s2 / (s1 + s2) with s1 = p^(2-alpha), s2 = (1-p)^(2-alpha)
        // strictly inside (0, 1), 0 elsewhere (and for NaN).
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var p = Activate(input);
            var inside = engine.TensorMultiply(
                engine.TensorGreaterThan(p, NumOps.Zero), engine.TensorLessThan(p, NumOps.One));
            var half = engine.TensorAddScalar(new Tensor<T>(input._shape), NumOps.FromDouble(0.5));
            var safeP = engine.TensorWhere(inside, p, half);
            var exponent = NumOps.FromDouble(2.0 - _alpha);
            var s1 = engine.TensorPower(safeP, exponent);
            var s2 = engine.TensorPower(engine.TensorSubtract(engine.TensorAddScalar(new Tensor<T>(input._shape), NumOps.One), safeP), exponent);
            var slope = engine.TensorDivide(engine.TensorMultiply(s1, s2), engine.TensorAdd(s1, s2));
            return engine.TensorWhere(inside, slope, new Tensor<T>(input._shape));
        }
    }

    /// <summary>
    /// Gets whether entmoid supports GPU-resident training.
    /// </summary>
    public override bool SupportsGpuTraining => false;

    /// <summary>
    /// Applies the entmoid activation function on GPU.
    /// </summary>
    public override void ForwardGpu(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size)
    {
        throw new NotSupportedException("Entmoid activation does not yet support GPU training.");
    }
}

/// <summary>
/// Entmax sparse attention function for NODE architecture.
/// </summary>
/// <remarks>
/// <para>
/// Entmax is a sparse alternative to softmax that can produce exact zeros in the output
/// distribution. This is useful for attention mechanisms where you want to focus on
/// only a few important elements.
/// </para>
/// <para>
/// <b>For Beginners:</b> Entmax is like softmax but can completely ignore some inputs:
/// - Softmax: Every input gets some attention (even if tiny)
/// - Entmax: Unimportant inputs get exactly zero attention
///
/// This helps the model focus better and makes the attention patterns easier to interpret.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public class EntmaxAttention<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly double _alpha;

    /// <summary>
    /// Initializes entmax attention.
    /// </summary>
    /// <param name="alpha">Alpha parameter (default 1.5, use 2.0 for sparsemax).</param>
    public EntmaxAttention(double alpha = 1.5)
    {
        if (alpha < 1.0)
        {
            throw new ArgumentException("Alpha must be >= 1", nameof(alpha));
        }
        _alpha = alpha;
    }

    /// <summary>
    /// Applies entmax to convert scores to a sparse probability distribution.
    /// </summary>
    /// <param name="scores">Input scores [batchSize, sequenceLength].</param>
    /// <returns>Sparse attention weights summing to 1.</returns>
    public Tensor<T> Forward(Tensor<T> scores)
    {
        int batchSize = scores.Shape[0];
        int seqLen = scores.Shape[1];

        // Special case: alpha = 1 is softmax
        if (Math.Abs(_alpha - 1.0) < 1e-6)
        {
            return ApplySoftmax(scores, batchSize, seqLen);
        }

        // Threshold geometry needs more precision than low-precision storage types provide.
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            using var noGradWide = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
            return new EntmaxAttention<double>(_alpha).Forward(scores.Cast<double>()).Cast<T>();
        }

        // Special case: alpha = 2 is sparsemax
        if (Math.Abs(_alpha - 2.0) < 1e-6)
        {
            return ApplySparsemax(scores, batchSize, seqLen);
        }

        // General entmax via bisection (slower but works for any alpha > 1)
        return ApplyEntmaxBisection(scores, batchSize, seqLen);
    }

    private Tensor<T> ApplySoftmax(Tensor<T> scores, int batchSize, int seqLen)
    {
        var reshaped = scores.Reshape([batchSize, seqLen]);
        var result = AiDotNetEngine.Current.Softmax(reshaped, -1);
        return result.Reshape(scores._shape);
    }

    private Tensor<T> ApplySparsemax(Tensor<T> scores, int batchSize, int seqLen)
    {
        var engine = AiDotNetEngine.Current;

        // Fresh, detached output as before. Per row: sort descending, threshold_k = (cumsum_k - 1) / k,
        // tau = the threshold at the last k with sorted_k > threshold_k (0 if none), p = max(0, z - tau).
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var z = engine.Reshape(scores, new[] { batchSize, seqLen });
            z = engine.TensorSubtract(z, engine.TensorBroadcastTo(engine.ReduceMax(z, new[] { 1 }, true), z._shape));
            var sorted = engine.TensorSort(z, 1, true).Item1;
            var k = engine.TensorBroadcastTo(
                engine.Reshape(engine.TensorArange<T>(1, seqLen + 1, 1), new[] { 1, seqLen }), new[] { batchSize, seqLen });
            var threshold = engine.TensorDivide(engine.TensorSubtractScalar(engine.TensorCumSum(sorted, 1), NumOps.One), k);
            var inSupport = engine.TensorGreaterThan(sorted, threshold);
            var supportRank = engine.TensorMultiply(inSupport, k);
            var lastRank = engine.TensorBroadcastTo(engine.ReduceMax(supportRank, new[] { 1 }, true), new[] { batchSize, seqLen });
            var isLast = engine.TensorMultiply(inSupport, engine.TensorEquals(supportRank, lastRank));
            var tau = engine.ReduceSum(engine.TensorWhere(isLast, threshold,
                new Tensor<T>(new[] { batchSize, seqLen })), new[] { 1 }, true);

            var shifted = engine.TensorSubtract(z, engine.TensorBroadcastTo(tau, new[] { batchSize, seqLen }));
            var output = engine.TensorWhere(engine.TensorGreaterThan(shifted, NumOps.Zero), shifted, new Tensor<T>(new[] { batchSize, seqLen }));
            return engine.Reshape(output, scores._shape);
        }
    }

    private Tensor<T> ApplyEntmaxBisection(Tensor<T> scores, int batchSize, int seqLen)
    {
        var engine = AiDotNetEngine.Current;
        var alphaMinusOne = NumOps.FromDouble(_alpha - 1.0);
        var invAlphaMinusOne = NumOps.FromDouble(1.0 / (_alpha - 1.0));
        var half = NumOps.FromDouble(0.5);
        var rowShape = new[] { batchSize, seqLen };

        // Fresh, detached output as before. entmax_alpha(z) = [(alpha - 1) z - tau]_+^(1/(alpha-1))
        // (Peters et al., 2019, eq. 9), with tau found per row by bisection so the output sums to 1.
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var z = engine.Reshape(scores, rowShape);
            z = engine.TensorSubtract(z, engine.TensorBroadcastTo(engine.ReduceMax(z, new[] { 1 }, true), rowShape));
            z = engine.TensorMultiplyScalar(z, alphaMinusOne);
            var zeros = new Tensor<T>(rowShape);

            Tensor<T> Powered(Tensor<T> tau)
            {
                var diff = engine.TensorSubtract(z, engine.TensorBroadcastTo(tau, rowShape));
                var positive = engine.TensorWhere(engine.TensorGreaterThan(diff, NumOps.Zero), diff, zeros);
                return engine.TensorPower(positive, invAlphaMinusOne);
            }

            // A maximum entry alone reaches probability one at max - 1; a tight bracket
            // converges independently of the gap between the largest and smallest logits.
            var tauHigh = engine.ReduceMax(z, new[] { 1 }, true);
            var tauLow = engine.TensorSubtractScalar(tauHigh, NumOps.One);

            for (int iter = 0; iter < 50; iter++)
            {
                var tauMid = engine.TensorMultiplyScalar(engine.TensorAdd(tauLow, tauHigh), half);
                var sum = engine.ReduceSum(Powered(tauMid), new[] { 1 }, true);
                var tooLow = engine.TensorGreaterThan(sum, NumOps.One);
                tauLow = engine.TensorWhere(tooLow, tauMid, tauLow);
                tauHigh = engine.TensorWhere(tooLow, tauHigh, tauMid);
            }

            var tauFinal = engine.TensorMultiplyScalar(engine.TensorAdd(tauLow, tauHigh), half);
            return engine.Reshape(Powered(tauFinal), scores._shape);
        }
    }
}
