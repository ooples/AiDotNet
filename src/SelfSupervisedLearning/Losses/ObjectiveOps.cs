using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.SelfSupervisedLearning.Losses;

/// <summary>
/// Tape-visible building blocks shared by the self-supervised objectives.
/// </summary>
/// <remarks>
/// <para>
/// Every operation here goes through <see cref="IEngine"/> so the result carries tape history and
/// the objective can actually produce gradients. These objectives previously assembled their loss
/// from host loops over <c>Tensor</c> indexers and returned a bare scalar, which cannot be
/// differentiated — the loss could be measured but never trained on.
/// </para>
/// <para>
/// One audited implementation, shared. Hand-rolling a contrastive objective per model is where the
/// classic bugs live: reducing the wrong axis, dropping the symmetric term, or exponentiating raw
/// logits and overflowing at a small temperature.
/// </para>
/// </remarks>
internal static class ObjectiveOps
{
    /// <summary>
    /// The guard <paramref name="epsilon"/> in <typeparamref name="T"/>, or the smallest positive normal
    /// value of <typeparamref name="T"/> when <paramref name="epsilon"/> does not survive conversion.
    /// </summary>
    /// <remarks>
    /// 1e-8 and 1e-12 round to zero in Half, which turns sqrt(0 + eps) into a division by zero and
    /// log(0 + eps) into -inf. The normal floor (2^-14 in Half) keeps 1 / eps finite as well.
    /// </remarks>
    internal static T Epsilon<T>(double epsilon)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T value = ops.FromDouble(epsilon);
        if (ops.ToDouble(value) >= epsilon * 0.5)
        {
            return value;
        }

        // float's smallest normal, then Half's.
        value = ops.FromDouble(1.1754943508222875e-38);
        return ops.ToDouble(value) > 0 ? value : ops.FromDouble(6.103515625e-05);
    }

    /// <summary>
    /// L2-normalizes each row, differentiably.
    /// </summary>
    /// <remarks>
    /// <paramref name="epsilon"/> is added inside the square root so a zero row yields a finite
    /// gradient instead of a division by zero.
    /// </remarks>
    internal static Tensor<T> L2NormalizeRows<T>(Tensor<T> x, double epsilon = 1e-12)
    {
        var engine = AiDotNetEngine.Current;
        var squared = engine.TensorMultiply(x, x);
        var sumSq = engine.ReduceSum(squared, new[] { x.Shape.Length - 1 }, keepDims: true);
        var safe = engine.TensorAddScalar(sumSq, Epsilon<T>(epsilon));
        var norm = engine.TensorSqrt(safe);
        // norm is [rows, 1] against x's [rows, cols]; this engine does not broadcast implicitly.
        return engine.TensorDivide(x, norm);
    }

    /// <summary>
    /// Backward of row-wise L2 normalization <c>e = x / sqrt(sum(x^2) + epsilon)</c>: maps the gradient with
    /// respect to <c>e</c> to the gradient with respect to the raw rows <paramref name="x"/>.
    /// </summary>
    /// <remarks>
    /// With <c>n = sqrt(|x|^2 + epsilon)</c> the Jacobian is <c>(I - e e^T) / n</c> exactly (the epsilon only
    /// changes <c>n</c>), so <c>dL/dx = (g - e * (g . e)) / n</c> per row. The manual-gradient APIs use this so
    /// they return the gradient for the tensors the caller passed, not for the normalized embeddings.
    /// </remarks>
    internal static Tensor<T> L2NormalizeRowsBackward<T>(Tensor<T> x, Tensor<T> gradNormalized, double epsilon)
    {
        var engine = AiDotNetEngine.Current;
        var sumSq = engine.ReduceSum(engine.TensorMultiply(x, x), new[] { 1 }, keepDims: true);
        var norm = engine.TensorSqrt(engine.TensorAddScalar(sumSq, Epsilon<T>(epsilon)));
        var e = engine.TensorDivide(x, norm);
        var dot = engine.ReduceSum(engine.TensorMultiply(gradNormalized, e), new[] { 1 }, keepDims: true);
        return engine.TensorDivide(engine.TensorSubtract(gradNormalized, engine.TensorMultiply(e, dot)), norm);
    }

    /// <summary>
    /// Backward of per-feature batch standardization <c>xhat = (x - mean) / sqrt(var + epsilon)</c> (biased
    /// variance over the batch axis 0): maps the gradient with respect to <c>xhat</c> to the gradient with
    /// respect to <paramref name="x"/>.
    /// </summary>
    /// <remarks>
    /// The standard batch-norm backward, <c>dL/dx = (g - mean_b(g) - xhat * mean_b(g * xhat)) / std</c>, which
    /// carries the mean and variance terms the batch statistics contribute.
    /// </remarks>
    internal static Tensor<T> BatchStandardizeBackward<T>(Tensor<T> x, Tensor<T> gradStandardized, double epsilon)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var batch = ops.FromDouble(x.Shape[0]);
        var mean = engine.TensorDivideScalar(engine.ReduceSum(x, new[] { 0 }, keepDims: true), batch);
        var centered = engine.TensorSubtract(x, mean);
        var variance = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: true), batch);
        var std = engine.TensorSqrt(engine.TensorAddScalar(variance, Epsilon<T>(epsilon)));
        var xhat = engine.TensorDivide(centered, std);
        var meanGrad = engine.TensorDivideScalar(engine.ReduceSum(gradStandardized, new[] { 0 }, keepDims: true), batch);
        var meanGradXhat = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(gradStandardized, xhat), new[] { 0 }, keepDims: true), batch);
        var inner = engine.TensorSubtract(
            engine.TensorSubtract(gradStandardized, meanGrad), engine.TensorMultiply(xhat, meanGradXhat));
        return engine.TensorDivide(inner, std);
    }

    /// <summary>
    /// Numerically stable log-softmax along <paramref name="axis"/>, differentiably.
    /// </summary>
    /// <remarks>
    /// Computed as <c>x - (max + log(sum(exp(x - max))))</c>. The max subtraction is what keeps
    /// <c>exp</c> from overflowing; a naive <c>log(softmax(x))</c> overflows at the small
    /// temperatures these objectives use (MoCo's default is 0.07, so logits are scaled by ~14x).
    /// </remarks>
    internal static Tensor<T> LogSoftmax<T>(Tensor<T> logits, int axis)
    {
        var engine = AiDotNetEngine.Current;
        var max = engine.ReduceMax(logits, new[] { axis }, keepDims: true);
        var shifted = engine.TensorSubtract(logits, max);
        var sumExp = engine.ReduceSum(engine.TensorExp(shifted), new[] { axis }, keepDims: true);
        return engine.TensorSubtract(shifted, engine.TensorLog(sumExp));
    }

    /// <summary>
    /// Mean of the diagonal of a square <c>[n, n]</c> tensor, differentiably.
    /// </summary>
    /// <remarks>
    /// Extracted by multiplying with a constant identity mask and reducing, rather than indexing.
    /// Indexing would read values off the tape and sever the gradient — the exact mistake that made
    /// these objectives untrainable.
    /// </remarks>
    internal static Tensor<T> MeanDiagonal<T>(Tensor<T> square)
    {
        var engine = AiDotNetEngine.Current;
        int n = square.Shape[0];
        var identity = Identity<T>(n);
        var picked = engine.TensorMultiply(square, identity);
        var summed = engine.ReduceSum(picked, null, keepDims: false);
        return engine.TensorDivideScalar(summed, MathHelper.GetNumericOperations<T>().FromDouble(n));
    }

    /// <summary>
    /// Constant <c>[n, n]</c> identity. Not a parameter and never on the tape as a leaf to learn.
    /// </summary>
    internal static Tensor<T> Identity<T>(int n)
    {
        return AiDotNetEngine.Current.TensorEye<T>(n);
    }

    /// <summary>
    /// Scaled similarity matrix <c>a @ b^T / temperature</c>, optionally L2-normalized first.
    /// </summary>
    internal static Tensor<T> SimilarityMatrix<T>(Tensor<T> a, Tensor<T> b, double temperature, bool normalize)
    {
        var engine = AiDotNetEngine.Current;
        var left = normalize ? L2NormalizeRows(a) : a;
        var right = normalize ? L2NormalizeRows(b) : b;
        var logits = engine.TensorMatMul(left, engine.TensorTranspose(right));
        return engine.TensorMultiplyScalar(
            logits, MathHelper.GetNumericOperations<T>().FromDouble(1.0 / temperature));
    }
}
