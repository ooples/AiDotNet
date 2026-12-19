using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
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
    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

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

    private static float FloatEpsilon(double epsilon)
    {
        float value = (float)epsilon;
        if (value >= epsilon * 0.5)
        {
            return value;
        }

        return 1.17549435e-38f;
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
        if (CanUseDirectCpuReal<T>() && IsDense(x) && x.Shape.Length >= 1)
        {
            int rank = x.Shape.Length;
            int cols = x.Shape[rank - 1];
            if (cols > 0 && x.Length > 0)
            {
                int rows = x.Length / cols;
                var result = new Tensor<T>(x.Shape.ToArray());
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    NormalizeRowsDouble(ref sRef, ref dRef, rows, cols, epsilon);
                }
                else
                {
                    float eps = FloatEpsilon(epsilon);
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    NormalizeRowsFloat(ref sRef, ref dRef, rows, cols, eps);
                }

                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var squared = engine.TensorMultiply(x, x);
        var sumSq = engine.ReduceSum(squared, new[] { x.Shape.Length - 1 }, keepDims: true);
        var safe = engine.TensorAddScalar(sumSq, Epsilon<T>(epsilon));
        var norm = engine.TensorSqrt(safe);
        // norm is [rows, 1] against x's [rows, cols]; this engine does not broadcast implicitly.
        return engine.TensorDivide(x, norm);
    }

    private static void NormalizeRowsDouble(ref double sRef, ref double dRef, int rows, int cols, double eps)
    {
        for (int r = 0; r < rows; r++)
        {
            int off = r * cols;
            double sumSq = 0.0;
            for (int c = 0; c < cols; c++)
            {
                double v = Unsafe.Add(ref sRef, off + c);
                sumSq += v * v;
            }

            double invNorm = 1.0 / Math.Sqrt(sumSq + eps);
            for (int c = 0; c < cols; c++)
            {
                Unsafe.Add(ref dRef, off + c) = Unsafe.Add(ref sRef, off + c) * invNorm;
            }
        }
    }

    private static void NormalizeRowsFloat(ref float sRef, ref float dRef, int rows, int cols, float eps)
    {
        for (int r = 0; r < rows; r++)
        {
            int off = r * cols;
            double sumSq = 0.0;
            for (int c = 0; c < cols; c++)
            {
                double v = Unsafe.Add(ref sRef, off + c); // widen before squaring: 1e20f^2 overflows float
                sumSq += v * v;
            }

            float invNorm = (float)(1.0 / Math.Sqrt(sumSq + eps));
            for (int c = 0; c < cols; c++)
            {
                Unsafe.Add(ref dRef, off + c) = Unsafe.Add(ref sRef, off + c) * invNorm;
            }
        }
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
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(gradNormalized)
            && x.Shape.Length == 2 && gradNormalized.Shape.Length == 2
            && x.Shape[0] == gradNormalized.Shape[0] && x.Shape[1] == gradNormalized.Shape[1]
            && x.Length > 0)
        {
            int rows = x.Shape[0];
            int cols = x.Shape[1];
            var result = new Tensor<T>(new[] { rows, cols });
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradNormalized.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    double sumSq = 0.0;
                    double dotGX = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        double xv = Unsafe.Add(ref xRef, off + c);
                        double gv = Unsafe.Add(ref gRef, off + c);
                        sumSq += xv * xv;
                        dotGX += gv * xv;
                    }

                    double invNorm = 1.0 / Math.Sqrt(sumSq + epsilon);
                    double coeff = dotGX * invNorm * invNorm;
                    for (int c = 0; c < cols; c++)
                    {
                        Unsafe.Add(ref dRef, off + c) = (Unsafe.Add(ref gRef, off + c) - Unsafe.Add(ref xRef, off + c) * coeff) * invNorm;
                    }
                }
            }
            else
            {
                double eps = FloatEpsilon(epsilon);
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradNormalized.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    double sumSq = 0.0;
                    double dotGX = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        double xv = Unsafe.Add(ref xRef, off + c);
                        double gv = Unsafe.Add(ref gRef, off + c);
                        sumSq += xv * xv;
                        dotGX += gv * xv;
                    }

                    double invNorm = 1.0 / Math.Sqrt(sumSq + eps);
                    double coeff = dotGX * invNorm * invNorm;
                    for (int c = 0; c < cols; c++)
                    {
                        Unsafe.Add(ref dRef, off + c) = (float)((Unsafe.Add(ref gRef, off + c) - Unsafe.Add(ref xRef, off + c) * coeff) * invNorm);
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var sumSqT = engine.ReduceSum(engine.TensorMultiply(x, x), new[] { 1 }, keepDims: true);
        var norm = engine.TensorSqrt(engine.TensorAddScalar(sumSqT, Epsilon<T>(epsilon)));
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
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(gradStandardized)
            && x.Shape.Length == 2 && gradStandardized.Shape.Length == 2
            && x.Shape[0] == gradStandardized.Shape[0] && x.Shape[1] == gradStandardized.Shape[1]
            && x.Shape[0] > 0 && x.Shape[1] > 0)
        {
            int batch = x.Shape[0];
            int cols = x.Shape[1];
            double invBatch = 1.0 / batch;
            var result = new Tensor<T>(new[] { batch, cols });
            double[] mean = ArrayPool<double>.Shared.Rent(cols);
            double[] invStd = ArrayPool<double>.Shared.Rent(cols);
            double[] meanG = ArrayPool<double>.Shared.Rent(cols);
            double[] meanGXh = ArrayPool<double>.Shared.Rent(cols);
            try
            {
                Array.Clear(mean, 0, cols);
                Array.Clear(invStd, 0, cols);
                Array.Clear(meanG, 0, cols);
                Array.Clear(meanGXh, 0, cols);

                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradStandardized.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                    for (int r = 0; r < batch; r++)
                    {
                        int off = r * cols;
                        for (int c = 0; c < cols; c++)
                        {
                            mean[c] += Unsafe.Add(ref xRef, off + c);
                            meanG[c] += Unsafe.Add(ref gRef, off + c);
                        }
                    }

                    for (int c = 0; c < cols; c++)
                    {
                        mean[c] *= invBatch;
                        meanG[c] *= invBatch;
                    }

                    for (int r = 0; r < batch; r++)
                    {
                        int off = r * cols;
                        for (int c = 0; c < cols; c++)
                        {
                            double diff = Unsafe.Add(ref xRef, off + c) - mean[c];
                            invStd[c] += diff * diff;
                            meanGXh[c] += Unsafe.Add(ref gRef, off + c) * diff;
                        }
                    }

                    for (int c = 0; c < cols; c++)
                    {
                        double istd = 1.0 / Math.Sqrt(invStd[c] * invBatch + epsilon);
                        invStd[c] = istd;
                        meanGXh[c] = meanGXh[c] * invBatch * istd * istd;
                    }

                    for (int r = 0; r < batch; r++)
                    {
                        int off = r * cols;
                        for (int c = 0; c < cols; c++)
                        {
                            double diff = Unsafe.Add(ref xRef, off + c) - mean[c];
                            Unsafe.Add(ref dRef, off + c) = (Unsafe.Add(ref gRef, off + c) - meanG[c] - diff * meanGXh[c]) * invStd[c];
                        }
                    }
                }
                else
                {
                    double eps = FloatEpsilon(epsilon);
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                    ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradStandardized.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                    for (int r = 0; r < batch; r++)
                    {
                        int off = r * cols;
                        for (int c = 0; c < cols; c++)
                        {
                            mean[c] += Unsafe.Add(ref xRef, off + c);
                            meanG[c] += Unsafe.Add(ref gRef, off + c);
                        }
                    }

                    for (int c = 0; c < cols; c++)
                    {
                        mean[c] *= invBatch;
                        meanG[c] *= invBatch;
                    }

                    for (int r = 0; r < batch; r++)
                    {
                        int off = r * cols;
                        for (int c = 0; c < cols; c++)
                        {
                            double diff = Unsafe.Add(ref xRef, off + c) - mean[c];
                            invStd[c] += diff * diff;
                            meanGXh[c] += Unsafe.Add(ref gRef, off + c) * diff;
                        }
                    }

                    for (int c = 0; c < cols; c++)
                    {
                        double istd = 1.0 / Math.Sqrt(invStd[c] * invBatch + eps);
                        invStd[c] = istd;
                        meanGXh[c] = meanGXh[c] * invBatch * istd * istd;
                    }

                    for (int r = 0; r < batch; r++)
                    {
                        int off = r * cols;
                        for (int c = 0; c < cols; c++)
                        {
                            double diff = Unsafe.Add(ref xRef, off + c) - mean[c];
                            Unsafe.Add(ref dRef, off + c) = (float)((Unsafe.Add(ref gRef, off + c) - meanG[c] - diff * meanGXh[c]) * invStd[c]);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(mean);
                ArrayPool<double>.Shared.Return(invStd);
                ArrayPool<double>.Shared.Return(meanG);
                ArrayPool<double>.Shared.Return(meanGXh);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var batchT = ops.FromDouble(x.Shape[0]);
        var meanT = engine.TensorDivideScalar(engine.ReduceSum(x, new[] { 0 }, keepDims: true), batchT);
        var centered = engine.TensorSubtract(x, meanT);
        var variance = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: true), batchT);
        var std = engine.TensorSqrt(engine.TensorAddScalar(variance, Epsilon<T>(epsilon)));
        var xhat = engine.TensorDivide(centered, std);
        var meanGrad = engine.TensorDivideScalar(engine.ReduceSum(gradStandardized, new[] { 0 }, keepDims: true), batchT);
        var meanGradXhat = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(gradStandardized, xhat), new[] { 0 }, keepDims: true), batchT);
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
        if (CanUseDirectCpuReal<T>() && IsDense(logits) && logits.Shape.Length >= 1 && logits.Length > 0)
        {
            int rank = logits.Shape.Length;
            if (axis >= 0 && axis < rank)
            {
                int axisSize = logits.Shape[axis];
                int inner = 1;
                for (int i = axis + 1; i < rank; i++) inner *= logits.Shape[i];
                int outer = logits.Length / (axisSize * inner);
                var result = new Tensor<T>(logits.Shape.ToArray());

                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    if (inner == 1)
                    {
                        for (int o = 0; o < outer; o++)
                        {
                            int off = o * axisSize;
                            double max = Unsafe.Add(ref sRef, off);
                            for (int a = 1; a < axisSize; a++)
                            {
                                double v = Unsafe.Add(ref sRef, off + a);
                                if (v > max) max = v;
                            }

                            double sumExp = 0.0;
                            for (int a = 0; a < axisSize; a++)
                            {
                                sumExp += Math.Exp(Unsafe.Add(ref sRef, off + a) - max);
                            }

                            // (value - max) - log(sumExp): folding log(sumExp) into max first rounds it away
                            // for a large common offset ([1e20, 1e20] would give [0, 0] instead of -log 2).
                            double logCorrection = Math.Log(sumExp);
                            for (int a = 0; a < axisSize; a++)
                            {
                                Unsafe.Add(ref dRef, off + a) = (Unsafe.Add(ref sRef, off + a) - max) - logCorrection;
                            }
                        }
                    }
                    else
                    {
                        double[] maxBuf = ArrayPool<double>.Shared.Rent(inner);
                        double[] sumBuf = ArrayPool<double>.Shared.Rent(inner);
                        try
                        {
                            int stride = axisSize * inner;
                            for (int o = 0; o < outer; o++)
                            {
                                int baseOff = o * stride;
                                for (int i = 0; i < inner; i++) maxBuf[i] = Unsafe.Add(ref sRef, baseOff + i);
                                for (int a = 1; a < axisSize; a++)
                                {
                                    int off = baseOff + a * inner;
                                    for (int i = 0; i < inner; i++)
                                    {
                                        double v = Unsafe.Add(ref sRef, off + i);
                                        if (v > maxBuf[i]) maxBuf[i] = v;
                                    }
                                }

                                Array.Clear(sumBuf, 0, inner);
                                for (int a = 0; a < axisSize; a++)
                                {
                                    int off = baseOff + a * inner;
                                    for (int i = 0; i < inner; i++)
                                    {
                                        sumBuf[i] += Math.Exp(Unsafe.Add(ref sRef, off + i) - maxBuf[i]);
                                    }
                                }

                                // Keep the max in maxBuf and the log correction in sumBuf: (value - max) - log(sum).
                                for (int i = 0; i < inner; i++) sumBuf[i] = Math.Log(sumBuf[i]);
                                for (int a = 0; a < axisSize; a++)
                                {
                                    int off = baseOff + a * inner;
                                    for (int i = 0; i < inner; i++)
                                    {
                                        Unsafe.Add(ref dRef, off + i) = (Unsafe.Add(ref sRef, off + i) - maxBuf[i]) - sumBuf[i];
                                    }
                                }
                            }
                        }
                        finally
                        {
                            ArrayPool<double>.Shared.Return(maxBuf);
                            ArrayPool<double>.Shared.Return(sumBuf);
                        }
                    }
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    if (inner == 1)
                    {
                        for (int o = 0; o < outer; o++)
                        {
                            int off = o * axisSize;
                            double max = Unsafe.Add(ref sRef, off);
                            for (int a = 1; a < axisSize; a++)
                            {
                                double v = Unsafe.Add(ref sRef, off + a);
                                if (v > max) max = v;
                            }

                            double sumExp = 0.0;
                            for (int a = 0; a < axisSize; a++)
                            {
                                sumExp += Math.Exp(Unsafe.Add(ref sRef, off + a) - max);
                            }

                            double logCorrection = Math.Log(sumExp);
                            for (int a = 0; a < axisSize; a++)
                            {
                                Unsafe.Add(ref dRef, off + a) = (float)((Unsafe.Add(ref sRef, off + a) - max) - logCorrection);
                            }
                        }
                    }
                    else
                    {
                        double[] maxBuf = ArrayPool<double>.Shared.Rent(inner);
                        double[] sumBuf = ArrayPool<double>.Shared.Rent(inner);
                        try
                        {
                            int stride = axisSize * inner;
                            for (int o = 0; o < outer; o++)
                            {
                                int baseOff = o * stride;
                                for (int i = 0; i < inner; i++) maxBuf[i] = Unsafe.Add(ref sRef, baseOff + i);
                                for (int a = 1; a < axisSize; a++)
                                {
                                    int off = baseOff + a * inner;
                                    for (int i = 0; i < inner; i++)
                                    {
                                        double v = Unsafe.Add(ref sRef, off + i);
                                        if (v > maxBuf[i]) maxBuf[i] = v;
                                    }
                                }

                                Array.Clear(sumBuf, 0, inner);
                                for (int a = 0; a < axisSize; a++)
                                {
                                    int off = baseOff + a * inner;
                                    for (int i = 0; i < inner; i++)
                                    {
                                        sumBuf[i] += Math.Exp(Unsafe.Add(ref sRef, off + i) - maxBuf[i]);
                                    }
                                }

                                // Keep the max in maxBuf and the log correction in sumBuf: (value - max) - log(sum).
                                for (int i = 0; i < inner; i++) sumBuf[i] = Math.Log(sumBuf[i]);
                                for (int a = 0; a < axisSize; a++)
                                {
                                    int off = baseOff + a * inner;
                                    for (int i = 0; i < inner; i++)
                                    {
                                        Unsafe.Add(ref dRef, off + i) = (float)((Unsafe.Add(ref sRef, off + i) - maxBuf[i]) - sumBuf[i]);
                                    }
                                }
                            }
                        }
                        finally
                        {
                            ArrayPool<double>.Shared.Return(maxBuf);
                            ArrayPool<double>.Shared.Return(sumBuf);
                        }
                    }
                }

                return result;
            }
        }

        var engine = AiDotNetEngine.Current;
        var maxT = engine.ReduceMax(logits, new[] { axis }, keepDims: true);
        var shifted = engine.TensorSubtract(logits, maxT);
        var sumExpT = engine.ReduceSum(engine.TensorExp(shifted), new[] { axis }, keepDims: true);
        return engine.TensorSubtract(shifted, engine.TensorLog(sumExpT));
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
        if (CanUseDirectCpuReal<T>() && IsDense(square) && square.Shape.Length == 2
            && square.Shape[0] == square.Shape[1] && square.Shape[0] > 0)
        {
            int n = square.Shape[0];
            var result = new Tensor<T>(Array.Empty<int>());
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(square.AsSpan()));
                double sum = 0.0;
                int stride = n + 1;
                for (int i = 0; i < n; i++) sum += Unsafe.Add(ref sRef, i * stride);
                Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = sum / n;
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(square.AsSpan()));
                double sum = 0.0;
                int stride = n + 1;
                for (int i = 0; i < n; i++) sum += Unsafe.Add(ref sRef, i * stride);
                Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = (float)(sum / n);
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        int dim = square.Shape[0];
        var identity = Identity<T>(dim);
        var picked = engine.TensorMultiply(square, identity);
        var summed = engine.ReduceSum(picked, null, keepDims: false);
        return engine.TensorDivideScalar(summed, MathHelper.GetNumericOperations<T>().FromDouble(dim));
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
        if (CanUseDirectCpuReal<T>() && IsDense(a) && IsDense(b)
            && a.Shape.Length == 2 && b.Shape.Length == 2
            && a.Shape[1] == b.Shape[1] && a.Shape[0] > 0 && b.Shape[0] > 0 && a.Shape[1] > 0)
        {
            int m = a.Shape[0];
            int n = b.Shape[0];
            int k = a.Shape[1];
            double invTemp = 1.0 / temperature;
            // Inverse temperature is applied to the matrix product, as on the engine path: folding it into an
            // operand first can overflow (a = 1e38f with temperature 0.1) even though the final logit is finite.
            var leftOperand = normalize ? new Tensor<T>(new[] { m, k }) : a;
            var rightTrans = new Tensor<T>(new[] { k, n });
            Tensor<T> product;
            if (typeof(T) == typeof(double))
            {
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rightTrans.AsWritableSpan()));
                if (normalize)
                {
                    ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(leftOperand.AsWritableSpan()));
                    for (int i = 0; i < m; i++)
                    {
                        int off = i * k;
                        double sumSq = 0.0;
                        for (int t = 0; t < k; t++) { double v = Unsafe.Add(ref aRef, off + t); sumSq += v * v; }
                        double invNorm = 1.0 / Math.Sqrt(sumSq + 1e-12);
                        for (int t = 0; t < k; t++) Unsafe.Add(ref lRef, off + t) = Unsafe.Add(ref aRef, off + t) * invNorm;
                    }

                    for (int j = 0; j < n; j++)
                    {
                        int off = j * k;
                        double sumSq = 0.0;
                        for (int t = 0; t < k; t++) { double v = Unsafe.Add(ref bRef, off + t); sumSq += v * v; }
                        double invNorm = 1.0 / Math.Sqrt(sumSq + 1e-12);
                        for (int t = 0; t < k; t++) Unsafe.Add(ref rRef, t * n + j) = Unsafe.Add(ref bRef, off + t) * invNorm;
                    }
                }
                else
                {
                    for (int j = 0; j < n; j++)
                    {
                        int off = j * k;
                        for (int t = 0; t < k; t++) Unsafe.Add(ref rRef, t * n + j) = Unsafe.Add(ref bRef, off + t);
                    }
                }

                product = engine.TensorMatMul(leftOperand, rightTrans);
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(product.AsWritableSpan()));
                int mn = m * n;
                for (int i = 0; i < mn; i++) Unsafe.Add(ref pRef, i) *= invTemp;
            }
            else
            {
                float eps = FloatEpsilon(1e-12);
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rightTrans.AsWritableSpan()));
                if (normalize)
                {
                    ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(leftOperand.AsWritableSpan()));
                    for (int i = 0; i < m; i++)
                    {
                        int off = i * k;
                        double sumSq = 0.0;
                        for (int t = 0; t < k; t++) { double v = Unsafe.Add(ref aRef, off + t); sumSq += v * v; }
                        float invNorm = (float)(1.0 / Math.Sqrt(sumSq + eps));
                        for (int t = 0; t < k; t++) Unsafe.Add(ref lRef, off + t) = Unsafe.Add(ref aRef, off + t) * invNorm;
                    }

                    for (int j = 0; j < n; j++)
                    {
                        int off = j * k;
                        double sumSq = 0.0;
                        for (int t = 0; t < k; t++) { double v = Unsafe.Add(ref bRef, off + t); sumSq += v * v; }
                        float invNorm = (float)(1.0 / Math.Sqrt(sumSq + eps));
                        for (int t = 0; t < k; t++) Unsafe.Add(ref rRef, t * n + j) = Unsafe.Add(ref bRef, off + t) * invNorm;
                    }
                }
                else
                {
                    for (int j = 0; j < n; j++)
                    {
                        int off = j * k;
                        for (int t = 0; t < k; t++) Unsafe.Add(ref rRef, t * n + j) = Unsafe.Add(ref bRef, off + t);
                    }
                }

                product = engine.TensorMatMul(leftOperand, rightTrans);
                float invTempF = (float)invTemp;
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(product.AsWritableSpan()));
                int mn = m * n;
                for (int i = 0; i < mn; i++) Unsafe.Add(ref pRef, i) *= invTempF;
            }

            return product;
        }

        var left = normalize ? L2NormalizeRows(a) : a;
        var right = normalize ? L2NormalizeRows(b) : b;
        var logits = engine.TensorMatMul(left, engine.TensorTranspose(right));
        return engine.TensorMultiplyScalar(
            logits, MathHelper.GetNumericOperations<T>().FromDouble(1.0 / temperature));
    }
}
