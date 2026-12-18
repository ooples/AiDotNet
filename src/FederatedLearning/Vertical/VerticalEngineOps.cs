using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.FederatedLearning.Vertical;

/// <summary>
/// Whole-tensor building blocks for the small dense networks used by the vertical FL parties
/// (row-major flat storage, as the original per-element loops read it).
/// </summary>
internal static class VerticalEngineOps
{
    private static bool IsDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>a[m,k] * b[k,n].</summary>
    internal static Tensor<T> MatMul<T>(Tensor<T> a, Tensor<T> b, int m, int k, int n)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorMatMul(Rows(a, m, k), Rows(b, k, n));
    }

    /// <summary>a[m,k]^T * b[m,n], a <c>[k, n]</c> result.</summary>
    internal static Tensor<T> MatMulTransposeA<T>(Tensor<T> a, Tensor<T> b, int m, int k, int n)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorMatMul(engine.TensorTranspose(Rows(a, m, k)), Rows(b, m, n));
    }

    /// <summary>a[m,k] * b[n,k]^T, a <c>[m, n]</c> result.</summary>
    internal static Tensor<T> MatMulTransposeB<T>(Tensor<T> a, Tensor<T> b, int m, int k, int n)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorMatMul(Rows(a, m, k), engine.TensorTranspose(Rows(b, n, k)));
    }

    /// <summary>tensor[b, d] + bias[d] for every row b.</summary>
    internal static Tensor<T> AddBias<T>(Tensor<T> tensor, Tensor<T> bias, int batchSize, int dim)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(tensor) && IsDirectTensor(bias)
            && batchSize >= 0 && dim >= 0
            && (long)batchSize * dim <= tensor.Length && dim <= bias.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { batchSize, dim });
            if (batchSize == 0 || dim == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tensor.AsSpan()));
                ref double b = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bias.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < batchSize; r++)
                {
                    int rowOff = r * dim;
                    for (int c = 0; c < dim; c++)
                    {
                        Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) + Unsafe.Add(ref b, c);
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tensor.AsSpan()));
                ref float b = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bias.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < batchSize; r++)
                {
                    int rowOff = r * dim;
                    for (int c = 0; c < dim; c++)
                    {
                        Unsafe.Add(ref dst, rowOff + c) = Unsafe.Add(ref src, rowOff + c) + Unsafe.Add(ref b, c);
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var tiled = engine.TensorTile(Rows(bias, 1, dim), new[] { batchSize, 1 });
        return engine.TensorAdd(Rows(tensor, batchSize, dim), tiled);
    }

    /// <summary>Negative entries become zero; NaN is kept.</summary>
    internal static Tensor<T> Relu<T>(Tensor<T> tensor)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(tensor)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(tensor.Shape.ToArray());
            int n = tensor.Length;
            if (n == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tensor.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, i) = v < 0.0 ? 0.0 : v;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tensor.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    Unsafe.Add(ref dst, i) = v < 0.0f ? 0.0f : v;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var negative = engine.TensorLessThan(tensor, numOps.Zero);
        return engine.TensorWhere(negative, new Tensor<T>(tensor.Shape.ToArray()), tensor);
    }

    /// <summary>
    /// Zeroes the gradient where the activation is not positive. A NaN activation zeroes the gradient
    /// when <paramref name="zeroWhereActivationIsNaN"/> is set and keeps it otherwise.
    /// </summary>
    internal static Tensor<T> ReluGradient<T>(Tensor<T> grad, Tensor<T> activation, bool zeroWhereActivationIsNaN)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(grad) && IsDirectTensor(activation)
            && grad.Length == activation.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(grad.Shape.ToArray());
            int n = grad.Length;
            if (n == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double g = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(grad.AsSpan()));
                ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(activation.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                if (zeroWhereActivationIsNaN)
                {
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = Unsafe.Add(ref a, i) > 0.0 ? Unsafe.Add(ref g, i) : 0.0;
                    }
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = Unsafe.Add(ref a, i) <= 0.0 ? 0.0 : Unsafe.Add(ref g, i);
                    }
                }
            }
            else
            {
                ref float g = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(grad.AsSpan()));
                ref float a = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(activation.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                if (zeroWhereActivationIsNaN)
                {
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = Unsafe.Add(ref a, i) > 0.0f ? Unsafe.Add(ref g, i) : 0.0f;
                    }
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dst, i) = Unsafe.Add(ref a, i) <= 0.0f ? 0.0f : Unsafe.Add(ref g, i);
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var zeros = new Tensor<T>(grad.Shape.ToArray());
        var act = activation.Reshape(grad.Shape.ToArray());
        if (zeroWhereActivationIsNaN)
        {
            // keep only where activation > 0
            return engine.TensorWhere(engine.TensorGreaterThan(act, numOps.Zero), grad, zeros);
        }

        // zero only where activation <= 0
        return engine.TensorWhere(engine.TensorLessEqual(act, new Tensor<T>(grad.Shape.ToArray())), zeros, grad);
    }

    /// <summary>Column sums of a <c>[batchSize, dim]</c> tensor.</summary>
    internal static Tensor<T> SumOverBatch<T>(Tensor<T> tensor, int batchSize, int dim)
    {
        if (IsDirectCpu<T>() && IsDirectTensor(tensor)
            && batchSize >= 0 && dim >= 0 && (long)batchSize * dim <= tensor.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { dim });
            if (batchSize == 0 || dim == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tensor.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < batchSize; r++)
                {
                    int rowOff = r * dim;
                    for (int c = 0; c < dim; c++)
                    {
                        Unsafe.Add(ref dst, c) += Unsafe.Add(ref src, rowOff + c);
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tensor.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < batchSize; r++)
                {
                    int rowOff = r * dim;
                    for (int c = 0; c < dim; c++)
                    {
                        Unsafe.Add(ref dst, c) += Unsafe.Add(ref src, rowOff + c);
                    }
                }
            }

            return result;
        }

        return AiDotNetEngine.Current.ReduceSum(Rows(tensor, batchSize, dim), new[] { 0 }, false);
    }

    /// <summary>param -= lr * grad, written into <paramref name="param"/> (its storage is shared with callers).</summary>
    internal static void UpdateInPlace<T>(Tensor<T> param, Tensor<T> grad, double lr)
    {
        int total = param.Length;
        if (IsDirectCpu<T>() && IsDirectTensor(param) && IsDirectTensor(grad)
            && grad.Length >= total
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (total > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double p = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(param.AsWritableSpan()));
                    ref double g = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(grad.AsSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        Unsafe.Add(ref p, i) -= lr * Unsafe.Add(ref g, i);
                    }
                }
                else
                {
                    float lrf = (float)lr;
                    ref float p = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(param.AsWritableSpan()));
                    ref float g = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(grad.AsSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        Unsafe.Add(ref p, i) -= lrf * Unsafe.Add(ref g, i);
                    }
                }
            }

            param.MarkModified();
            return;
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var flatGrad = engine.TensorSlice(grad.Reshape(new[] { grad.Length }), new[] { 0 }, new[] { total });
        var updated = engine.TensorSubtract(param.Reshape(new[] { total }), engine.TensorMultiplyScalar(flatGrad, numOps.FromDouble(lr)));
        updated.AsSpan().CopyTo(param.AsWritableSpan());
        param.MarkModified();
    }

    /// <summary>The first <c>rows * cols</c> entries of <paramref name="tensor"/> as a new <c>[rows, cols]</c> tensor.</summary>
    internal static Tensor<T> Rows<T>(Tensor<T> tensor, int rows, int cols)
    {
        int count = rows * cols;
        if (tensor.Length == count)
        {
            return tensor.Reshape(new[] { rows, cols });
        }

        var engine = AiDotNetEngine.Current;
        return engine.TensorSlice(tensor.Reshape(new[] { tensor.Length }), new[] { 0 }, new[] { count }).Reshape(new[] { rows, cols });
    }
}
