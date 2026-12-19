using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection.Helpers;

/// <summary>
/// Engine-op building blocks of the small neural feature selectors trained by per-sample gradient descent:
/// column standardization, row splitting, vector-matrix products and outer products.
/// </summary>
internal static class NeuralSelectorOps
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
    /// Columns of x [n, p] centered and divided by the population standard deviation, using 1 for a column
    /// whose deviation is below 1e-10.
    /// </summary>
    public static Tensor<T> StandardizePopulation<T>(Tensor<T> x)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && x.Shape.Length == 2 && x.Shape[0] > 0 && x.Shape[1] > 0)
        {
            return StandardizeDirect(x, sample: false);
        }

        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0];
        int p = x.Shape[1];
        var centered = engine.TensorSubtract(x, engine.TensorBroadcastTo(engine.ReduceMean(x, new[] { 0 }, true), new[] { n, p }));
        return ZeroConstantColumns(x, engine.TensorDivide(centered, engine.TensorBroadcastTo(PopulationStdOrOne(centered), new[] { n, p })));
    }

    // A constant column (max = min) has zero deviation, but its rounded mean can differ from the entries and fake a
    // small variance that standardization blows up; such columns standardize to exactly zero.
    private static Tensor<T> ZeroConstantColumns<T>(Tensor<T> x, Tensor<T> standardized)
    {
        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0];
        int p = x.Shape[1];
        var constant = engine.TensorEquals(PreprocessingTensorOps.ColumnMax(x), PreprocessingTensorOps.ColumnMin(x));
        return engine.TensorWhere(
            engine.TensorBroadcastTo(engine.Reshape(constant, new[] { 1, p }), new[] { n, p }),
            engine.TensorZerosLike(standardized),
            standardized);
    }

    private static Tensor<T> StandardizeDirect<T>(Tensor<T> x, bool sample)
    {
        int n = x.Shape[0];
        int p = x.Shape[1];
        var result = new Tensor<T>(new[] { n, p });
        if (typeof(T) == typeof(double))
        {
            double[] mean = ArrayPool<double>.Shared.Rent(p);
            double[] invStd = ArrayPool<double>.Shared.Rent(p);
            bool[] constant = ArrayPool<bool>.Shared.Rent(p);
            try
            {
                Array.Clear(mean, 0, p);
                Array.Clear(invStd, 0, p);
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                double invN = 1.0 / n;
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * p;
                    for (int c = 0; c < p; c++) mean[c] += Unsafe.Add(ref xRef, rowOff + c);
                }

                // A column whose entries all equal its first entry has zero deviation, but the rounded mean of
                // such a column (ten copies of 0.1f, say) can differ from the entry and fake a small variance
                // that standardization would then blow up to about +-1. Such columns keep their zero output.
                for (int c = 0; c < p; c++) constant[c] = true;
                for (int r = 1; r < n; r++)
                {
                    int rowOff = r * p;
                    for (int c = 0; c < p; c++)
                    {
                        if (Unsafe.Add(ref xRef, rowOff + c) != Unsafe.Add(ref xRef, c)) constant[c] = false;
                    }
                }

                for (int c = 0; c < p; c++) mean[c] *= invN;
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * p;
                    for (int c = 0; c < p; c++)
                    {
                        double diff = Unsafe.Add(ref xRef, rowOff + c) - mean[c];
                        invStd[c] += diff * diff;
                    }
                }

                double denom = sample ? (n - 1) : n;
                double invDenom = 1.0 / denom;
                for (int c = 0; c < p; c++)
                {
                    double sd = Math.Sqrt(invStd[c] * invDenom);
                    invStd[c] = sample ? 1.0 / (sd + 1e-10) : (sd < 1e-10 ? 1.0 : 1.0 / sd);
                }

                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * p;
                    for (int c = 0; c < p; c++)
                    {
                        if (constant[c]) continue;
                        Unsafe.Add(ref dRef, rowOff + c) = (Unsafe.Add(ref xRef, rowOff + c) - mean[c]) * invStd[c];
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(mean);
                ArrayPool<double>.Shared.Return(invStd);
                ArrayPool<bool>.Shared.Return(constant);
            }
        }
        else
        {
            float[] mean = ArrayPool<float>.Shared.Rent(p);
            float[] invStd = ArrayPool<float>.Shared.Rent(p);
            bool[] constant = ArrayPool<bool>.Shared.Rent(p);
            try
            {
                Array.Clear(mean, 0, p);
                Array.Clear(invStd, 0, p);
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                float invN = 1.0f / n;
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * p;
                    for (int c = 0; c < p; c++) mean[c] += Unsafe.Add(ref xRef, rowOff + c);
                }

                // A column whose entries all equal its first entry has zero deviation, but the rounded mean of
                // such a column (ten copies of 0.1f, say) can differ from the entry and fake a small variance
                // that standardization would then blow up to about +-1. Such columns keep their zero output.
                for (int c = 0; c < p; c++) constant[c] = true;
                for (int r = 1; r < n; r++)
                {
                    int rowOff = r * p;
                    for (int c = 0; c < p; c++)
                    {
                        if (Unsafe.Add(ref xRef, rowOff + c) != Unsafe.Add(ref xRef, c)) constant[c] = false;
                    }
                }

                for (int c = 0; c < p; c++) mean[c] *= invN;
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * p;
                    for (int c = 0; c < p; c++)
                    {
                        float diff = Unsafe.Add(ref xRef, rowOff + c) - mean[c];
                        invStd[c] += diff * diff;
                    }
                }

                float invDenom = 1.0f / (sample ? (n - 1) : n);
                for (int c = 0; c < p; c++)
                {
                    float sd = (float)Math.Sqrt(invStd[c] * invDenom);
                    invStd[c] = sample ? 1.0f / (sd + 1e-10f) : (sd < 1e-10f ? 1.0f : 1.0f / sd);
                }

                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * p;
                    for (int c = 0; c < p; c++)
                    {
                        if (constant[c]) continue;
                        Unsafe.Add(ref dRef, rowOff + c) = (Unsafe.Add(ref xRef, rowOff + c) - mean[c]) * invStd[c];
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(mean);
                ArrayPool<float>.Shared.Return(invStd);
                ArrayPool<bool>.Shared.Return(constant);
            }
        }

        return result;
    }

    /// <summary>
    /// The population standard deviation [1, p] of every column of the centred <paramref name="centered"/> [n, p],
    /// with 1 for a column whose deviation is below 1e-10 (the smallest normal value in Half: 1e-10 itself is 0
    /// in Half, so a constant column kept std 0 and divided 0 by 0). Half and BFloat16 square in float, since a
    /// deviation of 256 already squares past 65504, and the 1e-10 guard is applied after the cast back.
    /// </summary>
    public static Tensor<T> PopulationStdOrOne<T>(Tensor<T> centered)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(centered) && centered.Shape.Length == 2 && centered.Shape[0] > 0 && centered.Shape[1] > 0)
        {
            int n = centered.Shape[0];
            int cols = centered.Shape[1];
            var result = new Tensor<T>(new[] { 1, cols });
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(centered.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                double invN = 1.0 / n;
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        double v = Unsafe.Add(ref xRef, rowOff + c);
                        Unsafe.Add(ref dRef, c) += v * v;
                    }
                }

                for (int c = 0; c < cols; c++)
                {
                    double sd = Math.Sqrt(Unsafe.Add(ref dRef, c) * invN);
                    Unsafe.Add(ref dRef, c) = sd < 1e-10 ? 1.0 : sd;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(centered.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                float invN = 1.0f / n;
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        float v = Unsafe.Add(ref xRef, rowOff + c);
                        Unsafe.Add(ref dRef, c) += v * v;
                    }
                }

                for (int c = 0; c < cols; c++)
                {
                    float sd = (float)Math.Sqrt(Unsafe.Add(ref dRef, c) * invN);
                    Unsafe.Add(ref dRef, c) = sd < 1e-10f ? 1.0f : sd;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int p = centered.Shape[1];
        var std = PreprocessingTensorOps.IsNarrowFloat<T>()
            ? engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(centered.Cast<float>()), new[] { 0 }, true)).Cast<T>()
            : engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(centered), new[] { 0 }, true));
        return engine.TensorWhere(
            engine.TensorLessThan(std, PreprocessingTensorOps.Tolerance<T>(1e-10)),
            PreprocessingTensorOps.Filled(new[] { 1, p }, ops.One),
            std);
    }

    /// <summary>
    /// Columns of x [n, p] centered and divided by (sample standard deviation + 1e-10). Half and BFloat16
    /// standardize in float, since squared deviations of representable data pass 65504.
    /// </summary>
    public static Tensor<T> StandardizeSample<T>(Tensor<T> x)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && x.Shape.Length == 2 && x.Shape[0] > 1 && x.Shape[1] > 0)
        {
            return StandardizeDirect(x, sample: true);
        }

        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return StandardizeSample(x.Cast<float>()).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        var centered = engine.TensorSubtract(x, engine.TensorBroadcastTo(engine.ReduceMean(x, new[] { 0 }, true), new[] { n, p }));
        var std = engine.TensorAddScalar(
            engine.TensorSqrt(engine.TensorDivideScalar(
                engine.ReduceSum(engine.TensorSquare(centered), new[] { 0 }, true), ops.FromDouble(n - 1))),
            PopulationSearchOps.Tiny<T>(1e-10));
        return ZeroConstantColumns(x, engine.TensorDivide(centered, engine.TensorBroadcastTo(std, new[] { n, p })));
    }

    /// <summary>The rows of x [n, p] as n tensors [p].</summary>
    public static Tensor<T>[] SplitRows<T>(Tensor<T> x)
    {
        int n = x.Shape[0];
        var rows = new Tensor<T>[n];
        if (CanUseDirectCpu<T>() && IsDense(x) && x.Shape.Length == 2)
        {
            int p = x.Shape[1];
            var src = x.AsSpan();
            for (int i = 0; i < n; i++)
            {
                var row = new Tensor<T>(new[] { p });
                if (p > 0) src.Slice(i * p, p).CopyTo(row.AsWritableSpan());
                rows[i] = row;
            }

            return rows;
        }

        for (int i = 0; i < n; i++)
            rows[i] = PopulationSearchOps.Row(x, i);
        return rows;
    }

    /// <summary>The elements of v [n] as n tensors [1].</summary>
    public static Tensor<T>[] SplitValues<T>(Tensor<T> v)
    {
        int n = v.Length;
        var values = new Tensor<T>[n];
        if (CanUseDirectCpu<T>() && IsDense(v))
        {
            ref T sRef = ref MemoryMarshal.GetReference(v.AsSpan());
            for (int i = 0; i < n; i++)
            {
                var elem = new Tensor<T>(new[] { 1 });
                MemoryMarshal.GetReference(elem.AsWritableSpan()) = Unsafe.Add(ref sRef, i);
                values[i] = elem;
            }

            return values;
        }

        for (int i = 0; i < n; i++)
            values[i] = PopulationSearchOps.At(v, i);
        return values;
    }

    /// <summary>v W for v [m] and W [m, k] ([k]).</summary>
    public static Tensor<T> VecMat<T>(Tensor<T> v, Tensor<T> w)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Reshape(engine.TensorMatMul(engine.Reshape(v, new[] { 1, v.Length }), w), new[] { w.Shape[1] });
    }

    /// <summary>W v for W [m, k] and v [k] ([m]).</summary>
    public static Tensor<T> MatVec<T>(Tensor<T> w, Tensor<T> v)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Reshape(engine.TensorMatMul(w, engine.Reshape(v, new[] { v.Length, 1 })), new[] { w.Shape[0] });
    }

    /// <summary>The outer product a b^T of a [m] and b [k] ([m, k]).</summary>
    public static Tensor<T> Outer<T>(Tensor<T> a, Tensor<T> b)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorMatMul(engine.Reshape(a, new[] { a.Length, 1 }), engine.Reshape(b, new[] { 1, b.Length }));
    }

    /// <summary>w - rate * gradient.</summary>
    public static Tensor<T> Step<T>(Tensor<T> w, Tensor<T> gradient, T rate)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(w) && IsDense(gradient) && w.Length == gradient.Length)
        {
            int len = w.Length;
            var result = new Tensor<T>(w.Shape.ToArray());
            if (typeof(T) == typeof(double))
            {
                double lr = Unsafe.As<T, double>(ref rate);
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(w.AsSpan()));
                ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradient.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < len; i++)
                {
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref wRef, i) - lr * Unsafe.Add(ref gRef, i);
                }
            }
            else
            {
                float lr = Unsafe.As<T, float>(ref rate);
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(w.AsSpan()));
                ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradient.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < len; i++)
                {
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref wRef, i) - lr * Unsafe.Add(ref gRef, i);
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        return engine.TensorSubtract(w, engine.TensorMultiplyScalar(gradient, rate));
    }

    /// <summary>Uniform draws of the given shape mapped to [-scale, scale).</summary>
    public static Tensor<T> SymmetricUniform<T>(Random random, double scale, params int[] shape)
    {
        if (CanUseDirectCpuReal<T>())
        {
            var result = new Tensor<T>(shape);
            int total = result.Length;
            if (total > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    double twoScale = 2.0 * scale;
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        Unsafe.Add(ref dRef, i) = random.NextDouble() * twoScale - scale;
                    }
                }
                else
                {
                    float twoScale = (float)(2.0 * scale);
                    float scaleF = (float)scale;
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        Unsafe.Add(ref dRef, i) = (float)random.NextDouble() * twoScale - scaleF;
                    }
                }
            }

            return result;
        }

        return PopulationSearchOps.Affine(PopulationSearchOps.Uniform<T>(random, shape), 2 * scale, -scale);
    }
}
