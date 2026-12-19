using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection.Helpers;

/// <summary>
/// Engine-op FastICA (Hyvarinen 1999) for the ICA-based feature selectors: PCA whitening and the deflation
/// scheme of one-unit fixed-point iterations with the tanh contrast.
/// </summary>
internal static class FastIcaOps
{
    private static bool CanUseDirectCpuReal<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// PCA whitening of the centered data [n, p] to <paramref name="dimensions"/> dimensions: z = x K with
    /// K = E D^(-1/2) [p, d] from the top eigenpairs of the covariance x^T x / n, so z has identity covariance.
    /// Directions without variance are dropped (numpy.linalg.matrix_rank's cutoff, largest eigenvalue * p * eps):
    /// flooring their eigenvalue instead gave a constant feature a whitening gain of 1e5. d is therefore at most
    /// <paramref name="dimensions"/> and is the column count of the result; it is 0 for constant data.
    /// Half and BFloat16 whiten in float, since the covariance of representable data passes 65504.
    /// </summary>
    public static Tensor<T> Whiten<T>(Tensor<T> centered, int dimensions, out Tensor<T> whitening)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(centered) && centered.Shape.Length == 2 && centered.Shape[0] > 0 && centered.Shape[1] > 0)
        {
            return WhitenDirect(centered, dimensions, out whitening);
        }

        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            var wide = Whiten(centered.Cast<float>(), dimensions, out var wideWhitening);
            whitening = wideWhitening.Cast<T>();
            return wide.Cast<T>();
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = centered.Shape[0];
        int p = centered.Shape[1];
        // divided by sqrt(n) before the product, which keeps x^T x / n finite where x^T x is not
        var scaled = engine.TensorDivideScalar(centered, ops.FromDouble(Math.Sqrt(n)));
        var covariance = engine.TensorMatMul(engine.TensorTranspose(scaled), scaled);
        var vectors = FeatureSelectionTensorOps.TopEigenpairs(covariance, dimensions, out var values);

        // values are in descending order, so the retained directions are a prefix
        double largest = values.Length > 0 ? Math.Max(ops.ToDouble(values[0]), 0.0) : 0.0;
        double epsilon = typeof(T) == typeof(float) ? 1.1920928955078125e-7 : 2.220446049250313e-16;
        var retained = PreprocessingTensorOps.MaskPositions(
            engine.TensorGreaterThan(values, ops.FromDouble(largest * Math.Max(p, 1) * epsilon)));
        int d = retained.Length;
        if (d == 0)
        {
            whitening = new Tensor<T>(new[] { p, 0 });
            return new Tensor<T>(new[] { n, 0 });
        }

        if (d < values.Length)
        {
            var keep = new Tensor<int>(retained, new[] { d });
            values = engine.TensorIndexSelect(values, keep, 0);
            vectors = engine.TensorIndexSelect(vectors, keep, 1);
        }

        var inverseRoot = engine.TensorDivide(
            PreprocessingTensorOps.Filled(new[] { d }, ops.One), engine.TensorSqrt(values));
        whitening = engine.TensorMultiply(
            vectors, engine.TensorBroadcastTo(engine.Reshape(inverseRoot, new[] { 1, d }), new[] { p, d }));
        return engine.TensorMatMul(centered, whitening);
    }

    private static Tensor<T> WhitenDirect<T>(Tensor<T> centered, int dimensions, out Tensor<T> whitening)
    {
        int n = centered.Shape[0];
        int p = centered.Shape[1];
        var covariance = new Tensor<T>(new[] { p, p });

        if (typeof(T) == typeof(double))
        {
            double invSqrtN = 1.0 / Math.Sqrt(n);
            ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(centered.AsSpan()));
            ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(covariance.AsWritableSpan()));
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                for (int a = 0; a < p; a++)
                {
                    double xa = Unsafe.Add(ref xRef, rowOff + a) * invSqrtN;
                    int covOff = a * p;
                    for (int b = a; b < p; b++)
                    {
                        Unsafe.Add(ref cRef, covOff + b) += xa * (Unsafe.Add(ref xRef, rowOff + b) * invSqrtN);
                    }
                }
            }

            for (int a = 0; a < p; a++)
            {
                for (int b = 0; b < a; b++)
                {
                    Unsafe.Add(ref cRef, a * p + b) = Unsafe.Add(ref cRef, b * p + a);
                }
            }

            var vectors = FeatureSelectionTensorOps.TopEigenpairs(covariance, dimensions, out var values);
            int numVals = values.Length;
            ref double valRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
            double largest = numVals > 0 ? Math.Max(valRef, 0.0) : 0.0;
            double cutoff = largest * Math.Max(p, 1) * 2.220446049250313e-16;
            int[] retained = ArrayPool<int>.Shared.Rent(numVals);
            double[] invRoot = ArrayPool<double>.Shared.Rent(numVals);
            try
            {
                int d = 0;
                for (int j = 0; j < numVals; j++)
                {
                    double vj = Unsafe.Add(ref valRef, j);
                    if (vj > cutoff)
                    {
                        retained[d] = j;
                        invRoot[d] = 1.0 / Math.Sqrt(vj);
                        d++;
                    }
                }

                if (d == 0)
                {
                    whitening = new Tensor<T>(new[] { p, 0 });
                    return new Tensor<T>(new[] { n, 0 });
                }

                whitening = new Tensor<T>(new[] { p, d });
                int vecCols = vectors.Shape[1];
                ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vectors.AsSpan()));
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(whitening.AsWritableSpan()));
                for (int r = 0; r < p; r++)
                {
                    int vRow = r * vecCols;
                    int wRow = r * d;
                    for (int c = 0; c < d; c++)
                    {
                        Unsafe.Add(ref wRef, wRow + c) = Unsafe.Add(ref vRef, vRow + retained[c]) * invRoot[c];
                    }
                }

                return AiDotNetEngine.Current.TensorMatMul(centered, whitening);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(retained);
                ArrayPool<double>.Shared.Return(invRoot);
            }
        }
        else
        {
            float invSqrtN = 1.0f / (float)Math.Sqrt(n);
            ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(centered.AsSpan()));
            ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(covariance.AsWritableSpan()));
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                for (int a = 0; a < p; a++)
                {
                    float xa = Unsafe.Add(ref xRef, rowOff + a) * invSqrtN;
                    int covOff = a * p;
                    for (int b = a; b < p; b++)
                    {
                        Unsafe.Add(ref cRef, covOff + b) += xa * (Unsafe.Add(ref xRef, rowOff + b) * invSqrtN);
                    }
                }
            }

            for (int a = 0; a < p; a++)
            {
                for (int b = 0; b < a; b++)
                {
                    Unsafe.Add(ref cRef, a * p + b) = Unsafe.Add(ref cRef, b * p + a);
                }
            }

            var vectors = FeatureSelectionTensorOps.TopEigenpairs(covariance, dimensions, out var values);
            int numVals = values.Length;
            ref float valRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
            double largest = numVals > 0 ? Math.Max(valRef, 0.0) : 0.0;
            float cutoff = (float)(largest * Math.Max(p, 1) * 1.1920928955078125e-7);
            int[] retained = ArrayPool<int>.Shared.Rent(numVals);
            float[] invRoot = ArrayPool<float>.Shared.Rent(numVals);
            try
            {
                int d = 0;
                for (int j = 0; j < numVals; j++)
                {
                    float vj = Unsafe.Add(ref valRef, j);
                    if (vj > cutoff)
                    {
                        retained[d] = j;
                        invRoot[d] = 1.0f / (float)Math.Sqrt(vj);
                        d++;
                    }
                }

                if (d == 0)
                {
                    whitening = new Tensor<T>(new[] { p, 0 });
                    return new Tensor<T>(new[] { n, 0 });
                }

                whitening = new Tensor<T>(new[] { p, d });
                int vecCols = vectors.Shape[1];
                ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vectors.AsSpan()));
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(whitening.AsWritableSpan()));
                for (int r = 0; r < p; r++)
                {
                    int vRow = r * vecCols;
                    int wRow = r * d;
                    for (int c = 0; c < d; c++)
                    {
                        Unsafe.Add(ref wRef, wRow + c) = Unsafe.Add(ref vRef, vRow + retained[c]) * invRoot[c];
                    }
                }

                return AiDotNetEngine.Current.TensorMatMul(centered, whitening);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(retained);
                ArrayPool<float>.Shared.Return(invRoot);
            }
        }
    }

    /// <summary>
    /// Deflationary FastICA on whitened data z [n, d]: component c starts from column c of
    /// <paramref name="initial"/> [d, k] (normalized) and iterates w = E[z g(w^T z)] - E[g'(w^T z)] w with
    /// g = tanh, Gram-Schmidt against the earlier components and normalization, for at most
    /// <paramref name="maxIterations"/> steps or until sum_j | |w_new,j| - |w_j| | &lt; <paramref name="tolerance"/>
    /// (no early stop for a tolerance of 0). Returns the unmixing vectors as the columns of [d, k].
    /// </summary>
    public static Tensor<T> Deflation<T>(Tensor<T> z, Tensor<T> initial, int maxIterations, double tolerance)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(z) && IsDense(initial)
            && z.Shape.Length == 2 && initial.Shape.Length == 2
            && z.Shape[0] > 0 && z.Shape[1] > 0 && initial.Shape[0] == z.Shape[1] && initial.Shape[1] > 0)
        {
            return DeflationDirect(z, initial, maxIterations, tolerance);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = z.Shape[0];
        int d = z.Shape[1];
        int k = initial.Shape[1];
        T invN = ops.FromDouble(1.0 / n);
        var tol = PreprocessingTensorOps.Filled(new[] { 1 }, ops.FromDouble(tolerance));
        var zt = engine.TensorTranspose(z);

        var components = new List<Tensor<T>>(k);
        for (int c = 0; c < k; c++)
        {
            var w = Normalize(engine.Reshape(engine.TensorSlice(initial, new[] { 0, c }, new[] { d, 1 }), new[] { d }));
            var previous = c == 0
                ? null
                : engine.TensorConcatenate(components.Select(v => engine.Reshape(v, new[] { d, 1 })).ToArray(), 1);

            for (int iter = 0; iter < maxIterations; iter++)
            {
                var projection = engine.Reshape(engine.TensorMatMul(z, engine.Reshape(w, new[] { d, 1 })), new[] { n });
                var g = engine.TensorTanh(projection);
                var gPrime = PreprocessingTensorOps.OneMinus(engine.TensorSquare(g));
                var first = engine.TensorMultiplyScalar(
                    engine.Reshape(engine.TensorMatMul(zt, engine.Reshape(g, new[] { n, 1 })), new[] { d }), invN);
                var meanSlope = engine.ReduceMean(gPrime, new[] { 0 }, true);
                var next = engine.TensorSubtract(first, PopulationSearchOps.Scale(w, meanSlope));

                // Gram-Schmidt against the earlier (orthonormal) components
                if (previous is not null)
                {
                    var overlap = engine.TensorMatMul(engine.TensorTranspose(previous), engine.Reshape(next, new[] { d, 1 }));
                    next = engine.TensorSubtract(next, engine.Reshape(engine.TensorMatMul(previous, overlap), new[] { d }));
                }

                next = Normalize(next);
                var change = engine.ReduceSum(
                    engine.TensorAbs(engine.TensorSubtract(engine.TensorAbs(next), engine.TensorAbs(w))), new[] { 0 }, true);
                w = next;
                if (tolerance > 0 && PopulationSearchOps.Greater(tol, change))
                    break;
            }

            components.Add(w);
        }

        return engine.TensorConcatenate(components.Select(v => engine.Reshape(v, new[] { d, 1 })).ToArray(), 1);
    }

    private static Tensor<T> DeflationDirect<T>(Tensor<T> z, Tensor<T> initial, int maxIterations, double tolerance)
    {
        int n = z.Shape[0];
        int d = z.Shape[1];
        int k = initial.Shape[1];
        var result = new Tensor<T>(new[] { d, k });

        if (typeof(T) == typeof(double))
        {
            double invN = 1.0 / n;
            double[] w = ArrayPool<double>.Shared.Rent(d);
            double[] next = ArrayPool<double>.Shared.Rent(d);
            double[] prev = ArrayPool<double>.Shared.Rent(k * d);
            try
            {
                ref double zRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(z.AsSpan()));
                ref double initRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(initial.AsSpan()));
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                for (int c = 0; c < k; c++)
                {
                    double normSq = 0.0;
                    for (int j = 0; j < d; j++)
                    {
                        double v = Unsafe.Add(ref initRef, j * k + c);
                        w[j] = v;
                        normSq += v * v;
                    }

                    double norm = Math.Sqrt(normSq);
                    if (norm > 1e-10)
                    {
                        double invNorm = 1.0 / norm;
                        for (int j = 0; j < d; j++) w[j] *= invNorm;
                    }

                    for (int iter = 0; iter < maxIterations; iter++)
                    {
                        Array.Clear(next, 0, d);
                        double slopeSum = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            int rowOff = i * d;
                            double proj = 0.0;
                            for (int j = 0; j < d; j++)
                            {
                                proj += Unsafe.Add(ref zRef, rowOff + j) * w[j];
                            }

                            double gv = Math.Tanh(proj);
                            slopeSum += 1.0 - gv * gv;
                            for (int j = 0; j < d; j++)
                            {
                                next[j] += Unsafe.Add(ref zRef, rowOff + j) * gv;
                            }
                        }

                        double meanSlope = slopeSum * invN;
                        for (int j = 0; j < d; j++)
                        {
                            next[j] = next[j] * invN - w[j] * meanSlope;
                        }

                        for (int pIdx = 0; pIdx < c; pIdx++)
                        {
                            int pOff = pIdx * d;
                            double dot = 0.0;
                            for (int j = 0; j < d; j++) dot += prev[pOff + j] * next[j];
                            for (int j = 0; j < d; j++) next[j] -= prev[pOff + j] * dot;
                        }

                        normSq = 0.0;
                        for (int j = 0; j < d; j++) normSq += next[j] * next[j];
                        norm = Math.Sqrt(normSq);
                        if (norm > 1e-10)
                        {
                            double invNorm = 1.0 / norm;
                            for (int j = 0; j < d; j++) next[j] *= invNorm;
                        }

                        double change = 0.0;
                        for (int j = 0; j < d; j++)
                        {
                            change += Math.Abs(Math.Abs(next[j]) - Math.Abs(w[j]));
                            w[j] = next[j];
                        }

                        if (tolerance > 0.0 && change < tolerance)
                        {
                            break;
                        }
                    }

                    int dstPrev = c * d;
                    for (int j = 0; j < d; j++)
                    {
                        prev[dstPrev + j] = w[j];
                        Unsafe.Add(ref outRef, j * k + c) = w[j];
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(w);
                ArrayPool<double>.Shared.Return(next);
                ArrayPool<double>.Shared.Return(prev);
            }
        }
        else
        {
            float invN = 1.0f / n;
            float tolF = (float)tolerance;
            float[] w = ArrayPool<float>.Shared.Rent(d);
            float[] next = ArrayPool<float>.Shared.Rent(d);
            float[] prev = ArrayPool<float>.Shared.Rent(k * d);
            try
            {
                ref float zRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(z.AsSpan()));
                ref float initRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(initial.AsSpan()));
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

                for (int c = 0; c < k; c++)
                {
                    float normSq = 0.0f;
                    for (int j = 0; j < d; j++)
                    {
                        float v = Unsafe.Add(ref initRef, j * k + c);
                        w[j] = v;
                        normSq += v * v;
                    }

                    float norm = (float)Math.Sqrt(normSq);
                    if (norm > 1e-10f)
                    {
                        float invNorm = 1.0f / norm;
                        for (int j = 0; j < d; j++) w[j] *= invNorm;
                    }

                    for (int iter = 0; iter < maxIterations; iter++)
                    {
                        Array.Clear(next, 0, d);
                        float slopeSum = 0.0f;
                        for (int i = 0; i < n; i++)
                        {
                            int rowOff = i * d;
                            float proj = 0.0f;
                            for (int j = 0; j < d; j++)
                            {
                                proj += Unsafe.Add(ref zRef, rowOff + j) * w[j];
                            }

                            float gv = (float)Math.Tanh(proj);
                            slopeSum += 1.0f - gv * gv;
                            for (int j = 0; j < d; j++)
                            {
                                next[j] += Unsafe.Add(ref zRef, rowOff + j) * gv;
                            }
                        }

                        float meanSlope = slopeSum * invN;
                        for (int j = 0; j < d; j++)
                        {
                            next[j] = next[j] * invN - w[j] * meanSlope;
                        }

                        for (int pIdx = 0; pIdx < c; pIdx++)
                        {
                            int pOff = pIdx * d;
                            float dot = 0.0f;
                            for (int j = 0; j < d; j++) dot += prev[pOff + j] * next[j];
                            for (int j = 0; j < d; j++) next[j] -= prev[pOff + j] * dot;
                        }

                        normSq = 0.0f;
                        for (int j = 0; j < d; j++) normSq += next[j] * next[j];
                        norm = (float)Math.Sqrt(normSq);
                        if (norm > 1e-10f)
                        {
                            float invNorm = 1.0f / norm;
                            for (int j = 0; j < d; j++) next[j] *= invNorm;
                        }

                        float change = 0.0f;
                        for (int j = 0; j < d; j++)
                        {
                            change += Math.Abs(Math.Abs(next[j]) - Math.Abs(w[j]));
                            w[j] = next[j];
                        }

                        if (tolerance > 0.0 && change < tolF)
                        {
                            break;
                        }
                    }

                    int dstPrev = c * d;
                    for (int j = 0; j < d; j++)
                    {
                        prev[dstPrev + j] = w[j];
                        Unsafe.Add(ref outRef, j * k + c) = w[j];
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(w);
                ArrayPool<float>.Shared.Return(next);
                ArrayPool<float>.Shared.Return(prev);
            }
        }

        return result;
    }

    /// <summary>The vector divided by its Euclidean norm, or unchanged when the norm is at most 1e-10.</summary>
    private static Tensor<T> Normalize<T>(Tensor<T> v)
    {
        var engine = AiDotNetEngine.Current;
        var norm = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(v), new[] { 0 }, true));
        return PopulationSearchOps.Greater(norm, PreprocessingTensorOps.Filled(new[] { 1 }, PreprocessingTensorOps.Tolerance<T>(1e-10)))
            ? engine.TensorDivide(v, engine.TensorBroadcastTo(norm, new[] { v.Length }))
            : v;
    }
}
