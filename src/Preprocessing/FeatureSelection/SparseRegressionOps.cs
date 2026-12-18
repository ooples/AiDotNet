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

namespace AiDotNet.Preprocessing.FeatureSelection;

/// <summary>
/// Penalised least-squares solvers shared by the sparse feature selectors, as whole-tensor engine ops generic in
/// <typeparamref name="T"/>.
/// </summary>
internal static class SparseRegressionOps
{
    private static bool CanUseDirectCpuReal<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Minimises the sparse-group elastic-net objective
    /// <c>(1/2n) ||y - X b||^2 + l1 ||b||_1 + (l2 / 2) ||b||^2 + group sum_g sqrt(p_g) ||b_g||_2</c>, which covers the
    /// lasso and elastic net of scikit-learn (<c>Lasso</c>, <c>ElasticNet</c>), the group lasso of Yuan and Lin (2006)
    /// and the sparse group lasso of Simon et al. (2013). Uses FISTA (Beck and Teboulle, 2009) with step 1 / L, where
    /// L is the largest eigenvalue of <c>X'X / n + l2 I</c>; the proximal step soft-thresholds by l1 and then shrinks
    /// each group's norm by its group penalty. Stops once no coefficient moves by <paramref name="tolerance"/> or more.
    /// </summary>
    /// <param name="x">The [n, p] design.</param>
    /// <param name="y">The [n, 1] response.</param>
    /// <param name="groups">The group label of every feature (any integers).</param>
    /// <param name="l1">The lasso weight.</param>
    /// <param name="l2">The ridge weight.</param>
    /// <param name="group">The group-lasso weight.</param>
    /// <param name="maxIterations">The iteration limit.</param>
    /// <param name="tolerance">The largest coefficient change that counts as converged.</param>
    /// <returns>The coefficients, [p].</returns>
    public static Tensor<T> SparseGroupElasticNet<T>(Tensor<T> x, Tensor<T> y, int[] groups,
        double l1, double l2, double group, int maxIterations, double tolerance)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(y)
            && x.Rank == 2 && y.Length == x.Shape[0] && groups.Length == x.Shape[1])
        {
            return SparseGroupElasticNetDirect(x, y, groups, l1, l2, group, maxIterations, tolerance);
        }

        // Half and BFloat16 are solved in float and the coefficients converted once: X'X of a standardized design
        // has n on its diagonal, X'y sums n products, and both pass Half's 65504 or stop growing at 2048
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return SparseGroupElasticNet(x.Cast<float>(), y.Cast<float>(), groups, l1, l2, group, maxIterations, tolerance).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        var coefficients = new Tensor<T>(new[] { p, 1 });
        if (p == 0 || n == 0)
            return engine.Reshape(coefficients, new[] { p });

        // Group membership [p, m] and the per-group weight sqrt(p_g) as [m, 1]
        var labels = groups.Distinct().OrderBy(g => g).ToArray();
        var position = groups.Select(g => Array.BinarySearch(labels, g)).ToArray();
        int m = labels.Length;
        var membership = engine.TensorOneHot<T>(new Tensor<int>(position, new[] { p }), m);
        var membershipT = engine.TensorTranspose(membership);
        // (group sizes counted as int: a 0/1 sum in T stops counting at 2048 for Half)
        var groupSizes = engine.ReduceSum(membership.Cast<int>(), new[] { 0 }, false).Cast<T>();
        var groupWeights = engine.Reshape(engine.TensorSqrt(groupSizes), new[] { m, 1 });

        // Smooth part: gradient H b - X'y / n with H = X'X / n + l2 I
        T count = ops.FromDouble(n);
        var xt = engine.TensorTranspose(x);
        var hessian = engine.TensorAdd(engine.TensorDivideScalar(engine.TensorMatMul(xt, x), count),
            engine.TensorMultiplyScalar(engine.TensorEye<T>(p), ops.FromDouble(l2)));
        var xty = engine.TensorDivideScalar(engine.TensorMatMul(xt, y), count);
        T lipschitz = engine.TensorMaxValue(PreprocessingTensorOps.SymmetricEigh(hessian).Values);
        if (!ops.GreaterThan(lipschitz, ops.Zero))
            return engine.Reshape(coefficients, new[] { p });

        T step = ops.Divide(ops.One, lipschitz);
        T l1Threshold = ops.Multiply(step, ops.FromDouble(l1));
        var groupThreshold = engine.TensorMultiplyScalar(groupWeights, ops.Multiply(step, ops.FromDouble(group)));
        var groupOnes = PreprocessingTensorOps.Filled(new[] { m, 1 }, ops.One);
        T zero = ops.Zero;
        T tol = ops.FromDouble(tolerance);
        var momentumPoint = coefficients;
        double t = 1;

        // Proximal step: soft-threshold by l1, then scale each group by (1 - threshold / ||s_g||)_+
        Tensor<T> Proximal(Tensor<T> v)
        {
            var s = engine.TensorMultiply(engine.TensorSign(v),
                engine.TensorMax(engine.TensorSubtractScalar(engine.TensorAbs(v), l1Threshold), zero));
            var groupNorm = engine.TensorSqrt(engine.TensorMatMul(membershipT, engine.TensorMultiply(s, s)));
            var hasNorm = engine.TensorGreaterThan(groupNorm, zero);
            var safeNorm = engine.TensorWhere(hasNorm, groupNorm, groupOnes);
            var factor = SelectorTensorOps.ZeroUnless(hasNorm,
                engine.TensorMax(PreprocessingTensorOps.OneMinus(engine.TensorDivide(groupThreshold, safeNorm)), zero));
            return engine.TensorMultiply(s, engine.TensorMatMul(membership, factor));
        }

        for (int iter = 0; iter < maxIterations; iter++)
        {
            // Gradient step from the momentum point
            var gradient = engine.TensorSubtract(engine.TensorMatMul(hessian, momentumPoint), xty);
            var v = engine.TensorSubtract(momentumPoint, engine.TensorMultiplyScalar(gradient, step));

            var next = Proximal(v);

            // FISTA momentum
            double tNext = (1 + Math.Sqrt(1 + 4 * t * t)) / 2;
            momentumPoint = engine.TensorAdd(next,
                engine.TensorMultiplyScalar(engine.TensorSubtract(next, coefficients), Scalar<T>((t - 1) / tNext)));
            t = tNext;

            T change = engine.TensorMaxValue(engine.TensorAbs(engine.TensorSubtract(next, coefficients)));
            coefficients = next;

            if (PreprocessingTensorOps.IsBelow(change, tol))
            {
                var plain = Proximal(engine.TensorSubtract(next, engine.TensorMultiplyScalar(
                    engine.TensorSubtract(engine.TensorMatMul(hessian, next), xty), step)));
                T residual = engine.TensorMaxValue(engine.TensorAbs(engine.TensorSubtract(plain, next)));
                if (PreprocessingTensorOps.IsBelow(residual, tol))
                    break;
            }
        }

        return engine.Reshape(coefficients, new[] { p });
    }

    private static Tensor<T> SparseGroupElasticNetDirect<T>(Tensor<T> x, Tensor<T> y, int[] groups,
        double l1, double l2, double group, int maxIterations, double tolerance)
    {
        int n = x.Shape[0];
        int p = x.Shape[1];
        if (p == 0 || n == 0)
            return new Tensor<T>(new[] { p });

        // Map arbitrary integer group labels to contiguous [0, m) indices without LINQ.
        var labelToIdx = new Dictionary<int, int>();
        int[] position = ArrayPool<int>.Shared.Rent(p);
        int[] groupCounts = ArrayPool<int>.Shared.Rent(p);
        try
        {
            int m = 0;
            for (int j = 0; j < p; j++)
            {
                int g = groups[j];
                if (!labelToIdx.TryGetValue(g, out int idx))
                {
                    idx = m++;
                    labelToIdx[g] = idx;
                    groupCounts[idx] = 0;
                }

                position[j] = idx;
                groupCounts[idx]++;
            }

            if (typeof(T) == typeof(double))
            {
                return SolveFistaDouble<T>(x, y, position, groupCounts, m, n, p, l1, l2, group, maxIterations, tolerance);
            }

            return SolveFistaFloat<T>(x, y, position, groupCounts, m, n, p, l1, l2, group, maxIterations, tolerance);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(position);
            ArrayPool<int>.Shared.Return(groupCounts);
        }
    }

    private static Tensor<T> SolveFistaDouble<T>(Tensor<T> x, Tensor<T> y, int[] position, int[] groupCounts,
        int m, int n, int p, double l1, double l2, double group, int maxIterations, double tolerance)
    {
        ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));

        var hessArr = new double[p * p];
        double[] xty = ArrayPool<double>.Shared.Rent(p);
        double[] coeff = ArrayPool<double>.Shared.Rent(p);
        double[] next = ArrayPool<double>.Shared.Rent(p);
        double[] momentum = ArrayPool<double>.Shared.Rent(p);
        double[] sBuf = ArrayPool<double>.Shared.Rent(p);
        double[] plain = ArrayPool<double>.Shared.Rent(p);
        double[] gThresh = ArrayPool<double>.Shared.Rent(m);
        double[] gNormSq = ArrayPool<double>.Shared.Rent(m);
        double[] gFactor = ArrayPool<double>.Shared.Rent(m);
        try
        {
            double invN = 1.0 / n;
            Array.Clear(xty, 0, p);
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                double yi = Unsafe.Add(ref yRef, i);
                for (int j = 0; j < p; j++)
                {
                    double xij = Unsafe.Add(ref xRef, rowOff + j);
                    xty[j] += xij * yi;
                    int hOff = j * p;
                    for (int k = j; k < p; k++)
                    {
                        hessArr[hOff + k] += xij * Unsafe.Add(ref xRef, rowOff + k);
                    }
                }
            }

            for (int j = 0; j < p; j++)
            {
                xty[j] *= invN;
                int hOff = j * p;
                for (int k = j; k < p; k++)
                {
                    double v = hessArr[hOff + k] * invN;
                    hessArr[hOff + k] = v;
                    hessArr[k * p + j] = v;
                }

                hessArr[hOff + j] += l2;
            }

            var hessTensor = new Tensor<double>(hessArr, new[] { p, p });
            var eigVals = PreprocessingTensorOps.SymmetricEigh(hessTensor).Values;
            double lipschitz = eigVals.AsSpan()[0];
            var eigSpan = eigVals.AsSpan();
            for (int j = 1; j < eigSpan.Length; j++)
            {
                if (eigSpan[j] > lipschitz) lipschitz = eigSpan[j];
            }

            var outArr = new T[p];
            if (!(lipschitz > 0.0))
                return new Tensor<T>(outArr, new[] { p });

            double step = 1.0 / lipschitz;
            double l1Thresh = step * l1;
            double gScale = step * group;
            for (int g = 0; g < m; g++)
            {
                gThresh[g] = Math.Sqrt(groupCounts[g]) * gScale;
            }

            Array.Clear(coeff, 0, p);
            Array.Clear(momentum, 0, p);
            double t = 1.0;

            void ProximalStep(double[] point, double[] dst)
            {
                Array.Clear(gNormSq, 0, m);
                for (int j = 0; j < p; j++)
                {
                    int hOff = j * p;
                    double grad = -xty[j];
                    for (int k = 0; k < p; k++)
                    {
                        grad += hessArr[hOff + k] * point[k];
                    }

                    double vj = point[j] - grad * step;
                    double av = Math.Abs(vj) - l1Thresh;
                    double sj = av > 0.0 ? (vj > 0.0 ? av : -av) : 0.0;
                    sBuf[j] = sj;
                    gNormSq[position[j]] += sj * sj;
                }

                for (int g = 0; g < m; g++)
                {
                    double ns = gNormSq[g];
                    if (ns > 0.0)
                    {
                        double norm = Math.Sqrt(ns);
                        double f = 1.0 - gThresh[g] / norm;
                        gFactor[g] = f > 0.0 ? f : 0.0;
                    }
                    else
                    {
                        gFactor[g] = 0.0;
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    dst[j] = sBuf[j] * gFactor[position[j]];
                }
            }

            for (int iter = 0; iter < maxIterations; iter++)
            {
                ProximalStep(momentum, next);

                double tNext = (1.0 + Math.Sqrt(1.0 + 4.0 * t * t)) * 0.5;
                double beta = (t - 1.0) / tNext;
                t = tNext;

                double maxChange = 0.0;
                for (int j = 0; j < p; j++)
                {
                    double nj = next[j];
                    double diff = nj - coeff[j];
                    momentum[j] = nj + diff * beta;
                    double ad = Math.Abs(diff);
                    if (ad > maxChange) maxChange = ad;
                    coeff[j] = nj;
                }

                if (maxChange < tolerance)
                {
                    ProximalStep(coeff, plain);
                    double maxRes = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        double ar = Math.Abs(plain[j] - coeff[j]);
                        if (ar > maxRes) maxRes = ar;
                    }

                    if (maxRes < tolerance)
                        break;
                }
            }

            ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
            for (int j = 0; j < p; j++)
            {
                Unsafe.Add(ref oRef, j) = coeff[j];
            }

            return new Tensor<T>(outArr, new[] { p });
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xty);
            ArrayPool<double>.Shared.Return(coeff);
            ArrayPool<double>.Shared.Return(next);
            ArrayPool<double>.Shared.Return(momentum);
            ArrayPool<double>.Shared.Return(sBuf);
            ArrayPool<double>.Shared.Return(plain);
            ArrayPool<double>.Shared.Return(gThresh);
            ArrayPool<double>.Shared.Return(gNormSq);
            ArrayPool<double>.Shared.Return(gFactor);
        }
    }

    private static Tensor<T> SolveFistaFloat<T>(Tensor<T> x, Tensor<T> y, int[] position, int[] groupCounts,
        int m, int n, int p, double l1, double l2, double group, int maxIterations, double tolerance)
    {
        ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));

        var hessArr = new float[p * p];
        float[] xty = ArrayPool<float>.Shared.Rent(p);
        float[] coeff = ArrayPool<float>.Shared.Rent(p);
        float[] next = ArrayPool<float>.Shared.Rent(p);
        float[] momentum = ArrayPool<float>.Shared.Rent(p);
        float[] sBuf = ArrayPool<float>.Shared.Rent(p);
        float[] plain = ArrayPool<float>.Shared.Rent(p);
        float[] gThresh = ArrayPool<float>.Shared.Rent(m);
        float[] gNormSq = ArrayPool<float>.Shared.Rent(m);
        float[] gFactor = ArrayPool<float>.Shared.Rent(m);
        try
        {
            float invN = 1f / n;
            float l2f = (float)l2;
            Array.Clear(xty, 0, p);
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                float yi = Unsafe.Add(ref yRef, i);
                for (int j = 0; j < p; j++)
                {
                    float xij = Unsafe.Add(ref xRef, rowOff + j);
                    xty[j] += xij * yi;
                    int hOff = j * p;
                    for (int k = j; k < p; k++)
                    {
                        hessArr[hOff + k] += xij * Unsafe.Add(ref xRef, rowOff + k);
                    }
                }
            }

            for (int j = 0; j < p; j++)
            {
                xty[j] *= invN;
                int hOff = j * p;
                for (int k = j; k < p; k++)
                {
                    float v = hessArr[hOff + k] * invN;
                    hessArr[hOff + k] = v;
                    hessArr[k * p + j] = v;
                }

                hessArr[hOff + j] += l2f;
            }

            var hessTensor = new Tensor<float>(hessArr, new[] { p, p });
            var eigVals = PreprocessingTensorOps.SymmetricEigh(hessTensor).Values;
            var eigSpan = eigVals.AsSpan();
            float lipschitz = eigSpan[0];
            for (int j = 1; j < eigSpan.Length; j++)
            {
                if (eigSpan[j] > lipschitz) lipschitz = eigSpan[j];
            }

            var outArr = new T[p];
            if (!(lipschitz > 0f))
                return new Tensor<T>(outArr, new[] { p });

            float step = 1f / lipschitz;
            float l1Thresh = step * (float)l1;
            float gScale = step * (float)group;
            float tol = (float)tolerance;
            for (int g = 0; g < m; g++)
            {
                gThresh[g] = (float)Math.Sqrt(groupCounts[g]) * gScale;
            }

            Array.Clear(coeff, 0, p);
            Array.Clear(momentum, 0, p);
            double t = 1.0;

            void ProximalStep(float[] point, float[] dst)
            {
                Array.Clear(gNormSq, 0, m);
                for (int j = 0; j < p; j++)
                {
                    int hOff = j * p;
                    float grad = -xty[j];
                    for (int k = 0; k < p; k++)
                    {
                        grad += hessArr[hOff + k] * point[k];
                    }

                    float vj = point[j] - grad * step;
                    float av = Math.Abs(vj) - l1Thresh;
                    float sj = av > 0f ? (vj > 0f ? av : -av) : 0f;
                    sBuf[j] = sj;
                    gNormSq[position[j]] += sj * sj;
                }

                for (int g = 0; g < m; g++)
                {
                    float ns = gNormSq[g];
                    if (ns > 0f)
                    {
                        float norm = (float)Math.Sqrt(ns);
                        float f = 1f - gThresh[g] / norm;
                        gFactor[g] = f > 0f ? f : 0f;
                    }
                    else
                    {
                        gFactor[g] = 0f;
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    dst[j] = sBuf[j] * gFactor[position[j]];
                }
            }

            for (int iter = 0; iter < maxIterations; iter++)
            {
                ProximalStep(momentum, next);

                double tNext = (1.0 + Math.Sqrt(1.0 + 4.0 * t * t)) * 0.5;
                float beta = (float)((t - 1.0) / tNext);
                t = tNext;

                float maxChange = 0f;
                for (int j = 0; j < p; j++)
                {
                    float nj = next[j];
                    float diff = nj - coeff[j];
                    momentum[j] = nj + diff * beta;
                    float ad = Math.Abs(diff);
                    if (ad > maxChange) maxChange = ad;
                    coeff[j] = nj;
                }

                if (maxChange < tol)
                {
                    ProximalStep(coeff, plain);
                    float maxRes = 0f;
                    for (int j = 0; j < p; j++)
                    {
                        float ar = Math.Abs(plain[j] - coeff[j]);
                        if (ar > maxRes) maxRes = ar;
                    }

                    if (maxRes < tol)
                        break;
                }
            }

            ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
            for (int j = 0; j < p; j++)
            {
                Unsafe.Add(ref oRef, j) = coeff[j];
            }

            return new Tensor<T>(outArr, new[] { p });
        }
        finally
        {
            ArrayPool<float>.Shared.Return(xty);
            ArrayPool<float>.Shared.Return(coeff);
            ArrayPool<float>.Shared.Return(next);
            ArrayPool<float>.Shared.Return(momentum);
            ArrayPool<float>.Shared.Return(sBuf);
            ArrayPool<float>.Shared.Return(plain);
            ArrayPool<float>.Shared.Return(gThresh);
            ArrayPool<float>.Shared.Return(gNormSq);
            ArrayPool<float>.Shared.Return(gFactor);
        }
    }

    /// <summary>A double constant as a scalar of type T.</summary>
    private static T Scalar<T>(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);
}
