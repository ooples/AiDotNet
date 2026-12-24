using System;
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
/// Engine-op least-squares helpers of the wrapper feature selectors: subset design matrices, ridge-stabilized
/// coefficients and the coefficient of determination.
/// </summary>
internal static class SubsetRegressionOps
{
    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>The given columns of <paramref name="x"/> [n, p], in order ([n, k]).</summary>
    public static Tensor<T> Columns<T>(Tensor<T> x, IReadOnlyList<int> columns)
    {
        if (CanUseDirectCpu<T>() && IsDense(x) && x.Shape.Length == 2 && columns is int[] colArr)
        {
            int n = x.Shape[0];
            int p = x.Shape[1];
            int k = colArr.Length;
            var result = new Tensor<T>(new[] { n, k });
            if (n > 0 && k > 0)
            {
                ref T sRef = ref MemoryMarshal.GetReference(x.AsSpan());
                ref T dRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());
                ref int cRef = ref colArr[0];
                for (int r = 0; r < n; r++)
                {
                    int srcOff = r * p;
                    int dstOff = r * k;
                    for (int c = 0; c < k; c++)
                    {
                        Unsafe.Add(ref dRef, dstOff + c) = Unsafe.Add(ref sRef, srcOff + Unsafe.Add(ref cRef, c));
                    }
                }
            }

            return result;
        }

        return AiDotNetEngine.Current.TensorIndexSelect(x, new Tensor<int>(columns.ToArray(), new[] { columns.Count }), 1);
    }

    /// <summary>The given rows of <paramref name="x"/> (rank 1 or 2), in order.</summary>
    public static Tensor<T> Rows<T>(Tensor<T> x, IReadOnlyList<int> rows)
    {
        if (CanUseDirectCpu<T>() && IsDense(x))
        {
            int k = rows.Count;
            if (x.Shape.Length == 1)
            {
                var result = new Tensor<T>(new[] { k });
                if (k > 0)
                {
                    ref T sRef = ref MemoryMarshal.GetReference(x.AsSpan());
                    ref T dRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());
                    for (int i = 0; i < k; i++)
                    {
                        Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, rows[i]);
                    }
                }

                return result;
            }

            if (x.Shape.Length == 2)
            {
                int p = x.Shape[1];
                var result = new Tensor<T>(new[] { k, p });
                if (k > 0 && p > 0)
                {
                    var sSpan = x.AsSpan();
                    var dSpan = result.AsWritableSpan();
                    for (int i = 0; i < k; i++)
                    {
                        sSpan.Slice(rows[i] * p, p).CopyTo(dSpan.Slice(i * p, p));
                    }
                }

                return result;
            }
        }

        return AiDotNetEngine.Current.TensorIndexSelect(x, new Tensor<int>(rows.ToArray(), new[] { rows.Count }), 0);
    }

    /// <summary>A leading column of ones followed by <paramref name="design"/> [n, k] ([n, k + 1]).</summary>
    public static Tensor<T> WithIntercept<T>(Tensor<T> design)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(design) && design.Shape.Length == 2)
        {
            int n = design.Shape[0];
            int k = design.Shape[1];
            int kp1 = k + 1;
            var result = new Tensor<T>(new[] { n, kp1 });
            if (n > 0)
            {
                var sSpan = design.AsSpan();
                var dSpan = result.AsWritableSpan();
                double oneD = 1.0;
                float oneF = 1.0f;
                T one = typeof(T) == typeof(double)
                    ? Unsafe.As<double, T>(ref oneD)
                    : Unsafe.As<float, T>(ref oneF);
                for (int r = 0; r < n; r++)
                {
                    int dstOff = r * kp1;
                    dSpan[dstOff] = one;
                    if (k > 0)
                    {
                        sSpan.Slice(r * k, k).CopyTo(dSpan.Slice(dstOff + 1, k));
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        int rows = design.Shape[0];
        var ones = PreprocessingTensorOps.Filled(new[] { rows, 1 }, MathHelper.GetNumericOperations<T>().One);
        return engine.TensorConcatenate(new[] { ones, design }, 1);
    }

    /// <summary>The coefficients (D^T D + ridge I)^-1 D^T y of a design D [n, k] and response y [n] ([k]).</summary>
    public static Tensor<T> RidgeCoefficients<T>(Tensor<T> design, Tensor<T> y, double ridge)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(design) && IsDense(y)
            && design.Shape.Length == 2 && design.Shape[0] == y.Length && design.Shape[1] > 0)
        {
            return RidgeCoefficientsDirect(design, y, ridge, prependIntercept: false);
        }

        // Half and BFloat16 form and solve the system in double: the 1e-6 ridge is below Half's spacing near the
        // Gram diagonal (2 + 1e-6 rounds to 2), so a collinear design stayed singular
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return RidgeCoefficients(design.Cast<double>(), y.Cast<double>(), ridge).Cast<T>();

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = design.Shape[0];
        int k = design.Shape[1];
        var transposed = engine.TensorTranspose(design);
        var gram = engine.TensorAdd(
            engine.TensorMatMul(transposed, design), engine.TensorMultiplyScalar(engine.TensorEye<T>(k), ops.FromDouble(ridge)));
        var rhs = engine.TensorMatMul(transposed, engine.Reshape(y, new[] { n, 1 }));
        var (solution, info) = PreprocessingTensorOps.SolveEx(gram, rhs);
        if (info[0] == 0) return engine.Reshape(solution, new[] { k });
        return typeof(T) == typeof(double)
            ? engine.Reshape(PreprocessingTensorOps.SolveOrMinimumNorm(gram, rhs), new[] { k })
            : RidgeCoefficients(design.Cast<double>(), y.Cast<double>(), ridge).Cast<T>();
    }

    private static Tensor<T> RidgeCoefficientsDirect<T>(Tensor<T> x, Tensor<T> y, double ridge, bool prependIntercept)
    {
        int n = x.Shape[0];
        int p = x.Shape[1];
        int k = prependIntercept ? p + 1 : p;
        var gram = new Tensor<T>(new[] { k, k });
        var rhs = new Tensor<T>(new[] { k, 1 });

        if (typeof(T) == typeof(double))
        {
            ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
            ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gram.AsWritableSpan()));
            ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rhs.AsWritableSpan()));

            if (prependIntercept)
            {
                double sumY = 0.0;
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double yi = Unsafe.Add(ref yRef, i);
                    sumY += yi;
                    for (int a = 0; a < p; a++)
                    {
                        double xa = Unsafe.Add(ref xRef, rowOff + a);
                        Unsafe.Add(ref gRef, a + 1) += xa;
                        Unsafe.Add(ref rRef, a + 1) += xa * yi;
                        int gOff = (a + 1) * k + 1;
                        for (int b = a; b < p; b++)
                        {
                            Unsafe.Add(ref gRef, gOff + b) += xa * Unsafe.Add(ref xRef, rowOff + b);
                        }
                    }
                }

                gRef = n + ridge;
                rRef = sumY;
                for (int a = 0; a < p; a++)
                {
                    Unsafe.Add(ref gRef, (a + 1) * k) = Unsafe.Add(ref gRef, a + 1);
                    Unsafe.Add(ref gRef, (a + 1) * k + (a + 1)) += ridge;
                    for (int b = a + 1; b < p; b++)
                    {
                        Unsafe.Add(ref gRef, (b + 1) * k + (a + 1)) = Unsafe.Add(ref gRef, (a + 1) * k + (b + 1));
                    }
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * k;
                    double yi = Unsafe.Add(ref yRef, i);
                    for (int a = 0; a < k; a++)
                    {
                        double xa = Unsafe.Add(ref xRef, rowOff + a);
                        Unsafe.Add(ref rRef, a) += xa * yi;
                        int gOff = a * k;
                        for (int b = a; b < k; b++)
                        {
                            Unsafe.Add(ref gRef, gOff + b) += xa * Unsafe.Add(ref xRef, rowOff + b);
                        }
                    }
                }

                for (int a = 0; a < k; a++)
                {
                    Unsafe.Add(ref gRef, a * k + a) += ridge;
                    for (int b = a + 1; b < k; b++)
                    {
                        Unsafe.Add(ref gRef, b * k + a) = Unsafe.Add(ref gRef, a * k + b);
                    }
                }
            }
        }
        else
        {
            float ridgeF = (float)ridge;
            ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
            ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gram.AsWritableSpan()));
            ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rhs.AsWritableSpan()));

            if (prependIntercept)
            {
                float sumY = 0.0f;
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    float yi = Unsafe.Add(ref yRef, i);
                    sumY += yi;
                    for (int a = 0; a < p; a++)
                    {
                        float xa = Unsafe.Add(ref xRef, rowOff + a);
                        Unsafe.Add(ref gRef, a + 1) += xa;
                        Unsafe.Add(ref rRef, a + 1) += xa * yi;
                        int gOff = (a + 1) * k + 1;
                        for (int b = a; b < p; b++)
                        {
                            Unsafe.Add(ref gRef, gOff + b) += xa * Unsafe.Add(ref xRef, rowOff + b);
                        }
                    }
                }

                gRef = n + ridgeF;
                rRef = sumY;
                for (int a = 0; a < p; a++)
                {
                    Unsafe.Add(ref gRef, (a + 1) * k) = Unsafe.Add(ref gRef, a + 1);
                    Unsafe.Add(ref gRef, (a + 1) * k + (a + 1)) += ridgeF;
                    for (int b = a + 1; b < p; b++)
                    {
                        Unsafe.Add(ref gRef, (b + 1) * k + (a + 1)) = Unsafe.Add(ref gRef, (a + 1) * k + (b + 1));
                    }
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * k;
                    float yi = Unsafe.Add(ref yRef, i);
                    for (int a = 0; a < k; a++)
                    {
                        float xa = Unsafe.Add(ref xRef, rowOff + a);
                        Unsafe.Add(ref rRef, a) += xa * yi;
                        int gOff = a * k;
                        for (int b = a; b < k; b++)
                        {
                            Unsafe.Add(ref gRef, gOff + b) += xa * Unsafe.Add(ref xRef, rowOff + b);
                        }
                    }
                }

                for (int a = 0; a < k; a++)
                {
                    Unsafe.Add(ref gRef, a * k + a) += ridgeF;
                    for (int b = a + 1; b < k; b++)
                    {
                        Unsafe.Add(ref gRef, b * k + a) = Unsafe.Add(ref gRef, a * k + b);
                    }
                }
            }
        }

        var (solution, info) = PreprocessingTensorOps.SolveEx(gram, rhs);
        if (info[0] == 0) return AiDotNetEngine.Current.Reshape(solution, new[] { k });

        // Single precision can round the ridge away; double keeps it.
        return typeof(T) == typeof(double)
            ? AiDotNetEngine.Current.Reshape(PreprocessingTensorOps.SolveOrMinimumNorm(gram, rhs), new[] { k })
            : RidgeCoefficientsDirect(x.Cast<double>(), y.Cast<double>(), ridge, prependIntercept).Cast<T>();
    }

    /// <summary>The predictions D c of a design [n, k] and coefficients [k] ([n]).</summary>
    public static Tensor<T> Predict<T>(Tensor<T> design, Tensor<T> coefficients)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(design) && IsDense(coefficients)
            && design.Shape.Length == 2 && design.Shape[1] == coefficients.Length)
        {
            int n = design.Shape[0];
            int k = design.Shape[1];
            var result = new Tensor<T>(new[] { n });
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(design.AsSpan()));
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefficients.AsSpan()));
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * k;
                    double sum = 0.0;
                    for (int c = 0; c < k; c++) sum += Unsafe.Add(ref dRef, rowOff + c) * Unsafe.Add(ref cRef, c);
                    Unsafe.Add(ref oRef, r) = sum;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(design.AsSpan()));
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefficients.AsSpan()));
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * k;
                    float sum = 0.0f;
                    for (int c = 0; c < k; c++) sum += Unsafe.Add(ref dRef, rowOff + c) * Unsafe.Add(ref cRef, c);
                    Unsafe.Add(ref oRef, r) = sum;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        int rows = design.Shape[0];
        int cols = design.Shape[1];
        return engine.Reshape(engine.TensorMatMul(design, engine.Reshape(coefficients, new[] { cols, 1 })), new[] { rows });
    }

    /// <summary>
    /// The intercept-first coefficients [p + 1] of a least-squares fit (ridge 1e-6) of y [n] on all columns of
    /// <paramref name="x"/> [n, p].
    /// </summary>
    public static Tensor<T> FitLinear<T>(Tensor<T> x, Tensor<T> y)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(y)
            && x.Shape.Length == 2 && x.Shape[0] == y.Length)
        {
            return RidgeCoefficientsDirect(x, y, 1e-6, prependIntercept: true);
        }

        return RidgeCoefficients(WithIntercept(x), y, 1e-6);
    }

    /// <summary>
    /// The training R^2 (about the mean of y) of the linear model with intercept-first
    /// <paramref name="coefficients"/> on <paramref name="x"/> [n, p]; 0 for a constant target. Returns [1].
    /// </summary>
    public static Tensor<T> LinearRSquared<T>(Tensor<T> x, Tensor<T> y, Tensor<T> coefficients)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(y) && IsDense(coefficients)
            && x.Shape.Length == 2 && x.Shape[0] == y.Length && x.Shape[0] > 0 && coefficients.Length == x.Shape[1] + 1)
        {
            int n = x.Shape[0];
            int p = x.Shape[1];
            var result = new Tensor<T>(new[] { 1 });
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefficients.AsSpan()));
                double meanY = 0.0;
                for (int i = 0; i < n; i++) meanY += Unsafe.Add(ref yRef, i);
                meanY /= n;

                double intercept = cRef;
                double ssRes = 0.0;
                double ssTot = 0.0;
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double pred = intercept;
                    for (int j = 0; j < p; j++) pred += Unsafe.Add(ref xRef, rowOff + j) * Unsafe.Add(ref cRef, j + 1);
                    double yi = Unsafe.Add(ref yRef, i);
                    double dr = yi - pred;
                    double dt = yi - meanY;
                    ssRes += dr * dr;
                    ssTot += dt * dt;
                }

                if (ssTot > 1e-10)
                {
                    Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = 1.0 - ssRes / ssTot;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefficients.AsSpan()));
                float meanY = 0.0f;
                for (int i = 0; i < n; i++) meanY += Unsafe.Add(ref yRef, i);
                meanY /= n;

                float intercept = cRef;
                float ssRes = 0.0f;
                float ssTot = 0.0f;
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    float pred = intercept;
                    for (int j = 0; j < p; j++) pred += Unsafe.Add(ref xRef, rowOff + j) * Unsafe.Add(ref cRef, j + 1);
                    float yi = Unsafe.Add(ref yRef, i);
                    float dr = yi - pred;
                    float dt = yi - meanY;
                    ssRes += dr * dr;
                    ssTot += dt * dt;
                }

                if (ssTot > 1e-10f)
                {
                    Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = 1.0f - ssRes / ssTot;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var prediction = Predict(WithIntercept(x), coefficients);
        return RSquared(y, prediction, engine.ReduceMean(y, new[] { 0 }, true), out _);
    }

    /// <summary>
    /// 1 - SS_res / SS_tot as [1], with SS_tot = sum (y - <paramref name="center"/>)^2 for a [1] center, or 0 when
    /// SS_tot is at most 1e-10. <paramref name="valid"/> receives whether SS_tot exceeded 1e-10.
    /// </summary>
    public static Tensor<T> RSquared<T>(Tensor<T> y, Tensor<T> prediction, Tensor<T> center, out bool valid)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(y) && IsDense(prediction) && IsDense(center)
            && y.Length == prediction.Length && center.Length == 1)
        {
            int n = y.Length;
            var result = new Tensor<T>(new[] { 1 });
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(prediction.AsSpan()));
                double ctr = Unsafe.As<T, double>(ref MemoryMarshal.GetReference(center.AsSpan()));
                double ssRes = 0.0;
                double ssTot = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double yi = Unsafe.Add(ref yRef, i);
                    double dr = yi - Unsafe.Add(ref pRef, i);
                    double dt = yi - ctr;
                    ssRes += dr * dr;
                    ssTot += dt * dt;
                }

                valid = ssTot > 1e-10;
                if (valid)
                {
                    Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = 1.0 - ssRes / ssTot;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(prediction.AsSpan()));
                float ctr = Unsafe.As<T, float>(ref MemoryMarshal.GetReference(center.AsSpan()));
                float ssRes = 0.0f;
                float ssTot = 0.0f;
                for (int i = 0; i < n; i++)
                {
                    float yi = Unsafe.Add(ref yRef, i);
                    float dr = yi - Unsafe.Add(ref pRef, i);
                    float dt = yi - ctr;
                    ssRes += dr * dr;
                    ssTot += dt * dt;
                }

                valid = ssTot > 1e-10f;
                if (valid)
                {
                    Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan())) = 1.0f - ssRes / ssTot;
                }
            }

            return result;
        }

        // The validity floor stays the T-aware tolerance; Half and BFloat16 form the sums and ratio in double, since
        // squared errors past 256 overflow Half (targets -300, 300 gave inf / inf = NaN instead of 0)
        T floor = PreprocessingTensorOps.Tolerance<T>(1e-10);
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            double wideFloor = MathHelper.GetNumericOperations<T>().ToDouble(floor);
            return RSquaredCore(y.Cast<double>(), prediction.Cast<double>(), center.Cast<double>(), wideFloor, out valid)
                .Cast<T>();
        }

        return RSquaredCore(y, prediction, center, floor, out valid);
    }

    private static Tensor<TC> RSquaredCore<TC>(
        Tensor<TC> y, Tensor<TC> prediction, Tensor<TC> center, TC floor, out bool valid)
    {
        var engine = AiDotNetEngine.Current;
        int n = y.Length;
        var ssRes = engine.ReduceSum(engine.TensorSquare(engine.TensorSubtract(y, prediction)), new[] { 0 }, true);
        var ssTot = engine.ReduceSum(
            engine.TensorSquare(engine.TensorSubtract(y, engine.TensorBroadcastTo(center, new[] { n }))), new[] { 0 }, true);
        valid = PopulationSearchOps.Greater(ssTot, PreprocessingTensorOps.Filled(new[] { 1 }, floor));
        return valid
            ? PreprocessingTensorOps.OneMinus(engine.TensorDivide(ssRes, ssTot))
            : new Tensor<TC>(new[] { 1 });
    }
}
