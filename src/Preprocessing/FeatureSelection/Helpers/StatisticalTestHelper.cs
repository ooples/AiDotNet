using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection.Helpers;

/// <summary>
/// The univariate scoring functions of scikit-learn's <c>sklearn.feature_selection</c> module, generic in T and
/// computed for every feature at once with engine operations.
/// </summary>
/// <remarks>
/// <list type="bullet">
/// <item><see cref="SelectKBestScoreFunc.FClassif"/>: one-way ANOVA F of each feature across the classes of the
/// target (<c>f_classif</c>), p-value from the F distribution.</item>
/// <item><see cref="SelectKBestScoreFunc.FRegression"/>: F of the univariate linear regression of the target on each
/// feature, <c>r^2 / (1 - r^2) (n - 2)</c> (<c>f_regression</c>), p-value from F(1, n - 2).</item>
/// <item><see cref="SelectKBestScoreFunc.Chi2"/>: chi-squared statistic of the class-wise feature sums against
/// their expectation (<c>chi2</c>), p-value from the chi-squared distribution with (classes - 1) degrees of
/// freedom. Features must be non-negative.</item>
/// <item><see cref="SelectKBestScoreFunc.MutualInfoRegression"/>: the Kraskov k-nearest-neighbour estimate of the
/// mutual information between each feature and a continuous target (<c>mutual_info_regression</c>, 3 neighbours).
/// It has no p-values.</item>
/// </list>
/// </remarks>
internal static class StatisticalTestHelper
{
    // Below this, a mean square of a feature scaled to unit largest deviation is treated as zero: the cut-off is
    // relative to the feature's own spread (an absolute 1e-10 on raw sums of squares scored a feature that varies
    // at 1e-6 as constant).
    private const double ZeroVariance = 1e-10;

    // numpy.isclose(r^2, 1) defaults, the "perfect fit" test of scikit-learn's f_regression(force_finite=True).
    private const double IsCloseAbsoluteTolerance = 1e-8;
    private const double IsCloseRelativeTolerance = 1e-5;

    // scikit-learn's mutual_info_regression default neighbour count.
    private const int MutualInfoNeighbors = 3;

    // Euler-Mascheroni constant: digamma(m) = H(m - 1) - gamma for a positive integer m.
    private const double EulerGamma = 0.57721566490153286060651209;

    // Scale of the tie-breaking noise of scikit-learn's mutual_info_regression.
    private const double TieNoiseScale = 1e-10;

    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    // Encodes sorted distinct values of target into classIdx[0..n-1] and classCounts[0..k-1].
    // Returns -1 if any target value is NaN (caller falls back to engine path).
    private static int TryEncodeClasses<T>(Vector<T> target, int[] classIdx, out int[] classCounts)
    {
        int n = target.Length;
        const int SmallCap = 32;
        double[] small = ArrayPool<double>.Shared.Rent(SmallCap);
        bool overflow = false;
        int k = 0;
        try
        {
            if (typeof(T) == typeof(double))
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref tRef, i);
                    if (double.IsNaN(v)) { classCounts = Array.Empty<int>(); return -1; }
                    int pos = -1;
                    for (int c = 0; c < k; c++)
                    {
                        if (small[c] == v) { pos = c; break; }
                    }

                    if (pos < 0)
                    {
                        if (k == SmallCap) { overflow = true; break; }
                        small[k++] = v;
                    }
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref tRef, i);
                    if (float.IsNaN(v)) { classCounts = Array.Empty<int>(); return -1; }
                    double dv = v;
                    int pos = -1;
                    for (int c = 0; c < k; c++)
                    {
                        if (small[c] == dv) { pos = c; break; }
                    }

                    if (pos < 0)
                    {
                        if (k == SmallCap) { overflow = true; break; }
                        small[k++] = dv;
                    }
                }
            }

            if (!overflow)
            {
                Array.Sort(small, 0, k);
                classCounts = ArrayPool<int>.Shared.Rent(k);
                Array.Clear(classCounts, 0, k);
                if (typeof(T) == typeof(double))
                {
                    ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref tRef, i);
                        int c = 0;
                        while (small[c] != v) c++;
                        classIdx[i] = c;
                        classCounts[c]++;
                    }
                }
                else
                {
                    ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref tRef, i);
                        int c = 0;
                        while (small[c] != v) c++;
                        classIdx[i] = c;
                        classCounts[c]++;
                    }
                }

                return k;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(small);
        }

        double[] sorted = ArrayPool<double>.Shared.Rent(n);
        try
        {
            if (typeof(T) == typeof(double))
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref tRef, i);
                    if (double.IsNaN(v)) { classCounts = Array.Empty<int>(); return -1; }
                    sorted[i] = v;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref tRef, i);
                    if (float.IsNaN(v)) { classCounts = Array.Empty<int>(); return -1; }
                    sorted[i] = v;
                }
            }

            Array.Sort(sorted, 0, n);
            k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || sorted[i] != sorted[i - 1])
                {
                    sorted[k++] = sorted[i];
                }
            }

            classCounts = ArrayPool<int>.Shared.Rent(k);
            Array.Clear(classCounts, 0, k);
            if (typeof(T) == typeof(double))
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int c = Array.BinarySearch(sorted, 0, k, Unsafe.Add(ref tRef, i));
                    classIdx[i] = c;
                    classCounts[c]++;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int c = Array.BinarySearch(sorted, 0, k, (double)Unsafe.Add(ref tRef, i));
                    classIdx[i] = c;
                    classCounts[c]++;
                }
            }

            return k;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sorted);
        }
    }

    /// <summary>
    /// Scores every feature (column) of <paramref name="data"/> against <paramref name="target"/>.
    /// </summary>
    /// <returns>The scores and the p-values; the p-values are null for mutual information, which has none.</returns>
    public static (Vector<T> Scores, Vector<T>? PValues) ComputeScores<T>(
        Matrix<T> data, Vector<T> target, SelectKBestScoreFunc scoringFunction)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match the number of rows in data.");

        switch (scoringFunction)
        {
            case SelectKBestScoreFunc.FRegression:
                return FRegression(data, target);
            case SelectKBestScoreFunc.MutualInfoRegression:
                return (MutualInfoRegression(data, target), null);
            case SelectKBestScoreFunc.FClassif:
                return FClassif(data, target);
            case SelectKBestScoreFunc.Chi2:
                return Chi2(data, target);
            default:
                throw new ArgumentOutOfRangeException(nameof(scoringFunction), scoringFunction, "Unknown scoring function.");
        }
    }

    /// <summary>
    /// Scores every feature and requires p-values, as the p-value based selectors (false positive rate, false
    /// discovery rate, family-wise error) do; scikit-learn rejects a scorer without p-values there too.
    /// </summary>
    public static (Vector<T> Scores, Vector<T> PValues) ComputeScoresWithPValues<T>(
        Matrix<T> data, Vector<T> target, SelectKBestScoreFunc scoringFunction)
    {
        var (scores, pValues) = ComputeScores(data, target, scoringFunction);
        if (pValues is null)
            throw new ArgumentException(
                $"The {scoringFunction} scoring function produces no p-values; p-value based selection needs one that does.",
                nameof(scoringFunction));
        return (scores, pValues);
    }

    /// <summary>
    /// The class of every row as its position among the sorted distinct target values (numpy.unique), and the
    /// one-hot [n, classes] membership.
    /// </summary>
    public static Tensor<T> ClassOneHot<T>(Vector<T> target, out int classCount)
    {
        var engine = AiDotNetEngine.Current;
        if (target.Length == 0)
        {
            classCount = 0;
            return new Tensor<T>(new[] { 0, 0 });
        }

        if (CanUseDirectCpuReal<T>())
        {
            int n = target.Length;
            int[] classIdx = ArrayPool<int>.Shared.Rent(n);
            int[]? classCounts = null;
            try
            {
                int k = TryEncodeClasses(target, classIdx, out classCounts);
                if (k >= 0)
                {
                    classCount = k;
                    var result = new Tensor<T>(new[] { n, k });
                    if (typeof(T) == typeof(double))
                    {
                        ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                        for (int i = 0; i < n; i++) Unsafe.Add(ref dRef, i * k + classIdx[i]) = 1.0;
                    }
                    else
                    {
                        ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                        for (int i = 0; i < n; i++) Unsafe.Add(ref dRef, i * k + classIdx[i]) = 1.0f;
                    }

                    return result;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classIdx);
                if (classCounts is not null && classCounts.Length > 0) ArrayPool<int>.Shared.Return(classCounts);
            }
        }

        var (classes, inverse, _) = engine.TensorUniqueWithInfo(FilterStatisticTensorOps.AsTensor(target), true, true, false);
        if (inverse is null)
            throw new InvalidOperationException("The engine returned no inverse map for the class labels.");
        classCount = classes.Length;
        return FilterStatisticTensorOps.ClassOneHot<T>(inverse.ToArray(), classCount);
    }

    // sklearn.feature_selection.f_classif
    private static (Vector<T> Scores, Vector<T>? PValues) FClassif<T>(Matrix<T> data, Vector<T> target)
    {
        int n = data.Rows;
        int p = data.Columns;
        if (CanUseDirectCpuReal<T>() && n > 0)
        {
            int[] classIdx = ArrayPool<int>.Shared.Rent(n);
            int[]? classCounts = null;
            try
            {
                int k = TryEncodeClasses(target, classIdx, out classCounts);
                if (k >= 0)
                {
                    int dfBetween = k - 1;
                    int dfWithin = n - k;
                    if (dfBetween <= 0)
                        throw new ArgumentException(
                            "The FClassif scoring function needs a target with at least two classes; this target has one value.",
                            nameof(target));
                    if (dfWithin <= 0)
                        throw new ArgumentException(
                            $"The FClassif scoring function needs more rows ({n}) than classes ({k}); every distinct target value " +
                            "is a class, so a continuous target needs the FRegression scoring function.", nameof(target));

                    var fTensor = new Tensor<T>(new[] { p });
                    if (p > 0)
                    {
                        double[] colMean = ArrayPool<double>.Shared.Rent(p);
                        double[] colMin = ArrayPool<double>.Shared.Rent(p);
                        double[] colMax = ArrayPool<double>.Shared.Rent(p);
                        double[] colSpread = ArrayPool<double>.Shared.Rent(p);
                        double[] classSums = ArrayPool<double>.Shared.Rent(k * p);
                        double[] totalSq = ArrayPool<double>.Shared.Rent(p);
                        try
                        {
                            Array.Clear(colMean, 0, p);
                            Array.Clear(colSpread, 0, p);
                            Array.Clear(classSums, 0, k * p);
                            Array.Clear(totalSq, 0, p);
                            double invN = 1.0 / n;
                            if (typeof(T) == typeof(double))
                            {
                                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                                for (int j = 0; j < p; j++)
                                {
                                    double v0 = Unsafe.Add(ref xRef, j);
                                    colMin[j] = v0;
                                    colMax[j] = v0;
                                }

                                for (int r = 0; r < n; r++)
                                {
                                    int off = r * p;
                                    for (int j = 0; j < p; j++)
                                    {
                                        double v = Unsafe.Add(ref xRef, off + j);
                                        colMean[j] += v;
                                        if (v < colMin[j]) colMin[j] = v;
                                        if (v > colMax[j]) colMax[j] = v;
                                    }
                                }

                                for (int j = 0; j < p; j++) colMean[j] *= invN;
                                for (int r = 0; r < n; r++)
                                {
                                    int off = r * p;
                                    for (int j = 0; j < p; j++)
                                    {
                                        double a = Math.Abs(Unsafe.Add(ref xRef, off + j) - colMean[j]);
                                        if (a > colSpread[j]) colSpread[j] = a;
                                    }
                                }

                                for (int j = 0; j < p; j++)
                                {
                                    // Keep the spread itself (0 marks a constant column) and divide by it below:
                                    // a subnormal spread has an infinite reciprocal, which turned the class sums NaN.
                                    colSpread[j] = (colMax[j] != colMin[j] && colSpread[j] > 0.0) ? colSpread[j] : 0.0;
                                }

                                for (int r = 0; r < n; r++)
                                {
                                    int off = r * p;
                                    int cOff = classIdx[r] * p;
                                    for (int j = 0; j < p; j++)
                                    {
                                        double spread = colSpread[j];
                                        if (spread == 0.0) continue;
                                        double u = (Unsafe.Add(ref xRef, off + j) - colMean[j]) / spread;
                                        classSums[cOff + j] += u;
                                        totalSq[j] += u * u;
                                    }
                                }
                            }
                            else
                            {
                                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                                for (int j = 0; j < p; j++)
                                {
                                    double v0 = Unsafe.Add(ref xRef, j);
                                    colMin[j] = v0;
                                    colMax[j] = v0;
                                }

                                for (int r = 0; r < n; r++)
                                {
                                    int off = r * p;
                                    for (int j = 0; j < p; j++)
                                    {
                                        double v = Unsafe.Add(ref xRef, off + j);
                                        colMean[j] += v;
                                        if (v < colMin[j]) colMin[j] = v;
                                        if (v > colMax[j]) colMax[j] = v;
                                    }
                                }

                                for (int j = 0; j < p; j++) colMean[j] *= invN;
                                for (int r = 0; r < n; r++)
                                {
                                    int off = r * p;
                                    for (int j = 0; j < p; j++)
                                    {
                                        double a = Math.Abs(Unsafe.Add(ref xRef, off + j) - colMean[j]);
                                        if (a > colSpread[j]) colSpread[j] = a;
                                    }
                                }

                                for (int j = 0; j < p; j++)
                                {
                                    // Keep the spread itself (0 marks a constant column) and divide by it below:
                                    // a subnormal spread has an infinite reciprocal, which turned the class sums NaN.
                                    colSpread[j] = (colMax[j] != colMin[j] && colSpread[j] > 0.0) ? colSpread[j] : 0.0;
                                }

                                for (int r = 0; r < n; r++)
                                {
                                    int off = r * p;
                                    int cOff = classIdx[r] * p;
                                    for (int j = 0; j < p; j++)
                                    {
                                        double spread = colSpread[j];
                                        if (spread == 0.0) continue;
                                        double u = (Unsafe.Add(ref xRef, off + j) - colMean[j]) / spread;
                                        classSums[cOff + j] += u;
                                        totalSq[j] += u * u;
                                    }
                                }
                            }

                            double invDfB = 1.0 / dfBetween;
                            double invDfW = 1.0 / dfWithin;
                            if (typeof(T) == typeof(double))
                            {
                                ref double fRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fTensor.AsWritableSpan()));
                                for (int j = 0; j < p; j++)
                                {
                                    double ssB = 0.0;
                                    for (int c = 0; c < k; c++)
                                    {
                                        double s = classSums[c * p + j];
                                        ssB += (s * s) / classCounts[c];
                                    }

                                    double ssW = totalSq[j] - ssB;
                                    if (ssW < 0.0) ssW = 0.0;
                                    double msB = ssB * invDfB;
                                    double msW = ssW * invDfW;
                                    Unsafe.Add(ref fRef, j) = msW > ZeroVariance ? (msB / msW) : (msB > ZeroVariance ? double.PositiveInfinity : 0.0);
                                }
                            }
                            else
                            {
                                ref float fRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fTensor.AsWritableSpan()));
                                for (int j = 0; j < p; j++)
                                {
                                    double ssB = 0.0;
                                    for (int c = 0; c < k; c++)
                                    {
                                        double s = classSums[c * p + j];
                                        ssB += (s * s) / classCounts[c];
                                    }

                                    double ssW = totalSq[j] - ssB;
                                    if (ssW < 0.0) ssW = 0.0;
                                    double msB = ssB * invDfB;
                                    double msW = ssW * invDfW;
                                    Unsafe.Add(ref fRef, j) = (float)(msW > ZeroVariance ? (msB / msW) : (msB > ZeroVariance ? double.PositiveInfinity : 0.0));
                                }
                            }
                        }
                        finally
                        {
                            ArrayPool<double>.Shared.Return(colMean);
                            ArrayPool<double>.Shared.Return(colMin);
                            ArrayPool<double>.Shared.Return(colMax);
                            ArrayPool<double>.Shared.Return(colSpread);
                            ArrayPool<double>.Shared.Return(classSums);
                            ArrayPool<double>.Shared.Return(totalSq);
                        }
                    }

                    return (fTensor.ToVector(), FilterStatisticTensorOps.FSurvival(fTensor, dfBetween, dfWithin).ToVector());
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classIdx);
                if (classCounts is not null && classCounts.Length > 0) ArrayPool<int>.Shared.Return(classCounts);
            }
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();

        var oneHot = ClassOneHot(target, out int kFallback);
        int dfBetweenFallback = kFallback - 1;
        int dfWithinFallback = n - kFallback;

        // every distinct target value is a class: a constant target has no second class, and a continuous one (all
        // values distinct) leaves no within-class degrees of freedom, so f_classif has no statistic at all
        if (dfBetweenFallback <= 0)
            throw new ArgumentException(
                "The FClassif scoring function needs a target with at least two classes; this target has one value.",
                nameof(target));
        if (dfWithinFallback <= 0)
            throw new ArgumentException(
                $"The FClassif scoring function needs more rows ({n}) than classes ({kFallback}); every distinct target value " +
                "is a class, so a continuous target needs the FRegression scoring function.", nameof(target));

        // F is unchanged by scaling a feature, so every feature is centred and divided by its largest deviation
        // first: the sums of squares then stay at most n (raw ones overflow Half past 256) and the zero-scatter
        // cut-off below is relative to the feature's spread; a constant feature (all zero) scores 0 with p = 1
        var scaled = FeatureScoringTensorOps.UnitDeviationColumns(FilterStatisticTensorOps.AsTensor(data), out _);
        var (ssBetween, ssWithin) = FilterStatisticTensorOps.AnovaSums(scaled, oneHot);
        var msBetween = engine.TensorDivideScalar(ssBetween, ops.FromDouble(dfBetweenFallback));
        var msWithin = engine.TensorDivideScalar(ssWithin, ops.FromDouble(dfWithinFallback));

        // no within-class scatter: class means that differ separate the classes exactly (F = +inf)
        var f = FilterStatisticTensorOps.SeparationAwareRatio(msBetween, msWithin, ZeroVariance);
        return (f.ToVector(), FilterStatisticTensorOps.FSurvival(f, dfBetweenFallback, dfWithinFallback).ToVector());
    }

    // sklearn.feature_selection.f_regression (center=True, force_finite=True)
    private static (Vector<T> Scores, Vector<T>? PValues) FRegression<T>(Matrix<T> data, Vector<T> target)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = data.Rows;
        int p = data.Columns;
        int df = n - 2;
        if (df <= 0)
            return Uninformative<T>(p);

        if (CanUseDirectCpuReal<T>() && p > 0)
        {
            return FRegressionDirect(data, target, n, p, df);
        }

        var x = FilterStatisticTensorOps.AsTensor(data);
        var y = FilterStatisticTensorOps.AsTensor(target);

        // a constant target leaves r undefined for every feature (scikit-learn: NaN, forced to F = 0 with p = 1)
        if (ops.Equals(engine.TensorMaxValue(y), engine.TensorMinValue(y)))
            return Uninformative<T>(p);

        // r of every feature (scale-free, so its sums stay in range for Half), squared; a constant feature (max = min)
        // has an undefined correlation, scored 0 with p = 1
        var r2 = engine.TensorSquare(FeatureScoringTensorOps.Correlation(x, y));
        var constantFeature = engine.TensorEquals(PreprocessingTensorOps.ColumnMax(x), PreprocessingTensorOps.ColumnMin(x));
        var informative = PreprocessingTensorOps.OneMinus(constantFeature);

        // F = r^2 / (1 - r^2) (n - 2). scikit-learn's force_finite replaces scores only when some F is not finite: an
        // exact fit (1 - r^2 = 0, or below 0 by rounding) or a constant feature (NaN). Then every feature whose r^2
        // is numpy.isclose to 1 takes the largest finite value with p = 0; otherwise near-perfect fits keep their
        // finite F, so a closer fit still ranks above a looser one
        var oneMinusR2 = PreprocessingTensorOps.OneMinus(r2);
        var f = engine.TensorMultiplyScalar(
            FilterStatisticTensorOps.GuardedDivide(r2, oneMinusR2, 0.0, ops.Zero), ops.FromDouble(df));
        var pValues = FilterStatisticTensorOps.FSurvival(f, 1, df);
        bool forceFinite = engine.TensorCountNonzero(engine.TensorLessThan(oneMinusR2, ops.Zero)) > 0
            || engine.TensorCountNonzero(engine.TensorEquals(oneMinusR2, ops.Zero)) > 0
            || engine.TensorCountNonzero(constantFeature) > 0;
        if (forceFinite)
        {
            var perfect = engine.TensorLessThan(
                engine.TensorAbs(oneMinusR2), ops.FromDouble(IsCloseAbsoluteTolerance + IsCloseRelativeTolerance));
            f = engine.TensorWhere(perfect, FilterStatisticTensorOps.FilledLike(f, ops.MaxValue), f);
            pValues = engine.TensorWhere(perfect, FilterStatisticTensorOps.FilledLike(pValues, ops.Zero), pValues);
        }

        f = engine.TensorWhere(informative, f, FilterStatisticTensorOps.FilledLike(f, ops.Zero));
        pValues = engine.TensorWhere(informative, pValues, FilterStatisticTensorOps.FilledLike(pValues, ops.One));
        return (f.ToVector(), pValues.ToVector());
    }

    private static (Vector<T> Scores, Vector<T>? PValues) FRegressionDirect<T>(Matrix<T> data, Vector<T> target, int n, int p, int df)
    {
        double invN = 1.0 / n;
        double[] yUnit = ArrayPool<double>.Shared.Rent(n);
        double[] colMean = ArrayPool<double>.Shared.Rent(p);
        double[] colMin = ArrayPool<double>.Shared.Rent(p);
        double[] colMax = ArrayPool<double>.Shared.Rent(p);
        double[] colSpread = ArrayPool<double>.Shared.Rent(p);
        double[] colDot = ArrayPool<double>.Shared.Rent(p);
        double[] colSq = ArrayPool<double>.Shared.Rent(p);
        double[] oneMinusR2 = ArrayPool<double>.Shared.Rent(p);
        bool[] isConst = ArrayPool<bool>.Shared.Rent(p);
        try
        {
            double yMin = 0.0;
            double yMax = 0.0;
            double ySum = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                yMin = yMax = Unsafe.Add(ref yRef, 0);
                for (int r = 0; r < n; r++)
                {
                    double yv = Unsafe.Add(ref yRef, r);
                    ySum += yv;
                    if (yv < yMin) yMin = yv;
                    if (yv > yMax) yMax = yv;
                }

                if (yMin == yMax) return Uninformative<T>(p);
                double yMean = ySum * invN;
                double ySpread = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double d = Unsafe.Add(ref yRef, r) - yMean;
                    yUnit[r] = d;
                    double a = Math.Abs(d);
                    if (a > ySpread) ySpread = a;
                }

                // Divide rather than multiply by 1/ySpread: a subnormal spread has an infinite reciprocal.
                double ySq = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double v = ySpread > 0.0 ? yUnit[r] / ySpread : 0.0;
                    yUnit[r] = v;
                    ySq += v * v;
                }

                double yNorm = Math.Sqrt(ySq);
                Array.Clear(colMean, 0, p);
                Array.Clear(colSpread, 0, p);
                Array.Clear(colDot, 0, p);
                Array.Clear(colSq, 0, p);
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                for (int j = 0; j < p; j++) colMin[j] = colMax[j] = Unsafe.Add(ref xRef, j);
                for (int r = 0; r < n; r++)
                {
                    int off = r * p;
                    for (int j = 0; j < p; j++)
                    {
                        double xv = Unsafe.Add(ref xRef, off + j);
                        colMean[j] += xv;
                        if (xv < colMin[j]) colMin[j] = xv;
                        if (xv > colMax[j]) colMax[j] = xv;
                    }
                }

                for (int j = 0; j < p; j++) colMean[j] *= invN;
                for (int r = 0; r < n; r++)
                {
                    int off = r * p;
                    for (int j = 0; j < p; j++)
                    {
                        double a = Math.Abs(Unsafe.Add(ref xRef, off + j) - colMean[j]);
                        if (a > colSpread[j]) colSpread[j] = a;
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    bool c = colMin[j] == colMax[j];
                    isConst[j] = c;
                    colSpread[j] = (!c && colSpread[j] > 0.0) ? colSpread[j] : 0.0;
                }

                for (int r = 0; r < n; r++)
                {
                    int off = r * p;
                    double yu = yUnit[r];
                    for (int j = 0; j < p; j++)
                    {
                        double spread = colSpread[j];
                        if (spread == 0.0) continue;
                        double u = (Unsafe.Add(ref xRef, off + j) - colMean[j]) / spread;
                        colDot[j] += u * yu;
                        colSq[j] += u * u;
                    }
                }

                return FinalizeFRegression<T>(p, df, yNorm, colDot, colSq, oneMinusR2, isConst);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                yMin = yMax = Unsafe.Add(ref yRef, 0);
                for (int r = 0; r < n; r++)
                {
                    double yv = Unsafe.Add(ref yRef, r);
                    ySum += yv;
                    if (yv < yMin) yMin = yv;
                    if (yv > yMax) yMax = yv;
                }

                if (yMin == yMax) return Uninformative<T>(p);
                double yMean = ySum * invN;
                double ySpread = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double d = Unsafe.Add(ref yRef, r) - yMean;
                    yUnit[r] = d;
                    double a = Math.Abs(d);
                    if (a > ySpread) ySpread = a;
                }

                // Divide rather than multiply by 1/ySpread: a subnormal spread has an infinite reciprocal.
                double ySq = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double v = ySpread > 0.0 ? yUnit[r] / ySpread : 0.0;
                    yUnit[r] = v;
                    ySq += v * v;
                }

                double yNorm = Math.Sqrt(ySq);
                Array.Clear(colMean, 0, p);
                Array.Clear(colSpread, 0, p);
                Array.Clear(colDot, 0, p);
                Array.Clear(colSq, 0, p);
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                for (int j = 0; j < p; j++) colMin[j] = colMax[j] = Unsafe.Add(ref xRef, j);
                for (int r = 0; r < n; r++)
                {
                    int off = r * p;
                    for (int j = 0; j < p; j++)
                    {
                        double xv = Unsafe.Add(ref xRef, off + j);
                        colMean[j] += xv;
                        if (xv < colMin[j]) colMin[j] = xv;
                        if (xv > colMax[j]) colMax[j] = xv;
                    }
                }

                for (int j = 0; j < p; j++) colMean[j] *= invN;
                for (int r = 0; r < n; r++)
                {
                    int off = r * p;
                    for (int j = 0; j < p; j++)
                    {
                        double a = Math.Abs(Unsafe.Add(ref xRef, off + j) - colMean[j]);
                        if (a > colSpread[j]) colSpread[j] = a;
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    bool c = colMin[j] == colMax[j];
                    isConst[j] = c;
                    colSpread[j] = (!c && colSpread[j] > 0.0) ? colSpread[j] : 0.0;
                }

                for (int r = 0; r < n; r++)
                {
                    int off = r * p;
                    double yu = yUnit[r];
                    for (int j = 0; j < p; j++)
                    {
                        double spread = colSpread[j];
                        if (spread == 0.0) continue;
                        double u = (Unsafe.Add(ref xRef, off + j) - colMean[j]) / spread;
                        colDot[j] += u * yu;
                        colSq[j] += u * u;
                    }
                }

                return FinalizeFRegression<T>(p, df, yNorm, colDot, colSq, oneMinusR2, isConst);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yUnit);
            ArrayPool<double>.Shared.Return(colMean);
            ArrayPool<double>.Shared.Return(colMin);
            ArrayPool<double>.Shared.Return(colMax);
            ArrayPool<double>.Shared.Return(colSpread);
            ArrayPool<double>.Shared.Return(colDot);
            ArrayPool<double>.Shared.Return(colSq);
            ArrayPool<double>.Shared.Return(oneMinusR2);
            ArrayPool<bool>.Shared.Return(isConst);
        }
    }

    private static (Vector<T> Scores, Vector<T>? PValues) FinalizeFRegression<T>(
        int p, int df, double yNorm, double[] colDot, double[] colSq, double[] oneMinusR2, bool[] isConst)
    {
        var fTensor = new Tensor<T>(new[] { p });
        bool forceFinite = false;
        double closeTol = IsCloseAbsoluteTolerance + IsCloseRelativeTolerance;
        if (typeof(T) == typeof(double))
        {
            ref double fRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fTensor.AsWritableSpan()));
            for (int j = 0; j < p; j++)
            {
                double denom = Math.Sqrt(colSq[j]) * yNorm;
                double r = (isConst[j] || !(denom > 0.0)) ? 0.0 : (colDot[j] / denom);
                double r2 = r * r;
                double omr = 1.0 - r2;
                oneMinusR2[j] = omr;
                if (omr <= 0.0 || isConst[j]) forceFinite = true;
                Unsafe.Add(ref fRef, j) = omr > 0.0 ? (r2 / omr) * df : 0.0;
            }

            var pVec = FilterStatisticTensorOps.FSurvival(fTensor, 1, df).ToVector();
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
            for (int j = 0; j < p; j++)
            {
                if (forceFinite && Math.Abs(oneMinusR2[j]) < closeTol)
                {
                    Unsafe.Add(ref fRef, j) = double.MaxValue;
                    Unsafe.Add(ref pRef, j) = 0.0;
                }

                if (isConst[j])
                {
                    Unsafe.Add(ref fRef, j) = 0.0;
                    Unsafe.Add(ref pRef, j) = 1.0;
                }
            }

            return (fTensor.ToVector(), pVec);
        }
        else
        {
            ref float fRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fTensor.AsWritableSpan()));
            for (int j = 0; j < p; j++)
            {
                // The fallback holds r, r^2 and 1 - r^2 in float, so round the same way before the exact-fit
                // test: a perfect float fit whose double r lands a hair below 1 (two rounded roots in the
                // denominator) still gives 1 - r^2 = 0 and the documented float.MaxValue / p = 0 score.
                double denom = Math.Sqrt(colSq[j]) * yNorm;
                float r = (isConst[j] || !(denom > 0.0)) ? 0.0f : (float)(colDot[j] / denom);
                float r2 = r * r;
                float omr = 1.0f - r2;
                oneMinusR2[j] = omr;
                if (omr <= 0.0f || isConst[j]) forceFinite = true;
                Unsafe.Add(ref fRef, j) = omr > 0.0f ? (r2 / omr) * df : 0.0f;
            }

            var pVec = FilterStatisticTensorOps.FSurvival(fTensor, 1, df).ToVector();
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
            for (int j = 0; j < p; j++)
            {
                if (forceFinite && Math.Abs(oneMinusR2[j]) < closeTol)
                {
                    Unsafe.Add(ref fRef, j) = float.MaxValue;
                    Unsafe.Add(ref pRef, j) = 0.0f;
                }

                if (isConst[j])
                {
                    Unsafe.Add(ref fRef, j) = 0.0f;
                    Unsafe.Add(ref pRef, j) = 1.0f;
                }
            }

            return (fTensor.ToVector(), pVec);
        }
    }

    // sklearn.feature_selection.chi2
    private static (Vector<T> Scores, Vector<T>? PValues) Chi2<T>(Matrix<T> data, Vector<T> target)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = data.Rows;
        int p = data.Columns;
        if (CanUseDirectCpuReal<T>() && n > 0 && p > 0)
        {
            int[] classIdx = ArrayPool<int>.Shared.Rent(n);
            int[]? classCounts = null;
            double[] scaleBuf = ArrayPool<double>.Shared.Rent(p);
            double[] invScale = ArrayPool<double>.Shared.Rent(p);
            double[] featureTotalBuf = ArrayPool<double>.Shared.Rent(p);
            double[]? observedBuf = null;
            try
            {
                int total = n * p;
                Array.Clear(scaleBuf, 0, p);
                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i);
                        if (v < 0.0) throw new ArgumentException("The chi-squared score needs non-negative feature values (counts or frequencies).");
                    }

                    for (int r = 0; r < n; r++)
                    {
                        int off = r * p;
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref xRef, off + j);
                            if (v > scaleBuf[j]) scaleBuf[j] = v;
                        }
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        float v = Unsafe.Add(ref xRef, i);
                        if (v < 0.0f) throw new ArgumentException("The chi-squared score needs non-negative feature values (counts or frequencies).");
                    }

                    for (int r = 0; r < n; r++)
                    {
                        int off = r * p;
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref xRef, off + j);
                            if (v > scaleBuf[j]) scaleBuf[j] = v;
                        }
                    }
                }

                int kClasses = TryEncodeClasses(target, classIdx, out classCounts);
                if (kClasses >= 0)
                {
                    if (kClasses < 2) return Uninformative<T>(p);
                    for (int j = 0; j < p; j++)
                    {
                        if (scaleBuf[j] > 0.0) invScale[j] = 1.0 / scaleBuf[j];
                        else { scaleBuf[j] = 1.0; invScale[j] = 1.0; }
                    }

                    observedBuf = ArrayPool<double>.Shared.Rent(kClasses * p);
                    Array.Clear(observedBuf, 0, kClasses * p);
                    Array.Clear(featureTotalBuf, 0, p);
                    if (typeof(T) == typeof(double))
                    {
                        ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                        for (int r = 0; r < n; r++)
                        {
                            int off = r * p;
                            int cOff = classIdx[r] * p;
                            for (int j = 0; j < p; j++)
                            {
                                double sv = Unsafe.Add(ref xRef, off + j) * invScale[j];
                                observedBuf[cOff + j] += sv;
                                featureTotalBuf[j] += sv;
                            }
                        }
                    }
                    else
                    {
                        ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                        for (int r = 0; r < n; r++)
                        {
                            int off = r * p;
                            int cOff = classIdx[r] * p;
                            for (int j = 0; j < p; j++)
                            {
                                double sv = Unsafe.Add(ref xRef, off + j) * invScale[j];
                                observedBuf[cOff + j] += sv;
                                featureTotalBuf[j] += sv;
                            }
                        }
                    }

                    var chi2Tensor = new Tensor<T>(new[] { p });
                    double invN = 1.0 / n;
                    if (typeof(T) == typeof(double))
                    {
                        ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(chi2Tensor.AsWritableSpan()));
                        for (int j = 0; j < p; j++)
                        {
                            double ft = featureTotalBuf[j];
                            double sum = 0.0;
                            if (ft > 0.0)
                            {
                                for (int c = 0; c < kClasses; c++)
                                {
                                    double exp = classCounts[c] * invN * ft;
                                    double diff = observedBuf[c * p + j] - exp;
                                    if (exp > 0.0) sum += diff * (diff / exp);
                                }
                            }

                            Unsafe.Add(ref cRef, j) = sum * scaleBuf[j];
                        }

                        var pVec = FilterStatisticTensorOps.ChiSquareSurvival(chi2Tensor, kClasses - 1).ToVector();
                        ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                        for (int j = 0; j < p; j++)
                        {
                            if (!(featureTotalBuf[j] > 0.0)) Unsafe.Add(ref pRef, j) = 1.0;
                        }

                        return (chi2Tensor.ToVector(), pVec);
                    }
                    else
                    {
                        ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(chi2Tensor.AsWritableSpan()));
                        for (int j = 0; j < p; j++)
                        {
                            double ft = featureTotalBuf[j];
                            double sum = 0.0;
                            if (ft > 0.0)
                            {
                                for (int c = 0; c < kClasses; c++)
                                {
                                    double exp = classCounts[c] * invN * ft;
                                    double diff = observedBuf[c * p + j] - exp;
                                    if (exp > 0.0) sum += diff * (diff / exp);
                                }
                            }

                            Unsafe.Add(ref cRef, j) = (float)(sum * scaleBuf[j]);
                        }

                        var pVec = FilterStatisticTensorOps.ChiSquareSurvival(chi2Tensor, kClasses - 1).ToVector();
                        ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                        for (int j = 0; j < p; j++)
                        {
                            if (!(featureTotalBuf[j] > 0.0)) Unsafe.Add(ref pRef, j) = 1.0f;
                        }

                        return (chi2Tensor.ToVector(), pVec);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classIdx);
                if (classCounts is not null && classCounts.Length > 0) ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<double>.Shared.Return(scaleBuf);
                ArrayPool<double>.Shared.Return(invScale);
                ArrayPool<double>.Shared.Return(featureTotalBuf);
                if (observedBuf is not null) ArrayPool<double>.Shared.Return(observedBuf);
            }
        }

        var x = FilterStatisticTensorOps.AsTensor(data);

        if (n > 0 && engine.TensorCountNonzero(engine.TensorLessThan(x, ops.Zero)) > 0)
            throw new ArgumentException("The chi-squared score needs non-negative feature values (counts or frequencies).");

        var oneHot = ClassOneHot(target, out int k);
        if (k < 2)
            return Uninformative<T>(p);

        // chi2 of a feature scaled by c is c times its chi2, so every feature is divided by its largest value first and
        // its statistic multiplied back at the end: the class sums and the feature total then stay at most n, where the
        // raw sums of count data overflowed Half past 65504 (total = inf, O - E = inf - inf = NaN)
        var largest = PreprocessingTensorOps.ColumnMax(x);
        var scale = engine.TensorWhere(
            engine.TensorGreaterThan(largest, ops.Zero), largest, FilterStatisticTensorOps.FilledLike(largest, ops.One));
        var scaled = engine.TensorDivide(x, FilterStatisticTensorOps.RowBroadcast(scale, n));

        // observed[c, j] = sum of feature j over class c; expected = P(class c) * total of feature j
        var observed = engine.TensorMatMul(engine.TensorTranspose(oneHot), scaled);
        var classProbability = engine.TensorDivideScalar(FeatureScoringTensorOps.Counts(oneHot, 0), ops.FromDouble(n));
        var featureTotal = engine.ReduceSum(scaled, new[] { 0 }, false);
        var expected = engine.TensorOuter(classProbability, featureTotal);

        // a feature that is zero everywhere has no expected mass: scored 0 with p = 1
        // (O - E) * ((O - E) / E): (O - E)^2 overflows Half once |O - E| passes 256
        var difference = engine.TensorSubtract(observed, expected);
        var terms = engine.TensorMultiply(
            difference, FilterStatisticTensorOps.GuardedDivide(difference, expected, 0.0, ops.Zero));
        var chi2 = engine.TensorMultiply(engine.ReduceSum(terms, new[] { 0 }, false), scale);
        var pValues = FilterStatisticTensorOps.ChiSquareSurvival(chi2, k - 1);
        var informative = engine.TensorGreaterThan(featureTotal, ops.Zero);
        pValues = engine.TensorWhere(informative, pValues, FilterStatisticTensorOps.FilledLike(pValues, ops.One));
        return (chi2.ToVector(), pValues.ToVector());
    }

    // sklearn.feature_selection.mutual_info_regression (n_neighbors = 3): MI = psi(n) + psi(k) - mean psi(n_x + 1)
    // - mean psi(n_y + 1), the Kraskov et al. (2004) estimator 1, on features and target scaled to unit (population)
    // standard deviation. With a noise seed it first adds the tie-breaking noise of scikit-learn,
    // 1e-10 max(1, mean |v|) N(0, 1) per column and for the target (its random_state); without one the data are used
    // as they are, so the estimate is deterministic. Rows run in blocks (see FeatureScoringTensorOps.RowBlocks) and
    // the k-th neighbour distance is a partial selection, so only a block x n slice of the pair distances is held: the
    // full [n, n] grids it replaced were 3.2 GB each at 20000 rows.
    internal static Vector<T> MutualInfoRegression<T>(
        Matrix<T> data, Vector<T> target, int neighbors = MutualInfoNeighbors, int? noiseSeed = null)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = data.Rows;
        int p = data.Columns;
        if (n <= neighbors || p == 0)
            return new Vector<T>(p);

        if (!noiseSeed.HasValue && neighbors > 0 && CanUseDirectCpuReal<T>())
        {
            return MutualInfoRegressionDirect(data, target, n, p, neighbors);
        }

        var digammaTable = DigammaTable<T>(n);
        T constant = ops.Add(
            ops.Subtract(ops.FromDouble(HarmonicNumber(n - 1)), ops.FromDouble(EulerGamma)),
            ops.Subtract(ops.FromDouble(HarmonicNumber(neighbors - 1)), ops.FromDouble(EulerGamma)));

        // the feature noise is drawn before the target noise, as scikit-learn does
        var random = noiseSeed.HasValue ? RandomHelper.CreateSeededRandom(noiseSeed.Value) : null;
        var x = FilterStatisticTensorOps.AsTensor(data);
        var columns = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
            columns[j] = WithTieNoise(ScaleToUnitStd(engine.Reshape(
                engine.TensorIndexSelect(x, new Tensor<int>(new[] { j }, new[] { 1 }), 1), new[] { n })), random);
        var y = WithTieNoise(ScaleToUnitStd(FilterStatisticTensorOps.AsTensor(target)), random);

        T infinity = ops.FromDouble(double.PositiveInfinity);
        T rowShare = ops.FromDouble(1.0 / n);
        var meanPsi = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
            meanPsi[j] = new Tensor<T>(new[] { 1 });

        foreach (var block in FeatureScoringTensorOps.RowBlocks(Enumerable.Range(0, n).ToArray(), n))
        {
            int start = block[0];
            int count = block.Length;
            var notSelf = PreprocessingTensorOps.OneMinus(FeatureScoringTensorOps.SelfMask<T>(block, n));
            var dy = FeatureScoringTensorOps.KeepOrFill(AbsoluteDifferences(y, start, count), notSelf, infinity);
            for (int j = 0; j < p; j++)
            {
                var dx = FeatureScoringTensorOps.KeepOrFill(AbsoluteDifferences(columns[j], start, count), notSelf, infinity);

                // distance to the k-th nearest neighbour in the joint space (max norm), self excluded: the largest of
                // the k smallest distances, from a top-k of the negated distances
                var joint = engine.TensorMax(dx, dy);
                var nearest = engine.TensorTopK(engine.TensorNegate(joint), neighbors, 1, out _);
                var radius = engine.ReduceMax(engine.TensorNegate(nearest), new[] { 1 }, true);
                var radiusGrid = engine.TensorBroadcastTo(radius, new[] { count, n });

                // neighbours strictly inside that radius in each marginal space, counted in int (a 0/1 sum in T stops
                // counting at 2048 for Half)
                var nx = engine.ReduceSum(engine.TensorLessThan(dx, radiusGrid).Cast<int>(), new[] { 1 }, false);
                var ny = engine.ReduceSum(engine.TensorLessThan(dy, radiusGrid).Cast<int>(), new[] { 1 }, false);
                var psi = engine.TensorAdd(engine.TensorGather(digammaTable, nx, 0), engine.TensorGather(digammaTable, ny, 0));

                // the row means, every term divided by n before the sum (a sum of n digammas overflows Half)
                meanPsi[j] = engine.TensorAdd(meanPsi[j],
                    engine.ReduceSum(engine.TensorMultiplyScalar(psi, rowShare), new[] { 0 }, true));
            }
        }

        // MI = psi(n) + psi(k) - (mean psi(n_x + 1) + mean psi(n_y + 1)), clipped at 0 as scikit-learn does
        var mi = engine.TensorAddScalar(engine.TensorNegate(engine.TensorConcatenate(meanPsi, 0)), constant);
        return engine.TensorMax(mi, ops.Zero).ToVector();
    }

    private static void ScaleToUnitStdInPlace(double[] buf, int n)
    {
        double sum = 0.0;
        for (int i = 0; i < n; i++) sum += buf[i];
        double mean = sum / n;
        double largest = 0.0;
        for (int i = 0; i < n; i++)
        {
            double a = Math.Abs(buf[i] - mean);
            if (a > largest) largest = a;
        }

        if (!(largest > 0.0)) return;
        double invLargest = 1.0 / largest;
        double sumSq = 0.0;
        for (int i = 0; i < n; i++)
        {
            double u = (buf[i] - mean) * invLargest;
            sumSq += u * u;
        }

        double std = largest * (Math.Sqrt(sumSq) / Math.Sqrt(n));
        if (!(std > 0.0)) return;
        double invStd = 1.0 / std;
        for (int i = 0; i < n; i++) buf[i] *= invStd;
    }

    // Replaces the root of the max-heap heap[0..count) with value and sifts it down.
    private static void ReplaceMaxHeapRoot(double[] heap, int count, double value)
    {
        int i = 0;
        while (true)
        {
            int left = 2 * i + 1;
            if (left >= count) break;
            int right = left + 1;
            int largest = right < count && heap[right] > heap[left] ? right : left;
            if (!(heap[largest] > value)) break;
            heap[i] = heap[largest];
            i = largest;
        }

        heap[i] = value;
    }

    private static Vector<T> MutualInfoRegressionDirect<T>(Matrix<T> data, Vector<T> target, int n, int p, int neighbors)
    {
        double[] digamma = ArrayPool<double>.Shared.Rent(n);
        double[] yBuf = ArrayPool<double>.Shared.Rent(n);
        double[] xBuf = ArrayPool<double>.Shared.Rent(n);
        double[] kNearest = ArrayPool<double>.Shared.Rent(neighbors);
        try
        {
            double h = 0.0;
            digamma[0] = -EulerGamma;
            for (int i = 1; i < n; i++)
            {
                h += 1.0 / i;
                digamma[i] = h - EulerGamma;
            }

            double constant = (HarmonicNumber(n - 1) - EulerGamma) + (HarmonicNumber(neighbors - 1) - EulerGamma);
            double invN = 1.0 / n;

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++) yBuf[i] = Unsafe.Add(ref yRef, i);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++) yBuf[i] = Unsafe.Add(ref yRef, i);
            }

            ScaleToUnitStdInPlace(yBuf, n);

            var result = new Vector<T>(p);
            for (int j = 0; j < p; j++)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    for (int i = 0; i < n; i++) xBuf[i] = Unsafe.Add(ref xRef, i * p + j);
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    for (int i = 0; i < n; i++) xBuf[i] = Unsafe.Add(ref xRef, i * p + j);
                }

                ScaleToUnitStdInPlace(xBuf, n);

                double meanPsiSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double xi = xBuf[i];
                    double yi = yBuf[i];
                    // kNearest is a bounded max-heap of the k smallest distances seen so far: its root is the current
                    // k-th neighbour distance, and an insertion costs O(log k) rather than a rescan of all k slots.
                    for (int t = 0; t < neighbors; t++) kNearest[t] = double.PositiveInfinity;

                    for (int m = 0; m < n; m++)
                    {
                        if (m == i) continue;
                        double dx = Math.Abs(xi - xBuf[m]);
                        double dy = Math.Abs(yi - yBuf[m]);
                        double d = dx >= dy ? dx : dy;
                        if (d < kNearest[0])
                        {
                            ReplaceMaxHeapRoot(kNearest, neighbors, d);
                        }
                    }

                    double radius = kNearest[0];
                    int nx = 0;
                    int ny = 0;
                    for (int m = 0; m < n; m++)
                    {
                        if (m == i) continue;
                        if (Math.Abs(xi - xBuf[m]) < radius) nx++;
                        if (Math.Abs(yi - yBuf[m]) < radius) ny++;
                    }

                    meanPsiSum += (digamma[nx] + digamma[ny]) * invN;
                }

                double miVal = constant - meanPsiSum;
                if (miVal < 0.0) miVal = 0.0;
                if (typeof(T) == typeof(double))
                {
                    Unsafe.Add(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan())), j) = miVal;
                }
                else
                {
                    Unsafe.Add(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan())), j) = (float)miVal;
                }
            }

            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(digamma);
            ArrayPool<double>.Shared.Return(yBuf);
            ArrayPool<double>.Shared.Return(xBuf);
            ArrayPool<double>.Shared.Return(kNearest);
        }
    }

    // The tie-breaking noise of scikit-learn, v + 1e-10 max(1, mean |v|) N(0, 1), drawn with the next seed of the
    // random source; the values unchanged without one. (1e-10 is below the resolution of Half and float at unit
    // scale, so the noise only moves double values.)
    private static Tensor<T> WithTieNoise<T>(Tensor<T> values, Random? random)
    {
        if (random is null)
            return values;

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T meanMagnitude = engine.TensorMean(engine.TensorAbs(values));
        T amplitude = ops.Multiply(ops.FromDouble(TieNoiseScale),
            ops.GreaterThan(meanMagnitude, ops.One) ? meanMagnitude : ops.One);
        var noise = engine.TensorRandnLike(values, random.Next());
        return engine.TensorAdd(values, engine.TensorMultiplyScalar(noise, amplitude));
    }

    // The entries of a vector divided by its population standard deviation (sklearn.preprocessing.scale without
    // centring); a constant vector stays as it is. The deviations are divided by s, their largest magnitude, before
    // they are squared, and std = s (sqrt(sum of those squares) / sqrt(n)), at most s: the raw sum of squares
    // overflowed Half once the deviations passed a few hundred (std = inf turned every value into 0).
    private static Tensor<T> ScaleToUnitStd<T>(Tensor<T> values)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var centered = engine.TensorSubtractScalar(values, engine.TensorMean(values));
        T largest = engine.TensorMaxValue(engine.TensorAbs(centered));
        if (!ops.GreaterThan(largest, ops.Zero))
            return values;

        var unit = engine.TensorDivideScalar(centered, largest);
        T std = ops.Multiply(largest,
            ops.Divide(ops.Sqrt(TensorReductionHelper.SumOfSquares(engine, unit)), ops.FromDouble(Math.Sqrt(values.Length))));
        return ops.GreaterThan(std, ops.Zero) ? engine.TensorDivideScalar(values, std) : values;
    }

    /// <summary>
    /// <c>psi(m + 1) = H(m) - gamma</c> for <c>m = 0 .. n - 1</c> ([n]): the digamma function at the integers 1..n
    /// from the harmonic numbers. The table depends on <paramref name="n"/> alone (no data), so it is summed in
    /// double and returned in T: in Half the integers past 2048 are not exact and a running sum of 1 / m stops
    /// growing once 1 / m is below half its spacing (near 6.8 by m = 512), so psi(3001) would read 6.2, not 8.0.
    /// </summary>
    internal static Tensor<T> DigammaTable<T>(int n)
    {
        var engine = AiDotNetEngine.Current;
        if (n <= 0)
            return new Tensor<T>(new[] { 0 });

        if (CanUseDirectCpuReal<T>())
        {
            var result = new Tensor<T>(new[] { n });
            double sum = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                Unsafe.Add(ref dRef, 0) = -EulerGamma;
                for (int i = 1; i < n; i++)
                {
                    sum += 1.0 / i;
                    Unsafe.Add(ref dRef, i) = sum - EulerGamma;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                Unsafe.Add(ref dRef, 0) = (float)(-EulerGamma);
                for (int i = 1; i < n; i++)
                {
                    sum += 1.0 / i;
                    Unsafe.Add(ref dRef, i) = (float)(sum - EulerGamma);
                }
            }

            return result;
        }

        var harmonic = engine.TensorCumSum(engine.TensorReciprocal(engine.TensorArange<double>(1, n, 1)), 0);
        return engine.TensorAddScalar(
            engine.TensorConcatenate(new[] { new Tensor<double>(new[] { 1 }), harmonic }, 0), -EulerGamma).Cast<T>();
    }

    // |v[i] - v[j]| for the rows i in [start, start + count) and every j ([n] to [count, n]).
    private static Tensor<T> AbsoluteDifferences<T>(Tensor<T> values, int start, int count)
    {
        var engine = AiDotNetEngine.Current;
        int n = values.Length;
        return engine.TensorAbs(engine.TensorSubtract(
            FilterStatisticTensorOps.ColumnBroadcast(engine.TensorNarrow(values, 0, start, count), n),
            FilterStatisticTensorOps.RowBroadcast(values, count)));
    }

    // H(m) = 1 + 1/2 + ... + 1/m, H(0) = 0; a scalar constant of the estimator, not data.
    private static double HarmonicNumber(int m)
    {
        double sum = 0;
        for (int i = 1; i <= m; i++)
            sum += 1.0 / i;
        return sum;
    }

    // Every feature scored 0 with p-value 1 (the statistic is undefined for this sample).
    private static (Vector<T> Scores, Vector<T>? PValues) Uninformative<T>(int p)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return (new Vector<T>(p), FilterStatisticTensorOps.Filled(new[] { p }, ops.One).ToVector());
    }

    /// <summary>
    /// Benjamini-Hochberg adjusted p-values: <c>min(1, min_{r' &gt;= r} p_(r') n / r')</c> for the p-value of rank r
    /// (statsmodels <c>multipletests(method="fdr_bh")</c>). Comparing them with alpha (<c>&lt;=</c>) is the selection
    /// rule of scikit-learn's <c>SelectFdr</c>.
    /// </summary>
    public static Vector<T> BenjaminiHochbergCorrection<T>(Vector<T> pValues)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = pValues.Length;
        if (n == 0)
            return new Vector<T>(0);

        if (CanUseDirectCpuReal<T>())
        {
            var result = new Vector<T>(n);
            int[] idx = ArrayPool<int>.Shared.Rent(n);
            double[] vals = ArrayPool<double>.Shared.Rent(n);
            try
            {
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pValues.AsSpan()));
                    // A missing (NaN) p-value is never significant: count it as 1, so it sorts last, keeps the
                    // total number of tests, and cannot inherit a smaller adjusted value through the running minimum.
                    for (int i = 0; i < n; i++) { double pv = Unsafe.Add(ref sRef, i); vals[i] = double.IsNaN(pv) ? 1.0 : pv; idx[i] = i; }
                    Array.Sort(vals, idx, 0, n);
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    double curMin = 1.0;
                    for (int r = n - 1; r >= 0; r--)
                    {
                        double factor = (double)n / (r + 1);
                        double adj = vals[r] * factor;
                        if (adj < curMin) curMin = adj;
                        Unsafe.Add(ref dRef, idx[r]) = curMin;
                    }
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pValues.AsSpan()));
                    // A missing (NaN) p-value is never significant: count it as 1, so it sorts last, keeps the
                    // total number of tests, and cannot inherit a smaller adjusted value through the running minimum.
                    for (int i = 0; i < n; i++) { double pv = Unsafe.Add(ref sRef, i); vals[i] = double.IsNaN(pv) ? 1.0 : pv; idx[i] = i; }
                    Array.Sort(vals, idx, 0, n);
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    double curMin = 1.0;
                    for (int r = n - 1; r >= 0; r--)
                    {
                        double factor = (double)n / (r + 1);
                        if (factor > float.MaxValue) factor = float.MaxValue;
                        double adj = vals[r] * factor;
                        if (adj < curMin) curMin = adj;
                        Unsafe.Add(ref dRef, idx[r]) = (float)curMin;
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(idx);
                ArrayPool<double>.Shared.Return(vals);
            }

            return result;
        }

        var p = FilterStatisticTensorOps.AsTensor(pValues);
        var order = PreprocessingTensorOps.StableOrder(p, descending: false);
        var orderTensor = new Tensor<int>(order, new[] { n });
        var sorted = engine.TensorGather(p, orderTensor, 0);

        // p_(r) n / r, then the running minimum from the largest rank down
        // the factors n / r depend on the ranks alone, so they are formed in double (capped at T's largest value)
        // and applied in one multiply: in Half the ranks past 2048 are not exact, and p_(r) / r underflows to 0 for a
        // small p-value at a high rank (1e-5 / 3000) before the product with n can bring it back
        var factors = engine.TensorClampMax(
            engine.TensorMultiplyScalar(engine.TensorReciprocal(engine.TensorArange<double>(1, n + 1, 1)), (double)n),
            ops.ToDouble(ops.MaxValue)).Cast<T>();
        var scaled = engine.TensorMultiply(sorted, factors);
        var runningMin = engine.TensorFlip(engine.TensorCumMin(engine.TensorFlip(scaled, new[] { 0 }), 0), new[] { 0 });
        var adjustedSorted = engine.TensorMin(runningMin, ops.One);

        // back to the original feature order
        var inverse = engine.TensorArgsort(orderTensor, 0, false);
        return engine.TensorGather(adjustedSorted, inverse, 0).ToVector();
    }

    /// <summary>
    /// Bonferroni adjusted p-values: <c>min(1, p n)</c>. The factor n is capped at T's largest value: 65536 tests read
    /// as infinity in Half, which made a zero p-value 0 * infinity = NaN and rejected a perfectly predictive feature
    /// (any p-value above 1 / 65504 is adjusted to 1 either way).
    /// </summary>
    public static Vector<T> BonferroniCorrection<T>(Vector<T> pValues)
    {
        int n = pValues.Length;
        if (CanUseDirectCpuReal<T>())
        {
            var result = new Vector<T>(n);
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                double factorD = n;
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pValues.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref sRef, i) * factorD;
                    Unsafe.Add(ref dRef, i) = v < 1.0 ? v : 1.0;
                }
            }
            else
            {
                float factorF = n;
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pValues.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref sRef, i) * factorF;
                    Unsafe.Add(ref dRef, i) = v < 1.0f ? v : 1.0f;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T factor = ops.FromDouble(Math.Min(pValues.Length, ops.ToDouble(ops.MaxValue)));
        return engine.TensorMin(
            engine.TensorMultiplyScalar(FilterStatisticTensorOps.AsTensor(pValues), factor), ops.One).ToVector();
    }
}
