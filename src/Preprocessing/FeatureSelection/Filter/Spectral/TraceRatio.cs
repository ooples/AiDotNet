using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral;

/// <summary>
/// Trace Ratio criterion for multi-class feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Trace Ratio maximizes the ratio of between-class scatter to within-class
/// scatter. Unlike Fisher Score which works per feature, Trace Ratio considers
/// feature interactions through scatter matrices.
/// </para>
/// <para>
/// The subset is found with the iterative algorithm of Nie, Xiang, Jia, Zhang and Yan (2008), "Trace Ratio
/// Criterion for Feature Selection" (AAAI): with lambda the trace ratio of the current subset, the next subset is
/// the k features with the largest <c>Sb - lambda Sw</c>, repeated until the subset stops changing. Every change
/// raises lambda, and the loop ends at the k-subset with the globally largest trace ratio.
/// </para>
/// <para><b>For Beginners:</b> This extends Fisher Score to consider how features
/// work together. Instead of scoring each feature independently, it evaluates
/// how a set of features collectively separates classes.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TraceRatio<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    // Safety cap on the subset updates; each one strictly raises the trace ratio, so the loop ends long before.
    private const int MaxIterations = 100;

    private readonly int _nFeaturesToSelect;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;
    private T _traceRatioValue = MathHelper.GetNumericOperations<T>().Zero;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    public T TraceRatioValue => _traceRatioValue;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TraceRatio(int nFeaturesToSelect = 10, int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "TraceRatio requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        int k = Math.Min(_nFeaturesToSelect, p);

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p, k);
            IsFitted = true;
            return;
        }

        // Diagonal between-class (Sb) and within-class (Sw) scatter of every feature, classes = distinct targets.
        // Half and BFloat16 are evaluated in float: the trace ratio mixes the features' scatters, so they cannot be
        // rescaled one by one, and the raw scatters overflow Half once the deviations pass a few hundred (Sw = inf
        // scored a separating feature 0)
        var x = FilterStatisticTensorOps.AsTensor(data);
        var classOneHot = StatisticalTestHelper.ClassOneHot(target, out _);
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            var (scores, selected, lambda) = Solve(x.Cast<float>(), classOneHot.Cast<float>(), k);
            _featureScores = scores.Cast<T>().ToVector();
            if (k > 0)
                _traceRatioValue = NumOps.FromDouble(lambda);
            _selectedIndices = selected;
        }
        else
        {
            var (scores, selected, lambda) = Solve(x, classOneHot, k);
            _featureScores = scores.ToVector();
            if (k > 0)
                _traceRatioValue = NumOps.FromDouble(lambda);
            _selectedIndices = selected;
        }

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p, int k)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;

        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] ySorted = ArrayPool<double>.Shared.Rent(n);
        int[] classIdx = ArrayPool<int>.Shared.Rent(n);
        double[] sb = ArrayPool<double>.Shared.Rent(p);
        double[] sw = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        double[] obj = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        int[] curSel = ArrayPool<int>.Shared.Rent(Math.Max(1, k));
        int[] nextSel = ArrayPool<int>.Shared.Rent(Math.Max(1, k));
        int[]? classCounts = null;
        double[]? classSums = null;
        double[]? classMeans = null;

        try
        {
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    yVals[i] = v;
                    ySorted[i] = v;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    yVals[i] = v;
                    ySorted[i] = v;
                }
            }

            Array.Sort(ySorted, 0, n);
            int cCount = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || ySorted[i] != ySorted[i - 1])
                    ySorted[cCount++] = ySorted[i];
            }

            classCounts = ArrayPool<int>.Shared.Rent(cCount);
            classSums = ArrayPool<double>.Shared.Rent(cCount);
            classMeans = ArrayPool<double>.Shared.Rent(cCount);
            Array.Clear(classCounts, 0, cCount);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(ySorted, 0, cCount, yVals[i]);
                classIdx[i] = c;
                classCounts[c]++;
            }

            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            for (int j = 0; j < p; j++)
            {
                double totalSum = 0.0;
                Array.Clear(classSums, 0, cCount);
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        totalSum += v;
                        classSums[classIdx[i]] += v;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        totalSum += v;
                        classSums[classIdx[i]] += v;
                    }
                }

                double overallMean = totalSum * invN;
                double ssB = 0.0;
                for (int c = 0; c < cCount; c++)
                {
                    int cnt = classCounts[c];
                    double cm = cnt > 0 ? classSums[c] / cnt : 0.0;
                    classMeans[c] = cm;
                    double diff = cm - overallMean;
                    ssB += cnt * diff * diff;
                }

                double ssW = 0.0;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double d = Unsafe.Add(ref xRef, i * p + j) - classMeans[classIdx[i]];
                        ssW += d * d;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double d = Unsafe.Add(ref xRef, i * p + j) - classMeans[classIdx[i]];
                        ssW += d * d;
                    }
                }

                if (!isDouble)
                {
                    ssB = (float)ssB;
                    ssW = (float)ssW;
                }
                sb[j] = ssB;
                sw[j] = ssW;
                double scatterTol = isDouble ? 1e-10 : (float)1e-10;
                if (ssW > scatterTol)
                    scores[j] = isDouble ? (ssB / ssW) : (float)((float)ssB / (float)ssW);
                else if (ssB > scatterTol)
                    scores[j] = double.PositiveInfinity;
                else
                    scores[j] = 0.0;
            }

            TopKSorted(scores, p, k, order, curSel);
            double lambda = ComputeSubsetRatio(sb, sw, curSel, k, isDouble);

            for (int iter = 0; iter < MaxIterations && k > 0; iter++)
            {
                if (!(lambda < double.PositiveInfinity))
                    break;

                for (int j = 0; j < p; j++)
                    obj[j] = sb[j] - lambda * sw[j];

                TopKSorted(obj, p, k, order, nextSel);
                bool same = true;
                for (int i = 0; i < k; i++)
                {
                    if (nextSel[i] != curSel[i])
                    {
                        same = false;
                        break;
                    }
                }
                if (same)
                    break;

                double nextLambda = ComputeSubsetRatio(sb, sw, nextSel, k, isDouble);
                if (!(nextLambda > lambda))
                    break;

                Array.Copy(nextSel, 0, curSel, 0, k);
                lambda = nextLambda;
            }

            var scoreVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = scores[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)scores[j];
            }
            _featureScores = scoreVec;
            if (k > 0)
                _traceRatioValue = NumOps.FromDouble(lambda);

            var selected = new int[k];
            Array.Copy(curSel, 0, selected, 0, k);
            _selectedIndices = selected;
        }
        finally
        {
            if (classMeans is not null) ArrayPool<double>.Shared.Return(classMeans);
            if (classSums is not null) ArrayPool<double>.Shared.Return(classSums);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(nextSel);
            ArrayPool<int>.Shared.Return(curSel);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(obj);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(sw);
            ArrayPool<double>.Shared.Return(sb);
            ArrayPool<int>.Shared.Return(classIdx);
            ArrayPool<double>.Shared.Return(ySorted);
            ArrayPool<double>.Shared.Return(yVals);
        }
    }

    private static void TopKSorted(double[] values, int p, int k, int[] order, int[] dst)
    {
        for (int j = 0; j < p; j++)
            order[j] = j;
        Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
        {
            double va = values[a];
            double vb = values[b];
            bool aNan = double.IsNaN(va);
            bool bNan = double.IsNaN(vb);
            if (aNan != bNan) return aNan ? 1 : -1;
            int cmp = vb.CompareTo(va);
            return cmp != 0 ? cmp : a.CompareTo(b);
        }));
        Array.Copy(order, 0, dst, 0, k);
        Array.Sort(dst, 0, k);
    }

    private static double ComputeSubsetRatio(double[] sb, double[] sw, int[] subset, int k, bool isDouble)
    {
        if (isDouble)
        {
            double num = 0.0;
            double den = 0.0;
            for (int i = 0; i < k; i++)
            {
                int idx = subset[i];
                num += sb[idx];
                den += sw[idx];
            }
            if (den > 1e-10)
                return num / den;
            return num > 1e-10 ? double.PositiveInfinity : 0.0;
        }
        else
        {
            float num = 0f;
            float den = 0f;
            for (int i = 0; i < k; i++)
            {
                int idx = subset[i];
                num += (float)sb[idx];
                den += (float)sw[idx];
            }
            float tol = (float)1e-10;
            if (den > tol)
                return (float)(num / den);
            return num > tol ? double.PositiveInfinity : 0.0;
        }
    }

    // The single-feature scores Sb / Sw (in TN), the selected subset and its trace ratio (Nie et al. 2008); the
    // ratio and the search over Sb - lambda Sw run in double.
    private static (Tensor<TN> Scores, int[] Selected, double Lambda) Solve<TN>(Tensor<TN> x, Tensor<TN> classOneHot, int k)
    {
        var engine = AiDotNetEngine.Current;
        var (sb, sw) = FilterStatisticTensorOps.AnovaSums(x, classOneHot);

        // Feature scores Sb / Sw; with no within-class scatter a feature whose class means differ separates the
        // classes exactly (+infinity), a constant one scores 0
        var scores = FilterStatisticTensorOps.SeparationAwareRatio(sb, sw, 1e-10);

        // Nie et al. (2008): start from the k best single-feature ratios, then repeat lambda = sum_S Sb / sum_S Sw and
        // S = the k largest Sb - lambda Sw (ties to the lower index) until S stops changing or lambda stops rising.
        // A greedy forward search (add the feature that raises the ratio most) misses the optimum, e.g. Sb = [3, 2,
        // 1, 6], Sw = [7, 6, 5, 1], k = 3: greedy keeps {0, 2, 3} (10 / 13), the optimum is {0, 1, 3} (11 / 14).
        var selected = PreprocessingTensorOps.TopKIndicesSorted(scores, k);
        var sbValues = sb.Cast<double>();
        var swValues = sw.Cast<double>();
        double lambda = SubsetRatio(sb, sw, selected);
        for (int iteration = 0; iteration < MaxIterations && k > 0; iteration++)
        {
            // an infinite ratio (no within-class scatter, some between-class scatter) cannot be beaten; NaN stops too
            if (!(lambda < double.PositiveInfinity))
                break;

            var next = PreprocessingTensorOps.TopKIndicesSorted(
                engine.TensorSubtract(sbValues, engine.TensorMultiplyScalar(swValues, lambda)), k);
            if (next.SequenceEqual(selected))
                break;

            double nextLambda = SubsetRatio(sb, sw, next);
            if (!(nextLambda > lambda))
                break;

            selected = next;
            lambda = nextLambda;
        }

        return (scores, selected, lambda);
    }

    // The trace ratio sum(Sb) / sum(Sw) of a feature subset: +infinity when the subset has between-class scatter but
    // no within-class scatter, 0 when it has neither.
    private static double SubsetRatio<TN>(Tensor<TN> sb, Tensor<TN> sw, int[] subset)
    {
        var engine = AiDotNetEngine.Current;
        var numerator = engine.Reshape(engine.ReduceSum(FeatureScoringTensorOps.Entries(sb, subset), new[] { 0 }, false), new[] { 1 });
        var denominator = engine.Reshape(engine.ReduceSum(FeatureScoringTensorOps.Entries(sw, subset), new[] { 0 }, false), new[] { 1 });
        return FilterStatisticTensorOps.SeparationAwareRatio(numerator, denominator, 1e-10).Cast<double>().ToArray()[0];
    }

    /// <inheritdoc />
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TraceRatio has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int cols = data.Columns;
            int outCols = _selectedIndices.Length;
            for (int c = 0; c < outCols; c++)
            {
                if ((uint)_selectedIndices[c] >= (uint)cols)
                    throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[c]} is out of range [0, {cols}).");
            }
            var result = new Matrix<T>(rows, outCols);
            if (rows > 0 && outCols > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
            }
            return result;
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("TraceRatio does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TraceRatio has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
