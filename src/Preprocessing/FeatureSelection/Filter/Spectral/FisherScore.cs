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
/// Fisher Score for class-separability based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Fisher Score measures how well a feature separates different classes.
/// It's the ratio of between-class variance to within-class variance.
/// Higher scores indicate better class discrimination.
/// </para>
/// <para><b>For Beginners:</b> A good feature for classification should have
/// values that are similar within each class but different across classes.
/// Fisher Score captures this by comparing spread between vs within groups.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FisherScore<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    // A scatter at or below this is treated as zero (no within-class scatter, or no separation at all).
    private const double ScatterTolerance = 1e-10;

    private readonly int _nFeaturesToSelect;

    private Vector<T>? _fisherScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FisherScores => _fisherScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FisherScore(int nFeaturesToSelect = 10, int[]? columnIndices = null)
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
            "FisherScore requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            IsFitted = true;
            return;
        }

        // Group samples by class (distinct target values)
        var classOneHot = StatisticalTestHelper.ClassOneHot(target, out int nClasses);
        if (nClasses < 2)
            throw new ArgumentException("FisherScore requires at least 2 classes.");

        // Fisher score = sum_k n_k (mean_k - mean)^2 / sum_k n_k var_k (between / within class scatter); with no
        // within-class scatter, class means that differ separate the classes exactly (+infinity), equal ones score 0.
        // The ratio does not change when a feature is scaled, so every feature is centred and divided by its largest
        // deviation first (a constant one becomes all zero): the raw scatters overflowed Half once the deviations
        // passed a few hundred (within = inf scored a separating feature 0, both inf gave NaN)
        var (betweenClassVar, withinClassVar) = FilterStatisticTensorOps.AnovaSums(
            FeatureScoringTensorOps.UnitDeviationColumns(FilterStatisticTensorOps.AsTensor(data), out _), classOneHot);
        var scores = FilterStatisticTensorOps.SeparationAwareRatio(betweenClassVar, withinClassVar, ScatterTolerance);
        _fisherScores = scores.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;

        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] ySorted = ArrayPool<double>.Shared.Rent(n);
        int[] classIdx = ArrayPool<int>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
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
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || ySorted[i] != ySorted[i - 1])
                    ySorted[k++] = ySorted[i];
            }

            if (k < 2)
                throw new ArgumentException("FisherScore requires at least 2 classes.");

            classCounts = ArrayPool<int>.Shared.Rent(k);
            classSums = ArrayPool<double>.Shared.Rent(k);
            classMeans = ArrayPool<double>.Shared.Rent(k);
            Array.Clear(classCounts, 0, k);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(ySorted, 0, k, yVals[i]);
                classIdx[i] = c;
                classCounts[c]++;
            }

            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            for (int j = 0; j < p; j++)
            {
                double minVal = double.PositiveInfinity;
                double maxVal = double.NegativeInfinity;
                double sum = 0.0;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                        sum += v;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                        sum += v;
                    }
                }

                if (maxVal == minVal)
                {
                    scores[j] = 0.0;
                    continue;
                }

                double mean = sum * invN;
                double spread = Math.Max(Math.Abs(maxVal - mean), Math.Abs(minVal - mean));
                if (!(spread > 0.0))
                {
                    scores[j] = 0.0;
                    continue;
                }

                double invSpread = 1.0 / spread;
                bool useReciprocal = !double.IsInfinity(invSpread);
                Array.Clear(classSums, 0, k);
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    if (useReciprocal)
                    {
                        for (int i = 0; i < n; i++)
                            classSums[classIdx[i]] += (Unsafe.Add(ref xRef, i * p + j) - mean) * invSpread;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                            classSums[classIdx[i]] += (Unsafe.Add(ref xRef, i * p + j) - mean) / spread;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    if (useReciprocal)
                    {
                        for (int i = 0; i < n; i++)
                            classSums[classIdx[i]] += (Unsafe.Add(ref xRef, i * p + j) - mean) * invSpread;
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                            classSums[classIdx[i]] += (Unsafe.Add(ref xRef, i * p + j) - mean) / spread;
                    }
                }

                double ssBetween = 0.0;
                for (int c = 0; c < k; c++)
                {
                    int cnt = classCounts[c];
                    double cm = cnt > 0 ? classSums[c] / cnt : 0.0;
                    classMeans[c] = cm;
                    ssBetween += cnt * cm * cm;
                }

                double ssWithin = 0.0;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    if (useReciprocal)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double u = (Unsafe.Add(ref xRef, i * p + j) - mean) * invSpread;
                            double d = u - classMeans[classIdx[i]];
                            ssWithin += d * d;
                        }
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double u = (Unsafe.Add(ref xRef, i * p + j) - mean) / spread;
                            double d = u - classMeans[classIdx[i]];
                            ssWithin += d * d;
                        }
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    if (useReciprocal)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double u = (Unsafe.Add(ref xRef, i * p + j) - mean) * invSpread;
                            double d = u - classMeans[classIdx[i]];
                            ssWithin += d * d;
                        }
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double u = (Unsafe.Add(ref xRef, i * p + j) - mean) / spread;
                            double d = u - classMeans[classIdx[i]];
                            ssWithin += d * d;
                        }
                    }
                }

                if (ssWithin > ScatterTolerance)
                    scores[j] = ssBetween / ssWithin;
                else if (ssBetween > ScatterTolerance)
                    scores[j] = double.PositiveInfinity;
                else
                    scores[j] = 0.0;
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
            _fisherScores = scoreVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++)
                order[j] = j;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                double va = isDouble ? scores[a] : (float)scores[a];
                double vb = isDouble ? scores[b] : (float)scores[b];
                bool aNan = double.IsNaN(va);
                bool bNan = double.IsNaN(vb);
                if (aNan != bNan) return aNan ? 1 : -1;
                int cmp = vb.CompareTo(va);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var selected = new int[topK];
            Array.Copy(order, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            if (classMeans is not null) ArrayPool<double>.Shared.Return(classMeans);
            if (classSums is not null) ArrayPool<double>.Shared.Return(classSums);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(classIdx);
            ArrayPool<double>.Shared.Return(ySorted);
            ArrayPool<double>.Shared.Return(yVals);
        }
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
            throw new InvalidOperationException("FisherScore has not been fitted.");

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
        throw new NotSupportedException("FisherScore does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FisherScore has not been fitted.");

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
