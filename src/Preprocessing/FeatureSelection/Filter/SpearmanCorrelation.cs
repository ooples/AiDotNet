using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Spearman rank correlation for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Measures the monotonic relationship between features and target using ranks
/// instead of raw values. Robust to outliers and non-linear monotonic relationships.
/// </para>
/// <para><b>For Beginners:</b> While Pearson correlation only detects linear relationships,
/// Spearman detects any monotonic relationship (consistently increasing or decreasing).
/// It works by ranking values, so outliers have less impact. Perfect for ordinal data
/// or when relationships are curved but consistent.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SpearmanCorrelation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minCorrelation;

    private Vector<T>? _correlations;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? Correlations => _correlations;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SpearmanCorrelation(
        int nFeaturesToSelect = 10,
        double minCorrelation = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minCorrelation = minCorrelation;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SpearmanCorrelation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // ranked and correlated in double, as master did: ranks pass 2048 and the rank sums of squares
        // (about n^3 / 12) pass 65504 in Half once n > 91
        var x = FeatureScoringTensorOps.ColumnAverageRanks(FilterStatisticTensorOps.AsTensor(data).Cast<double>());
        var y = FeatureScoringTensorOps.VectorAverageRanks(FilterStatisticTensorOps.AsTensor(target).Cast<double>());
        var (sxx, sxy, syy) = FilterStatisticTensorOps.CenteredCrossSums(x, y);
        var correlations = FilterStatisticTensorOps.GuardedDivide(
            sxy, Engine.TensorMultiplyScalar(Engine.TensorSqrt(sxx), Math.Sqrt(syy)), 1e-10, 0.0).Cast<T>();
        _correlations = correlations.ToVector();
        _selectedIndices = FilterStatisticTensorOps.CandidatesOrTopK(
            Engine.TensorAbs(correlations), NumOps.FromDouble(_minCorrelation), Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);

        double[] vals = ArrayPool<double>.Shared.Rent(n);
        int[] rowOrder = ArrayPool<int>.Shared.Rent(n);
        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] corrArr = ArrayPool<double>.Shared.Rent(p);
        int[] featOrder = ArrayPool<int>.Shared.Rent(p);

        try
        {
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    vals[i] = Unsafe.Add(ref yRef, i);
                    rowOrder[i] = i;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    vals[i] = Unsafe.Add(ref yRef, i);
                    rowOrder[i] = i;
                }
            }

            Array.Sort(vals, rowOrder, 0, n);
            double yRankMean = 0.5 * (n + 1);
            int idx = 0;
            while (idx < n)
            {
                int end = idx + 1;
                double v = vals[idx];
                while (end < n && vals[end] == v)
                    end++;
                double avgRank = 0.5 * (idx + end + 1);
                for (int m = idx; m < end; m++)
                    yCentered[rowOrder[m]] = avgRank - yRankMean;
                idx = end;
            }

            double syy = 0.0;
            for (int i = 0; i < n; i++)
                syy += yCentered[i] * yCentered[i];
            double sqrtSyy = Math.Sqrt(syy);

            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            for (int j = 0; j < p; j++)
            {
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        vals[i] = Unsafe.Add(ref xRef, i * p + j);
                        rowOrder[i] = i;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        vals[i] = Unsafe.Add(ref xRef, i * p + j);
                        rowOrder[i] = i;
                    }
                }

                Array.Sort(vals, rowOrder, 0, n);
                double sxx = 0.0;
                double sxy = 0.0;
                idx = 0;
                while (idx < n)
                {
                    int end = idx + 1;
                    double v = vals[idx];
                    while (end < n && vals[end] == v)
                        end++;
                    double dx = 0.5 * (idx + end + 1) - yRankMean;
                    sxx += (end - idx) * dx * dx;
                    double ySum = 0.0;
                    for (int m = idx; m < end; m++)
                        ySum += yCentered[rowOrder[m]];
                    sxy += dx * ySum;
                    idx = end;
                }

                double denom = Math.Sqrt(sxx) * sqrtSyy;
                corrArr[j] = denom > 1e-10 ? (sxy / denom) : 0.0;
            }

            var corrVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(corrVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = corrArr[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(corrVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)corrArr[j];
            }
            _correlations = corrVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            double minCorr = isDouble ? _minCorrelation : (float)_minCorrelation;
            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                double absVal = Math.Abs(isDouble ? corrArr[j] : (float)corrArr[j]);
                if (!double.IsNaN(absVal) && absVal >= minCorr)
                    featOrder[candCount++] = j;
            }

            int sortLen;
            if (candCount >= topK)
            {
                sortLen = candCount;
            }
            else
            {
                for (int j = 0; j < p; j++)
                    featOrder[j] = j;
                sortLen = p;
            }

            Array.Sort(featOrder, 0, sortLen, Comparer<int>.Create((a, b) =>
            {
                double va = Math.Abs(isDouble ? corrArr[a] : (float)corrArr[a]);
                double vb = Math.Abs(isDouble ? corrArr[b] : (float)corrArr[b]);
                if (double.IsNaN(va)) return double.IsNaN(vb) ? a.CompareTo(b) : 1;
                if (double.IsNaN(vb)) return -1;
                int cmp = vb.CompareTo(va);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var selected = new int[topK];
            Array.Copy(featOrder, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(featOrder);
            ArrayPool<double>.Shared.Return(corrArr);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<int>.Shared.Return(rowOrder);
            ArrayPool<double>.Shared.Return(vals);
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
            throw new InvalidOperationException("SpearmanCorrelation has not been fitted.");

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
                    throw new ArgumentOutOfRangeException(nameof(data),
                        $"Selected column index {_selectedIndices[c]} is out of range for input with {cols} columns.");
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
        throw new NotSupportedException("SpearmanCorrelation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SpearmanCorrelation has not been fitted.");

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
