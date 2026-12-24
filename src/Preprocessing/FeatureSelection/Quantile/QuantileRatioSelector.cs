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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Quantile;

/// <summary>
/// Quantile Ratio based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on the ratio between two quantiles, measuring
/// the relative spread at different parts of the distribution.
/// </para>
/// <para><b>For Beginners:</b> Quantile ratio compares values at different
/// percentiles. For example, the 90th/10th percentile ratio shows how much
/// larger the high values are compared to low values. This can detect features
/// with skewed distributions or outliers.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class QuantileRatioSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _upperQuantile;
    private readonly double _lowerQuantile;

    private Vector<T>? _ratioValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double UpperQuantile => _upperQuantile;
    public double LowerQuantile => _lowerQuantile;
    public Vector<T>? RatioValues => _ratioValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public QuantileRatioSelector(
        int nFeaturesToSelect = 10,
        double upperQuantile = 0.90,
        double lowerQuantile = 0.10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (upperQuantile <= 0 || upperQuantile > 1)
            throw new ArgumentException("Upper quantile must be between 0 and 1.", nameof(upperQuantile));
        if (lowerQuantile < 0 || lowerQuantile >= 1)
            throw new ArgumentException("Lower quantile must be between 0 and 1.", nameof(lowerQuantile));
        if (lowerQuantile >= upperQuantile)
            throw new ArgumentException("Lower quantile must be less than upper quantile.");

        _nFeaturesToSelect = nFeaturesToSelect;
        _upperQuantile = upperQuantile;
        _lowerQuantile = lowerQuantile;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCoreCpuDirect(data, n, p);
            return;
        }

        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);
        var upper = FilterStatisticTensorOps.ColumnQuantile(x, _upperQuantile);
        var lower = FilterStatisticTensorOps.ColumnQuantile(x, _lowerQuantile);

        // |upper / lower| (mixed signs give the same |upper| / |lower|); a lower quantile near zero
        // (|lower| < 1e-10) falls back to the difference upper - lower.
        var absLower = engine.TensorAbs(lower);
        var nearZero = engine.TensorLessThan(absLower, NumOps.FromDouble(1e-10));
        var safeLower = engine.TensorWhere(nearZero, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), absLower);
        var ratio = engine.TensorDivide(engine.TensorAbs(upper), safeLower);
        var ratios = engine.TensorWhere(nearZero, engine.TensorSubtract(upper, lower), ratio);
        _ratioValues = ratios.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(ratios, numToSelect);

        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        var dataSpan = data.AsSpan();
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double upperPos = _upperQuantile * (n - 1);
            int upperLo = (int)upperPos;
            int upperHi = upperLo + 1 < n ? upperLo + 1 : upperLo;
            double upperFrac = upperPos - upperLo;

            double lowerPos = _lowerQuantile * (n - 1);
            int lowerLo = (int)lowerPos;
            int lowerHi = lowerLo + 1 < n ? lowerLo + 1 : lowerLo;
            double lowerFrac = lowerPos - lowerLo;

            var ratioVec = new Vector<T>(p);
            var ratioSpan = ratioVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ratioSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref srcRef, idx);
                        idx += p;
                    }

                    Array.Sort(colBuf, 0, n);
                    double uVal = colBuf[upperLo] * (1.0 - upperFrac) + colBuf[upperHi] * upperFrac;
                    double lVal = colBuf[lowerLo] * (1.0 - lowerFrac) + colBuf[lowerHi] * lowerFrac;
                    double absL = Math.Abs(lVal);
                    double rVal = absL < 1e-10 ? (uVal - lVal) : (Math.Abs(uVal) / absL);
                    scores[j] = rVal;
                    Unsafe.Add(ref dstRef, j) = rVal;
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ratioSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref srcRef, idx);
                        idx += p;
                    }

                    Array.Sort(colBuf, 0, n);
                    double uVal = colBuf[upperLo] + upperFrac * (colBuf[upperHi] - colBuf[upperLo]);
                    double lVal = colBuf[lowerLo] + lowerFrac * (colBuf[lowerHi] - colBuf[lowerLo]);
                    double absL = Math.Abs(lVal);
                    double rVal = absL < 1e-10 ? (uVal - lVal) : (Math.Abs(uVal) / absL);
                    float storedValue = (float)rVal;
                    scores[j] = storedValue;
                    Unsafe.Add(ref dstRef, j) = storedValue;
                }
            }

            _ratioValues = ratioVec;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = SelectTopKIndicesSorted(scores, p, numToSelect);
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        if (k <= 0)
            return [];

        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heap = new int[k];
        for (int i = 0; i < k; i++)
            heap[i] = i;

        for (int i = (k >> 1) - 1; i >= 0; i--)
            SiftDownWorst(heap, scores, k, i);

        for (int j = k; j < p; j++)
        {
            if (IsBetter(scores[j], j, scores[heap[0]], heap[0]))
            {
                heap[0] = j;
                SiftDownWorst(heap, scores, k, 0);
            }
        }

        Array.Sort(heap);
        return heap;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetter(double scoreA, int idxA, double scoreB, int idxB)
    {
        if (double.IsNaN(scoreA))
            return double.IsNaN(scoreB) && idxA < idxB;
        if (double.IsNaN(scoreB))
            return true;
        return scoreA > scoreB || (scoreA == scoreB && idxA < idxB);
    }

    private static void SiftDownWorst(int[] heap, double[] scores, int size, int pos)
    {
        int item = heap[pos];
        double itemScore = scores[item];
        int half = size >> 1;

        while (pos < half)
        {
            int child = (pos << 1) + 1;
            int right = child + 1;
            if (right < size && IsBetter(scores[heap[child]], heap[child], scores[heap[right]], heap[right]))
                child = right;

            if (IsBetter(scores[heap[child]], heap[child], itemScore, item))
                break;

            heap[pos] = heap[child];
            pos = child;
        }

        heap[pos] = item;
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        Fit(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("QuantileRatioSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            if (rows == 0 || dstCols == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            int[] cols = _selectedIndices;

            for (int i = 0; i < rows; i++)
            {
                int srcRow = i * srcCols;
                int dstRow = i * dstCols;
                for (int j = 0; j < dstCols; j++)
                    dstSpan[dstRow + j] = srcSpan[srcRow + cols[j]];
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("QuantileRatioSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("QuantileRatioSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
