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

namespace AiDotNet.Preprocessing.FeatureSelection.Range;

/// <summary>
/// Median Absolute Deviation (MAD) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their median absolute deviation, which is a
/// robust measure of variability that is resistant to outliers.
/// </para>
/// <para><b>For Beginners:</b> MAD measures how spread out values are around
/// the median. Unlike standard deviation, MAD isn't affected by extreme values.
/// Features with higher MAD have more robust variation in their data.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MADSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _madValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? MADValues => _madValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MADSelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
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

        // MAD = median(|x - median(x)|) per column (scipy.stats.median_abs_deviation with scale 1)
        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);
        var median = engine.Reshape(FilterStatisticTensorOps.ColumnQuantile(x, 0.5), new[] { 1, p });
        var absDeviations = engine.TensorAbs(engine.TensorSubtract(x, median));
        var mad = FilterStatisticTensorOps.ColumnQuantile(absDeviations, 0.5);
        _madValues = mad.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(mad, numToSelect);

        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        var dataSpan = data.AsSpan();
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double medPos = 0.5 * (n - 1);
            int medLo = (int)medPos;
            int medHi = medLo + 1 < n ? medLo + 1 : medLo;
            double medFrac = medPos - medLo;

            var madVec = new Vector<T>(p);
            var madSpan = madVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(madSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref srcRef, idx);
                        idx += p;
                    }

                    Array.Sort(colBuf, 0, n);
                    double med = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);
                    for (int i = 0; i < n; i++)
                        colBuf[i] = Math.Abs(colBuf[i] - med);

                    Array.Sort(colBuf, 0, n);
                    double madVal = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);
                    scores[j] = madVal;
                    Unsafe.Add(ref dstRef, j) = madVal;
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(madSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref srcRef, idx);
                        idx += p;
                    }

                    Array.Sort(colBuf, 0, n);
                    double med = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);
                    for (int i = 0; i < n; i++)
                        colBuf[i] = Math.Abs(colBuf[i] - med);

                    Array.Sort(colBuf, 0, n);
                    double madVal = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);
                    float storedValue = (float)madVal;
                    scores[j] = storedValue;
                    Unsafe.Add(ref dstRef, j) = storedValue;
                }
            }

            _madValues = madVec;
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
            throw new InvalidOperationException("MADSelector has not been fitted.");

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

            for (int j = 0; j < dstCols; j++)
            {
                if ((uint)cols[j] >= (uint)srcCols)
                    throw new ArgumentOutOfRangeException(nameof(data), $"Column index {cols[j]} is out of range [0, {srcCols}).");
            }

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
        throw new NotSupportedException("MADSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MADSelector has not been fitted.");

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
