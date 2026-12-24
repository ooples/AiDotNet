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

namespace AiDotNet.Preprocessing.FeatureSelection.Unsupervised;

/// <summary>
/// Median Absolute Deviation (MAD) based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses MAD as a robust measure of variability. Unlike variance, MAD is
/// resistant to outliers, making it better for selecting features in
/// datasets with extreme values.
/// </para>
/// <para><b>For Beginners:</b> Standard variance can be thrown off by outliers.
/// MAD uses the median instead of mean, making it more robust. Features with
/// higher MAD have more consistent spread in their values.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MADSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _threshold;

    private Vector<T>? _madScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Threshold => _threshold;
    public Vector<T>? MADScores => _madScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MADSelector(
        int nFeaturesToSelect = -1,
        double threshold = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _nFeaturesToSelect = nFeaturesToSelect;
        _threshold = threshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0)
        {
            FitCpuDirect(data, n, p);
            IsFitted = true;
            return;
        }

        var scores = n == 0
            ? PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero)
            : SelectorTensorOps.ColumnMedianAbsoluteDeviation(Tensor<T>.FromMatrix(data));
        _madScores = scores.ToVector();

        // Select features
        if (_nFeaturesToSelect > 0)
        {
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        }
        else
        {
            // Use threshold
            _selectedIndices = PreprocessingTensorOps.MaskPositions(
                Engine.TensorGreaterThan(scores, NumOps.FromDouble(_threshold)));

            if (_selectedIndices.Length == 0)
            {
                // Keep highest MAD
                _selectedIndices = new[] { PreprocessingTensorOps.FirstArgMax(scores) };
            }
        }

        IsFitted = true;
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        FitCore(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MADSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, int n, int p)
    {
        var colBuf = ArrayPool<double>.Shared.Rent(n);
        var scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var dataSpan = data.AsSpan();
            int mid = n >> 1;
            bool isOdd = (n & 1) == 1;

            for (int j = 0; j < p; j++)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                        colBuf[i] = Unsafe.Add(ref xRef, i * p + j);
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                        colBuf[i] = Unsafe.Add(ref xRef, i * p + j);
                }

                Array.Sort(colBuf, 0, n);
                double med = isOdd ? colBuf[mid] : 0.5 * (colBuf[mid - 1] + colBuf[mid]);

                for (int i = 0; i < n; i++)
                    colBuf[i] = Math.Abs(colBuf[i] - med);

                Array.Sort(colBuf, 0, n);
                scores[j] = isOdd ? colBuf[mid] : 0.5 * (colBuf[mid - 1] + colBuf[mid]);
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref outRef, j) = scores[j];
            }
            else
            {
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    float s = (float)scores[j];
                    scores[j] = s;
                    Unsafe.Add(ref outRef, j) = s;
                }
            }

            _madScores = scoreVec;

            if (_nFeaturesToSelect > 0)
            {
                _selectedIndices = TopKIndicesSortedDirect(scores, p, Math.Min(_nFeaturesToSelect, p));
            }
            else
            {
                double thresh = typeof(T) == typeof(float) ? (double)(float)_threshold : _threshold;
                int count = 0;
                for (int j = 0; j < p; j++)
                    if (scores[j] > thresh)
                        count++;

                if (count > 0)
                {
                    var selected = new int[count];
                    int idx = 0;
                    for (int j = 0; j < p; j++)
                        if (scores[j] > thresh)
                            selected[idx++] = j;
                    _selectedIndices = selected;
                }
                else
                {
                    int bestIdx = 0;
                    double bestVal = scores[0];
                    for (int j = 1; j < p; j++)
                    {
                        if (scores[j] > bestVal)
                        {
                            bestVal = scores[j];
                            bestIdx = j;
                        }
                    }
                    _selectedIndices = new[] { bestIdx };
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] TopKIndicesSortedDirect(double[] scores, int p, int k)
    {
        if (k <= 0 || p <= 0)
            return Array.Empty<int>();
        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heapVal = ArrayPool<double>.Shared.Rent(k);
        var heapIdx = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int i = 0; i < k; i++)
            {
                double v = scores[i];
                int pos = i;
                while (pos > 0)
                {
                    int parent = (pos - 1) >> 1;
                    double pv = heapVal[parent];
                    int pi = heapIdx[parent];
                    if (pv < v || (pv == v && pi > i))
                        break;
                    heapVal[pos] = pv;
                    heapIdx[pos] = pi;
                    pos = parent;
                }
                heapVal[pos] = v;
                heapIdx[pos] = i;
            }

            for (int i = k; i < p; i++)
            {
                double v = scores[i];
                double rootV = heapVal[0];
                int rootI = heapIdx[0];
                if (v > rootV || (v == rootV && i < rootI))
                {
                    int pos = 0;
                    while (true)
                    {
                        int left = (pos << 1) + 1;
                        if (left >= k)
                            break;
                        int smallest = left;
                        int right = left + 1;
                        if (right < k && (heapVal[right] < heapVal[left] || (heapVal[right] == heapVal[left] && heapIdx[right] > heapIdx[left])))
                            smallest = right;
                        double sv = heapVal[smallest];
                        int si = heapIdx[smallest];
                        if (v < sv || (v == sv && i > si))
                            break;
                        heapVal[pos] = sv;
                        heapIdx[pos] = si;
                        pos = smallest;
                    }
                    heapVal[pos] = v;
                    heapIdx[pos] = i;
                }
            }

            var result = new int[k];
            Array.Copy(heapIdx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heapVal);
            ArrayPool<int>.Shared.Return(heapIdx);
        }
    }

    private static Matrix<T> SelectColumnsDirect(Matrix<T> data, int[] columns)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = columns.Length;
        var result = new Matrix<T>(rows, dstCols);
        if (rows == 0 || dstCols == 0)
            return result;

        for (int j = 0; j < dstCols; j++)
        {
            if ((uint)columns[j] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(columns), $"Column index {columns[j]} is out of range [0, {srcCols}).");
        }

        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();
        for (int i = 0; i < rows; i++)
        {
            int srcRow = i * srcCols;
            int dstRow = i * dstCols;
            for (int j = 0; j < dstCols; j++)
                dstSpan[dstRow + j] = srcSpan[srcRow + columns[j]];
        }
        return result;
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
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
