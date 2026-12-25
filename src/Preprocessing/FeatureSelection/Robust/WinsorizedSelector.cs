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

namespace AiDotNet.Preprocessing.FeatureSelection.Robust;

/// <summary>
/// Winsorized Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses Winsorization to replace extreme values with less extreme values before
/// computing feature importance, providing robust feature selection.
/// </para>
/// <para><b>For Beginners:</b> Winsorizing means replacing the most extreme values
/// in your data with less extreme ones (typically at the 5th and 95th percentile).
/// This way, outliers don't disappear but are "capped" at reasonable values,
/// giving more robust feature importance measurements.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WinsorizedSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _lowerPercentile;
    private readonly double _upperPercentile;

    private Vector<T>? _winsorizedScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double LowerPercentile => _lowerPercentile;
    public double UpperPercentile => _upperPercentile;
    public Vector<T>? WinsorizedScores => _winsorizedScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WinsorizedSelector(
        int nFeaturesToSelect = 10,
        double lowerPercentile = 0.05,
        double upperPercentile = 0.95,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (lowerPercentile < 0 || lowerPercentile >= upperPercentile || upperPercentile > 1)
            throw new ArgumentException("Percentiles must satisfy 0 <= lower < upper <= 1.");

        _nFeaturesToSelect = nFeaturesToSelect;
        _lowerPercentile = lowerPercentile;
        _upperPercentile = upperPercentile;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "WinsorizedSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        var engine = Engine;

        // Winsorize target and features, then correlate
        var yWinsorized = SelectorTensorOps.WinsorizeColumns(
            engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }), _lowerPercentile, _upperPercentile);
        var xWinsorized = SelectorTensorOps.WinsorizeColumns(Tensor<T>.FromMatrix(data), _lowerPercentile, _upperPercentile);
        var scores = engine.TensorAbs(SelectorTensorOps.PearsonWithColumn(xWinsorized, yWinsorized));

        _winsorizedScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int lowerIndex = (int)(n * _lowerPercentile);
        int upperIndex = Math.Min((int)(n * _upperPercentile), n - 1);

        double[] sortBuf = ArrayPool<double>.Shared.Rent(n);
        double[] yWinCentered = ArrayPool<double>.Shared.Rent(n);
        double[] colWin = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    sortBuf[i] = Unsafe.Add(ref yRef, i);
                Array.Sort(sortBuf, 0, n);
                double yLo = sortBuf[lowerIndex];
                double yHi = sortBuf[upperIndex];

                double ySum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yLo) v = yLo;
                    else if (v > yHi) v = yHi;
                    yWinCentered[i] = v;
                    ySum += v;
                }
                double yMean = ySum * invN;
                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = yWinCentered[i] - yMean;
                    yWinCentered[i] = dy;
                    syy += dy * dy;
                }
                bool yValid = syy > 1e-10;

                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    if (!yValid)
                    {
                        scores[j] = 0.0;
                        Unsafe.Add(ref dstRef, j) = 0.0;
                        continue;
                    }

                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colWin[i] = v;
                        sortBuf[i] = v;
                        idx += p;
                    }

                    Array.Sort(sortBuf, 0, n);
                    double xLo = sortBuf[lowerIndex];
                    double xHi = sortBuf[upperIndex];

                    double xSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = colWin[i];
                        if (v < xLo) v = xLo;
                        else if (v > xHi) v = xHi;
                        colWin[i] = v;
                        xSum += v;
                    }
                    double xMean = xSum * invN;

                    double sxx = 0.0;
                    double sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = colWin[i] - xMean;
                        sxx += dx * dx;
                        sxy += dx * yWinCentered[i];
                    }

                    double s = sxx > 1e-10 ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                    scores[j] = s;
                    Unsafe.Add(ref dstRef, j) = s;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    sortBuf[i] = Unsafe.Add(ref yRef, i);
                Array.Sort(sortBuf, 0, n);
                double yLo = sortBuf[lowerIndex];
                double yHi = sortBuf[upperIndex];

                double ySum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yLo) v = yLo;
                    else if (v > yHi) v = yHi;
                    yWinCentered[i] = v;
                    ySum += v;
                }
                double yMean = ySum * invN;
                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = yWinCentered[i] - yMean;
                    yWinCentered[i] = dy;
                    syy += dy * dy;
                }
                bool yValid = syy > 1e-10;

                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    if (!yValid)
                    {
                        scores[j] = 0.0;
                        Unsafe.Add(ref dstRef, j) = 0.0f;
                        continue;
                    }

                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colWin[i] = v;
                        sortBuf[i] = v;
                        idx += p;
                    }

                    Array.Sort(sortBuf, 0, n);
                    double xLo = sortBuf[lowerIndex];
                    double xHi = sortBuf[upperIndex];

                    double xSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = colWin[i];
                        if (v < xLo) v = xLo;
                        else if (v > xHi) v = xHi;
                        colWin[i] = v;
                        xSum += v;
                    }
                    double xMean = xSum * invN;

                    double sxx = 0.0;
                    double sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = colWin[i] - xMean;
                        sxx += dx * dx;
                        sxy += dx * yWinCentered[i];
                    }

                    double s = sxx > 1e-10 ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                    float sf = (float)s;
                    scores[j] = sf;
                    Unsafe.Add(ref dstRef, j) = sf;
                }
            }

            _winsorizedScores = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sortBuf);
            ArrayPool<double>.Shared.Return(yWinCentered);
            ArrayPool<double>.Shared.Return(colWin);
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
            throw new InvalidOperationException("WinsorizedSelector has not been fitted.");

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
        throw new NotSupportedException("WinsorizedSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WinsorizedSelector has not been fitted.");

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
