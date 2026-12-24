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
/// Robust Feature Selection resistant to outliers and noise.
/// </summary>
/// <remarks>
/// <para>
/// Uses robust statistics (median, MAD, rank-based measures) to identify
/// important features while being resistant to outliers and noise in the data.
/// </para>
/// <para><b>For Beginners:</b> Regular feature selection can be fooled by extreme
/// values (outliers) in the data. This method uses statistics that are "robust"
/// - they don't change much when a few data points are extreme. This gives
/// more reliable feature selection for messy real-world data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RobustFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _outlierThreshold;

    private Vector<T>? _robustScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? RobustScores => _robustScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public RobustFeatureSelector(
        int nFeaturesToSelect = 10,
        double outlierThreshold = 3.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _outlierThreshold = outlierThreshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "RobustFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        var yColumn = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });

        // Non-outlier rows by the target: |y - median| / (MAD + 1e-10) <= threshold
        var deviation = engine.TensorAbs(engine.TensorSubtract(yColumn, SelectorTensorOps.ColumnMedian(yColumn, keepDims: true)));
        var mad = engine.TensorAddScalar(SelectorTensorOps.ColumnMedian(deviation, keepDims: true), NumOps.FromDouble(1e-10));
        var scaled = engine.Reshape(engine.TensorDivide(deviation, mad), new[] { n });
        var nonOutlierIndices = PreprocessingTensorOps.MaskPositions(
            engine.TensorLessEqual(scaled, PreprocessingTensorOps.Filled(new[] { n }, NumOps.FromDouble(_outlierThreshold))));

        // Spearman correlation (average ranks) on the non-outlier rows
        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (nonOutlierIndices.Length >= 3)
        {
            var rows = new Tensor<int>(nonOutlierIndices, new[] { nonOutlierIndices.Length });
            var xRanks = SelectorTensorOps.AverageRanks(engine.TensorIndexSelect(Tensor<T>.FromMatrix(data), rows, 0));
            var yRanks = SelectorTensorOps.AverageRanks(engine.TensorIndexSelect(yColumn, rows, 0));
            scores = SelectorTensorOps.PearsonWithColumn(xRanks, yRanks);
        }

        _robustScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(engine.TensorAbs(scores), Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        int[] keepRows = ArrayPool<int>.Shared.Rent(n);
        int[] order = ArrayPool<int>.Shared.Rent(n);
        double[] yCenteredRanks = ArrayPool<double>.Shared.Rent(n);
        double[] xRanks = ArrayPool<double>.Shared.Rent(n);
        double[] absScores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double medPos = 0.5 * (n - 1);
            int medLo = (int)medPos;
            int medHi = medLo + 1 < n ? medLo + 1 : medLo;
            double medFrac = medPos - medLo;

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            int keptCount = 0;

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    colBuf[i] = Unsafe.Add(ref yRef, i);
                Array.Sort(colBuf, 0, n);
                double yMed = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);

                for (int i = 0; i < n; i++)
                    colBuf[i] = Math.Abs(Unsafe.Add(ref yRef, i) - yMed);
                Array.Sort(colBuf, 0, n);
                double yMad = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]) + 1e-10;

                for (int i = 0; i < n; i++)
                {
                    if (Math.Abs(Unsafe.Add(ref yRef, i) - yMed) / yMad <= _outlierThreshold)
                        keepRows[keptCount++] = i;
                }

                if (keptCount < 3)
                {
                    Array.Clear(absScores, 0, p);
                    scoreSpan.Clear();
                }
                else
                {
                    double rankMean = 0.5 * (keptCount + 1);
                    for (int i = 0; i < keptCount; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref yRef, keepRows[i]);
                        order[i] = i;
                    }
                    ComputeAverageRanks(colBuf, order, keptCount, yCenteredRanks);
                    double syy = 0.0;
                    for (int i = 0; i < keptCount; i++)
                    {
                        double dy = yCenteredRanks[i] - rankMean;
                        yCenteredRanks[i] = dy;
                        syy += dy * dy;
                    }
                    bool yValid = syy > 1e-10;

                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                    for (int j = 0; j < p; j++)
                    {
                        if (!yValid)
                        {
                            absScores[j] = 0.0;
                            Unsafe.Add(ref dstRef, j) = 0.0;
                            continue;
                        }

                        for (int i = 0; i < keptCount; i++)
                        {
                            colBuf[i] = Unsafe.Add(ref xRef, keepRows[i] * p + j);
                            order[i] = i;
                        }
                        ComputeAverageRanks(colBuf, order, keptCount, xRanks);
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < keptCount; i++)
                        {
                            double dx = xRanks[i] - rankMean;
                            sxx += dx * dx;
                            sxy += dx * yCenteredRanks[i];
                        }

                        double s = sxx > 1e-10 ? (sxy / Math.Sqrt(sxx * syy)) : 0.0;
                        absScores[j] = Math.Abs(s);
                        Unsafe.Add(ref dstRef, j) = s;
                    }
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    colBuf[i] = Unsafe.Add(ref yRef, i);
                Array.Sort(colBuf, 0, n);
                double yMed = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);

                for (int i = 0; i < n; i++)
                    colBuf[i] = Math.Abs(Unsafe.Add(ref yRef, i) - yMed);
                Array.Sort(colBuf, 0, n);
                double yMad = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]) + 1e-10;

                for (int i = 0; i < n; i++)
                {
                    if (Math.Abs(Unsafe.Add(ref yRef, i) - yMed) / yMad <= _outlierThreshold)
                        keepRows[keptCount++] = i;
                }

                if (keptCount < 3)
                {
                    Array.Clear(absScores, 0, p);
                    scoreSpan.Clear();
                }
                else
                {
                    double rankMean = 0.5 * (keptCount + 1);
                    for (int i = 0; i < keptCount; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref yRef, keepRows[i]);
                        order[i] = i;
                    }
                    ComputeAverageRanks(colBuf, order, keptCount, yCenteredRanks);
                    double syy = 0.0;
                    for (int i = 0; i < keptCount; i++)
                    {
                        double dy = yCenteredRanks[i] - rankMean;
                        yCenteredRanks[i] = dy;
                        syy += dy * dy;
                    }
                    bool yValid = syy > 1e-10;

                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                    for (int j = 0; j < p; j++)
                    {
                        if (!yValid)
                        {
                            absScores[j] = 0.0;
                            Unsafe.Add(ref dstRef, j) = 0.0f;
                            continue;
                        }

                        for (int i = 0; i < keptCount; i++)
                        {
                            colBuf[i] = Unsafe.Add(ref xRef, keepRows[i] * p + j);
                            order[i] = i;
                        }
                        ComputeAverageRanks(colBuf, order, keptCount, xRanks);
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < keptCount; i++)
                        {
                            double dx = xRanks[i] - rankMean;
                            sxx += dx * dx;
                            sxy += dx * yCenteredRanks[i];
                        }

                        double s = sxx > 1e-10 ? (sxy / Math.Sqrt(sxx * syy)) : 0.0;
                        float sf = (float)s;
                        absScores[j] = Math.Abs(sf);
                        Unsafe.Add(ref dstRef, j) = sf;
                    }
                }
            }

            _robustScores = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(absScores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<int>.Shared.Return(keepRows);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(yCenteredRanks);
            ArrayPool<double>.Shared.Return(xRanks);
            ArrayPool<double>.Shared.Return(absScores);
        }
    }

    private static void ComputeAverageRanks(double[] keys, int[] order, int n, double[] ranks)
    {
        Array.Sort(keys, order, 0, n);
        int i = 0;
        while (i < n)
        {
            int end = i + 1;
            double v = keys[i];
            while (end < n && keys[end] == v)
                end++;

            double avgRank = 1.0 + 0.5 * (i + end - 1);
            for (int k = i; k < end; k++)
                ranks[order[k]] = avgRank;

            i = end;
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
            throw new InvalidOperationException("RobustFeatureSelector has not been fitted.");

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
        throw new NotSupportedException("RobustFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RobustFeatureSelector has not been fitted.");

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
