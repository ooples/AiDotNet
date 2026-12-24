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

namespace AiDotNet.Preprocessing.FeatureSelection.Robustness;

/// <summary>
/// Outlier Robust Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features that maintain their predictive relationship with the target
/// even when outliers are present, using robust statistics.
/// </para>
/// <para><b>For Beginners:</b> Some features are heavily influenced by extreme values
/// (outliers). This selector finds features whose relationship with the target is
/// consistent whether outliers are present or removed.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class OutlierRobustSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _outlierThreshold;

    private Vector<T>? _robustnessScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double OutlierThreshold => _outlierThreshold;
    public Vector<T>? RobustnessScores => _robustnessScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public OutlierRobustSelector(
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
            "OutlierRobustSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        var x = Tensor<T>.FromMatrix(data);
        var y = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });

        // Outliers: |x - median| / (1.4826 * MAD) above the threshold (only when that MAD is above 1e-10)
        var deviation = engine.TensorAbs(engine.TensorSubtract(x, SelectorTensorOps.ColumnMedian(x, keepDims: true)));
        var mad = engine.TensorMultiplyScalar(SelectorTensorOps.ColumnMedian(deviation, keepDims: true), NumOps.FromDouble(1.4826));
        var spread = engine.TensorBroadcastTo(engine.TensorGreaterThan(mad, NumOps.FromDouble(1e-10)), new[] { n, p });
        var isOutlier = engine.TensorMultiply(spread,
            engine.TensorGreaterThan(engine.TensorDivide(deviation, mad), NumOps.FromDouble(_outlierThreshold)));

        // Correlation with all data and without each column's outliers (needs more than 2 rows)
        var all = PreprocessingTensorOps.Filled(new[] { n, p }, NumOps.One);
        var corrAll = SelectorTensorOps.MaskedPearson(x, y, all, 2);
        var corrFiltered = SelectorTensorOps.MaskedPearson(x, y, PreprocessingTensorOps.Not(isOutlier), 3);

        // Robustness score: high correlation that is stable with and without outliers
        var stability = PreprocessingTensorOps.OneMinus(engine.TensorAbs(engine.TensorSubtract(corrAll, corrFiltered)));
        var scores = engine.TensorMultiply(engine.TensorAbs(corrAll), stability);

        _robustnessScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] devBuf = ArrayPool<double>.Shared.Rent(n);
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double medPos = 0.5 * (n - 1);
            int medLo = (int)medPos;
            int medHi = medLo + 1 < n ? medLo + 1 : medLo;
            double medFrac = medPos - medLo;
            double invN = 1.0 / n;

            double yAllMean = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double yi = Unsafe.Add(ref yRef, i);
                    yVals[i] = yi;
                    yAllMean += yi;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double yi = Unsafe.Add(ref yRef, i);
                    yVals[i] = yi;
                    yAllMean += yi;
                }
            }
            yAllMean *= invN;

            double syyAll = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dy = yVals[i] - yAllMean;
                syyAll += dy * dy;
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    double xSumAll = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colBuf[i] = v;
                        xSumAll += v;
                        idx += p;
                    }
                    double xMeanAll = xSumAll * invN;

                    Array.Sort(colBuf, 0, n);
                    double med = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);

                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        devBuf[i] = Math.Abs(Unsafe.Add(ref xRef, idx) - med);
                        idx += p;
                    }
                    Array.Sort(devBuf, 0, n);
                    double scaledMad = 1.4826 * (devBuf[medLo] + medFrac * (devBuf[medHi] - devBuf[medLo]));
                    bool checkOutliers = scaledMad > 1e-10;
                    double cutoff = _outlierThreshold * scaledMad;

                    double sxxAll = 0.0;
                    double sxyAll = 0.0;
                    int filtCount = 0;
                    double xSumFilt = 0.0;
                    double ySumFilt = 0.0;

                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double xij = Unsafe.Add(ref xRef, idx);
                        double yi = yVals[i];
                        double dx = xij - xMeanAll;
                        sxxAll += dx * dx;
                        sxyAll += dx * (yi - yAllMean);

                        if (!checkOutliers || Math.Abs(xij - med) <= cutoff)
                        {
                            filtCount++;
                            xSumFilt += xij;
                            ySumFilt += yi;
                        }
                        idx += p;
                    }

                    double denomAll = Math.Sqrt(sxxAll * syyAll);
                    double corrAll = (n >= 2 && denomAll > 1e-10) ? (sxyAll / denomAll) : 0.0;

                    double corrFilt = 0.0;
                    if (filtCount >= 3)
                    {
                        if (filtCount == n)
                        {
                            corrFilt = corrAll;
                        }
                        else
                        {
                            double invF = 1.0 / filtCount;
                            double xMeanF = xSumFilt * invF;
                            double yMeanF = ySumFilt * invF;
                            double sxxF = 0.0;
                            double syyF = 0.0;
                            double sxyF = 0.0;
                            idx = j;
                            for (int i = 0; i < n; i++)
                            {
                                double xij = Unsafe.Add(ref xRef, idx);
                                if (!checkOutliers || Math.Abs(xij - med) <= cutoff)
                                {
                                    double dx = xij - xMeanF;
                                    double dy = yVals[i] - yMeanF;
                                    sxxF += dx * dx;
                                    syyF += dy * dy;
                                    sxyF += dx * dy;
                                }
                                idx += p;
                            }
                            double denomF = Math.Sqrt(sxxF * syyF);
                            if (denomF > 1e-10)
                                corrFilt = sxyF / denomF;
                        }
                    }

                    double stability = 1.0 - Math.Abs(corrAll - corrFilt);
                    double sc = Math.Abs(corrAll) * stability;
                    scores[j] = sc;
                    Unsafe.Add(ref dstRef, j) = sc;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    double xSumAll = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colBuf[i] = v;
                        xSumAll += v;
                        idx += p;
                    }
                    double xMeanAll = xSumAll * invN;

                    Array.Sort(colBuf, 0, n);
                    double med = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);

                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        devBuf[i] = Math.Abs(Unsafe.Add(ref xRef, idx) - med);
                        idx += p;
                    }
                    Array.Sort(devBuf, 0, n);
                    double scaledMad = 1.4826 * (devBuf[medLo] + medFrac * (devBuf[medHi] - devBuf[medLo]));
                    bool checkOutliers = scaledMad > 1e-10;
                    double cutoff = _outlierThreshold * scaledMad;

                    double sxxAll = 0.0;
                    double sxyAll = 0.0;
                    int filtCount = 0;
                    double xSumFilt = 0.0;
                    double ySumFilt = 0.0;

                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double xij = Unsafe.Add(ref xRef, idx);
                        double yi = yVals[i];
                        double dx = xij - xMeanAll;
                        sxxAll += dx * dx;
                        sxyAll += dx * (yi - yAllMean);

                        if (!checkOutliers || Math.Abs(xij - med) <= cutoff)
                        {
                            filtCount++;
                            xSumFilt += xij;
                            ySumFilt += yi;
                        }
                        idx += p;
                    }

                    double denomAll = Math.Sqrt(sxxAll * syyAll);
                    double corrAll = (n >= 2 && denomAll > 1e-10) ? (sxyAll / denomAll) : 0.0;

                    double corrFilt = 0.0;
                    if (filtCount >= 3)
                    {
                        if (filtCount == n)
                        {
                            corrFilt = corrAll;
                        }
                        else
                        {
                            double invF = 1.0 / filtCount;
                            double xMeanF = xSumFilt * invF;
                            double yMeanF = ySumFilt * invF;
                            double sxxF = 0.0;
                            double syyF = 0.0;
                            double sxyF = 0.0;
                            idx = j;
                            for (int i = 0; i < n; i++)
                            {
                                double xij = Unsafe.Add(ref xRef, idx);
                                if (!checkOutliers || Math.Abs(xij - med) <= cutoff)
                                {
                                    double dx = xij - xMeanF;
                                    double dy = yVals[i] - yMeanF;
                                    sxxF += dx * dx;
                                    syyF += dy * dy;
                                    sxyF += dx * dy;
                                }
                                idx += p;
                            }
                            double denomF = Math.Sqrt(sxxF * syyF);
                            if (denomF > 1e-10)
                                corrFilt = sxyF / denomF;
                        }
                    }

                    double stability = 1.0 - Math.Abs(corrAll - corrFilt);
                    double sc = Math.Abs(corrAll) * stability;
                    float scf = (float)sc;
                    scores[j] = scf;
                    Unsafe.Add(ref dstRef, j) = scf;
                }
            }

            _robustnessScores = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(devBuf);
            ArrayPool<double>.Shared.Return(yVals);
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
            throw new InvalidOperationException("OutlierRobustSelector has not been fitted.");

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
        throw new NotSupportedException("OutlierRobustSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("OutlierRobustSelector has not been fitted.");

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
