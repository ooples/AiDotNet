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

namespace AiDotNet.Preprocessing.FeatureSelection.Similarity;

/// <summary>
/// Pearson Correlation based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their Pearson correlation coefficient with the target,
/// measuring the linear relationship strength between feature and target.
/// </para>
/// <para><b>For Beginners:</b> Pearson correlation measures how closely two variables
/// follow a straight line together. Values near 1 or -1 indicate strong linear
/// relationships, while values near 0 indicate no linear relationship.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PearsonCorrelationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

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

    public PearsonCorrelationSelector(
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
        throw new InvalidOperationException(
            "PearsonCorrelationSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // |Pearson r| from population moments; 0 where either standard deviation is below 1e-10
        var xc = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var yc = SelectorTensorOps.CenteredColumn(target);
        // (the standard deviations through ColumnMeanOfSquares and r through CenteredCorrelations, which scale and
        // widen a narrow T: the raw sums of squares and cross products overflow Half from about 1,000 rows of 10)
        T eps = PreprocessingTensorOps.Tolerance<T>(1e-10);
        T yStd = NumOps.Sqrt(SelectorTensorOps.ColumnMeanOfSquares(yc, n).GetFlat(0));
        var xStd = Engine.TensorSqrt(SelectorTensorOps.ColumnMeanOfSquares(xc, n));
        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (!NumOps.LessThan(yStd, eps))
        {
            var usable = PreprocessingTensorOps.AtLeast(xStd, eps);
            scores = SelectorTensorOps.ZeroUnless(usable,
                Engine.TensorAbs(PreprocessingTensorOps.CenteredCorrelations(xc, yc)));
        }

        _correlations = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] xMeans = ArrayPool<double>.Shared.Rent(p);
        double[] xScales = ArrayPool<double>.Shared.Rent(p);
        double[] sxx = ArrayPool<double>.Shared.Rent(p);
        double[] sxy = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(xMeans, 0, p);
            Array.Clear(xScales, 0, p);
            Array.Clear(sxx, 0, p);
            Array.Clear(sxy, 0, p);

            double invN = 1.0 / n;
            double yMean = 0.0;
            double yScale = 0.0;
            double syy = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    yMean += Unsafe.Add(ref yRef, i);
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }

                yMean *= invN;
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    double ady = Math.Abs(Unsafe.Add(ref yRef, i) - yMean);
                    if (ady > yScale) yScale = ady;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double adx = Math.Abs(Unsafe.Add(ref xRef, rowBase + j) - xMeans[j]);
                        if (adx > xScales[j]) xScales[j] = adx;
                    }
                }

                if (yScale > 0.0)
                {
                    double invYScale = 1.0 / yScale;
                    for (int i = 0; i < n; i++)
                    {
                        double dy = (Unsafe.Add(ref yRef, i) - yMean) * invYScale;
                        syy += dy * dy;
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double xScale = xScales[j];
                            if (xScale > 0.0)
                            {
                                double dx = (Unsafe.Add(ref xRef, rowBase + j) - xMeans[j]) / xScale;
                                sxx[j] += dx * dx;
                                sxy[j] += dx * dy;
                            }
                        }
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    yMean += Unsafe.Add(ref yRef, i);
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }

                yMean *= invN;
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    double ady = Math.Abs(Unsafe.Add(ref yRef, i) - yMean);
                    if (ady > yScale) yScale = ady;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double adx = Math.Abs(Unsafe.Add(ref xRef, rowBase + j) - xMeans[j]);
                        if (adx > xScales[j]) xScales[j] = adx;
                    }
                }

                if (yScale > 0.0)
                {
                    double invYScale = 1.0 / yScale;
                    for (int i = 0; i < n; i++)
                    {
                        double dy = (Unsafe.Add(ref yRef, i) - yMean) * invYScale;
                        syy += dy * dy;
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double xScale = xScales[j];
                            if (xScale > 0.0)
                            {
                                double dx = (Unsafe.Add(ref xRef, rowBase + j) - xMeans[j]) / xScale;
                                sxx[j] += dx * dx;
                                sxy[j] += dx * dy;
                            }
                        }
                    }
                }
            }

            double yStd = yScale * Math.Sqrt(syy * invN);
            bool yValid = yStd >= 1e-10;

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    double s = 0.0;
                    if (yValid && xScales[j] > 0.0)
                    {
                        double xStd = xScales[j] * Math.Sqrt(sxx[j] * invN);
                        if (xStd >= 1e-10)
                            s = Math.Abs(sxy[j] / Math.Sqrt(sxx[j] * syy));
                    }
                    scores[j] = s;
                    Unsafe.Add(ref dstRef, j) = s;
                }
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                {
                    double s = 0.0;
                    if (yValid && xScales[j] > 0.0)
                    {
                        double xStd = xScales[j] * Math.Sqrt(sxx[j] * invN);
                        if (xStd >= 1e-10)
                            s = Math.Abs(sxy[j] / Math.Sqrt(sxx[j] * syy));
                    }
                    float sf = (float)s;
                    scores[j] = sf;
                    Unsafe.Add(ref dstRef, j) = sf;
                }
            }

            _correlations = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xMeans);
            ArrayPool<double>.Shared.Return(xScales);
            ArrayPool<double>.Shared.Return(sxx);
            ArrayPool<double>.Shared.Return(sxy);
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
            throw new InvalidOperationException("PearsonCorrelationSelector has not been fitted.");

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
        throw new NotSupportedException("PearsonCorrelationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PearsonCorrelationSelector has not been fitted.");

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
