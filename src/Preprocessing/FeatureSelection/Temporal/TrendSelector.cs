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

namespace AiDotNet.Preprocessing.FeatureSelection.Temporal;

/// <summary>
/// Trend based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on the strength of their temporal trends,
/// identifying features with clear increasing or decreasing patterns.
/// </para>
/// <para><b>For Beginners:</b> Some features have trends - they consistently
/// go up or down over time. This selector finds features with strong trends,
/// which can be useful for forecasting applications.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TrendSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _trendStrengths;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? TrendStrengths => _trendStrengths;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TrendSelector(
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

        var engine = Engine;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0)
        {
            FitCpuDirect(data, n, p);
            IsFitted = true;
            return;
        }

        var strengths = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);

        // Time indices, centred; tVar = sum (t - tMean)^2
        var t = engine.TensorArange<T>(0, n, 1);
        var tCentered = engine.Reshape(engine.TensorSubtractScalar(t, engine.TensorMean(t)), new[] { n, 1 });
        T tVar = engine.TensorSum(engine.TensorMultiply(tCentered, tCentered));
        if (n > 0 && !NumOps.LessThan(tVar, NumOps.FromDouble(1e-10)))
        {
            var yCentered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
            var yVar = SelectorTensorOps.ColumnSumOfSquares(yCentered);

            // Linear regression slope and the R-squared of the fitted trend line
            var slope = engine.TensorDivideScalar(
                engine.ReduceSum(engine.TensorMultiply(yCentered, tCentered), new[] { 0 }, false), tVar);
            var residual = engine.TensorSubtract(yCentered,
                engine.TensorMultiply(tCentered, engine.Reshape(slope, new[] { 1, p })));
            var ssRes = SelectorTensorOps.ColumnSumOfSquares(residual);
            var r2 = engine.TensorSubtract(PreprocessingTensorOps.Filled(new[] { p }, NumOps.One),
                engine.TensorDivide(ssRes, yVar));

            strengths = SelectorTensorOps.ZeroUnless(
                PreprocessingTensorOps.AtLeast(yVar, NumOps.FromDouble(1e-10)), engine.TensorMax(r2, NumOps.Zero));
        }

        _trendStrengths = strengths.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(strengths, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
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
            throw new InvalidOperationException("TrendSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, int n, int p)
    {
        var means = ArrayPool<double>.Shared.Rent(p);
        var yVar = ArrayPool<double>.Shared.Rent(p);
        var covTY = ArrayPool<double>.Shared.Rent(p);
        var scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(scores, 0, p);

            double tMean = (n - 1) * 0.5;
            double tVar = 0.0;
            for (int t = 0; t < n; t++)
            {
                double dt = t - tMean;
                tVar += dt * dt;
            }

            if (tVar >= 1e-10)
            {
                Array.Clear(means, 0, p);
                Array.Clear(yVar, 0, p);
                Array.Clear(covTY, 0, p);

                var dataSpan = data.AsSpan();
                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                            means[j] += Unsafe.Add(ref xRef, rowBase + j);
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < p; j++)
                        means[j] *= invN;

                    for (int i = 0; i < n; i++)
                    {
                        double dt = i - tMean;
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double dy = Unsafe.Add(ref xRef, rowBase + j) - means[j];
                            yVar[j] += dy * dy;
                            covTY[j] += dy * dt;
                        }
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                            means[j] += Unsafe.Add(ref xRef, rowBase + j);
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < p; j++)
                        means[j] *= invN;

                    for (int i = 0; i < n; i++)
                    {
                        double dt = i - tMean;
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double dy = Unsafe.Add(ref xRef, rowBase + j) - means[j];
                            yVar[j] += dy * dy;
                            covTY[j] += dy * dt;
                        }
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    if (yVar[j] >= 1e-10)
                    {
                        double correlation = (covTY[j] / Math.Sqrt(yVar[j])) / Math.Sqrt(tVar);
                        double r2 = correlation * correlation;
                        scores[j] = r2 > 0.0 ? r2 : 0.0;
                    }
                }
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

            _trendStrengths = scoreVec;
            _selectedIndices = TopKIndicesSortedDirect(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(means);
            ArrayPool<double>.Shared.Return(yVar);
            ArrayPool<double>.Shared.Return(covTY);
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
        throw new NotSupportedException("TrendSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TrendSelector has not been fitted.");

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
