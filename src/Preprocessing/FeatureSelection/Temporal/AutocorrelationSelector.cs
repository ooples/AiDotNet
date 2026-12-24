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
/// Autocorrelation based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their autocorrelation properties, identifying features
/// with meaningful temporal patterns.
/// </para>
/// <para><b>For Beginners:</b> Autocorrelation measures how a signal relates to
/// delayed versions of itself. Features with strong autocorrelation have patterns
/// that repeat over time, which can be useful for prediction.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class AutocorrelationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _maxLag;

    private Vector<T>? _autocorrelationScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int MaxLag => _maxLag;
    public Vector<T>? AutocorrelationScores => _autocorrelationScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public AutocorrelationSelector(
        int nFeaturesToSelect = 10,
        int maxLag = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _maxLag = maxLag;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        int effectiveMaxLag = Math.Min(_maxLag, n / 3);

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0)
        {
            FitCpuDirect(data, n, p, effectiveMaxLag);
            IsFitted = true;
            return;
        }

        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var variance = SelectorTensorOps.ColumnSumOfSquares(centered);

        // Largest absolute autocorrelation over lags 1 .. effectiveMaxLag
        var maxAC = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        for (int lag = 1; lag <= effectiveMaxLag; lag++)
        {
            var acf = engine.TensorDivide(SelectorTensorOps.LagProducts(centered, lag), variance);
            maxAC = engine.TensorMax(maxAC, engine.TensorAbs(acf));
        }

        // Near-constant columns score 0
        var scores = SelectorTensorOps.ZeroUnless(
            PreprocessingTensorOps.AtLeast(variance, NumOps.FromDouble(1e-10)), maxAC);
        _autocorrelationScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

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
            throw new InvalidOperationException("AutocorrelationSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, int n, int p, int effectiveMaxLag)
    {
        var centered = ArrayPool<double>.Shared.Rent(n * p);
        var means = ArrayPool<double>.Shared.Rent(p);
        var variances = ArrayPool<double>.Shared.Rent(p);
        var lagProd = ArrayPool<double>.Shared.Rent(p);
        var scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(means, 0, p);
            Array.Clear(variances, 0, p);
            Array.Clear(scores, 0, p);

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
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double c = Unsafe.Add(ref xRef, rowBase + j) - means[j];
                        centered[rowBase + j] = c;
                        variances[j] += c * c;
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
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double c = Unsafe.Add(ref xRef, rowBase + j) - means[j];
                        centered[rowBase + j] = c;
                        variances[j] += c * c;
                    }
                }
            }

            for (int lag = 1; lag <= effectiveMaxLag; lag++)
            {
                Array.Clear(lagProd, 0, p);
                int limit = n - lag;
                for (int t = 0; t < limit; t++)
                {
                    int rowA = t * p;
                    int rowB = (t + lag) * p;
                    for (int j = 0; j < p; j++)
                        lagProd[j] += centered[rowA + j] * centered[rowB + j];
                }

                for (int j = 0; j < p; j++)
                {
                    if (variances[j] >= 1e-10)
                    {
                        double acf = Math.Abs(lagProd[j] / variances[j]);
                        if (acf > scores[j])
                            scores[j] = acf;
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

            _autocorrelationScores = scoreVec;
            _selectedIndices = TopKIndicesSortedDirect(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(centered);
            ArrayPool<double>.Shared.Return(means);
            ArrayPool<double>.Shared.Return(variances);
            ArrayPool<double>.Shared.Return(lagProd);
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
        throw new NotSupportedException("AutocorrelationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("AutocorrelationSelector has not been fitted.");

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
