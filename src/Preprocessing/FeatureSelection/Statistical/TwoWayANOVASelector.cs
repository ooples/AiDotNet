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

namespace AiDotNet.Preprocessing.FeatureSelection.Statistical;

/// <summary>
/// Two-Way ANOVA based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on two-way ANOVA, which analyzes the effect of
/// two categorical factors and their interaction on a continuous response.
/// </para>
/// <para><b>For Beginners:</b> Two-way ANOVA extends one-way ANOVA by considering
/// two grouping variables simultaneously. It can detect main effects of each factor
/// and interaction effects between them. Features with significant F-statistics
/// for either main effects or interactions are selected.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TwoWayANOVASelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _fStatistics;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FStatistics => _fStatistics;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TwoWayANOVASelector(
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
            "TwoWayANOVASelector requires two factor vectors. Use Fit(Matrix<T> data, Vector<T> factor1, Vector<T> factor2) instead.");
    }

    public void Fit(Matrix<T> data, Vector<T> factor1, Vector<T> factor2)
    {
        if (data.Rows != factor1.Length || data.Rows != factor2.Length)
            throw new ArgumentException("Factor lengths must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, factor1, factor2, n, p);
            return;
        }

        PreprocessingTensorOps.ClassLabels(factor1, out var levels1, out var index1);
        PreprocessingTensorOps.ClassLabels(factor2, out var levels2, out var index2);
        int l1 = levels1.Length;
        int l2 = levels2.Length;

        // Degrees of freedom
        int df1 = l1 - 1;
        int df2 = l2 - 1;
        int dfWithin = n - l1 * l2;

        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (dfWithin > 0 && df1 > 0 && df2 > 0)
        {
            var x = Tensor<T>.FromMatrix(data);
            var cells = new int[n];
            for (int i = 0; i < n; i++)
                cells[i] = index1[i] * l2 + index2[i];

            // Main-effect sums of squares from the marginal means and the error from the cell means
            var ss1 = SelectorTensorOps.ClassScatter(x, new Tensor<int>(index1, new[] { n }), l1, out _);
            var ss2 = SelectorTensorOps.ClassScatter(x, new Tensor<int>(index2, new[] { n }), l2, out _);
            SelectorTensorOps.ClassScatter(x, new Tensor<int>(cells, new[] { n }), l1 * l2, out var ssWithin);

            // F-statistics (combine main effects), 0 where the error mean square is not above 1e-10
            var msWithin = Engine.TensorDivideScalar(ssWithin, NumOps.FromDouble(dfWithin));
            var usable = Engine.TensorGreaterThan(msWithin, PreprocessingTensorOps.Tolerance<T>(1e-10));
            var safeMsWithin = Engine.TensorWhere(usable, msWithin, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
            var f1Stat = Engine.TensorDivide(Engine.TensorDivideScalar(ss1, NumOps.FromDouble(df1)), safeMsWithin);
            var f2Stat = Engine.TensorDivide(Engine.TensorDivideScalar(ss2, NumOps.FromDouble(df2)), safeMsWithin);

            // Use maximum F-statistic
            scores = SelectorTensorOps.ZeroUnless(usable, Engine.TensorMax(f1Stat, f2Stat));
        }

        _fStatistics = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> factor1, Vector<T> factor2, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = isDouble ? 1e-10 : (double)1e-10f;
        var f1Span = factor1.AsSpan();
        var f2Span = factor2.AsSpan();

        var index1 = ArrayPool<int>.Shared.Rent(n);
        var index2 = ArrayPool<int>.Shared.Rent(n);
        var scores = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(scores, 0, p);
            int l1 = MapFactorLevelsCpu(f1Span, n, isDouble, index1);
            int l2 = MapFactorLevelsCpu(f2Span, n, isDouble, index2);

            int df1 = l1 - 1;
            int df2 = l2 - 1;
            int nCells = l1 * l2;
            int dfWithin = n - nCells;

            if (dfWithin > 0 && df1 > 0 && df2 > 0)
            {
                var grandMeans = ArrayPool<double>.Shared.Rent(p);
                var counts1 = ArrayPool<int>.Shared.Rent(l1);
                var counts2 = ArrayPool<int>.Shared.Rent(l2);
                var cellCounts = ArrayPool<int>.Shared.Rent(nCells);
                var means1 = ArrayPool<double>.Shared.Rent(l1 * p);
                var means2 = ArrayPool<double>.Shared.Rent(l2 * p);
                var cellMeans = ArrayPool<double>.Shared.Rent(nCells * p);
                var ssWithin = ArrayPool<double>.Shared.Rent(p);
                try
                {
                    Array.Clear(grandMeans, 0, p);
                    Array.Clear(counts1, 0, l1);
                    Array.Clear(counts2, 0, l2);
                    Array.Clear(cellCounts, 0, nCells);
                    Array.Clear(means1, 0, l1 * p);
                    Array.Clear(means2, 0, l2 * p);
                    Array.Clear(cellMeans, 0, nCells * p);
                    Array.Clear(ssWithin, 0, p);

                    var dataSpan = data.AsSpan();
                    if (isDouble)
                    {
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int c1 = index1[i];
                            int c2 = index2[i];
                            int cell = c1 * l2 + c2;
                            counts1[c1]++;
                            counts2[c2]++;
                            cellCounts[cell]++;
                            int dRow = i * p;
                            int m1Row = c1 * p;
                            int m2Row = c2 * p;
                            int mcRow = cell * p;
                            for (int j = 0; j < p; j++)
                            {
                                double v = Unsafe.Add(ref dSpan, dRow + j);
                                grandMeans[j] += v;
                                means1[m1Row + j] += v;
                                means2[m2Row + j] += v;
                                cellMeans[mcRow + j] += v;
                            }
                        }
                    }
                    else
                    {
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int c1 = index1[i];
                            int c2 = index2[i];
                            int cell = c1 * l2 + c2;
                            counts1[c1]++;
                            counts2[c2]++;
                            cellCounts[cell]++;
                            int dRow = i * p;
                            int m1Row = c1 * p;
                            int m2Row = c2 * p;
                            int mcRow = cell * p;
                            for (int j = 0; j < p; j++)
                            {
                                double v = Unsafe.Add(ref dSpan, dRow + j);
                                grandMeans[j] += v;
                                means1[m1Row + j] += v;
                                means2[m2Row + j] += v;
                                cellMeans[mcRow + j] += v;
                            }
                        }
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < p; j++) grandMeans[j] *= invN;
                    for (int c = 0; c < l1; c++)
                    {
                        if (counts1[c] > 0)
                        {
                            double inv = 1.0 / counts1[c];
                            int off = c * p;
                            for (int j = 0; j < p; j++) means1[off + j] *= inv;
                        }
                    }
                    for (int c = 0; c < l2; c++)
                    {
                        if (counts2[c] > 0)
                        {
                            double inv = 1.0 / counts2[c];
                            int off = c * p;
                            for (int j = 0; j < p; j++) means2[off + j] *= inv;
                        }
                    }
                    for (int c = 0; c < nCells; c++)
                    {
                        if (cellCounts[c] > 0)
                        {
                            double inv = 1.0 / cellCounts[c];
                            int off = c * p;
                            for (int j = 0; j < p; j++) cellMeans[off + j] *= inv;
                        }
                    }

                    // Within-cell sum of squares
                    if (isDouble)
                    {
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int cell = index1[i] * l2 + index2[i];
                            int dRow = i * p;
                            int mcRow = cell * p;
                            for (int j = 0; j < p; j++)
                            {
                                double diff = Unsafe.Add(ref dSpan, dRow + j) - cellMeans[mcRow + j];
                                ssWithin[j] += diff * diff;
                            }
                        }
                    }
                    else
                    {
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int cell = index1[i] * l2 + index2[i];
                            int dRow = i * p;
                            int mcRow = cell * p;
                            for (int j = 0; j < p; j++)
                            {
                                double diff = Unsafe.Add(ref dSpan, dRow + j) - cellMeans[mcRow + j];
                                ssWithin[j] += diff * diff;
                            }
                        }
                    }

                    double invDf1 = 1.0 / df1;
                    double invDf2 = 1.0 / df2;
                    double invDfWithin = 1.0 / dfWithin;

                    for (int j = 0; j < p; j++)
                    {
                        double msW = ssWithin[j] * invDfWithin;
                        if (msW <= eps)
                        {
                            scores[j] = 0.0;
                            continue;
                        }
                        double gm = grandMeans[j];
                        double ss1 = 0.0;
                        for (int c = 0; c < l1; c++)
                        {
                            int cnt = counts1[c];
                            if (cnt > 0)
                            {
                                double d = means1[c * p + j] - gm;
                                ss1 += cnt * d * d;
                            }
                        }
                        double ss2 = 0.0;
                        for (int c = 0; c < l2; c++)
                        {
                            int cnt = counts2[c];
                            if (cnt > 0)
                            {
                                double d = means2[c * p + j] - gm;
                                ss2 += cnt * d * d;
                            }
                        }
                        double f1 = (ss1 * invDf1) / msW;
                        double f2 = (ss2 * invDf2) / msW;
                        scores[j] = f1 >= f2 ? f1 : f2;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(grandMeans);
                    ArrayPool<int>.Shared.Return(counts1);
                    ArrayPool<int>.Shared.Return(counts2);
                    ArrayPool<int>.Shared.Return(cellCounts);
                    ArrayPool<double>.Shared.Return(means1);
                    ArrayPool<double>.Shared.Return(means2);
                    ArrayPool<double>.Shared.Return(cellMeans);
                    ArrayPool<double>.Shared.Return(ssWithin);
                }
            }

            var fVec = new Vector<T>(p);
            var fvSpan = fVec.AsWritableSpan();
            if (isDouble)
            {
                ref double fvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref fvD, j) = scores[j];
            }
            else
            {
                ref float fvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref fvF, j) = (float)scores[j];
            }
            _fStatistics = fVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = isDouble
                    ? scores[b].CompareTo(scores[a])
                    : ((float)scores[b]).CompareTo((float)scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(idxBuf, 0, selected, 0, k);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(index1);
            ArrayPool<int>.Shared.Return(index2);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private static int MapFactorLevelsCpu(ReadOnlySpan<T> factorSpan, int n, bool isDouble, int[] outIndices)
    {
        var map = new Dictionary<int, int>();
        int next = 0;
        if (isDouble)
        {
            ref double fRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(factorSpan));
            for (int i = 0; i < n; i++)
            {
                int v = (int)Math.Round(Unsafe.Add(ref fRef, i), MidpointRounding.ToEven);
                if (!map.TryGetValue(v, out int id))
                {
                    id = next++;
                    map[v] = id;
                }
                outIndices[i] = id;
            }
        }
        else
        {
            ref float fRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(factorSpan));
            for (int i = 0; i < n; i++)
            {
                int v = (int)Math.Round((double)Unsafe.Add(ref fRef, i), MidpointRounding.ToEven);
                if (!map.TryGetValue(v, out int id))
                {
                    id = next++;
                    map[v] = id;
                }
                outIndices[i] = id;
            }
        }
        return next;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TwoWayANOVASelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("TwoWayANOVASelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TwoWayANOVASelector has not been fitted.");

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
