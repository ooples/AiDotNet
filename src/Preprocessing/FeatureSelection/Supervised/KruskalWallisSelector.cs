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

namespace AiDotNet.Preprocessing.FeatureSelection.Supervised;

/// <summary>
/// Kruskal-Wallis H-Test Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Kruskal-Wallis H-test to select features for multi-class problems.
/// This is a non-parametric alternative to one-way ANOVA.
/// </para>
/// <para><b>For Beginners:</b> The Kruskal-Wallis test extends the Wilcoxon test
/// to more than two groups. It checks if different classes have significantly
/// different distributions for a feature, using ranks instead of actual values.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KruskalWallisSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _hStatistics;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? HStatistics => _hStatistics;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KruskalWallisSelector(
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
            "KruskalWallisSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;

        if (k < 2)
            throw new InvalidOperationException("At least 2 classes are required.");

        // Rank all values of every feature (average ranks for ties) and sum them per class
        var ranks = RankTestOps.AverageRanksWithTies(Tensor<T>.FromMatrix(data), out var tieTerm);
        var membership = PreprocessingTensorOps.ClassOneHot<T>(classIndex, k);
        // (class sizes counted as int: a 0/1 sum in T stops counting at 2048 for Half)
        var classCounts = Engine.Reshape(Engine.ReduceSum(
            membership.Cast<int>(), new[] { 0 }, false).Cast<T>(), new[] { k, 1 });

        // Kruskal-Wallis H = 12 / (n (n + 1)) sum_c R_c^2 / n_c - 3 (n + 1), divided by the tie correction
        // 1 - sum (t^3 - t) / (n^3 - n) as scipy.stats.kruskal (left as is when every value is tied). Formed as
        // H = 12 (n + 1) / n sum_c n_c (u_c - 1/2)^2 with u_c the class mean of rank / (n + 1), the same value:
        // R_c^2 / n_c reaches about n^3 / 4, past Half's 65504 from n = 64, while every term here stays below n.
        var scaledRanks = Engine.TensorDivideScalar(ranks, NumOps.FromDouble(n + 1.0));
        var classMeans = Engine.TensorDivide(Engine.TensorMatMul(Engine.TensorTranspose(membership), scaledRanks),
            Engine.TensorBroadcastTo(Engine.TensorMax(classCounts, NumOps.One), new[] { k, p }));
        var offset = Engine.TensorSubtractScalar(classMeans, NumOps.FromDouble(0.5));
        var spread = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorMultiply(offset, offset),
            Engine.TensorBroadcastTo(classCounts, new[] { k, p })), new[] { 0 }, false);
        var h = Engine.TensorMultiplyScalar(spread, NumOps.FromDouble(12.0 * (n + 1) / n));
        var correction = Engine.TensorSubtractScalar(
            Engine.TensorNegate(Engine.TensorDivideScalar(tieTerm, (double)n * n * n - n)), -1.0);
        var corrected = Engine.TensorGreaterThan(correction, 0.0);
        var divisor = Engine.TensorWhere(corrected, correction, PreprocessingTensorOps.Filled(new[] { p }, 1.0)).Cast<T>();
        var scores = Engine.TensorDivide(h, divisor);
        _hStatistics = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var targetSpan = target.AsSpan();
        var dataSpan = data.AsSpan();

        var classIndex = ArrayPool<int>.Shared.Rent(n);
        try
        {
            var uniqueList = new List<int>();
            var classMap = new Dictionary<int, int>();
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int v = (int)Math.Round(Unsafe.Add(ref ySpan, i));
                    if (!classMap.ContainsKey(v))
                    {
                        classMap[v] = uniqueList.Count;
                        uniqueList.Add(v);
                    }
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int v = (int)Math.Round((double)Unsafe.Add(ref ySpan, i));
                    if (!classMap.ContainsKey(v))
                    {
                        classMap[v] = uniqueList.Count;
                        uniqueList.Add(v);
                    }
                }
            }

            int k = uniqueList.Count;
            if (k < 2)
                throw new InvalidOperationException("At least 2 classes are required.");

            uniqueList.Sort();
            classMap.Clear();
            for (int c = 0; c < k; c++)
                classMap[uniqueList[c]] = c;

            var classCounts = ArrayPool<int>.Shared.Rent(k);
            var classRankSums = ArrayPool<double>.Shared.Rent(k);
            var colVals = ArrayPool<double>.Shared.Rent(n);
            var rowOrder = ArrayPool<int>.Shared.Rent(n);
            var scores = ArrayPool<double>.Shared.Rent(p);
            var idxBuf = ArrayPool<int>.Shared.Rent(p);
            try
            {
                Array.Clear(classCounts, 0, k);
                if (isDouble)
                {
                    ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[(int)Math.Round(Unsafe.Add(ref ySpan, i))];
                        classIndex[i] = c;
                        classCounts[c]++;
                    }
                }
                else
                {
                    ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int c = classMap[(int)Math.Round((double)Unsafe.Add(ref ySpan, i))];
                        classIndex[i] = c;
                        classCounts[c]++;
                    }
                }

                double invNp1 = 1.0 / (n + 1.0);
                double hFactor = 12.0 * (n + 1.0) / n;
                double nCubeMinusN = (double)n * n * n - n;

                for (int j = 0; j < p; j++)
                {
                    if (isDouble)
                    {
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            colVals[i] = Unsafe.Add(ref dSpan, i * p + j);
                            rowOrder[i] = i;
                        }
                    }
                    else
                    {
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            colVals[i] = Unsafe.Add(ref dSpan, i * p + j);
                            rowOrder[i] = i;
                        }
                    }

                    Array.Sort(colVals, rowOrder, 0, n);
                    Array.Clear(classRankSums, 0, k);

                    double tieTerm = 0.0;
                    int pos = 0;
                    while (pos < n)
                    {
                        int end = pos + 1;
                        double val = colVals[pos];
                        while (end < n && colVals[end] == val)
                            end++;

                        int tieCount = end - pos;
                        double avgRank = (pos + end + 1) * 0.5;
                        if (tieCount > 1)
                        {
                            double tc = tieCount;
                            tieTerm += tc * tc * tc - tc;
                        }
                        for (int idx = pos; idx < end; idx++)
                            classRankSums[classIndex[rowOrder[idx]]] += avgRank;

                        pos = end;
                    }

                    double spread = 0.0;
                    for (int c = 0; c < k; c++)
                    {
                        int cnt = classCounts[c];
                        if (cnt > 0)
                        {
                            double u = (classRankSums[c] * invNp1) / cnt;
                            double diff = u - 0.5;
                            spread += cnt * diff * diff;
                        }
                    }

                    double h = hFactor * spread;
                    double correction = 1.0 - tieTerm / nCubeMinusN;
                    scores[j] = correction > 0.0 ? h / correction : h;
                }

                var scoreVec = new Vector<T>(p);
                var svSpan = scoreVec.AsWritableSpan();
                if (isDouble)
                {
                    ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                    for (int j = 0; j < p; j++) Unsafe.Add(ref svD, j) = scores[j];
                }
                else
                {
                    ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                    for (int j = 0; j < p; j++) Unsafe.Add(ref svF, j) = (float)scores[j];
                }
                _hStatistics = scoreVec;

                int selCount = Math.Min(_nFeaturesToSelect, p);
                for (int j = 0; j < p; j++) idxBuf[j] = j;
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = scores[b].CompareTo(scores[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                var selected = new int[selCount];
                Array.Copy(idxBuf, 0, selected, 0, selCount);
                Array.Sort(selected);
                _selectedIndices = selected;
                IsFitted = true;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<double>.Shared.Return(classRankSums);
                ArrayPool<double>.Shared.Return(colVals);
                ArrayPool<int>.Shared.Return(rowOrder);
                ArrayPool<double>.Shared.Return(scores);
                ArrayPool<int>.Shared.Return(idxBuf);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIndex);
        }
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
            throw new InvalidOperationException("KruskalWallisSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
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
        throw new NotSupportedException("KruskalWallisSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KruskalWallisSelector has not been fitted.");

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
