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
/// Wilcoxon Rank-Sum Test Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Wilcoxon rank-sum test (Mann-Whitney U test) to select features
/// that show significant differences between classes without assuming
/// normal distributions.
/// </para>
/// <para><b>For Beginners:</b> The Wilcoxon test is a non-parametric test
/// that checks if one group tends to have larger values than another by
/// comparing ranks. It's robust and doesn't assume your data follows any
/// particular distribution.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WilcoxonSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _testStatistics;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? TestStatistics => _testStatistics;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WilcoxonSelector(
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
            "WilcoxonSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var positive = Engine.TensorGreaterThan(Tensor<T>.FromVector(target), NumOps.FromDouble(0.5)); // Binarize
        int n1 = PreprocessingTensorOps.CountNonZero(positive);
        int n0 = n - n1;

        if (n0 == 0 || n1 == 0)
            throw new InvalidOperationException("Target must have both classes present.");

        var ranks = RankTestOps.AverageRanksWithTies(Tensor<T>.FromMatrix(data), out var tieTerm);

        // Standardized Mann-Whitney statistic |U - n0 n1 / 2| / sigma (normal approximation) with the tie-corrected
        // variance of scipy.stats.mannwhitneyu: sigma^2 = n0 n1 / 12 ((n + 1) - sum (t^3 - t) / (n (n - 1))).
        // The tie term is an exact count in double, so sigma is formed there and converted to T once: sigma^2 reaches
        // n0 n1 (n + 1) / 12, past Half's 65504 from about 150 samples.
        var variance = Engine.TensorMultiplyScalar(
            Engine.TensorAddScalar(Engine.TensorNegate(Engine.TensorDivideScalar(tieTerm, (double)n * (n - 1))), n + 1.0),
            (double)n0 * n1 / 12);
        var stdU = Engine.TensorAddScalar(
            Engine.TensorSqrt(Engine.TensorMax(variance, 0.0)).Cast<T>(), PreprocessingTensorOps.Tolerance<T>(1e-10));

        // U1 - n0 n1 / 2 = R1 - n1 (n + 1) / 2 = sum over class 1 of (rank - (n + 1) / 2), and U0 - n0 n1 / 2 is its
        // negation, so |min(U0, U1) - n0 n1 / 2| is the magnitude of that sum. Each centred rank is divided by sigma
        // before summing: the rank sum and n0 n1 themselves pass Half's 65504 (n0 n1 from 512 samples).
        var standardized = Engine.TensorDivide(
            Engine.TensorSubtractScalar(ranks, NumOps.FromDouble((n + 1) / 2.0)),
            Engine.TensorBroadcastTo(Engine.Reshape(stdU, new[] { 1, p }), new[] { n, p }));
        var scores = Engine.TensorAbs(Engine.Reshape(
            Engine.TensorMatMul(Engine.Reshape(positive, new[] { 1, n }), standardized), new[] { p }));
        _testStatistics = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        var targetSpan = target.AsSpan();
        var dataSpan = data.AsSpan();

        var isPos = ArrayPool<bool>.Shared.Rent(n);
        var colVals = ArrayPool<double>.Shared.Rent(n);
        var rowOrder = ArrayPool<int>.Shared.Rent(n);
        var scores = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            int n1 = 0;
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    bool pos = Unsafe.Add(ref ySpan, i) > 0.5;
                    isPos[i] = pos;
                    if (pos) n1++;
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    bool pos = Unsafe.Add(ref ySpan, i) > 0.5f;
                    isPos[i] = pos;
                    if (pos) n1++;
                }
            }

            int n0 = n - n1;
            if (n0 == 0 || n1 == 0)
                throw new InvalidOperationException("Target must have both classes present.");

            double halfNp1 = (n + 1.0) * 0.5;
            double varScale = (double)n0 * n1 / 12.0;
            double invNnm1 = 1.0 / ((double)n * (n - 1.0));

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

                double tieTerm = 0.0;
                double posCenteredSum = 0.0;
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
                    double centered = avgRank - halfNp1;
                    for (int idx = pos; idx < end; idx++)
                    {
                        if (isPos[rowOrder[idx]])
                            posCenteredSum += centered;
                    }
                    pos = end;
                }

                double variance = ((n + 1.0) - tieTerm * invNnm1) * varScale;
                double stdU = Math.Sqrt(variance > 0.0 ? variance : 0.0) + eps;
                scores[j] = Math.Abs(posCenteredSum / stdU);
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
            _testStatistics = scoreVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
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
            ArrayPool<bool>.Shared.Return(isPos);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(rowOrder);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(idxBuf);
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
            throw new InvalidOperationException("WilcoxonSelector has not been fitted.");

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
        throw new NotSupportedException("WilcoxonSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WilcoxonSelector has not been fitted.");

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
