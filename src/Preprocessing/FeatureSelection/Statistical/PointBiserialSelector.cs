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
/// Point-Biserial Correlation Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses point-biserial correlation for feature selection when the target
/// is binary. This is the correlation between a continuous variable and
/// a binary variable.
/// </para>
/// <para><b>For Beginners:</b> Point-biserial correlation measures how well
/// a continuous feature separates two groups (like positive vs negative cases).
/// Features with high point-biserial correlation have very different values
/// for the two classes, making them useful for classification.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PointBiserialSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _correlationScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? CorrelationScores => _correlationScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public PointBiserialSelector(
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
            "PointBiserialSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var x = Tensor<T>.FromMatrix(data);
        var positive = Engine.TensorGreaterThan(Tensor<T>.FromVector(target), NumOps.FromDouble(0.5)); // Binarize

        // Count groups
        int n1 = PreprocessingTensorOps.CountNonZero(positive);
        int n0 = n - n1;

        if (n0 == 0 || n1 == 0)
            throw new InvalidOperationException("Target must have both classes present.");

        // Group means, population standard deviation and r_pb = (M1 - M0) / s * sqrt(n0 n1 / n^2)
        var membership = Engine.TensorStack(new[] { PreprocessingTensorOps.OneMinus(positive), positive }, 1);
        var groupMeans = SelectorTensorOps.GroupMeans(membership, x, out _);
        var meanDifference = Engine.TensorSubtract(
            PreprocessingTensorOps.RowVector(groupMeans, 1), PreprocessingTensorOps.RowVector(groupMeans, 0));
        var std = Engine.TensorAddScalar(
            Engine.TensorSqrt(SelectorTensorOps.ColumnVariance(x)), PreprocessingTensorOps.Tolerance<T>(1e-10));
        T share = NumOps.FromDouble(Math.Sqrt((double)n0 * n1 / ((double)n * n)));
        var scores = Engine.TensorAbs(Engine.TensorMultiplyScalar(Engine.TensorDivide(meanDifference, std), share));
        _correlationScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = isDouble ? 1e-10 : (double)1e-10f;
        var targetSpan = target.AsSpan();
        var dataSpan = data.AsSpan();

        var isPos = ArrayPool<bool>.Shared.Rent(n);
        var sum0 = ArrayPool<double>.Shared.Rent(p);
        var sum1 = ArrayPool<double>.Shared.Rent(p);
        var totalMean = ArrayPool<double>.Shared.Rent(p);
        var sumSq = ArrayPool<double>.Shared.Rent(p);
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

            Array.Clear(sum0, 0, p);
            Array.Clear(sum1, 0, p);
            Array.Clear(sumSq, 0, p);

            if (isDouble)
            {
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] dst = isPos[i] ? sum1 : sum0;
                    for (int j = 0; j < p; j++)
                        dst[j] += Unsafe.Add(ref dSpan, rowOff + j);
                }
                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                    totalMean[j] = (sum0[j] + sum1[j]) * invN;

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref dSpan, rowOff + j) - totalMean[j];
                        sumSq[j] += d * d;
                    }
                }
            }
            else
            {
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] dst = isPos[i] ? sum1 : sum0;
                    for (int j = 0; j < p; j++)
                        dst[j] += Unsafe.Add(ref dSpan, rowOff + j);
                }
                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                    totalMean[j] = (sum0[j] + sum1[j]) * invN;

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref dSpan, rowOff + j) - totalMean[j];
                        sumSq[j] += d * d;
                    }
                }
            }

            double inv0 = 1.0 / n0;
            double inv1 = 1.0 / n1;
            double invNVar = 1.0 / n;
            double share = Math.Sqrt((double)n0 * n1 / ((double)n * n));

            for (int j = 0; j < p; j++)
            {
                double meanDiff = sum1[j] * inv1 - sum0[j] * inv0;
                double std = Math.Sqrt(sumSq[j] * invNVar) + eps;
                scores[j] = Math.Abs((meanDiff / std) * share);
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
            _correlationScores = scoreVec;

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
            ArrayPool<bool>.Shared.Return(isPos);
            ArrayPool<double>.Shared.Return(sum0);
            ArrayPool<double>.Shared.Return(sum1);
            ArrayPool<double>.Shared.Return(totalMean);
            ArrayPool<double>.Shared.Return(sumSq);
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
            throw new InvalidOperationException("PointBiserialSelector has not been fitted.");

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
        throw new NotSupportedException("PointBiserialSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PointBiserialSelector has not been fitted.");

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
