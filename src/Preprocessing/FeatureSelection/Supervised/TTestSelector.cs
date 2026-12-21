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
/// T-Test Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Student's t-test to select features that show statistically
/// significant differences between two classes.
/// </para>
/// <para><b>For Beginners:</b> The t-test checks whether two groups have
/// significantly different means. Features with large t-statistics have
/// means that are very different between classes, making them useful for
/// classification.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TTestSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _equalVariance;

    private Vector<T>? _tStatistics;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? TStatistics => _tStatistics;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TTestSelector(
        int nFeaturesToSelect = 10,
        bool equalVariance = false,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _equalVariance = equalVariance;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "TTestSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var positive = Engine.TensorGreaterThan(Tensor<T>.FromVector(target), NumOps.FromDouble(0.5));
        int n1 = PreprocessingTensorOps.CountNonZero(positive);
        int n0 = n - n1;

        if (n0 < 2 || n1 < 2)
            throw new InvalidOperationException("Each class must have at least 2 samples.");

        // Means and sample variances of each class ([2, p], class 0 first)
        var x = Tensor<T>.FromMatrix(data);
        var membership = Engine.TensorStack(new[] { PreprocessingTensorOps.OneMinus(positive), positive }, 1);
        var means = SelectorTensorOps.GroupMeans(membership, x, out _);
        var classOfRow = Engine.TensorIndexSelect(means, positive.Cast<int>(), 0);
        var squares = Engine.TensorMatMul(Engine.TensorTranspose(membership),
            Engine.TensorSquare(Engine.TensorSubtract(x, classOfRow)));
        var ss0 = PreprocessingTensorOps.RowVector(squares, 0);
        var ss1 = PreprocessingTensorOps.RowVector(squares, 1);
        var meanDifference = Engine.TensorSubtract(
            PreprocessingTensorOps.RowVector(means, 1), PreprocessingTensorOps.RowVector(means, 0));

        Tensor<T> se;
        if (_equalVariance)
        {
            // Pooled variance t-test
            var pooledVar = Engine.TensorDivideScalar(Engine.TensorAdd(ss0, ss1), NumOps.FromDouble(n0 + n1 - 2));
            se = Engine.TensorSqrt(Engine.TensorMultiplyScalar(pooledVar, NumOps.FromDouble(1.0 / n0 + 1.0 / n1)));
        }
        else
        {
            // Welch's t-test (unequal variances)
            se = Engine.TensorSqrt(Engine.TensorAdd(
                // (divided by n_c - 1 and then by n_c: the product (n_c - 1) n_c is +infinity in Half past 256)
                Engine.TensorDivideScalar(Engine.TensorDivideScalar(ss0, NumOps.FromDouble(n0 - 1)), NumOps.FromDouble(n0)),
                Engine.TensorDivideScalar(Engine.TensorDivideScalar(ss1, NumOps.FromDouble(n1 - 1)), NumOps.FromDouble(n1))));
        }

        var scores = Engine.TensorAbs(Engine.TensorDivide(meanDifference, Engine.TensorAddScalar(se, PreprocessingTensorOps.Tolerance<T>(1e-10))));
        _tStatistics = scores.ToVector();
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
        var mean0 = ArrayPool<double>.Shared.Rent(p);
        var mean1 = ArrayPool<double>.Shared.Rent(p);
        var ss0 = ArrayPool<double>.Shared.Rent(p);
        var ss1 = ArrayPool<double>.Shared.Rent(p);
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
            if (n0 < 2 || n1 < 2)
                throw new InvalidOperationException("Each class must have at least 2 samples.");

            Array.Clear(mean0, 0, p);
            Array.Clear(mean1, 0, p);
            Array.Clear(ss0, 0, p);
            Array.Clear(ss1, 0, p);

            if (isDouble)
            {
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetMean = isPos[i] ? mean1 : mean0;
                    for (int j = 0; j < p; j++)
                        targetMean[j] += Unsafe.Add(ref dSpan, rowOff + j);
                }
                double inv0 = 1.0 / n0;
                double inv1 = 1.0 / n1;
                for (int j = 0; j < p; j++)
                {
                    mean0[j] *= inv0;
                    mean1[j] *= inv1;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    if (isPos[i])
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dSpan, rowOff + j) - mean1[j];
                            ss1[j] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dSpan, rowOff + j) - mean0[j];
                            ss0[j] += diff * diff;
                        }
                    }
                }
            }
            else
            {
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetMean = isPos[i] ? mean1 : mean0;
                    for (int j = 0; j < p; j++)
                        targetMean[j] += Unsafe.Add(ref dSpan, rowOff + j);
                }
                double inv0 = 1.0 / n0;
                double inv1 = 1.0 / n1;
                for (int j = 0; j < p; j++)
                {
                    mean0[j] *= inv0;
                    mean1[j] *= inv1;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    if (isPos[i])
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dSpan, rowOff + j) - mean1[j];
                            ss1[j] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double diff = Unsafe.Add(ref dSpan, rowOff + j) - mean0[j];
                            ss0[j] += diff * diff;
                        }
                    }
                }
            }

            if (_equalVariance)
            {
                double invDf = 1.0 / (n0 + n1 - 2);
                double nFactor = 1.0 / n0 + 1.0 / n1;
                for (int j = 0; j < p; j++)
                {
                    double pooledVar = (ss0[j] + ss1[j]) * invDf;
                    double se = Math.Sqrt(pooledVar * nFactor);
                    scores[j] = Math.Abs((mean1[j] - mean0[j]) / (se + eps));
                }
            }
            else
            {
                double inv0 = 1.0 / (n0 - 1) / n0;
                double inv1 = 1.0 / (n1 - 1) / n1;
                for (int j = 0; j < p; j++)
                {
                    double se = Math.Sqrt(ss0[j] * inv0 + ss1[j] * inv1);
                    scores[j] = Math.Abs((mean1[j] - mean0[j]) / (se + eps));
                }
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
            _tStatistics = scoreVec;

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
            ArrayPool<double>.Shared.Return(mean0);
            ArrayPool<double>.Shared.Return(mean1);
            ArrayPool<double>.Shared.Return(ss0);
            ArrayPool<double>.Shared.Return(ss1);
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
            throw new InvalidOperationException("TTestSelector has not been fitted.");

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
        throw new NotSupportedException("TTestSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TTestSelector has not been fitted.");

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
