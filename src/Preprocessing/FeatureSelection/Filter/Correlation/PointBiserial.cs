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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation;

/// <summary>
/// Point-Biserial Correlation for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Point-biserial correlation measures the relationship between a continuous
/// variable and a dichotomous (binary) variable. It's the appropriate correlation
/// measure when the target is binary.
/// </para>
/// <para><b>For Beginners:</b> When you're trying to predict something that has
/// only two outcomes (like yes/no, pass/fail), this measures how well a continuous
/// feature separates the two groups. Higher absolute values mean the feature is
/// better at distinguishing between the classes.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PointBiserial<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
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

    public PointBiserial(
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
            "PointBiserial requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        if (n > 0 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        var X = Tensor<T>.FromMatrix(data);

        // Split samples by class (target < 0.5 is class 0)
        var class1 = PreprocessingTensorOps.AtLeast(Tensor<T>.FromVector(target), NumOps.FromDouble(0.5));
        int n1 = PreprocessingTensorOps.CountNonZero(class1);
        int n0 = n - n1;

        if (n0 < 2 || n1 < 2)
        {
            _correlations = new Vector<T>(p);
            _selectedIndices = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
            IsFitted = true;
            return;
        }

        // r_pb = |mean1 - mean0| / std_n * sqrt(n0 n1 / n^2) (0 for a feature whose std is below 1e-10)
        // Class means through GroupMeans, which sums in double: a Half class sum stops growing once it passes 2048
        // times the values' spacing and overflows at 65504
        var classMeans = FeatureScoringTensorOps.GroupMeans(
            PreprocessingTensorOps.ClassOneHot<T>(class1.Cast<int>().AsSpan().ToArray(), 2), X, out _);
        var mean0 = engine.Reshape(PreprocessingTensorOps.Row(classMeans, 0), new[] { p });
        var mean1 = engine.Reshape(PreprocessingTensorOps.Row(classMeans, 1), new[] { p });
        var stdTotal = FeatureScoringTensorOps.ColumnStd(X);
        var usable = PreprocessingTensorOps.AtLeast(stdTotal, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var safeStd = engine.TensorWhere(usable, stdTotal, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        T sqrtPq = NumOps.Sqrt(NumOps.FromDouble((double)n0 * n1 / ((double)n * n)));
        var correlations = engine.TensorWhere(usable, engine.TensorAbs(engine.TensorMultiplyScalar(
            engine.TensorDivide(engine.TensorSubtract(mean1, mean0), safeStd), sqrtPq)), new Tensor<T>(new[] { p }));
        _correlations = correlations.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(correlations, numToSelect);

        IsFitted = true;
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
            throw new InvalidOperationException("PointBiserial has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        byte[] isClass1 = ArrayPool<byte>.Shared.Rent(n);
        double[] sum0 = ArrayPool<double>.Shared.Rent(p);
        double[] sum1 = ArrayPool<double>.Shared.Rent(p);
        double[] meanAll = ArrayPool<double>.Shared.Rent(p);
        double[] sqDiff = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            int n1 = 0;
            var ySpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) >= 0.5)
                    {
                        isClass1[i] = 1;
                        n1++;
                    }
                    else
                    {
                        isClass1[i] = 0;
                    }
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) >= 0.5f)
                    {
                        isClass1[i] = 1;
                        n1++;
                    }
                    else
                    {
                        isClass1[i] = 0;
                    }
                }
            }

            int n0 = n - n1;
            if (n0 < 2 || n1 < 2)
            {
                _correlations = new Vector<T>(p);
                int k = Math.Min(_nFeaturesToSelect, p);
                var idx = new int[k];
                for (int i = 0; i < k; i++) idx[i] = i;
                _selectedIndices = idx;
                return;
            }

            Array.Clear(sum0, 0, p);
            Array.Clear(sum1, 0, p);
            Array.Clear(sqDiff, 0, p);

            var dataSpan = data.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetSum = isClass1[i] != 0 ? sum1 : sum0;
                    for (int f = 0; f < p; f++)
                        targetSum[f] += Unsafe.Add(ref dRef, rowOff + f);
                }

                double invN = 1.0 / n;
                for (int f = 0; f < p; f++)
                    meanAll[f] = (sum0[f] + sum1[f]) * invN;

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int f = 0; f < p; f++)
                    {
                        double diff = Unsafe.Add(ref dRef, rowOff + f) - meanAll[f];
                        sqDiff[f] += diff * diff;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetSum = isClass1[i] != 0 ? sum1 : sum0;
                    for (int f = 0; f < p; f++)
                        targetSum[f] += Unsafe.Add(ref dRef, rowOff + f);
                }

                double invN = 1.0 / n;
                for (int f = 0; f < p; f++)
                    meanAll[f] = (sum0[f] + sum1[f]) * invN;

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int f = 0; f < p; f++)
                    {
                        double diff = Unsafe.Add(ref dRef, rowOff + f) - meanAll[f];
                        sqDiff[f] += diff * diff;
                    }
                }
            }

            double tol = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
            double invN0 = 1.0 / n0;
            double invN1 = 1.0 / n1;
            double invNTotal = 1.0 / n;
            double sqrtPq = Math.Sqrt((double)n0 * n1 / ((double)n * n));

            for (int f = 0; f < p; f++)
            {
                double stdTotal = Math.Sqrt(sqDiff[f] * invNTotal);
                if (stdTotal >= tol)
                {
                    double mean0 = sum0[f] * invN0;
                    double mean1 = sum1[f] * invN1;
                    scores[f] = Math.Abs((mean1 - mean0) / stdTotal * sqrtPq);
                }
                else
                {
                    scores[f] = 0.0;
                }
            }

            var corrVec = new Vector<T>(p);
            var corrSpan = corrVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(corrSpan));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref cRef, f) = scores[f];
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(corrSpan));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref cRef, f) = (float)scores[f];
            }

            _correlations = corrVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(isClass1);
            ArrayPool<double>.Shared.Return(sum0);
            ArrayPool<double>.Shared.Return(sum1);
            ArrayPool<double>.Shared.Return(meanAll);
            ArrayPool<double>.Shared.Return(sqDiff);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("PointBiserial does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PointBiserial has not been fitted.");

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
