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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Point-Biserial Correlation for feature selection with binary target.
/// </summary>
/// <remarks>
/// <para>
/// Point-biserial correlation measures the relationship between a continuous feature
/// and a binary (dichotomous) target. It's mathematically equivalent to Pearson
/// correlation when one variable is binary.
/// </para>
/// <para><b>For Beginners:</b> When your target is binary (like pass/fail, yes/no),
/// point-biserial correlation tells you how much a continuous feature differs between
/// the two groups. If the feature values are very different for class 0 vs class 1,
/// the correlation is high and the feature is useful for classification.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PointBiserial<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minCorrelation;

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
        double minCorrelation = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minCorrelation = minCorrelation;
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

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            IsFitted = true;
            return;
        }

        var engine = Engine;

        // Separate samples by class (binary)
        var class0 = FilterStatisticTensorOps.BelowMask(target, 0.5, out int n0);
        var class1 = PreprocessingTensorOps.OneMinus(class0);
        int n1 = n - n0;

        if (n0 == 0 || n1 == 0)
            throw new ArgumentException("Both classes must have at least one sample.");

        double pProp = (double)n1 / n;
        double qProp = (double)n0 / n;

        // Overall (population) standard deviation and class means of every feature
        var x = FilterStatisticTensorOps.AsTensor(data);
        Tensor<T> correlations;
        if (typeof(T) == typeof(float))
        {
            var xWide = x.Cast<double>();
            var c0Wide = class0.Cast<double>();
            var c1Wide = class1.Cast<double>();
            var overallStdWide = engine.TensorSqrt(engine.TensorDivideScalar(
                FilterStatisticTensorOps.ColumnSumOfSquaredDeviations(xWide), (double)n));
            var (mean0Wide, _) = FilterStatisticTensorOps.MaskedColumnMoments(xWide, c0Wide, n0);
            var (mean1Wide, _) = FilterStatisticTensorOps.MaskedColumnMoments(xWide, c1Wide, n1);
            correlations = engine.TensorMultiplyScalar(
                FilterStatisticTensorOps.GuardedDivide(engine.TensorSubtract(mean1Wide, mean0Wide), overallStdWide, 1e-10, 0.0),
                Math.Sqrt(pProp * qProp)).Cast<T>();
        }
        else
        {
            var overallStd = engine.TensorSqrt(engine.TensorDivideScalar(
                FilterStatisticTensorOps.ColumnSumOfSquaredDeviations(x), NumOps.FromDouble(n)));
            var (mean0, _) = FilterStatisticTensorOps.MaskedColumnMoments(x, class0, n0);
            var (mean1, _) = FilterStatisticTensorOps.MaskedColumnMoments(x, class1, n1);

            // Point-biserial correlation ((mean1 - mean0) / std) sqrt(p q); 0 for a constant feature
            correlations = engine.TensorMultiplyScalar(
                FilterStatisticTensorOps.GuardedDivide(engine.TensorSubtract(mean1, mean0), overallStd, 1e-10, NumOps.Zero),
                NumOps.FromDouble(Math.Sqrt(pProp * qProp)));
        }
        _correlations = correlations.ToVector();

        // Select features above threshold or top by absolute correlation
        _selectedIndices = FilterStatisticTensorOps.CandidatesOrTopK(
            engine.TensorAbs(correlations), NumOps.FromDouble(_minCorrelation), _nFeaturesToSelect);

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        bool[] isClass0 = ArrayPool<bool>.Shared.Rent(n);
        double[] corrArr = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            int n0 = 0;
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    bool c0 = Unsafe.Add(ref yRef, i) < 0.5;
                    isClass0[i] = c0;
                    if (c0) n0++;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    bool c0 = Unsafe.Add(ref yRef, i) < 0.5f;
                    isClass0[i] = c0;
                    if (c0) n0++;
                }
            }

            int n1 = n - n0;
            if (n0 == 0 || n1 == 0)
                throw new ArgumentException("Both classes must have at least one sample.");

            double invN = 1.0 / n;
            double invN0 = 1.0 / n0;
            double invN1 = 1.0 / n1;
            double pqSqrt = Math.Sqrt(((double)n1 / n) * ((double)n0 / n));

            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            for (int j = 0; j < p; j++)
            {
                double sumAll = 0.0;
                double sum0 = 0.0;
                double sum1 = 0.0;

                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        sumAll += v;
                        if (isClass0[i]) sum0 += v;
                        else sum1 += v;
                    }
                    double mean = sumAll * invN;
                    double ss = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = Unsafe.Add(ref xRef, i * p + j) - mean;
                        ss += d * d;
                    }
                    double std = Math.Sqrt(ss * invN);
                    corrArr[j] = std > 1e-10 ? ((sum1 * invN1 - sum0 * invN0) / std) * pqSqrt : 0.0;
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        sumAll += v;
                        if (isClass0[i]) sum0 += v;
                        else sum1 += v;
                    }
                    double mean = sumAll * invN;
                    double ss = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = Unsafe.Add(ref xRef, i * p + j) - mean;
                        ss += d * d;
                    }
                    double std = Math.Sqrt(ss * invN);
                    corrArr[j] = std > 1e-10 ? ((sum1 * invN1 - sum0 * invN0) / std) * pqSqrt : 0.0;
                }
            }

            var corrVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(corrVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = corrArr[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(corrVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)corrArr[j];
            }
            _correlations = corrVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            double minCorr = isDouble ? _minCorrelation : (float)_minCorrelation;
            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                double absVal = Math.Abs(isDouble ? corrArr[j] : (float)corrArr[j]);
                if (!double.IsNaN(absVal) && absVal >= minCorr)
                    order[candCount++] = j;
            }

            int sortLen;
            if (candCount >= topK)
            {
                sortLen = candCount;
            }
            else
            {
                for (int j = 0; j < p; j++)
                    order[j] = j;
                sortLen = p;
            }

            Array.Sort(order, 0, sortLen, Comparer<int>.Create((a, b) =>
            {
                double va = Math.Abs(isDouble ? corrArr[a] : (float)corrArr[a]);
                double vb = Math.Abs(isDouble ? corrArr[b] : (float)corrArr[b]);
                if (double.IsNaN(va)) return double.IsNaN(vb) ? a.CompareTo(b) : 1;
                if (double.IsNaN(vb)) return -1;
                int cmp = vb.CompareTo(va);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var selected = new int[topK];
            Array.Copy(order, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(corrArr);
            ArrayPool<bool>.Shared.Return(isClass0);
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
            throw new InvalidOperationException("PointBiserial has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int cols = data.Columns;
            int outCols = _selectedIndices.Length;
            for (int c = 0; c < outCols; c++)
            {
                if ((uint)_selectedIndices[c] >= (uint)cols)
                    throw new ArgumentOutOfRangeException(nameof(data),
                        $"Selected column index {_selectedIndices[c]} is out of range for input with {cols} columns.");
            }
            var result = new Matrix<T>(rows, outCols);
            if (rows > 0 && outCols > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
            }
            return result;
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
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
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
