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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical;

/// <summary>
/// Student's t-test for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// The Student's t-test compares the means of two groups to determine if they are
/// statistically different. For feature selection, it tests whether each feature
/// has significantly different values between positive and negative classes.
/// </para>
/// <para><b>For Beginners:</b> This test asks: "Is the average value of this feature
/// different enough between the two classes that it's probably not due to random
/// chance?" Features with large differences are more likely to be useful for
/// distinguishing between classes.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class StudentTTest<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;
    private readonly bool _equalVariances;

    private Vector<T>? _tStatistics;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public bool EqualVariances => _equalVariances;
    public Vector<T>? TStatistics => _tStatistics;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public StudentTTest(
        int nFeaturesToSelect = 10,
        double alpha = 0.05,
        bool equalVariances = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
        _equalVariances = equalVariances;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "StudentTTest requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Split samples by class (binary classification): target == 1 is group 1, everything else group 0
        var group1 = engine.TensorEquals(FilterStatisticTensorOps.AsTensor(target), NumOps.One);
        var group0 = PreprocessingTensorOps.OneMinus(group1);
        int n1 = engine.TensorCountNonzero(group1);
        int n0 = n - n1;

        if (n0 < 2 || n1 < 2)
        {
            _tStatistics = new Vector<T>(p);
            _pValues = FilterStatisticTensorOps.Filled(new[] { p }, NumOps.One).ToVector();
            _selectedIndices = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
            IsFitted = true;
            return;
        }

        // Means and sums of squared deviations of every feature within each group
        var x = FilterStatisticTensorOps.AsTensor(data);
        var (mean0, ss0) = FilterStatisticTensorOps.MaskedColumnMoments(x, group0, n0);
        var (mean1, ss1) = FilterStatisticTensorOps.MaskedColumnMoments(x, group1, n1);
        var var0 = engine.TensorDivideScalar(ss0, NumOps.FromDouble(n0 - 1));
        var var1 = engine.TensorDivideScalar(ss1, NumOps.FromDouble(n1 - 1));
        var meanDifference = engine.TensorSubtract(mean0, mean1);

        Tensor<T> tStatistics;
        Tensor<T> degreesOfFreedom;
        if (_equalVariances)
        {
            // Pooled variance (Student's t-test)
            var sp2 = engine.TensorDivideScalar(engine.TensorAdd(ss0, ss1), NumOps.FromDouble(n0 + n1 - 2));
            var se = engine.TensorSqrt(engine.TensorMultiplyScalar(sp2, NumOps.FromDouble(1.0 / n0 + 1.0 / n1)));
            tStatistics = FilterStatisticTensorOps.SignedSeparationAwareRatio(meanDifference, se, 1e-10);
            degreesOfFreedom = FilterStatisticTensorOps.Filled(new[] { p }, NumOps.FromDouble(n0 + n1 - 2));
        }
        else
        {
            // Welch's t-test (unequal variances)
            var s20 = engine.TensorDivideScalar(var0, NumOps.FromDouble(n0));
            var s21 = engine.TensorDivideScalar(var1, NumOps.FromDouble(n1));
            var sum = engine.TensorAdd(s20, s21);
            tStatistics = FilterStatisticTensorOps.SignedSeparationAwareRatio(meanDifference, engine.TensorSqrt(sum), 1e-10);

            // Welch-Satterthwaite degrees of freedom
            var den = engine.TensorAdd(
                engine.TensorDivideScalar(engine.TensorSquare(s20), NumOps.FromDouble(n0 - 1)),
                engine.TensorDivideScalar(engine.TensorSquare(s21), NumOps.FromDouble(n1 - 1)));
            degreesOfFreedom = FilterStatisticTensorOps.GuardedDivide(
                engine.TensorSquare(sum), den, 0.0, NumOps.FromDouble(n0 + n1 - 2));
        }

        _tStatistics = tStatistics.ToVector();

        // Two-tailed p-value from the t-distribution (scipy.stats.ttest_ind)
        var pValues = FilterStatisticTensorOps.StudentTTwoSided(tStatistics, degreesOfFreedom);
        _pValues = pValues.ToVector();

        // Select features with smallest p-values
        _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(pValues, Math.Min(_nFeaturesToSelect, p));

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
            throw new InvalidOperationException("StudentTTest has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        byte[] isGroup1 = ArrayPool<byte>.Shared.Rent(n);
        double[] mean0 = ArrayPool<double>.Shared.Rent(p);
        double[] mean1 = ArrayPool<double>.Shared.Rent(p);
        double[] ss0 = ArrayPool<double>.Shared.Rent(p);
        double[] ss1 = ArrayPool<double>.Shared.Rent(p);
        double[] tStats = ArrayPool<double>.Shared.Rent(p);
        double[] dfVals = ArrayPool<double>.Shared.Rent(p);

        try
        {
            int n1 = 0;
            var ySpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) == 1.0) { isGroup1[i] = 1; n1++; }
                    else isGroup1[i] = 0;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) == 1.0f) { isGroup1[i] = 1; n1++; }
                    else isGroup1[i] = 0;
                }
            }

            int n0 = n - n1;
            if (n0 < 2 || n1 < 2)
            {
                _tStatistics = new Vector<T>(p);
                var pVecDef = new Vector<T>(p);
                pVecDef.AsWritableSpan().Fill(NumOps.One);
                _pValues = pVecDef;
                int k = Math.Min(_nFeaturesToSelect, p);
                var idx = new int[k];
                for (int i = 0; i < k; i++) idx[i] = i;
                _selectedIndices = idx;
                return;
            }

            Array.Clear(mean0, 0, p);
            Array.Clear(mean1, 0, p);
            Array.Clear(ss0, 0, p);
            Array.Clear(ss1, 0, p);

            var dataSpan = data.AsSpan();
            double invN0 = 1.0 / n0;
            double invN1 = 1.0 / n1;
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetSum = isGroup1[i] != 0 ? mean1 : mean0;
                    for (int f = 0; f < p; f++)
                        targetSum[f] += Unsafe.Add(ref dRef, rowOff + f);
                }
                for (int f = 0; f < p; f++)
                {
                    mean0[f] *= invN0;
                    mean1[f] *= invN1;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    if (isGroup1[i] != 0)
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean1[f];
                            ss1[f] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean0[f];
                            ss0[f] += diff * diff;
                        }
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double[] targetSum = isGroup1[i] != 0 ? mean1 : mean0;
                    for (int f = 0; f < p; f++)
                        targetSum[f] += Unsafe.Add(ref dRef, rowOff + f);
                }
                for (int f = 0; f < p; f++)
                {
                    mean0[f] *= invN0;
                    mean1[f] *= invN1;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    if (isGroup1[i] != 0)
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean1[f];
                            ss1[f] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean0[f];
                            ss0[f] += diff * diff;
                        }
                    }
                }
            }

            double pooledDf = n0 + n1 - 2.0;
            if (_equalVariances)
            {
                double invPooledDf = 1.0 / pooledDf;
                double sampleFactor = invN0 + invN1;
                for (int f = 0; f < p; f++)
                {
                    double sp2 = (ss0[f] + ss1[f]) * invPooledDf;
                    double se = Math.Sqrt(sp2 * sampleFactor);
                    double diff = mean0[f] - mean1[f];
                    double t;
                    if (se > 1e-10)
                        t = diff / se;
                    else if (Math.Abs(diff) > 1e-10)
                        t = diff > 0.0 ? double.PositiveInfinity : double.NegativeInfinity;
                    else
                        t = 0.0;

                    tStats[f] = t;
                    dfVals[f] = pooledDf;
                }
            }
            else
            {
                double invDen0 = 1.0 / ((n0 - 1.0) * n0);
                double invDen1 = 1.0 / ((n1 - 1.0) * n1);
                double invDf0 = 1.0 / (n0 - 1.0);
                double invDf1 = 1.0 / (n1 - 1.0);
                for (int f = 0; f < p; f++)
                {
                    double s20 = ss0[f] * invDen0;
                    double s21 = ss1[f] * invDen1;
                    double sum = s20 + s21;
                    double se = Math.Sqrt(sum);
                    double diff = mean0[f] - mean1[f];
                    double t;
                    if (se > 1e-10)
                        t = diff / se;
                    else if (Math.Abs(diff) > 1e-10)
                        t = diff > 0.0 ? double.PositiveInfinity : double.NegativeInfinity;
                    else
                        t = 0.0;

                    double den = (s20 * s20) * invDf0 + (s21 * s21) * invDf1;
                    double df = den > 0.0 ? (sum * sum) / den : pooledDf;
                    tStats[f] = t;
                    dfVals[f] = df;
                }
            }

            var tVec = new Vector<T>(p);
            var dfVec = new Vector<T>(p);
            if (typeof(T) == typeof(double))
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tVec.AsWritableSpan()));
                ref double dfRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dfVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref tRef, f) = tStats[f];
                    Unsafe.Add(ref dfRef, f) = dfVals[f];
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tVec.AsWritableSpan()));
                ref float dfRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dfVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref tRef, f) = (float)tStats[f];
                    Unsafe.Add(ref dfRef, f) = (float)dfVals[f];
                }
            }

            // p-values and ranking through the reference helpers (direct CPU for float/double): the same beta
            // complement and endpoint rules, evaluated from the published T statistics, and NaN p-values ranked
            // after every numeric one with ties kept in index order
            var pValues = FilterStatisticTensorOps.StudentTTwoSided(Tensor<T>.FromVector(tVec), Tensor<T>.FromVector(dfVec));
            _tStatistics = tVec;
            _pValues = pValues.ToVector();
            _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(pValues, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(isGroup1);
            ArrayPool<double>.Shared.Return(mean0);
            ArrayPool<double>.Shared.Return(mean1);
            ArrayPool<double>.Shared.Return(ss0);
            ArrayPool<double>.Shared.Return(ss1);
            ArrayPool<double>.Shared.Return(tStats);
            ArrayPool<double>.Shared.Return(dfVals);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        FilterFastPathOps.ValidateSelectedColumns(selectedIndices, srcCols);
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
        throw new NotSupportedException("StudentTTest does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("StudentTTest has not been fitted.");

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
