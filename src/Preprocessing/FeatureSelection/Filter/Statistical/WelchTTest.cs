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
/// Welch's t-test for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Welch's t-test is a variant of the Student's t-test that does not assume equal
/// variances between the two groups. It uses the Welch-Satterthwaite approximation
/// for degrees of freedom.
/// </para>
/// <para><b>For Beginners:</b> When comparing two groups that might have different
/// amounts of spread (variance), Welch's test is more reliable than the standard
/// t-test. It's generally recommended as the default choice for comparing two
/// group means.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WelchTTest<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;

    private Vector<T>? _tStatistics;
    private Vector<T>? _pValues;
    private Vector<T>? _degreesOfFreedom;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public Vector<T>? TStatistics => _tStatistics;
    public Vector<T>? PValues => _pValues;
    public Vector<T>? DegreesOfFreedom => _degreesOfFreedom;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WelchTTest(
        int nFeaturesToSelect = 10,
        double alpha = 0.05,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "WelchTTest requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Split samples by class
        var group0 = FilterStatisticTensorOps.BelowMask(target, 0.5, out int n0);
        var group1 = PreprocessingTensorOps.OneMinus(group0);
        int n1 = n - n0;

        if (n0 < 2 || n1 < 2)
        {
            _tStatistics = new Vector<T>(p);
            _pValues = FilterStatisticTensorOps.Filled(new[] { p }, NumOps.One).ToVector();
            _degreesOfFreedom = FilterStatisticTensorOps.Filled(new[] { p }, NumOps.FromDouble(n - 2)).ToVector();
            _selectedIndices = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
            IsFitted = true;
            return;
        }

        // Means and sample variances of every feature within each group
        var x = FilterStatisticTensorOps.AsTensor(data);
        var (mean0, ss0) = FilterStatisticTensorOps.MaskedColumnMoments(x, group0, n0);
        var (mean1, ss1) = FilterStatisticTensorOps.MaskedColumnMoments(x, group1, n1);
        var s20 = engine.TensorDivideScalar(ss0, NumOps.FromDouble((n0 - 1.0) * n0));
        var s21 = engine.TensorDivideScalar(ss1, NumOps.FromDouble((n1 - 1.0) * n1));
        var sum = engine.TensorAdd(s20, s21);

        // Welch's t-statistic; groups that do not overlap at all give +-inf
        var tStatistics = FilterStatisticTensorOps.SignedSeparationAwareRatio(
            engine.TensorSubtract(mean0, mean1), engine.TensorSqrt(sum), 1e-10);
        _tStatistics = tStatistics.ToVector();

        // Welch-Satterthwaite degrees of freedom
        var den = engine.TensorAdd(
            engine.TensorDivideScalar(engine.TensorSquare(s20), NumOps.FromDouble(n0 - 1)),
            engine.TensorDivideScalar(engine.TensorSquare(s21), NumOps.FromDouble(n1 - 1)));
        var degreesOfFreedom = FilterStatisticTensorOps.GuardedDivide(
            engine.TensorSquare(sum), den, 0.0, NumOps.FromDouble(n0 + n1 - 2));
        _degreesOfFreedom = degreesOfFreedom.ToVector();

        // Two-tailed p-value from the t-distribution (scipy.stats.ttest_ind(equal_var=False))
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
            throw new InvalidOperationException("WelchTTest has not been fitted.");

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
        byte[] isGroup0 = ArrayPool<byte>.Shared.Rent(n);
        double[] mean0 = ArrayPool<double>.Shared.Rent(p);
        double[] mean1 = ArrayPool<double>.Shared.Rent(p);
        double[] ss0 = ArrayPool<double>.Shared.Rent(p);
        double[] ss1 = ArrayPool<double>.Shared.Rent(p);
        double[] tStats = ArrayPool<double>.Shared.Rent(p);
        double[] dfs = ArrayPool<double>.Shared.Rent(p);

        try
        {
            int n0 = 0;
            var ySpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) < 0.5) { isGroup0[i] = 1; n0++; }
                    else isGroup0[i] = 0;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref yRef, i) < 0.5f) { isGroup0[i] = 1; n0++; }
                    else isGroup0[i] = 0;
                }
            }

            int n1 = n - n0;
            if (n0 < 2 || n1 < 2)
            {
                _tStatistics = new Vector<T>(p);
                var pVecDef = new Vector<T>(p);
                var dfVecDef = new Vector<T>(p);
                pVecDef.AsWritableSpan().Fill(NumOps.One);
                dfVecDef.AsWritableSpan().Fill(NumOps.FromDouble(n - 2));
                _pValues = pVecDef;
                _degreesOfFreedom = dfVecDef;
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
                    double[] targetSum = isGroup0[i] != 0 ? mean0 : mean1;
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
                    if (isGroup0[i] != 0)
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean0[f];
                            ss0[f] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean1[f];
                            ss1[f] += diff * diff;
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
                    double[] targetSum = isGroup0[i] != 0 ? mean0 : mean1;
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
                    if (isGroup0[i] != 0)
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean0[f];
                            ss0[f] += diff * diff;
                        }
                    }
                    else
                    {
                        for (int f = 0; f < p; f++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + f) - mean1[f];
                            ss1[f] += diff * diff;
                        }
                    }
                }
            }

            double invDen0 = 1.0 / ((n0 - 1.0) * n0);
            double invDen1 = 1.0 / ((n1 - 1.0) * n1);
            double invDf0 = 1.0 / (n0 - 1.0);
            double invDf1 = 1.0 / (n1 - 1.0);
            double fallbackDf = n0 + n1 - 2.0;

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
                double df = den > 0.0 ? (sum * sum) / den : fallbackDf;

                tStats[f] = t;
                dfs[f] = df;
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
                    Unsafe.Add(ref dfRef, f) = dfs[f];
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tVec.AsWritableSpan()));
                ref float dfRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dfVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref tRef, f) = (float)tStats[f];
                    Unsafe.Add(ref dfRef, f) = (float)dfs[f];
                }
            }

            // p-values and ranking through the reference helpers (direct CPU for float/double): the same beta
            // complement and endpoint rules, evaluated from the published T statistics and degrees of freedom
            // (float p-values for float input), and NaN p-values ranked after every numeric one
            var pValues = FilterStatisticTensorOps.StudentTTwoSided(Tensor<T>.FromVector(tVec), Tensor<T>.FromVector(dfVec));
            _tStatistics = tVec;
            _pValues = pValues.ToVector();
            _degreesOfFreedom = dfVec;
            _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(pValues, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(isGroup0);
            ArrayPool<double>.Shared.Return(mean0);
            ArrayPool<double>.Shared.Return(mean1);
            ArrayPool<double>.Shared.Return(ss0);
            ArrayPool<double>.Shared.Return(ss1);
            ArrayPool<double>.Shared.Return(tStats);
            ArrayPool<double>.Shared.Return(dfs);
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
        throw new NotSupportedException("WelchTTest does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WelchTTest has not been fitted.");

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
