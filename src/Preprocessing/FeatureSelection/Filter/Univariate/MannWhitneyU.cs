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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;

/// <summary>
/// Mann-Whitney U test for feature selection in binary classification.
/// </summary>
/// <remarks>
/// <para>
/// The Mann-Whitney U test is a non-parametric test that compares the rank distributions
/// of two groups. For binary classification, it tests whether one class tends to have
/// systematically higher values than the other for each feature.
/// </para>
/// <para><b>For Beginners:</b> Mann-Whitney U is the non-parametric version of the t-test
/// for comparing two groups. It ranks all values and checks if one class has consistently
/// higher or lower ranks than the other. It's robust to outliers and doesn't assume
/// your data follows any particular distribution.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MannWhitneyU<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _uStatistics;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? UStatistics => _uStatistics;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MannWhitneyU(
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
            "MannWhitneyU requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        int p = data.Columns;
        int n = data.Rows;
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

        // the test compares two samples (scipy.stats.mannwhitneyu): a third label would be merged into class 1
        FilterStatisticTensorOps.ClassIndex(target, out int classCount);
        if (classCount > 2)
            throw new ArgumentException(
                $"MannWhitneyU compares two classes; the target has {classCount}.", nameof(target));

        _nInputFeatures = p;

        // Separate samples by class (binary): class 0 is the rounded label 0, the other label is class 1
        var labels = engine.TensorRound(FilterStatisticTensorOps.AsTensor(target));
        var class0 = engine.TensorEquals(labels, NumOps.Zero);
        int n1 = engine.TensorCountNonzero(class0);
        int n2 = data.Rows - n1;

        if (n1 == 0 || n2 == 0)
            throw new ArgumentException("Both classes must have at least one sample.");

        // U statistic (the smaller one) and tie-corrected normal p-value (scipy.stats.mannwhitneyu, asymptotic,
        // continuity corrected)
        var (u, pValues) = FeatureScoringTensorOps.MannWhitney(FilterStatisticTensorOps.AsTensor(data), class0, n1, n2);
        _uStatistics = u.ToVector();
        _pValues = pValues.ToVector();

        // Select features with smallest p-values (most significant)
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
            throw new InvalidOperationException("MannWhitneyU has not been fitted.");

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
        int[] sortedLabels = ArrayPool<int>.Shared.Rent(n);
        byte[] isClass0 = ArrayPool<byte>.Shared.Rent(n);
        double[] colVals = ArrayPool<double>.Shared.Rent(n);
        int[] colIdx = ArrayPool<int>.Shared.Rent(n);
        double[] uStats = ArrayPool<double>.Shared.Rent(p);
        double[] pVals = ArrayPool<double>.Shared.Rent(p);

        try
        {
            int n1 = 0;
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    sortedLabels[i] = lbl;
                    if (lbl == 0) { isClass0[i] = 1; n1++; }
                    else isClass0[i] = 0;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    sortedLabels[i] = lbl;
                    if (lbl == 0) { isClass0[i] = 1; n1++; }
                    else isClass0[i] = 0;
                }
            }

            Array.Sort(sortedLabels, 0, n);
            int classCount = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || sortedLabels[i] != sortedLabels[i - 1])
                    classCount++;
            }

            if (classCount > 2)
                throw new ArgumentException(
                    $"MannWhitneyU compares two classes; the target has {classCount}.", nameof(target));

            _nInputFeatures = p;
            int n2 = n - n1;
            if (n1 == 0 || n2 == 0)
                throw new ArgumentException("Both classes must have at least one sample.");

            double product = (double)n1 * n2;
            double rankOffset = (double)n1 * (n1 + 1) * 0.5;
            double varScale = product / 12.0;
            double invNMinus1 = 1.0 / ((double)n * (n - 1));
            double invSqrt2 = 1.0 / Math.Sqrt(2.0);
            var dataSpan = data.AsSpan();

            for (int f = 0; f < p; f++)
            {
                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        colVals[i] = Unsafe.Add(ref dRef, i * p + f);
                        colIdx[i] = i;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        colVals[i] = Unsafe.Add(ref dRef, i * p + f);
                        colIdx[i] = i;
                    }
                }

                Array.Sort(colVals, colIdx, 0, n);

                double rankSum0 = 0.0;
                double tieCubeSum = 0.0;
                int start = 0;
                while (start < n)
                {
                    double v = colVals[start];
                    int end = start + 1;
                    while (end < n && colVals[end] == v) end++;
                    int len = end - start;
                    double avgRank = (start + 1 + end) * 0.5;
                    int g0Count = 0;
                    for (int i = start; i < end; i++)
                        if (isClass0[colIdx[i]] != 0) g0Count++;
                    rankSum0 += g0Count * avgRank;
                    if (len > 1)
                        tieCubeSum += (double)len * len * len - len;
                    start = end;
                }

                double u0 = rankSum0 - rankOffset;
                double u1 = product - u0;
                double uMin = u0 < u1 ? u0 : u1;
                double uMax = u0 > u1 ? u0 : u1;
                double variance = varScale * ((n + 1.0) - tieCubeSum * invNMinus1);
                double pVal = 1.0;
                if (variance > 0.0)
                {
                    double z = (uMax - product * 0.5 - 0.5) / Math.Sqrt(variance);
                    double pTwo = ErfcScalar(z * invSqrt2);
                    pVal = pTwo < 1.0 ? pTwo : 1.0;
                }

                uStats[f] = uMin;
                pVals[f] = pVal;
            }

            var uVec = new Vector<T>(p);
            var pVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double uRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(uVec.AsWritableSpan()));
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref uRef, f) = uStats[f];
                    Unsafe.Add(ref pRef, f) = pVals[f];
                }
            }
            else
            {
                ref float uRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(uVec.AsWritableSpan()));
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref uRef, f) = (float)uStats[f];
                    Unsafe.Add(ref pRef, f) = (float)pVals[f];
                }
            }

            _uStatistics = uVec;
            _pValues = pVec;
            _selectedIndices = SelectBottomKIndicesSorted(pVals, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<byte>.Shared.Return(isClass0);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(colIdx);
            ArrayPool<double>.Shared.Return(uStats);
            ArrayPool<double>.Shared.Return(pVals);
        }
    }

    private static double ErfcScalar(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        double ax = Math.Abs(x);
        if (ax == 0.0) return 1.0;
        if (ax > 27.5) return x > 0.0 ? 0.0 : 2.0;

        double erfcPos;
        if (ax < 2.0)
        {
            double x2 = ax * ax;
            double term = ax;
            double sum = ax;
            for (int k = 1; k <= 60; k++)
            {
                term *= -x2 / k;
                double delta = term / (2 * k + 1);
                sum += delta;
                if (Math.Abs(delta) <= 1e-16 * Math.Abs(sum)) break;
            }
            erfcPos = 1.0 - (2.0 / Math.Sqrt(Math.PI)) * sum;
        }
        else
        {
            const double fpMin = 1e-30;
            double x2 = ax * ax;
            double b2 = x2 + 0.5;
            double c2 = 1.0 / fpMin;
            double d2 = 1.0 / b2;
            double h2 = d2;
            for (int k = 1; k <= 100; k++)
            {
                double an = -k * (k - 0.5);
                b2 += 2.0;
                d2 = an * d2 + b2;
                if (Math.Abs(d2) < fpMin) d2 = fpMin;
                c2 = b2 + an / c2;
                if (Math.Abs(c2) < fpMin) c2 = fpMin;
                d2 = 1.0 / d2;
                double del = d2 * c2;
                h2 *= del;
                if (Math.Abs(del - 1.0) <= 1e-15) break;
            }
            erfcPos = Math.Exp(-x2) * ax * h2 / Math.Sqrt(Math.PI);
        }

        return x >= 0.0 ? erfcPos : 2.0 - erfcPos;
    }

    private static int[] SelectBottomKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[a].CompareTo(scores[b]);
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
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(selectedIndices),
                    $"Selected column index {selectedIndices[c]} is out of range for matrix with {srcCols} columns.");
        }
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
        throw new NotSupportedException("MannWhitneyU does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MannWhitneyU has not been fitted.");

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
