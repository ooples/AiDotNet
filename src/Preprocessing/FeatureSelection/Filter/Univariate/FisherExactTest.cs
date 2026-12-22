using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;

/// <summary>
/// Fisher's Exact Test for categorical feature selection with small samples.
/// </summary>
/// <remarks>
/// <para>
/// Fisher's Exact Test computes the exact probability of observing the contingency
/// table assuming independence. Unlike chi-square, it's accurate for small samples.
/// </para>
/// <para><b>For Beginners:</b> When you have categorical features and binary targets,
/// this test determines if there's a significant relationship. Unlike chi-square,
/// it works well even with small sample sizes or sparse cells.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FisherExactTest<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _pValues;
    private Vector<T>? _oddsRatios;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? PValues => _pValues;
    public Vector<T>? OddsRatios => _oddsRatios;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FisherExactTest(int nFeaturesToSelect = 10, int nBins = 2, int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FisherExactTest requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        // Binary target (find unique classes)
        var classOneHot = StatisticalTestHelper.ClassOneHot(target, out int classCount);
        if (classCount != 2)
            throw new ArgumentException("FisherExactTest requires exactly 2 classes for binary target.");

        // 2x2 table per feature: feature at or below its split value (the sorted value at n / 2) against class 0
        var x = FilterStatisticTensorOps.AsTensor(data);
        var split = FeatureScoringTensorOps.Rows(Engine.TensorSort(x, 0, false).Item1, new[] { n / 2 });
        var low = PreprocessingTensorOps.OneMinus(Engine.TensorGreaterThan(x, Engine.TensorBroadcastTo(split, new[] { n, p })));
        // the table is counted in int and the test run in double, as master did: 0/1 sums in T stop at 2048 for
        // Half, and neither the support k = 0..n nor its log-binomials are exact in Half
        var lowCounts = low.Cast<int>();
        var firstClass = PreprocessingTensorOps.ColumnVector(classOneHot, 0).Cast<int>();
        var a = Engine.ReduceSum(
            Engine.TensorMultiply(lowCounts, Engine.TensorBroadcastTo(Engine.Reshape(firstClass, new[] { n, 1 }), new[] { n, p })),
            new[] { 0 }, false);
        var b = Engine.TensorSubtract(Engine.ReduceSum(lowCounts, new[] { 0 }, false), a);
        var c = Engine.TensorNegate(Engine.TensorSubtractScalar(a, Engine.TensorSum(firstClass)));
        var d = Engine.TensorNegate(Engine.TensorSubtractScalar(Engine.TensorAdd(Engine.TensorAdd(a, b), c), n));
        var (pValues, oddsRatios) = FeatureScoringTensorOps.FisherExact(
            a.Cast<double>(), b.Cast<double>(), c.Cast<double>(), d.Cast<double>(), n);
        _pValues = pValues.Cast<T>().ToVector();
        _oddsRatios = oddsRatios.Cast<T>().ToVector();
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
            throw new InvalidOperationException("FisherExactTest has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (n == 0)
            throw new ArgumentException("FisherExactTest requires exactly 2 classes for binary target.");

        bool isDouble = typeof(T) == typeof(double);
        ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
        ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
        ReadOnlySpan<double> ySpanD = isDouble ? Unsafe.As<Vector<double>>(target).AsSpan() : default;
        ReadOnlySpan<float> ySpanF = !isDouble ? Unsafe.As<Vector<float>>(target).AsSpan() : default;

        // Find exactly 2 distinct classes in target (class 0 is the smaller distinct value, matching sorted TensorUnique)
        double c0 = isDouble ? ySpanD[0] : ySpanF[0];
        bool hasSecond = false;
        double c1 = 0.0;
        for (int i = 1; i < n; i++)
        {
            double yv = isDouble ? ySpanD[i] : ySpanF[i];
            if (yv == c0) continue;
            if (!hasSecond)
            {
                c1 = yv;
                hasSecond = true;
            }
            else if (yv != c1)
            {
                throw new ArgumentException("FisherExactTest requires exactly 2 classes for binary target.");
            }
        }

        if (!hasSecond)
            throw new ArgumentException("FisherExactTest requires exactly 2 classes for binary target.");

        double class0Val = c0 < c1 ? c0 : c1;
        bool[] isClass0 = ArrayPool<bool>.Shared.Rent(n);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] logFact = ArrayPool<double>.Shared.Rent(n + 1);
        double[] pVals = ArrayPool<double>.Shared.Rent(Math.Max(1, p));
        double[] oddsArr = ArrayPool<double>.Shared.Rent(Math.Max(1, p));
        int[] order = ArrayPool<int>.Shared.Rent(Math.Max(1, p));
        try
        {
            int nClass0 = 0;
            for (int i = 0; i < n; i++)
            {
                double yv = isDouble ? ySpanD[i] : ySpanF[i];
                bool isC0 = yv == class0Val;
                isClass0[i] = isC0;
                if (isC0) nClass0++;
            }

            logFact[0] = 0.0;
            for (int k = 1; k <= n; k++)
                logFact[k] = logFact[k - 1] + Math.Log(k);

            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            int halfIdx = n / 2;
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                for (int i = 0; i < n; i++)
                {
                    colBuf[i] = isDouble
                        ? Unsafe.Add(ref xRefD, i * p + j)
                        : Unsafe.Add(ref xRefF, i * p + j);
                }
                Array.Sort(colBuf, 0, n);
                double split = colBuf[halfIdx];

                int a = 0;
                int b = 0;
                for (int i = 0; i < n; i++)
                {
                    double xv = isDouble
                        ? Unsafe.Add(ref xRefD, i * p + j)
                        : Unsafe.Add(ref xRefF, i * p + j);
                    if (!(xv > split))
                    {
                        if (isClass0[i]) a++;
                        else b++;
                    }
                }

                int c = nClass0 - a;
                int d = n - a - b - c;
                int row1 = a + b;
                int row2 = c + d;
                int col1 = a + c;
                int col2 = b + d;

                if (row1 == 0 || row2 == 0 || col1 == 0 || col2 == 0)
                {
                    pVals[j] = 1.0;
                    oddsArr[j] = double.NaN;
                    continue;
                }

                double logDenom = logFact[n] - logFact[row1] - logFact[n - row1];
                double obsLog = (logFact[col1] - logFact[a] - logFact[col1 - a])
                              + (logFact[col2] - logFact[b] - logFact[col2 - b])
                              - logDenom;
                double threshold = Math.Exp(obsLog) * (1.0 + 1e-7);

                int kMin = row1 - col2;
                if (kMin < 0) kMin = 0;
                int kMax = row1 < col1 ? row1 : col1;
                double pSum = 0.0;
                for (int k = kMin; k <= kMax; k++)
                {
                    int rest = row1 - k;
                    double logP = (logFact[col1] - logFact[k] - logFact[col1 - k])
                                + (logFact[col2] - logFact[rest] - logFact[col2 - rest])
                                - logDenom;
                    double pmf = Math.Exp(logP);
                    if (!(pmf > threshold))
                        pSum += pmf;
                }

                pVals[j] = pSum > 1.0 ? 1.0 : pSum;
                long bc = (long)b * c;
                oddsArr[j] = bc > 0 ? ((double)a * d) / bc : double.PositiveInfinity;
            }

            var pVec = new Vector<T>(p);
            var oVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> pDst = Unsafe.As<Vector<double>>(pVec).AsWritableSpan();
                Span<double> oDst = Unsafe.As<Vector<double>>(oVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    pDst[j] = pVals[j];
                    oDst[j] = oddsArr[j];
                }
            }
            else
            {
                Span<float> pDst = Unsafe.As<Vector<float>>(pVec).AsWritableSpan();
                Span<float> oDst = Unsafe.As<Vector<float>>(oVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    pDst[j] = (float)pVals[j];
                    oDst[j] = (float)oddsArr[j];
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = pVals[i1].CompareTo(pVals[i2]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++)
                selected[k] = order[k];
            Array.Sort(selected);

            _pValues = pVec;
            _oddsRatios = oVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isClass0);
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(logFact);
            ArrayPool<double>.Shared.Return(pVals);
            ArrayPool<double>.Shared.Return(oddsArr);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        for (int c = 0; c < k; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)p)
                throw new ArgumentOutOfRangeException(nameof(selectedIndices),
                    $"Selected column index {selectedIndices[c]} is out of range for matrix with {p} columns.");
        }
        var result = new Matrix<T>(n, k);
        if (n == 0 || k == 0)
            return result;

        if (typeof(T) == typeof(double))
        {
            ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
            Span<double> dst = Unsafe.As<Matrix<double>>(result).AsWritableSpan();
            ref double srcRef = ref MemoryMarshal.GetReference(src);
            ref double dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }
        else
        {
            ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
            Span<float> dst = Unsafe.As<Matrix<float>>(result).AsWritableSpan();
            ref float srcRef = ref MemoryMarshal.GetReference(src);
            ref float dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("FisherExactTest does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FisherExactTest has not been fitted.");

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
