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

namespace AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;

/// <summary>
/// Volcano plot-based feature selection combining fold change and statistical significance.
/// </summary>
/// <remarks>
/// <para>
/// Selects features that show both large fold changes AND statistical significance.
/// Named after the volcano-shaped plot with log fold change on x-axis and
/// -log(p-value) on y-axis.
/// </para>
/// <para><b>For Beginners:</b> A feature might change a lot but by random chance,
/// or change little but reliably. Volcano selection requires BOTH: the feature must
/// show a large difference between groups AND that difference must be statistically
/// significant (unlikely to be just noise).
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class VolcanoPlotSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minFoldChange;
    private readonly double _pValueThreshold;

    private double[]? _log2FoldChanges;
    private double[]? _pValues;
    private double[]? _volcanoScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double[]? Log2FoldChanges => _log2FoldChanges;
    public double[]? PValues => _pValues;
    public double[]? VolcanoScores => _volcanoScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public VolcanoPlotSelector(
        int nFeaturesToSelect = 100,
        double minFoldChange = 1.5,
        double pValueThreshold = 0.05,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (minFoldChange <= 0)
            throw new ArgumentOutOfRangeException(nameof(minFoldChange), "Minimum fold change must be positive.");
        if (pValueThreshold <= 0 || pValueThreshold > 1)
            throw new ArgumentOutOfRangeException(nameof(pValueThreshold), "P-value threshold must be in range (0, 1].");

        _nFeaturesToSelect = nFeaturesToSelect;
        _minFoldChange = minFoldChange;
        _pValueThreshold = pValueThreshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "VolcanoPlotSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Identify distinct class labels
        double[] yValues = ConversionsHelper.ToDoubles<T>(target.AsSpan());
        var labels = yValues.Distinct().OrderBy(x => x).ToArray();
        if (labels.Length != 2)
            throw new ArgumentException("VolcanoPlotSelector requires exactly two distinct class labels.");

        double label0 = labels[0];

        // Separate samples by class
        var class0 = new List<int>();
        var class1 = new List<int>();

        for (int i = 0; i < n; i++)
        {
            if (yValues[i] == label0)
                class0.Add(i);
            else
                class1.Add(i);
        }

        if (class0.Count < 2 || class1.Count < 2)
            throw new ArgumentException("Both classes must have at least 2 samples for t-test.");

        _log2FoldChanges = new double[p];
        _pValues = new double[p];
        _volcanoScores = new double[p];

        if (p == 0)
        {
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        int n0 = class0.Count;
        int n1 = class1.Count;

        double[] xFlat = ConversionsHelper.ToDoubles<T>(data.AsSpan());
        double[] mean0Values;
        double[] mean1Values;
        double[] var0Values;
        double[] var1Values;
        using (new NoGradScope<double>())
        {
            var xTensor = new Tensor<double>(xFlat, new[] { n, p });
            var x0 = Engine.TensorIndexSelect(xTensor, new Tensor<int>(class0.ToArray(), new[] { n0 }), 0);
            var x1 = Engine.TensorIndexSelect(xTensor, new Tensor<int>(class1.ToArray(), new[] { n1 }), 0);

            var m0 = Engine.ReduceMean(x0, new[] { 0 }, keepDims: true);
            var m1 = Engine.ReduceMean(x1, new[] { 0 }, keepDims: true);
            var d0 = Engine.TensorSubtract(x0, Engine.TensorBroadcastTo(m0, new[] { n0, p }));
            var d1 = Engine.TensorSubtract(x1, Engine.TensorBroadcastTo(m1, new[] { n1, p }));
            var v0 = Engine.TensorDivideScalar(
                Engine.ReduceSum(Engine.TensorMultiply(d0, d0), new[] { 0 }, keepDims: false),
                (double)(n0 - 1));
            var v1 = Engine.TensorDivideScalar(
                Engine.ReduceSum(Engine.TensorMultiply(d1, d1), new[] { 0 }, keepDims: false),
                (double)(n1 - 1));

            mean0Values = m0.AsSpan().ToArray();
            mean1Values = m1.AsSpan().ToArray();
            var0Values = v0.AsSpan().ToArray();
            var1Values = v1.AsSpan().ToArray();
        }

        for (int j = 0; j < p; j++)
        {
            double mean0 = mean0Values[j];
            double mean1 = mean1Values[j];
            double var0 = var0Values[j];
            double var1 = var1Values[j];

            // Log2 fold change - use absolute values to handle negative means
            double eps = 1e-10;
            double absMean0 = Math.Abs(mean0) + eps;
            double absMean1 = Math.Abs(mean1) + eps;
            double ratio = absMean1 / absMean0;
            _log2FoldChanges[j] = Math.Log(ratio) / Math.Log(2);
            // Preserve sign based on direction of change
            if ((mean1 - mean0) < 0)
                _log2FoldChanges[j] = -Math.Abs(_log2FoldChanges[j]);

            // Welch's t-test
            double se = Math.Sqrt(var0 / n0 + var1 / n1 + eps);
            double tStat = (mean1 - mean0) / se;

            // Approximate p-value using t-distribution
            double df = ApproxWelchDF(var0, var1, n0, n1);
            _pValues[j] = TwoTailedTTest(Math.Abs(tStat), df);

            // Volcano score: combines significance and effect size
            _volcanoScores[j] = Math.Abs(_log2FoldChanges[j]) * (-Math.Log10(_pValues[j] + eps));
        }

        // Select significant features with high fold change
        var candidates = new List<(int Index, double Score)>();
        double log2Threshold = Math.Log(_minFoldChange) / Math.Log(2);

        for (int j = 0; j < p; j++)
        {
            if (Math.Abs(_log2FoldChanges[j]) >= log2Threshold && _pValues[j] <= _pValueThreshold)
                candidates.Add((j, _volcanoScores[j]));
        }

        if (candidates.Count >= _nFeaturesToSelect)
        {
            _selectedIndices = candidates
                .OrderByDescending(x => x.Score)
                .Take(_nFeaturesToSelect)
                .Select(x => x.Index)
                .OrderBy(x => x)
                .ToArray();
        }
        else
        {
            // Fall back to top by volcano score
            _selectedIndices = _volcanoScores
                .Select((s, idx) => (Score: s, Index: idx))
                .OrderByDescending(x => x.Score)
                .Take(_nFeaturesToSelect)
                .Select(x => x.Index)
                .OrderBy(x => x)
                .ToArray();
        }

        IsFitted = true;
    }

    private double ApproxWelchDF(double var0, double var1, int n0, int n1)
    {
        double v0 = var0 / n0;
        double v1 = var1 / n1;
        double num = Math.Pow(v0 + v1, 2);
        double denom = (v0 * v0) / (n0 - 1) + (v1 * v1) / (n1 - 1);
        return denom > 0 ? num / denom : n0 + n1 - 2;
    }

    private double TwoTailedTTest(double t, double df)
    {
        // Approximate using incomplete beta function
        if (df <= 0) return 1;
        double x = df / (df + t * t);
        double a = df / 2.0;
        double b = 0.5;
        return IncompleteBeta(x, a, b);
    }

    private double IncompleteBeta(double x, double a, double b)
    {
        if (x < 0 || x > 1) return 1;
        if (x == 0) return 0;
        if (x == 1) return 1;

        // Regularized incomplete beta requires Beta(a,b) normalization
        double bt = Math.Exp(StatisticalSpecialFunctions.LogGamma(a + b) - StatisticalSpecialFunctions.LogGamma(a) - StatisticalSpecialFunctions.LogGamma(b)
                             + a * Math.Log(x) + b * Math.Log(1 - x));
        if (x < (a + 1) / (a + b + 2))
            return bt * BetaCF(x, a, b) / a;
        else
            return 1 - bt * BetaCF(1 - x, b, a) / b;
    }

    private double BetaCF(double x, double a, double b)
    {
        double qab = a + b;
        double qap = a + 1;
        double qam = a - 1;
        double c = 1;
        double d = 1 - qab * x / qap;
        if (Math.Abs(d) < 1e-30) d = 1e-30;
        d = 1 / d;
        double h = d;

        for (int m = 1; m <= 100; m++)
        {
            int m2 = 2 * m;
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1 + aa * d;
            if (Math.Abs(d) < 1e-30) d = 1e-30;
            c = 1 + aa / c;
            if (Math.Abs(c) < 1e-30) c = 1e-30;
            d = 1 / d;
            h *= d * c;

            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1 + aa * d;
            if (Math.Abs(d) < 1e-30) d = 1e-30;
            c = 1 + aa / c;
            if (Math.Abs(c) < 1e-30) c = 1e-30;
            d = 1 / d;
            double del = d * c;
            h *= del;

            if (Math.Abs(del - 1) < 1e-7) break;
        }

        return h;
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
            throw new InvalidOperationException("VolcanoPlotSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (n == 0)
            throw new ArgumentException("VolcanoPlotSelector requires exactly two distinct class labels.");

        bool isDouble = typeof(T) == typeof(double);
        ReadOnlySpan<double> ySpanD = isDouble ? Unsafe.As<Vector<double>>(target).AsSpan() : default;
        ReadOnlySpan<float> ySpanF = !isDouble ? Unsafe.As<Vector<float>>(target).AsSpan() : default;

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
                throw new ArgumentException("VolcanoPlotSelector requires exactly two distinct class labels.");
            }
        }

        if (!hasSecond)
            throw new ArgumentException("VolcanoPlotSelector requires exactly two distinct class labels.");

        double label0 = c0 < c1 ? c0 : c1;
        bool[] isClass0 = ArrayPool<bool>.Shared.Rent(n);
        double[] mean0Arr = ArrayPool<double>.Shared.Rent(Math.Max(1, p));
        double[] mean1Arr = ArrayPool<double>.Shared.Rent(Math.Max(1, p));
        double[] var0Arr = ArrayPool<double>.Shared.Rent(Math.Max(1, p));
        double[] var1Arr = ArrayPool<double>.Shared.Rent(Math.Max(1, p));
        int[] order = ArrayPool<int>.Shared.Rent(Math.Max(1, p));
        try
        {
            int n0 = 0;
            for (int i = 0; i < n; i++)
            {
                double yv = isDouble ? ySpanD[i] : ySpanF[i];
                bool isC0 = yv == label0;
                isClass0[i] = isC0;
                if (isC0) n0++;
            }
            int n1 = n - n0;
            if (n0 < 2 || n1 < 2)
                throw new ArgumentException("Both classes must have at least 2 samples for t-test.");

            Array.Clear(mean0Arr, 0, p);
            Array.Clear(mean1Arr, 0, p);
            Array.Clear(var0Arr, 0, p);
            Array.Clear(var1Arr, 0, p);

            if (isDouble)
            {
                ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
                ref double srcRef = ref MemoryMarshal.GetReference(src);
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    double[] targetMeans = isClass0[i] ? mean0Arr : mean1Arr;
                    for (int j = 0; j < p; j++)
                        targetMeans[j] += Unsafe.Add(ref srcRef, row + j);
                }
                double invN0 = 1.0 / n0;
                double invN1 = 1.0 / n1;
                for (int j = 0; j < p; j++)
                {
                    mean0Arr[j] *= invN0;
                    mean1Arr[j] *= invN1;
                }
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    bool c0Flag = isClass0[i];
                    double[] means = c0Flag ? mean0Arr : mean1Arr;
                    double[] vars = c0Flag ? var0Arr : var1Arr;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref srcRef, row + j) - means[j];
                        vars[j] += d * d;
                    }
                }
            }
            else
            {
                ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
                ref float srcRef = ref MemoryMarshal.GetReference(src);
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    double[] targetMeans = isClass0[i] ? mean0Arr : mean1Arr;
                    for (int j = 0; j < p; j++)
                        targetMeans[j] += Unsafe.Add(ref srcRef, row + j);
                }
                double invN0 = 1.0 / n0;
                double invN1 = 1.0 / n1;
                for (int j = 0; j < p; j++)
                {
                    mean0Arr[j] *= invN0;
                    mean1Arr[j] *= invN1;
                }
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    bool c0Flag = isClass0[i];
                    double[] means = c0Flag ? mean0Arr : mean1Arr;
                    double[] vars = c0Flag ? var0Arr : var1Arr;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref srcRef, row + j) - means[j];
                        vars[j] += d * d;
                    }
                }
            }

            var log2FC = new double[p];
            var pVals = new double[p];
            var vScores = new double[p];
            double invN0m1 = 1.0 / (n0 - 1);
            double invN1m1 = 1.0 / (n1 - 1);
            double invLog2 = 1.0 / Math.Log(2.0);
            const double Eps = 1e-10;
            double log2Threshold = Math.Log(_minFoldChange) * invLog2;

            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                double mean0 = mean0Arr[j];
                double mean1 = mean1Arr[j];
                double var0 = var0Arr[j] * invN0m1;
                double var1 = var1Arr[j] * invN1m1;

                double absMean0 = Math.Abs(mean0) + Eps;
                double absMean1 = Math.Abs(mean1) + Eps;
                double lfc = Math.Log(absMean1 / absMean0) * invLog2;
                if (mean1 - mean0 < 0.0)
                    lfc = -Math.Abs(lfc);
                log2FC[j] = lfc;

                double se = Math.Sqrt(var0 / n0 + var1 / n1 + Eps);
                double tStat = (mean1 - mean0) / se;
                double df = ApproxWelchDF(var0, var1, n0, n1);
                double pVal = TwoTailedTTest(Math.Abs(tStat), df);
                pVals[j] = pVal;

                double vScore = Math.Abs(lfc) * (-Math.Log10(pVal + Eps));
                vScores[j] = vScore;

                if (Math.Abs(lfc) >= log2Threshold && pVal <= _pValueThreshold)
                    order[candCount++] = j;
            }

            int[] selected;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            if (candCount >= _nFeaturesToSelect)
            {
                Array.Sort(order, 0, candCount, Comparer<int>.Create((i1, i2) =>
                {
                    int cmp = vScores[i2].CompareTo(vScores[i1]);
                    return cmp != 0 ? cmp : i1.CompareTo(i2);
                }));
                selected = new int[numToSelect];
                for (int k = 0; k < numToSelect; k++) selected[k] = order[k];
                Array.Sort(selected);
            }
            else
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
                {
                    int cmp = vScores[i2].CompareTo(vScores[i1]);
                    return cmp != 0 ? cmp : i1.CompareTo(i2);
                }));
                selected = new int[numToSelect];
                for (int k = 0; k < numToSelect; k++) selected[k] = order[k];
                Array.Sort(selected);
            }

            _log2FoldChanges = log2FC;
            _pValues = pVals;
            _volcanoScores = vScores;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isClass0);
            ArrayPool<double>.Shared.Return(mean0Arr);
            ArrayPool<double>.Shared.Return(mean1Arr);
            ArrayPool<double>.Shared.Return(var0Arr);
            ArrayPool<double>.Shared.Return(var1Arr);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("VolcanoPlotSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("VolcanoPlotSelector has not been fitted.");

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
