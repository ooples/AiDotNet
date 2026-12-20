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
/// ANOVA-based feature selection for multi-class problems.
/// </summary>
/// <remarks>
/// <para>
/// Analysis of Variance (ANOVA) extends the t-test to multiple classes. It measures
/// how much the mean of each feature varies across classes compared to within-class
/// variation.
/// </para>
/// <para><b>For Beginners:</b> ANOVA checks if the average value of a feature is
/// significantly different across multiple groups. If a feature has very different
/// averages for each class, it's good at distinguishing between them. Unlike the
/// t-test, ANOVA works with any number of classes.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ANOVASelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _fStatistics;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FStatistics => _fStatistics;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ANOVASelector(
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
            "ANOVASelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
            if (FitCpuFast(data, target, n, p))
            {
                IsFitted = true;
                return;
            }
        }

        var engine = Engine;

        // Group samples by class
        var classIndex = FilterStatisticTensorOps.ClassIndex(target, out int nClasses);

        // Between-group (SSB) and within-group (SSW) sums of squares of every feature
        var (ssb, ssw) = FilterStatisticTensorOps.AnovaSums(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.ClassOneHot<T>(classIndex, nClasses));

        // F = (SSB / dfb) / (SSW / dfw) = (SSB dfw / dfb) / SSW; a feature with no within-class scatter but
        // distinct class means separates the classes perfectly (+inf), a constant one scores 0
        int dfb = nClasses - 1;
        int dfw = n - nClasses;
        var fStatistics = dfw > 0
            ? FilterStatisticTensorOps.SeparationAwareRatio(
                engine.TensorMultiplyScalar(ssb, NumOps.Divide(NumOps.FromDouble(dfw), NumOps.FromDouble(dfb))), ssw, 1e-10)
            : FilterStatisticTensorOps.FilledLike(ssb, NumOps.Zero);
        _fStatistics = fStatistics.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(fStatistics, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private bool FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;

        int[] yLabels = ArrayPool<int>.Shared.Rent(n);
        int[] ySorted = ArrayPool<int>.Shared.Rent(n);
        int[] classIdx = ArrayPool<int>.Shared.Rent(n);
        double[] fStats = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        int[]? classCounts = null;
        double[]? classSums = null;
        double[]? classMeans = null;

        try
        {
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    yLabels[i] = lbl;
                    ySorted[i] = lbl;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    yLabels[i] = lbl;
                    ySorted[i] = lbl;
                }
            }

            Array.Sort(ySorted, 0, n);
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || ySorted[i] != ySorted[i - 1])
                    ySorted[k++] = ySorted[i];
            }

            if (k < 2)
                return false;

            int dfb = k - 1;
            int dfw = n - k;

            if (dfw <= 0)
            {
                Array.Clear(fStats, 0, p);
            }
            else
            {
                classCounts = ArrayPool<int>.Shared.Rent(k);
                classSums = ArrayPool<double>.Shared.Rent(k);
                classMeans = ArrayPool<double>.Shared.Rent(k);
                Array.Clear(classCounts, 0, k);
                for (int i = 0; i < n; i++)
                {
                    int c = Array.BinarySearch(ySorted, 0, k, yLabels[i]);
                    classIdx[i] = c;
                    classCounts[c]++;
                }

                double dfRatio = (double)dfw / dfb;
                ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
                for (int j = 0; j < p; j++)
                {
                    double totalSum = 0.0;
                    Array.Clear(classSums, 0, k);
                    if (isDouble)
                    {
                        ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref xRef, i * p + j);
                            totalSum += v;
                            classSums[classIdx[i]] += v;
                        }
                    }
                    else
                    {
                        ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref xRef, i * p + j);
                            totalSum += v;
                            classSums[classIdx[i]] += v;
                        }
                    }

                    double overallMean = totalSum * invN;
                    double ssb = 0.0;
                    for (int c = 0; c < k; c++)
                    {
                        int cnt = classCounts[c];
                        double cm = cnt > 0 ? classSums[c] / cnt : 0.0;
                        classMeans[c] = cm;
                        double diff = cm - overallMean;
                        ssb += cnt * diff * diff;
                    }

                    double ssw = 0.0;
                    if (isDouble)
                    {
                        ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            double d = Unsafe.Add(ref xRef, i * p + j) - classMeans[classIdx[i]];
                            ssw += d * d;
                        }
                    }
                    else
                    {
                        ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                        for (int i = 0; i < n; i++)
                        {
                            double d = Unsafe.Add(ref xRef, i * p + j) - classMeans[classIdx[i]];
                            ssw += d * d;
                        }
                    }

                    double num = ssb * dfRatio;
                    if (ssw > 1e-10)
                        fStats[j] = num / ssw;
                    else if (num > 1e-10)
                        fStats[j] = double.PositiveInfinity;
                    else
                        fStats[j] = 0.0;
                }
            }

            var fVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = fStats[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)fStats[j];
            }
            _fStatistics = fVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++)
                order[j] = j;
            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                double v1 = isDouble ? fStats[i1] : (float)fStats[i1];
                double v2 = isDouble ? fStats[i2] : (float)fStats[i2];
                bool n1 = double.IsNaN(v1);
                bool n2 = double.IsNaN(v2);
                if (n1 != n2) return n1 ? 1 : -1;
                if (!n1)
                {
                    int cmp = v2.CompareTo(v1);
                    if (cmp != 0) return cmp;
                }
                return i1.CompareTo(i2);
            }));

            var selected = new int[topK];
            Array.Copy(order, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
            return true;
        }
        finally
        {
            if (classMeans is not null) ArrayPool<double>.Shared.Return(classMeans);
            if (classSums is not null) ArrayPool<double>.Shared.Return(classSums);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(fStats);
            ArrayPool<int>.Shared.Return(classIdx);
            ArrayPool<int>.Shared.Return(ySorted);
            ArrayPool<int>.Shared.Return(yLabels);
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
            throw new InvalidOperationException("ANOVASelector has not been fitted.");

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
                        $"Selected column index {_selectedIndices[c]} is out of range for matrix with {cols} columns.");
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
        throw new NotSupportedException("ANOVASelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ANOVASelector has not been fitted.");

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
