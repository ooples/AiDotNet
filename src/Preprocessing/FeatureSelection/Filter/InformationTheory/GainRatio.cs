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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory;

/// <summary>
/// Gain Ratio for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Gain Ratio normalizes Information Gain by the intrinsic value (entropy) of the feature
/// itself. This prevents bias toward features with many values and provides a more balanced
/// measure of feature relevance.
/// </para>
/// <para><b>For Beginners:</b> Information Gain can be unfairly high for features with many
/// unique values (like IDs). Gain Ratio fixes this by dividing by how spread out the
/// feature itself is. A feature with 100 values needs more "justification" to score high
/// than one with just 2 values.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GainRatio<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _gainRatios;
    private Vector<T>? _informationGains;
    private Vector<T>? _intrinsicValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? GainRatios => _gainRatios;
    public Vector<T>? InformationGains => _informationGains;
    public Vector<T>? IntrinsicValues => _intrinsicValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GainRatio(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        int[]? columnIndices = null)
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
            "GainRatio requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var info = DiscreteInformation<T>.ForTarget(
            FeatureScoringTensorOps.EqualWidthBins(FilterStatisticTensorOps.AsTensor(data), _nBins), _nBins, target);
        var gains = info.Relevance();
        var intrinsic = info.FeatureEntropy();
        var ratios = FilterStatisticTensorOps.GuardedDivide(gains, intrinsic, 1e-10, NumOps.Zero);
        _informationGains = gains.ToVector();
        _intrinsicValues = intrinsic.ToVector();
        _gainRatios = ratios.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(ratios, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int bins = _nBins;
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;

        int[] yLabels = ArrayPool<int>.Shared.Rent(n);
        int[] ySorted = ArrayPool<int>.Shared.Rent(n);
        int[] yClass = ArrayPool<int>.Shared.Rent(n);
        int[] binCounts = ArrayPool<int>.Shared.Rent(bins);
        double[] gains = ArrayPool<double>.Shared.Rent(p);
        double[] intrinsic = ArrayPool<double>.Shared.Rent(p);
        double[] ratios = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        int[]? classCounts = null;
        int[]? jointCounts = null;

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

            classCounts = ArrayPool<int>.Shared.Rent(k);
            Array.Clear(classCounts, 0, k);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(ySorted, 0, k, yLabels[i]);
                yClass[i] = c;
                classCounts[c]++;
            }

            double hY = 0.0;
            for (int c = 0; c < k; c++)
            {
                int cnt = classCounts[c];
                if (cnt > 0)
                {
                    double prob = cnt * invN;
                    hY -= prob * Math.Log(prob);
                }
            }

            int jkSize = bins * k;
            jointCounts = ArrayPool<int>.Shared.Rent(jkSize);
            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());

            for (int j = 0; j < p; j++)
            {
                Array.Clear(binCounts, 0, bins);
                Array.Clear(jointCounts, 0, jkSize);

                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    double minVal = double.PositiveInfinity;
                    double maxVal = double.NegativeInfinity;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    double scale = 1.0;
                    double range = maxVal - minVal;
                    if (double.IsInfinity(range))
                    {
                        scale = 0.5;
                        minVal *= 0.5;
                        maxVal *= 0.5;
                        range = maxVal - minVal;
                    }
                    double width = range / bins;
                    if (width < 1e-10) width = 1.0;
                    for (int i = 0; i < n; i++)
                    {
                        double pos = Math.Truncate((Unsafe.Add(ref xRef, i * p + j) * scale - minVal) / width);
                        int b = !(pos >= 0.0) ? 0 : (pos >= bins - 1 ? bins - 1 : (int)pos);
                        binCounts[b]++;
                        jointCounts[b * k + yClass[i]]++;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    float minVal = float.PositiveInfinity;
                    float maxVal = float.NegativeInfinity;
                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref xRef, i * p + j);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }
                    float scale = 1.0f;
                    float range = maxVal - minVal;
                    if (float.IsInfinity(range))
                    {
                        scale = 0.5f;
                        minVal *= 0.5f;
                        maxVal *= 0.5f;
                        range = maxVal - minVal;
                    }
                    float width = range / bins;
                    if (width < 1e-10f) width = 1.0f;
                    for (int i = 0; i < n; i++)
                    {
                        double pos = Math.Truncate((Unsafe.Add(ref xRef, i * p + j) * scale - minVal) / width);
                        int b = !(pos >= 0.0) ? 0 : (pos >= bins - 1 ? bins - 1 : (int)pos);
                        binCounts[b]++;
                        jointCounts[b * k + yClass[i]]++;
                    }
                }

                double hx = 0.0;
                for (int b = 0; b < bins; b++)
                {
                    int cnt = binCounts[b];
                    if (cnt > 0)
                    {
                        double prob = cnt * invN;
                        hx -= prob * Math.Log(prob);
                    }
                }

                double hxy = 0.0;
                for (int idx = 0; idx < jkSize; idx++)
                {
                    int cnt = jointCounts[idx];
                    if (cnt > 0)
                    {
                        double prob = cnt * invN;
                        hxy -= prob * Math.Log(prob);
                    }
                }

                double ig = hx + hY - hxy;
                gains[j] = ig;
                intrinsic[j] = hx;
                ratios[j] = hx > 1e-10 ? (ig / hx) : 0.0;
            }

            var igVec = new Vector<T>(p);
            var ivVec = new Vector<T>(p);
            var grVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double igDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(igVec.AsWritableSpan()));
                ref double ivDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ivVec.AsWritableSpan()));
                ref double grDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(grVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref igDst, j) = gains[j];
                    Unsafe.Add(ref ivDst, j) = intrinsic[j];
                    Unsafe.Add(ref grDst, j) = ratios[j];
                }
            }
            else
            {
                ref float igDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(igVec.AsWritableSpan()));
                ref float ivDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ivVec.AsWritableSpan()));
                ref float grDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(grVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref igDst, j) = (float)gains[j];
                    Unsafe.Add(ref ivDst, j) = (float)intrinsic[j];
                    Unsafe.Add(ref grDst, j) = (float)ratios[j];
                }
            }

            _informationGains = igVec;
            _intrinsicValues = ivVec;
            _gainRatios = grVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++)
                order[j] = j;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                double va = isDouble ? ratios[a] : (float)ratios[a];
                double vb = isDouble ? ratios[b] : (float)ratios[b];
                bool aNan = double.IsNaN(va);
                bool bNan = double.IsNaN(vb);
                if (aNan != bNan) return aNan ? 1 : -1;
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
            if (jointCounts is not null) ArrayPool<int>.Shared.Return(jointCounts);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(ratios);
            ArrayPool<double>.Shared.Return(intrinsic);
            ArrayPool<double>.Shared.Return(gains);
            ArrayPool<int>.Shared.Return(binCounts);
            ArrayPool<int>.Shared.Return(yClass);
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
            throw new InvalidOperationException("GainRatio has not been fitted.");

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
                    throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[c]} is out of range [0, {cols}).");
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
        throw new NotSupportedException("GainRatio does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GainRatio has not been fitted.");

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
