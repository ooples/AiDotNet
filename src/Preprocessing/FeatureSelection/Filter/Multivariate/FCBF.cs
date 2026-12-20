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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate;

/// <summary>
/// Fast Correlation-Based Filter (FCBF) for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// FCBF uses symmetrical uncertainty to identify relevant features and remove
/// redundant ones. It's efficient for high-dimensional data with the concept
/// of predominant features that are not dominated by any other feature.
/// </para>
/// <para><b>For Beginners:</b> FCBF finds features that are strongly related to
/// the target and removes any feature that's "dominated" by another (meaning
/// the other feature is just as good at predicting the target AND is more
/// correlated with this feature). This efficiently eliminates redundancy.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FCBF<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private const int DiscretizationBins = 10;
    private readonly double _threshold;

    private Vector<T>? _symmetricalUncertainties;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public Vector<T>? SymmetricalUncertainties => _symmetricalUncertainties;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FCBF(
        double threshold = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _threshold = threshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FCBF requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
            FeatureScoringTensorOps.ScaledBins(FilterStatisticTensorOps.AsTensor(data), DiscretizationBins), DiscretizationBins, target);
        var suTarget = info.SymmetricUncertainty();
        _symmetricalUncertainties = suTarget.ToVector();

        // Relevant features (SU > threshold) by decreasing SU, ties by index
        var above = Engine.TensorGreaterThan(suTarget, NumOps.FromDouble(_threshold)).Cast<int>().ToArray();
        var relevant = PreprocessingTensorOps.StableOrder(suTarget, descending: true)
            .Where(j => above[j] == 1)
            .ToList();

        // Remove redundant features: fq is dominated by an earlier fp when SU(fp, fq) >= SU(fq, Y)
        var selectedList = new List<int>();
        var processed = new HashSet<int>();
        foreach (int fp in relevant)
        {
            if (processed.Contains(fp))
                continue;

            selectedList.Add(fp);
            processed.Add(fp);
            var notDominated = Engine.TensorLessThan(info.FeatureSymmetricUncertainty(fp), suTarget).Cast<int>().ToArray();
            foreach (int fq in relevant.Where(f => !processed.Contains(f)).ToList())
            {
                if (notDominated[fq] == 0)
                    processed.Add(fq);
            }
        }

        _selectedIndices = selectedList.OrderBy(x => x).ToArray();

        if (_selectedIndices.Length == 0)
        {
            // Fall back to top by SU
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(suTarget, Math.Min(10, p));
        }
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        const int bins = DiscretizationBins;
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;

        int[] yLabels = ArrayPool<int>.Shared.Rent(n);
        int[] ySorted = ArrayPool<int>.Shared.Rent(n);
        int[] yClass = ArrayPool<int>.Shared.Rent(n);
        int[] codes = ArrayPool<int>.Shared.Rent(p * n);
        double[] hFeat = ArrayPool<double>.Shared.Rent(p);
        double[] suTarget = ArrayPool<double>.Shared.Rent(p);
        int[] pairCounts = ArrayPool<int>.Shared.Rent(bins * bins);
        bool[] processed = ArrayPool<bool>.Shared.Rent(p);
        int[] relevantBuf = ArrayPool<int>.Shared.Rent(p);
        int[] selectedBuf = ArrayPool<int>.Shared.Rent(p);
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

            jointCounts = ArrayPool<int>.Shared.Rent(bins * k);
            int[] binCounts = ArrayPool<int>.Shared.Rent(bins);
            try
            {
                ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
                for (int j = 0; j < p; j++)
                {
                    Array.Clear(binCounts, 0, bins);
                    Array.Clear(jointCounts, 0, bins * k);
                    int colOff = j * n;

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
                        bool hasRange = range > 1e-10;
                        for (int i = 0; i < n; i++)
                        {
                            int b = 0;
                            if (hasRange)
                            {
                                double pos = (Unsafe.Add(ref xRef, i * p + j) * scale - minVal) / range * bins;
                                double trunc = Math.Truncate(pos);
                                b = !(trunc >= 0.0) ? 0 : (trunc >= bins - 1 ? bins - 1 : (int)trunc);
                            }
                            codes[colOff + i] = b;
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
                        bool hasRange = range > 1e-10f;
                        float binsF = bins;
                        for (int i = 0; i < n; i++)
                        {
                            int b = 0;
                            if (hasRange)
                            {
                                float pos = (Unsafe.Add(ref xRef, i * p + j) * scale - minVal) / range * binsF;
                                double trunc = Math.Truncate(pos);
                                b = !(trunc >= 0.0) ? 0 : (trunc >= bins - 1 ? bins - 1 : (int)trunc);
                            }
                            codes[colOff + i] = b;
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
                    int jkSize = bins * k;
                    for (int idx = 0; idx < jkSize; idx++)
                    {
                        int cnt = jointCounts[idx];
                        if (cnt > 0)
                        {
                            double prob = cnt * invN;
                            hxy -= prob * Math.Log(prob);
                        }
                    }

                    hFeat[j] = hx;
                    double rel = hx + hY - hxy;
                    double denom = hx + hY;
                    suTarget[j] = denom > 1e-10 ? (2.0 * rel / denom) : 0.0;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(binCounts);
            }

            var suVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(suVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = suTarget[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(suVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)suTarget[j];
            }
            _symmetricalUncertainties = suVec;

            int relCount = 0;
            for (int j = 0; j < p; j++)
            {
                double val = isDouble ? suTarget[j] : (float)suTarget[j];
                double thresh = isDouble ? _threshold : (float)_threshold;
                if (val > thresh)
                    relevantBuf[relCount++] = j;
            }

            // Stable descending sort of relevant features by SU(j, Y), ties by lower index
            Array.Sort(relevantBuf, 0, relCount, Comparer<int>.Create((a, b) =>
            {
                double va = isDouble ? suTarget[a] : (float)suTarget[a];
                double vb = isDouble ? suTarget[b] : (float)suTarget[b];
                bool aNan = double.IsNaN(va);
                bool bNan = double.IsNaN(vb);
                if (aNan != bNan) return aNan ? 1 : -1;
                int cmp = vb.CompareTo(va);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            Array.Clear(processed, 0, p);
            int selCount = 0;
            const int pairSize = bins * bins;
            for (int rIdx = 0; rIdx < relCount; rIdx++)
            {
                int fp = relevantBuf[rIdx];
                if (processed[fp])
                    continue;

                selectedBuf[selCount++] = fp;
                processed[fp] = true;
                int fpOff = fp * n;
                double hFp = hFeat[fp];

                for (int qIdx = rIdx + 1; qIdx < relCount; qIdx++)
                {
                    int fq = relevantBuf[qIdx];
                    if (processed[fq])
                        continue;

                    int fqOff = fq * n;
                    Array.Clear(pairCounts, 0, pairSize);
                    for (int i = 0; i < n; i++)
                        pairCounts[codes[fqOff + i] * bins + codes[fpOff + i]]++;

                    double hPair = 0.0;
                    for (int idx = 0; idx < pairSize; idx++)
                    {
                        int cnt = pairCounts[idx];
                        if (cnt > 0)
                        {
                            double prob = cnt * invN;
                            hPair -= prob * Math.Log(prob);
                        }
                    }

                    double denom = hFeat[fq] + hFp;
                    double suPair = denom > 1e-10 ? (2.0 * (hFeat[fq] + hFp - hPair) / denom) : 0.0;
                    if (!(suPair < suTarget[fq]))
                        processed[fq] = true;
                }
            }

            if (selCount > 0)
            {
                var selected = new int[selCount];
                Array.Copy(selectedBuf, 0, selected, 0, selCount);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            else
            {
                int topK = Math.Min(10, p);
                for (int j = 0; j < p; j++)
                    relevantBuf[j] = j;
                Array.Sort(relevantBuf, 0, p, Comparer<int>.Create((a, b) =>
                {
                    double va = isDouble ? suTarget[a] : (float)suTarget[a];
                    double vb = isDouble ? suTarget[b] : (float)suTarget[b];
                    bool aNan = double.IsNaN(va);
                    bool bNan = double.IsNaN(vb);
                    if (aNan != bNan) return aNan ? 1 : -1;
                    int cmp = vb.CompareTo(va);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                var selected = new int[topK];
                Array.Copy(relevantBuf, 0, selected, 0, topK);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
        }
        finally
        {
            if (jointCounts is not null) ArrayPool<int>.Shared.Return(jointCounts);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(selectedBuf);
            ArrayPool<int>.Shared.Return(relevantBuf);
            ArrayPool<bool>.Shared.Return(processed);
            ArrayPool<int>.Shared.Return(pairCounts);
            ArrayPool<double>.Shared.Return(suTarget);
            ArrayPool<double>.Shared.Return(hFeat);
            ArrayPool<int>.Shared.Return(codes);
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
            throw new InvalidOperationException("FCBF has not been fitted.");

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
        throw new NotSupportedException("FCBF does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FCBF has not been fitted.");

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
