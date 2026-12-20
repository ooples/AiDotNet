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
/// Interaction Capping (ICAP) feature selection.
/// </summary>
/// <remarks>
/// <para>
/// ICAP extends mRMR by adding interaction information. It considers not just pairwise
/// redundancy but also synergistic effects where combining features provides more
/// information than the sum of individual contributions.
/// </para>
/// <para><b>For Beginners:</b> ICAP looks for features that work well together.
/// Sometimes two features alone aren't very informative, but combined they reveal
/// patterns. ICAP tries to find these synergistic combinations while still avoiding
/// redundancy. It's like finding teammates who complement each other's abilities.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ICAP<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _icapScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? ICAPScores => _icapScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ICAP(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ICAP requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 && _nBins > 0 &&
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

        var info = DiscreteInformation<T>.ForTarget(
            FeatureScoringTensorOps.ScaledBins(FilterStatisticTensorOps.AsTensor(data), _nBins), _nBins, target);
        var relevance = info.Relevance();
        var penalty = FilterStatisticTensorOps.FilledLike(relevance, NumOps.Zero);
        var (selected, scores) = DiscreteInformation<T>.Greedy(p, _nFeaturesToSelect, chosen =>
        {
            if (chosen.Count == 0)
                return relevance;
            int last = chosen[chosen.Count - 1];
            penalty = Engine.TensorAdd(penalty, Engine.TensorReLU(Engine.TensorSubtract(
                info.FeatureMutualInformation(last), info.ConditionalFeatureMutualInformation(last))));
            return Engine.TensorSubtract(relevance, penalty);
        });

        _icapScores = scores;
        _selectedIndices = selected;
        IsFitted = true;
    }

    private bool FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        const int MaxDenseTableCells = 4 * 1024 * 1024;
        int bins = _nBins;
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;
        int targetCount = Math.Min(_nFeaturesToSelect, p);

        int[] yLabels = ArrayPool<int>.Shared.Rent(n);
        int[] ySorted = ArrayPool<int>.Shared.Rent(n);
        int[] yClass = ArrayPool<int>.Shared.Rent(n);
        int[] codes = ArrayPool<int>.Shared.Rent(p * n);
        double[] hFeat = ArrayPool<double>.Shared.Rent(p);
        double[] hFeatY = ArrayPool<double>.Shared.Rent(p);
        double[] relevance = ArrayPool<double>.Shared.Rent(p);
        double[] penalty = ArrayPool<double>.Shared.Rent(p);
        double[] wonScores = ArrayPool<double>.Shared.Rent(p);
        bool[] chosen = ArrayPool<bool>.Shared.Rent(p);
        int[] binCounts = ArrayPool<int>.Shared.Rent(bins);
        int[]? classCounts = null;
        int[]? jointCounts = null;
        int[]? tripleCounts = null;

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

            long jkSizeLong = (long)bins * k;
            if (jkSizeLong > MaxDenseTableCells)
                return false;
            int jkSize = (int)jkSizeLong;
            jointCounts = ArrayPool<int>.Shared.Rent(jkSize);
            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());

            for (int j = 0; j < p; j++)
            {
                Array.Clear(binCounts, 0, bins);
                Array.Clear(jointCounts, 0, jkSize);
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
                hFeatY[j] = hxy;
                relevance[j] = hx + hY - hxy;
            }

            Array.Clear(penalty, 0, p);
            Array.Clear(wonScores, 0, p);
            Array.Clear(chosen, 0, p);
            var selected = new int[targetCount];

            int pairSize = 0;
            int tripleSize = 0;
            int prevBest = -1;

            for (int step = 0; step < targetCount; step++)
            {
                int best = -1;
                double bestScore = double.NegativeInfinity;
                bool bestIsValid = false;

                if (step == 0)
                {
                    for (int j = 0; j < p; j++)
                    {
                        double sc = relevance[j];
                        bool valid = !double.IsNaN(sc);
                        if (best < 0 || (!bestIsValid && valid) || (valid && sc > bestScore))
                        {
                            best = j;
                            bestScore = sc;
                            bestIsValid = valid;
                        }
                    }
                }
                else
                {
                    if (tripleCounts is null)
                    {
                        long pairSizeLong = (long)bins * bins;
                        long tripleSizeLong = pairSizeLong * k;
                        if (tripleSizeLong > MaxDenseTableCells)
                            return false;
                        pairSize = (int)pairSizeLong;
                        tripleSize = (int)tripleSizeLong;
                        tripleCounts = ArrayPool<int>.Shared.Rent(tripleSize);
                    }
                    int lastOff = prevBest * n;
                    double hs = hFeat[prevBest];
                    double hsy = hFeatY[prevBest];
                    for (int j = 0; j < p; j++)
                    {
                        if (chosen[j])
                            continue;

                        int jOff = j * n;
                        Array.Clear(tripleCounts, 0, tripleSize);
                        for (int i = 0; i < n; i++)
                            tripleCounts[(codes[jOff + i] * bins + codes[lastOff + i]) * k + yClass[i]]++;

                        double hPair = 0.0;
                        double hPairY = 0.0;
                        for (int pq = 0; pq < pairSize; pq++)
                        {
                            int pairCnt = 0;
                            int baseIdx = pq * k;
                            for (int c = 0; c < k; c++)
                            {
                                int cnt = tripleCounts[baseIdx + c];
                                if (cnt > 0)
                                {
                                    pairCnt += cnt;
                                    double prob = cnt * invN;
                                    hPairY -= prob * Math.Log(prob);
                                }
                            }
                            if (pairCnt > 0)
                            {
                                double prob = pairCnt * invN;
                                hPair -= prob * Math.Log(prob);
                            }
                        }

                        double miFeat = hFeat[j] + hs - hPair;
                        double cmiFeat = hFeatY[j] + hsy - hPairY - hY;
                        double diff = miFeat - cmiFeat;
                        if (diff > 0.0)
                            penalty[j] += diff;
                        double sc = relevance[j] - penalty[j];

                        bool valid = !double.IsNaN(sc);
                        if (best < 0 || (!bestIsValid && valid) || (valid && sc > bestScore))
                        {
                            best = j;
                            bestScore = sc;
                            bestIsValid = valid;
                        }
                    }
                }

                chosen[best] = true;
                wonScores[best] = bestScore;
                selected[step] = best;
                prevBest = best;
            }

            Array.Sort(selected);

            var icapVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(icapVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = wonScores[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(icapVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)wonScores[j];
            }

            _icapScores = icapVec;
            _selectedIndices = selected;
            return true;
        }
        finally
        {
            if (tripleCounts is not null) ArrayPool<int>.Shared.Return(tripleCounts);
            if (jointCounts is not null) ArrayPool<int>.Shared.Return(jointCounts);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<int>.Shared.Return(binCounts);
            ArrayPool<bool>.Shared.Return(chosen);
            ArrayPool<double>.Shared.Return(wonScores);
            ArrayPool<double>.Shared.Return(penalty);
            ArrayPool<double>.Shared.Return(relevance);
            ArrayPool<double>.Shared.Return(hFeatY);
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
            throw new InvalidOperationException("ICAP has not been fitted.");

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
        throw new NotSupportedException("ICAP does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ICAP has not been fitted.");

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
