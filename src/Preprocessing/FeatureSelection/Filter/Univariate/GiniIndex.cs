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
/// Gini Index for feature selection based on impurity reduction.
/// </summary>
/// <remarks>
/// <para>
/// The Gini Index measures impurity in classification. Features that split
/// data into purer groups (lower Gini) are more informative for prediction.
/// </para>
/// <para><b>For Beginners:</b> Gini measures how mixed a group is. A group
/// with all same-class items has Gini=0 (pure). A 50/50 split has Gini=0.5.
/// Good features create pure groups when you split by them.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GiniIndex<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _giniGains;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? GiniGains => _giniGains;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GiniIndex(int nFeaturesToSelect = 10, int nBins = 10, int[]? columnIndices = null)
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
            "GiniIndex requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        // the target's distinct values are its classes
        var gains = FeatureScoringTensorOps.BestGiniReduction(
            FilterStatisticTensorOps.AsTensor(data), StatisticalTestHelper.ClassOneHot(target, out _), _nBins);
        _giniGains = gains.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(gains, Math.Min(_nFeaturesToSelect, p));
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
            throw new InvalidOperationException("GiniIndex has not been fitted.");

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
        if (n == 0 || p == 0)
        {
            _giniGains = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        int[] yCodes = ArrayPool<int>.Shared.Rent(n);
        var classMap = new Dictionary<double, int>();
        int classCount = 0;

        ReadOnlySpan<double> ySpanD = isDouble ? Unsafe.As<Vector<double>>(target).AsSpan() : default;
        ReadOnlySpan<float> ySpanF = !isDouble ? Unsafe.As<Vector<float>>(target).AsSpan() : default;
        for (int i = 0; i < n; i++)
        {
            double yv = isDouble ? ySpanD[i] : ySpanF[i];
            if (!classMap.TryGetValue(yv, out int cid))
            {
                cid = classCount++;
                classMap[yv] = cid;
            }
            yCodes[i] = cid;
        }

        int[] totalCounts = ArrayPool<int>.Shared.Rent(Math.Max(1, classCount));
        int[] leftCounts = ArrayPool<int>.Shared.Rent(Math.Max(1, classCount));
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(totalCounts, 0, classCount);
            for (int i = 0; i < n; i++)
                totalCounts[yCodes[i]]++;

            double invN = 1.0 / n;
            double parentSumSq = 0.0;
            for (int c = 0; c < classCount; c++)
            {
                double pc = totalCounts[c] * invN;
                parentSumSq += pc * pc;
            }
            double parentGini = 1.0 - parentSumSq;

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            int bins = _nBins;
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                double xMin = isDouble ? Unsafe.Add(ref xRefD, j) : Unsafe.Add(ref xRefF, j);
                double xMax = xMin;
                colBuf[0] = xMin;
                for (int i = 1; i < n; i++)
                {
                    double v = isDouble ? Unsafe.Add(ref xRefD, i * p + j) : Unsafe.Add(ref xRefF, i * p + j);
                    colBuf[i] = v;
                    if (v < xMin) xMin = v;
                    if (v > xMax) xMax = v;
                }

                double range = xMax - xMin;
                if (range < 1e-10) range = 1.0;

                float xMinF = (float)xMin;
                float rangeF = (float)xMax - xMinF;
                if (rangeF < 1e-10f) rangeF = 1.0f;

                double bestGain = 0.0;
                for (int b = 1; b < bins; b++)
                {
                    double threshold = isDouble
                        ? xMin + (range * b) / bins
                        : (double)(xMinF + (rangeF * b) / bins);
                    Array.Clear(leftCounts, 0, classCount);
                    int nLeft = 0;
                    for (int i = 0; i < n; i++)
                    {
                        if (colBuf[i] <= threshold)
                        {
                            leftCounts[yCodes[i]]++;
                            nLeft++;
                        }
                    }

                    int nRight = n - nLeft;
                    if (nLeft == 0 || nRight == 0) continue;

                    double invLeft = 1.0 / nLeft;
                    double invRight = 1.0 / nRight;
                    double sumSqL = 0.0;
                    double sumSqR = 0.0;
                    for (int c = 0; c < classCount; c++)
                    {
                        int lc = leftCounts[c];
                        int rc = totalCounts[c] - lc;
                        double pl = lc * invLeft;
                        double pr = rc * invRight;
                        sumSqL += pl * pl;
                        sumSqR += pr * pr;
                    }

                    double weightedGini = (nLeft * (1.0 - sumSqL) + nRight * (1.0 - sumSqR)) * invN;
                    double gain = parentGini - weightedGini;
                    if (gain > bestGain) bestGain = gain;
                }

                scores[j] = bestGain;
            }

            var scoreVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> dst = Unsafe.As<Vector<double>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = scores[j];
            }
            else
            {
                Span<float> dst = Unsafe.As<Vector<float>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = (float)scores[j];
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = scores[i2].CompareTo(scores[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++)
                selected[k] = order[k];
            Array.Sort(selected);

            _giniGains = scoreVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(yCodes);
            ArrayPool<int>.Shared.Return(totalCounts);
            ArrayPool<int>.Shared.Return(leftCounts);
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scores);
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
        throw new NotSupportedException("GiniIndex does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GiniIndex has not been fitted.");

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
