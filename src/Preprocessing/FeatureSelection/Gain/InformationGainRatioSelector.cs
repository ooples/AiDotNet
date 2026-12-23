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

namespace AiDotNet.Preprocessing.FeatureSelection.Gain;

/// <summary>
/// Information Gain Ratio based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on information gain ratio, which normalizes
/// information gain by the feature's intrinsic information to avoid
/// bias toward features with many distinct values.
/// </para>
/// <para><b>For Beginners:</b> Information gain measures how much knowing a
/// feature reduces uncertainty about the target. But features with many values
/// (like IDs) can have artificially high gain. Gain ratio fixes this by dividing
/// by the feature's own entropy, giving a fair comparison across features.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class InformationGainRatioSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _gainRatios;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? GainRatios => _gainRatios;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public InformationGainRatioSelector(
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
            "InformationGainRatioSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        // the target is binned on the same grid as the features; the ratio is the same in bits or nats, and the
        // intrinsic-information floor of 1e-10 bits is 1e-10 ln 2 nats
        var targetCodes = FeatureScoringTensorOps.RangeBins(
            Engine.Reshape(FilterStatisticTensorOps.AsTensor(target), new[] { n, 1 }), _nBins);
        var info = new DiscreteInformation<T>(
            FeatureScoringTensorOps.RangeBins(FilterStatisticTensorOps.AsTensor(data), _nBins), _nBins,
            Engine.Reshape(FeatureScoringTensorOps.OneHot<T>(targetCodes, _nBins), new[] { n, _nBins }));
        var ratios = FilterStatisticTensorOps.GuardedDivide(
            info.Relevance(), info.FeatureEntropy(), 1e-10 * Math.Log(2), NumOps.Zero);
        _gainRatios = ratios.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(ratios, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        if (n <= 0 || p <= 0)
        {
            return false;
        }

        int bins = _nBins;
        int binsSq = bins * bins;
        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] targetBins = ArrayPool<int>.Shared.Rent(n);
        int[] targetCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] featCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] jointCounts = ArrayPool<int>.Shared.Rent(binsSq);

        try
        {
            Array.Clear(targetCounts, 0, bins);

            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double tMin = Unsafe.Add(ref tRef, 0);
                double tMax = tMin;
                for (int i = 1; i < n; i++)
                {
                    double tv = Unsafe.Add(ref tRef, i);
                    if (tv < tMin) tMin = tv;
                    if (tv > tMax) tMax = tv;
                }

                double tRange = tMax - tMin;
                if (double.IsInfinity(tRange))
                    return false;
                if (tRange <= 1e-10)
                {
                    Array.Clear(targetBins, 0, n);
                    targetCounts[0] = n;
                }
                else
                {
                    double tScale = bins - 1;
                    for (int i = 0; i < n; i++)
                    {
                        double tv = Unsafe.Add(ref tRef, i);
                        int tb = (int)Math.Truncate(((tv - tMin) / tRange) * tScale);
                        if (tb < 0) tb = 0;
                        else if (tb >= bins) tb = bins - 1;
                        targetBins[i] = tb;
                        targetCounts[tb]++;
                    }
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                float tMin = Unsafe.Add(ref tRef, 0);
                float tMax = tMin;
                for (int i = 1; i < n; i++)
                {
                    float tv = Unsafe.Add(ref tRef, i);
                    if (tv < tMin) tMin = tv;
                    if (tv > tMax) tMax = tv;
                }

                float tRange = tMax - tMin;
                if (float.IsInfinity(tRange))
                    return false;
                if (tRange <= 1e-10f)
                {
                    Array.Clear(targetBins, 0, n);
                    targetCounts[0] = n;
                }
                else
                {
                    float tScale = bins - 1;
                    for (int i = 0; i < n; i++)
                    {
                        float tv = Unsafe.Add(ref tRef, i);
                        int tb = (int)Math.Truncate(((tv - tMin) / tRange) * tScale);
                        if (tb < 0) tb = 0;
                        else if (tb >= bins) tb = bins - 1;
                        targetBins[i] = tb;
                        targetCounts[tb]++;
                    }
                }
            }

            double invN = 1.0 / n;
            double entropyFloor = 1e-10 * Math.Log(2.0);

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));
                double scale = bins - 1;

                for (int j = 0; j < p; j++)
                {
                    double fMin = Unsafe.Add(ref dRef, j);
                    double fMax = fMin;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        if (v < fMin) fMin = v;
                        if (v > fMax) fMax = v;
                    }

                    double fRange = fMax - fMin;
                    if (double.IsInfinity(fRange))
                        return false;
                    if (fRange <= 1e-10)
                    {
                        Unsafe.Add(ref sRef, j) = 0.0;
                        continue;
                    }

                    Array.Clear(featCounts, 0, bins);
                    Array.Clear(jointCounts, 0, binsSq);

                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        int fb = (int)Math.Truncate(((v - fMin) / fRange) * scale);
                        if (fb < 0) fb = 0;
                        else if (fb >= bins) fb = bins - 1;
                        featCounts[fb]++;
                        jointCounts[fb * bins + targetBins[i]]++;
                    }

                    double featEntropy = 0.0;
                    for (int fb = 0; fb < bins; fb++)
                    {
                        int fc = featCounts[fb];
                        if (fc > 0)
                        {
                            double px = fc * invN;
                            featEntropy -= px * Math.Log(px);
                        }
                    }

                    if (featEntropy <= entropyFloor)
                    {
                        Unsafe.Add(ref sRef, j) = 0.0;
                        continue;
                    }

                    double mi = 0.0;
                    for (int fb = 0; fb < bins; fb++)
                    {
                        int fc = featCounts[fb];
                        if (fc == 0) continue;
                        double px = fc * invN;
                        int rowOffset = fb * bins;
                        for (int tb = 0; tb < bins; tb++)
                        {
                            int jc = jointCounts[rowOffset + tb];
                            if (jc > 0)
                            {
                                double pxy = jc * invN;
                                double py = targetCounts[tb] * invN;
                                mi += pxy * Math.Log(pxy / (px * py));
                            }
                        }
                    }

                    Unsafe.Add(ref sRef, j) = mi / featEntropy;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));
                float scale = bins - 1;

                for (int j = 0; j < p; j++)
                {
                    float fMin = Unsafe.Add(ref dRef, j);
                    float fMax = fMin;
                    for (int i = 1; i < n; i++)
                    {
                        float v = Unsafe.Add(ref dRef, i * p + j);
                        if (v < fMin) fMin = v;
                        if (v > fMax) fMax = v;
                    }

                    float fRange = fMax - fMin;
                    if (float.IsInfinity(fRange))
                        return false;
                    if (fRange <= 1e-10f)
                    {
                        Unsafe.Add(ref sRef, j) = 0f;
                        continue;
                    }

                    Array.Clear(featCounts, 0, bins);
                    Array.Clear(jointCounts, 0, binsSq);

                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref dRef, i * p + j);
                        int fb = (int)Math.Truncate(((v - fMin) / fRange) * scale);
                        if (fb < 0) fb = 0;
                        else if (fb >= bins) fb = bins - 1;
                        featCounts[fb]++;
                        jointCounts[fb * bins + targetBins[i]]++;
                    }

                    double featEntropy = 0.0;
                    for (int fb = 0; fb < bins; fb++)
                    {
                        int fc = featCounts[fb];
                        if (fc > 0)
                        {
                            double px = fc * invN;
                            featEntropy -= px * Math.Log(px);
                        }
                    }

                    if (featEntropy <= entropyFloor)
                    {
                        Unsafe.Add(ref sRef, j) = 0f;
                        continue;
                    }

                    double mi = 0.0;
                    for (int fb = 0; fb < bins; fb++)
                    {
                        int fc = featCounts[fb];
                        if (fc == 0) continue;
                        double px = fc * invN;
                        int rowOffset = fb * bins;
                        for (int tb = 0; tb < bins; tb++)
                        {
                            int jc = jointCounts[rowOffset + tb];
                            if (jc > 0)
                            {
                                double pxy = jc * invN;
                                double py = targetCounts[tb] * invN;
                                mi += pxy * Math.Log(pxy / (px * py));
                            }
                        }
                    }

                    Unsafe.Add(ref sRef, j) = (float)(mi / featEntropy);
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(targetBins);
            ArrayPool<int>.Shared.Return(targetCounts);
            ArrayPool<int>.Shared.Return(featCounts);
            ArrayPool<int>.Shared.Return(jointCounts);
        }

        _gainRatios = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static int[] SelectTopKDirect(Vector<T> scores, int k)
    {
        int p = scores.Length;
        if (k <= 0 || p == 0)
        {
            return Array.Empty<int>();
        }

        var idx = ArrayPool<int>.Shared.Rent(p);
        var vals = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var span = scores.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }

            Array.Sort(idx, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vals[b].CompareTo(vals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var result = new int[k];
            Array.Copy(idx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(vals);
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
            throw new InvalidOperationException("InformationGainRatioSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)srcCols)
                    throw new ArgumentOutOfRangeException(nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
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
        throw new NotSupportedException("InformationGainRatioSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("InformationGainRatioSelector has not been fitted.");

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
