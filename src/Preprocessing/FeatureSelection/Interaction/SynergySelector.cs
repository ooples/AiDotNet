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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Interaction;

/// <summary>
/// Synergy based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their synergistic information with other features,
/// measuring how features provide complementary information about the target.
/// </para>
/// <para><b>For Beginners:</b> Synergy occurs when two features together provide
/// more information than the sum of their individual information. This selector
/// finds features that work synergistically with others.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SynergySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _synergyScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? SynergyScores => _synergyScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SynergySelector(
        int nFeaturesToSelect = 10,
        int nBins = 5,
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
            "SynergySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        if (n == 0)
            throw new InvalidOperationException("Sequence contains no elements");

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;

        // Discretize all features and target
        var discretizedX = FeatureSelectionInformationOps.EqualWidthBinsExactRange(Tensor<T>.FromMatrix(data), _nBins);
        var discretizedY = FeatureSelectionInformationOps.EqualWidthBinsExactRange(
            engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }), _nBins);

        // Compute individual mutual information I(X_j;Y) in bits
        var individualMI = engine.TensorMax(FeatureSelectionInformationOps.ToBits(FeatureSelectionInformationOps.MutualInformation(
            FeatureSelectionInformationOps.JointCounts<T>(discretizedX, _nBins, discretizedY, _nBins), n)), NumOps.Zero);

        // For each feature, compute maximum synergy with one of the first (at most 20) features
        int partners = Math.Min(p, 20); // Limit comparisons for efficiency
        var scores = individualMI;
        if (partners > 0)
        {
            var partnerBins = engine.TensorSlice(discretizedX, new[] { 0, 0 }, new[] { n, partners });
            var partnerMI = engine.Reshape(engine.TensorSlice(individualMI, new[] { 0 }, new[] { partners }), new[] { 1, partners });
            var synergyRows = new Tensor<T>[p];
            for (int j1 = 0; j1 < p; j1++)
            {
                // Joint MI I(X_j1, X_j2; Y), joint bin = bin_j1 * nBins + bin_j2
                var pairs = FeatureSelectionInformationOps.Combine(
                    engine.TensorSlice(discretizedX, new[] { 0, j1 }, new[] { n, 1 }), partnerBins, _nBins);
                var jointMI = engine.TensorMax(FeatureSelectionInformationOps.ToBits(FeatureSelectionInformationOps.MutualInformation(
                    FeatureSelectionInformationOps.JointCounts<T>(pairs, _nBins * _nBins, discretizedY, _nBins), n)), NumOps.Zero);

                // Synergy = I(X_j1, X_j2; Y) - max(I(X_j1;Y), I(X_j2;Y))
                var own = engine.TensorBroadcastTo(
                    engine.Reshape(engine.TensorSlice(individualMI, new[] { j1 }, new[] { 1 }), new[] { 1, 1 }), new[] { 1, partners });
                synergyRows[j1] = engine.TensorSubtract(engine.Reshape(jointMI, new[] { 1, partners }), engine.TensorMax(partnerMI, own));
            }

            // max(0, best synergy) over the partners other than the feature itself
            var synergy = engine.TensorMax(engine.TensorConcatenate(synergyRows, 0), NumOps.Zero);
            var notSelf = PreprocessingTensorOps.OneMinus(engine.TensorSlice(engine.TensorEye<T>(p), new[] { 0, 0 }, new[] { p, partners }));
            var maxSynergy = engine.ReduceMax(engine.TensorMultiply(synergy, notSelf), new[] { 1 }, false);
            scores = engine.TensorAdd(maxSynergy, individualMI); // Combine synergy with individual MI
        }

        _synergyScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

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

        int bins = _nBins;
        if (p <= 0 || bins <= 0 || (long)bins * bins * bins > 65536)
        {
            return false;
        }

        int binsSq = bins * bins;
        int binsCube = binsSq * bins;
        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] yBins = ArrayPool<int>.Shared.Rent(n);
        int[] yCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] xBins = ArrayPool<int>.Shared.Rent(p * n);
        int[] xCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] joint2 = ArrayPool<int>.Shared.Rent(binsSq);
        int[] pairCounts = ArrayPool<int>.Shared.Rent(binsSq);
        int[] joint3 = ArrayPool<int>.Shared.Rent(binsCube);
        double[] indivMi = ArrayPool<double>.Shared.Rent(p);
        double[] maxSyn = ArrayPool<double>.Shared.Rent(p);
        double invN = 1.0 / n;
        double invLn2 = 1.0 / Math.Log(2.0);

        try
        {
            Array.Clear(yCounts, 0, bins);
            Array.Clear(maxSyn, 0, p);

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
                if (tRange <= 1e-10)
                {
                    Array.Clear(yBins, 0, n);
                    yCounts[0] = n;
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        int b = (int)Math.Floor(((Unsafe.Add(ref tRef, i) - tMin) / tRange) * bins);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = bins - 1;
                        yBins[i] = b;
                        yCounts[b]++;
                    }
                }

                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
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
                    int xBase = j * n;
                    if (fRange <= 1e-10)
                    {
                        Array.Clear(xBins, xBase, n);
                        indivMi[j] = 0.0;
                    }
                    else
                    {
                        Array.Clear(xCounts, 0, bins);
                        Array.Clear(joint2, 0, binsSq);
                        for (int i = 0; i < n; i++)
                        {
                            int fb = (int)Math.Floor(((Unsafe.Add(ref dRef, i * p + j) - fMin) / fRange) * bins);
                            if (fb < 0) fb = 0;
                            else if (fb >= bins) fb = bins - 1;
                            xBins[xBase + i] = fb;
                            xCounts[fb]++;
                            joint2[fb * bins + yBins[i]]++;
                        }

                        indivMi[j] = ComputeMiBitsClamped(joint2, xCounts, bins, yCounts, bins, invN, invLn2);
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
                if (tRange <= 1e-10f)
                {
                    Array.Clear(yBins, 0, n);
                    yCounts[0] = n;
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        int b = (int)Math.Floor(((Unsafe.Add(ref tRef, i) - tMin) / tRange) * bins);
                        if (b < 0) b = 0;
                        else if (b >= bins) b = bins - 1;
                        yBins[i] = b;
                        yCounts[b]++;
                    }
                }

                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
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
                    int xBase = j * n;
                    if (fRange <= 1e-10f)
                    {
                        Array.Clear(xBins, xBase, n);
                        indivMi[j] = 0.0;
                    }
                    else
                    {
                        Array.Clear(xCounts, 0, bins);
                        Array.Clear(joint2, 0, binsSq);
                        for (int i = 0; i < n; i++)
                        {
                            int fb = (int)Math.Floor(((Unsafe.Add(ref dRef, i * p + j) - fMin) / fRange) * bins);
                            if (fb < 0) fb = 0;
                            else if (fb >= bins) fb = bins - 1;
                            xBins[xBase + i] = fb;
                            xCounts[fb]++;
                            joint2[fb * bins + yBins[i]]++;
                        }

                        indivMi[j] = ComputeMiBitsClamped(joint2, xCounts, bins, yCounts, bins, invN, invLn2);
                    }
                }
            }

            int partners = Math.Min(p, 20);
            for (int j1 = 0; j1 < p; j1++)
            {
                int base1 = j1 * n;
                double mi1 = indivMi[j1];
                int start2 = j1 < partners ? j1 + 1 : 0;
                for (int j2 = start2; j2 < partners; j2++)
                {
                    int base2 = j2 * n;
                    Array.Clear(pairCounts, 0, binsSq);
                    Array.Clear(joint3, 0, binsCube);

                    for (int i = 0; i < n; i++)
                    {
                        int pairBin = xBins[base1 + i] * bins + xBins[base2 + i];
                        pairCounts[pairBin]++;
                        joint3[pairBin * bins + yBins[i]]++;
                    }

                    double jointMi = ComputeMiBitsClamped(joint3, pairCounts, binsSq, yCounts, bins, invN, invLn2);
                    double maxIndiv = mi1 > indivMi[j2] ? mi1 : indivMi[j2];
                    double syn = jointMi - maxIndiv;
                    if (syn > maxSyn[j1]) maxSyn[j1] = syn;
                    if (j1 < partners && syn > maxSyn[j2]) maxSyn[j2] = syn;
                }
            }

            if (isDouble)
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref sRef, j) = maxSyn[j] + indivMi[j];
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref sRef, j) = (float)(maxSyn[j] + indivMi[j]);
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(yBins);
            ArrayPool<int>.Shared.Return(yCounts);
            ArrayPool<int>.Shared.Return(xBins);
            ArrayPool<int>.Shared.Return(xCounts);
            ArrayPool<int>.Shared.Return(joint2);
            ArrayPool<int>.Shared.Return(pairCounts);
            ArrayPool<int>.Shared.Return(joint3);
            ArrayPool<double>.Shared.Return(indivMi);
            ArrayPool<double>.Shared.Return(maxSyn);
        }

        _synergyScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static double ComputeMiBitsClamped(
        int[] joint,
        int[] aCounts,
        int aCard,
        int[] bCounts,
        int bCard,
        double invN,
        double invLn2)
    {
        double sum = 0.0;
        for (int a = 0; a < aCard; a++)
        {
            int ca = aCounts[a];
            if (ca == 0) continue;
            double pa = ca * invN;
            int rowOffset = a * bCard;
            for (int b = 0; b < bCard; b++)
            {
                int cab = joint[rowOffset + b];
                if (cab > 0)
                {
                    double pab = cab * invN;
                    double pb = bCounts[b] * invN;
                    sum += pab * Math.Log(pab / (pa * pb));
                }
            }
        }

        sum *= invLn2;
        return sum > 0.0 ? sum : 0.0;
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
            throw new InvalidOperationException("SynergySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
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

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SynergySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SynergySelector has not been fitted.");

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
