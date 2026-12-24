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

namespace AiDotNet.Preprocessing.FeatureSelection.Multivariate;

/// <summary>
/// Joint Mutual Information Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features by maximizing joint mutual information with the target while
/// minimizing redundancy among selected features.
/// </para>
/// <para><b>For Beginners:</b> Regular mutual information looks at features one
/// at a time. Joint MI considers how features work together. It picks features
/// that provide unique information about the target, avoiding features that just
/// repeat what others already tell you.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class JointMISelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly double _redundancyPenalty;

    private Vector<T>? _jmiScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? JMIScores => _jmiScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public JointMISelector(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        double redundancyPenalty = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _redundancyPenalty = redundancyPenalty;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "JointMISelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Discretize features for MI computation
        var XBins = FeatureSelectionInformationOps.EqualWidthBinsPaddedWidth(Tensor<T>.FromMatrix(data), _nBins);
        var yBins = FeatureSelectionInformationOps.EqualWidthBinsPaddedWidth(engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }), _nBins);

        // Compute MI(X_j, Y) for all features
        var miWithTarget = FeatureSelectionInformationOps.MutualInformationBits<T>(XBins, _nBins, yBins, _nBins);

        // Greedy forward selection with the JMI criterion (Yang & Moody 1999; Brown et al. 2012, eq. 14):
        // score_k = I(X_k;Y) - penalty / |S| * sum over selected j of [I(X_k;X_j) - I(X_k;X_j|Y)]
        var selected = new List<int>();
        var remaining = PreprocessingTensorOps.Filled(new[] { p }, NumOps.One);
        var redundancy = new Tensor<T>(new[] { p });
        var scores = miWithTarget;
        var jmiScores = new Tensor<T>(new[] { p });
        T penalty = NumOps.FromDouble(_redundancyPenalty);

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        while (selected.Count < numToSelect && selected.Count < p)
        {
            // Ties go to the lowest index
            var best = FeatureSelectionTensorOps.TopKWhere(scores, remaining, 1);
            if (best.Length == 0)
                break;

            int bestFeature = best[0];
            var chosen = FeatureSelectionTensorOps.OneHot<T>(bestFeature, p);
            selected.Add(bestFeature);
            remaining = engine.TensorMultiply(remaining, PreprocessingTensorOps.OneMinus(chosen));
            jmiScores = engine.TensorAdd(jmiScores, engine.TensorMultiply(chosen, scores));

            // I(X_k;X_j) for the newly selected j, and I(X_k;X_j|Y) = I(X_k; (X_j,Y)) - I(X_k;Y)
            var selectedBins = engine.TensorSlice(XBins, new[] { 0, bestFeature }, new[] { n, 1 });
            var miWithSelected = FeatureSelectionInformationOps.MutualInformationBits<T>(XBins, _nBins, selectedBins, _nBins);
            var selectedAndTarget = FeatureSelectionInformationOps.Combine(selectedBins, yBins, _nBins);
            var conditional = engine.TensorMax(engine.TensorSubtract(
                FeatureSelectionInformationOps.MutualInformationBits<T>(XBins, _nBins, selectedAndTarget, _nBins * _nBins),
                miWithTarget), NumOps.Zero);
            redundancy = engine.TensorAdd(redundancy, engine.TensorSubtract(miWithSelected, conditional));

            var meanRedundancy = engine.TensorDivideScalar(redundancy, FeatureSelectionTensorOps.Count<T>(selected.Count));
            scores = engine.TensorSubtract(miWithTarget, engine.TensorMultiplyScalar(meanRedundancy, penalty));
        }

        _jmiScores = jmiScores.ToVector();
        _selectedIndices = selected.OrderBy(x => x).ToArray();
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
        scoresArr.Clear();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] yBins = ArrayPool<int>.Shared.Rent(n);
        int[] yCounts = ArrayPool<int>.Shared.Rent(bins);
        int[] xBins = ArrayPool<int>.Shared.Rent(p * n);
        int[] xCountsAll = ArrayPool<int>.Shared.Rent(p * bins);
        int[] joint2 = ArrayPool<int>.Shared.Rent(binsSq);
        int[] syBins = ArrayPool<int>.Shared.Rent(n);
        int[] syCounts = ArrayPool<int>.Shared.Rent(binsSq);
        int[] joint3 = ArrayPool<int>.Shared.Rent(binsCube);
        double[] miWithTarget = ArrayPool<double>.Shared.Rent(p);
        double[] redundancy = ArrayPool<double>.Shared.Rent(p);
        double[] curScores = ArrayPool<double>.Shared.Rent(p);
        byte[] remaining = ArrayPool<byte>.Shared.Rent(p);

        double invN = 1.0 / n;
        double invLn2 = 1.0 / Math.Log(2.0);

        try
        {
            Array.Clear(yCounts, 0, bins);
            Array.Clear(xCountsAll, 0, p * bins);
            Array.Clear(redundancy, 0, p);

            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double tMin = Unsafe.Add(ref tRef, 0);
                if (double.IsNaN(tMin) || double.IsInfinity(tMin))
                    return false;
                double tMax = tMin;
                for (int i = 1; i < n; i++)
                {
                    double tv = Unsafe.Add(ref tRef, i);
                    if (double.IsNaN(tv) || double.IsInfinity(tv))
                        return false;
                    if (tv < tMin) tMin = tv;
                    if (tv > tMax) tMax = tv;
                }

                double tWidth = (tMax - tMin) / bins + 1e-10;
                for (int i = 0; i < n; i++)
                {
                    int b = (int)Math.Floor((Unsafe.Add(ref tRef, i) - tMin) / tWidth);
                    if (b < 0) b = 0;
                    else if (b >= bins) b = bins - 1;
                    yBins[i] = b;
                    yCounts[b]++;
                }

                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double fMin = Unsafe.Add(ref dRef, j);
                    if (double.IsNaN(fMin) || double.IsInfinity(fMin))
                        return false;
                    double fMax = fMin;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        if (double.IsNaN(v) || double.IsInfinity(v))
                            return false;
                        if (v < fMin) fMin = v;
                        if (v > fMax) fMax = v;
                    }

                    double fWidth = (fMax - fMin) / bins + 1e-10;
                    Array.Clear(joint2, 0, binsSq);
                    int xBase = j * n;
                    int cBase = j * bins;

                    for (int i = 0; i < n; i++)
                    {
                        int fb = (int)Math.Floor((Unsafe.Add(ref dRef, i * p + j) - fMin) / fWidth);
                        if (fb < 0) fb = 0;
                        else if (fb >= bins) fb = bins - 1;
                        xBins[xBase + i] = fb;
                        xCountsAll[cBase + fb]++;
                        joint2[fb * bins + yBins[i]]++;
                    }

                    double mi = ComputeMiBitsClamped(joint2, xCountsAll, cBase, bins, yCounts, 0, bins, invN, invLn2);
                    miWithTarget[j] = mi;
                    curScores[j] = mi;
                    remaining[j] = 1;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                float tMin = Unsafe.Add(ref tRef, 0);
                if (float.IsNaN(tMin) || float.IsInfinity(tMin))
                    return false;
                float tMax = tMin;
                for (int i = 1; i < n; i++)
                {
                    float tv = Unsafe.Add(ref tRef, i);
                    if (float.IsNaN(tv) || float.IsInfinity(tv))
                        return false;
                    if (tv < tMin) tMin = tv;
                    if (tv > tMax) tMax = tv;
                }

                float tWidth = (tMax - tMin) / bins + 1e-10f;
                for (int i = 0; i < n; i++)
                {
                    int b = (int)Math.Floor((Unsafe.Add(ref tRef, i) - tMin) / tWidth);
                    if (b < 0) b = 0;
                    else if (b >= bins) b = bins - 1;
                    yBins[i] = b;
                    yCounts[b]++;
                }

                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    float fMin = Unsafe.Add(ref dRef, j);
                    if (float.IsNaN(fMin) || float.IsInfinity(fMin))
                        return false;
                    float fMax = fMin;
                    for (int i = 1; i < n; i++)
                    {
                        float v = Unsafe.Add(ref dRef, i * p + j);
                        if (float.IsNaN(v) || float.IsInfinity(v))
                            return false;
                        if (v < fMin) fMin = v;
                        if (v > fMax) fMax = v;
                    }

                    float fWidth = (fMax - fMin) / bins + 1e-10f;
                    Array.Clear(joint2, 0, binsSq);
                    int xBase = j * n;
                    int cBase = j * bins;

                    for (int i = 0; i < n; i++)
                    {
                        int fb = (int)Math.Floor((Unsafe.Add(ref dRef, i * p + j) - fMin) / fWidth);
                        if (fb < 0) fb = 0;
                        else if (fb >= bins) fb = bins - 1;
                        xBins[xBase + i] = fb;
                        xCountsAll[cBase + fb]++;
                        joint2[fb * bins + yBins[i]]++;
                    }

                    double mi = ComputeMiBitsClamped(joint2, xCountsAll, cBase, bins, yCounts, 0, bins, invN, invLn2);
                    miWithTarget[j] = mi;
                    curScores[j] = mi;
                    remaining[j] = 1;
                }
            }

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            int selCount = 0;

            while (selCount < numToSelect)
            {
                int bestFeature = -1;
                double bestScore = double.NegativeInfinity;
                for (int j = 0; j < p; j++)
                {
                    if (remaining[j] != 0 && curScores[j] > bestScore)
                    {
                        bestScore = curScores[j];
                        bestFeature = j;
                    }
                }

                if (bestFeature < 0)
                {
                    break;
                }

                selected[selCount++] = bestFeature;
                remaining[bestFeature] = 0;

                if (isDouble)
                {
                    Unsafe.Add(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr)), bestFeature) = bestScore;
                }
                else
                {
                    Unsafe.Add(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr)), bestFeature) = (float)bestScore;
                }

                if (selCount >= numToSelect)
                {
                    break;
                }

                int sBase = bestFeature * n;
                int sCBase = bestFeature * bins;
                Array.Clear(syCounts, 0, binsSq);
                for (int i = 0; i < n; i++)
                {
                    int syb = xBins[sBase + i] * bins + yBins[i];
                    syBins[i] = syb;
                    syCounts[syb]++;
                }

                double penaltyScale = _redundancyPenalty / selCount;
                for (int k = 0; k < p; k++)
                {
                    if (remaining[k] == 0) continue;
                    int kBase = k * n;
                    int kCBase = k * bins;
                    Array.Clear(joint2, 0, binsSq);
                    Array.Clear(joint3, 0, binsCube);

                    for (int i = 0; i < n; i++)
                    {
                        int kb = xBins[kBase + i];
                        joint2[kb * bins + xBins[sBase + i]]++;
                        joint3[kb * binsSq + syBins[i]]++;
                    }

                    double miWithSel = ComputeMiBitsClamped(joint2, xCountsAll, kCBase, bins, xCountsAll, sCBase, bins, invN, invLn2);
                    double miWithSelY = ComputeMiBitsClamped(joint3, xCountsAll, kCBase, bins, syCounts, 0, binsSq, invN, invLn2);
                    double cond = miWithSelY - miWithTarget[k];
                    if (cond < 0.0) cond = 0.0;
                    redundancy[k] += miWithSel - cond;
                    curScores[k] = miWithTarget[k] - redundancy[k] * penaltyScale;
                }
            }

            if (selCount < numToSelect)
            {
                var trimmed = new int[selCount];
                Array.Copy(selected, 0, trimmed, 0, selCount);
                selected = trimmed;
            }

            Array.Sort(selected);
            _jmiScores = scoresVec;
            _selectedIndices = selected;
            return true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(yBins);
            ArrayPool<int>.Shared.Return(yCounts);
            ArrayPool<int>.Shared.Return(xBins);
            ArrayPool<int>.Shared.Return(xCountsAll);
            ArrayPool<int>.Shared.Return(joint2);
            ArrayPool<int>.Shared.Return(syBins);
            ArrayPool<int>.Shared.Return(syCounts);
            ArrayPool<int>.Shared.Return(joint3);
            ArrayPool<double>.Shared.Return(miWithTarget);
            ArrayPool<double>.Shared.Return(redundancy);
            ArrayPool<double>.Shared.Return(curScores);
            ArrayPool<byte>.Shared.Return(remaining);
        }
    }

    private static double ComputeMiBitsClamped(
        int[] joint,
        int[] aCounts,
        int offsetA,
        int aCard,
        int[] bCounts,
        int offsetB,
        int bCard,
        double invN,
        double invLn2)
    {
        double sum = 0.0;
        for (int a = 0; a < aCard; a++)
        {
            int ca = aCounts[offsetA + a];
            if (ca == 0) continue;
            double pa = ca * invN;
            int rowOffset = a * bCard;
            for (int b = 0; b < bCard; b++)
            {
                int cab = joint[rowOffset + b];
                if (cab > 0)
                {
                    double pab = cab * invN;
                    double pb = bCounts[offsetB + b] * invN;
                    sum += pab * Math.Log(pab / (pa * pb));
                }
            }
        }

        sum *= invLn2;
        return sum > 0.0 ? sum : 0.0;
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
            throw new InvalidOperationException("JointMISelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            if (rows > 0)
            {
                for (int k = 0; k < dstCols; k++)
                {
                    if ((uint)_selectedIndices[k] >= (uint)srcCols)
                        throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[k]} is out of range [0, {srcCols}).");
                }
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

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("JointMISelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("JointMISelector has not been fitted.");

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
