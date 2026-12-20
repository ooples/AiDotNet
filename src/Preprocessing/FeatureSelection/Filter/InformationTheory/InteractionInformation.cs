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
/// Interaction Information for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Interaction Information measures the amount of information bound up in a set of
/// variables that is not present in any subset. It can be positive (synergy) or
/// negative (redundancy), revealing higher-order dependencies.
/// </para>
/// <para><b>For Beginners:</b> This method finds features that work together in
/// unexpected ways. Sometimes two features alone are useless, but together they're
/// very predictive (synergy). Other times, features duplicate each other's information
/// (redundancy). Interaction Information captures both.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class InteractionInformation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly bool _preferSynergy;

    private Vector<T>? _miScores;
    private Vector<T>? _interactionScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public bool PreferSynergy => _preferSynergy;
    public Vector<T>? MIScores => _miScores;
    public Vector<T>? InteractionScores => _interactionScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public InteractionInformation(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        bool preferSynergy = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _preferSynergy = preferSynergy;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "InteractionInformation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
            if (FitFastCpu(data, target, n, p))
            {
                IsFitted = true;
                return;
            }
        }

        var info = DiscreteInformation<T>.ForTarget(
            FeatureScoringTensorOps.RangeBins(FilterStatisticTensorOps.AsTensor(data), _nBins), _nBins, target);
        var relevance = info.Relevance();
        // mean interaction with the selected features, kept as a running mean (see DiscreteInformation.RunningMean);
        // |sum| / count = |mean|
        var meanInteraction = FilterStatisticTensorOps.FilledLike(relevance, NumOps.Zero);
        var (selected, scores) = DiscreteInformation<T>.Greedy(p, _nFeaturesToSelect, chosen =>
        {
            if (chosen.Count == 0)
                return relevance;
            int last = chosen[chosen.Count - 1];

            // I(Xj; Xs; Y) = I(Xj; Y) + I(Xs; Y) - I(Xj, Xs; Y)
            var interaction = Engine.TensorSubtract(
                Engine.TensorAdd(relevance, Engine.TensorBroadcastTo(
                    FeatureScoringTensorOps.Entries(relevance, new[] { last }), new[] { p })),
                info.JointRelevance(last));
            meanInteraction = DiscreteInformation<T>.RunningMean(meanInteraction, interaction, chosen.Count);
            return Engine.TensorSubtract(relevance, _preferSynergy ? meanInteraction : Engine.TensorAbs(meanInteraction));
        });

        _miScores = relevance.ToVector();
        _interactionScores = scores;
        _selectedIndices = selected;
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
            throw new InvalidOperationException("InteractionInformation has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private bool FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        const int MaxDenseTableCells = 4 * 1024 * 1024;
        double tol = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        int nBins = _nBins;
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] sortedLabels = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        int[] binnedCols = ArrayPool<int>.Shared.Rent(p * n);
        double[] relevance = ArrayPool<double>.Shared.Rent(p);
        double[] meanInteraction = ArrayPool<double>.Shared.Rent(p);
        double[] finalScores = ArrayPool<double>.Shared.Rent(p);
        byte[] isSelected = ArrayPool<byte>.Shared.Rent(p);
        int[]? classCounts = null;
        int[]? binCounts = null;
        int[]? jointTarget = null;
        int[]? pairCounts = null;
        int[]? tripleCounts = null;

        try
        {
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    rawLabels[i] = lbl;
                    sortedLabels[i] = lbl;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    rawLabels[i] = lbl;
                    sortedLabels[i] = lbl;
                }
            }

            Array.Sort(sortedLabels, 0, n);
            int nClasses = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || sortedLabels[i] != sortedLabels[i - 1])
                    sortedLabels[nClasses++] = sortedLabels[i];
            }

            classCounts = ArrayPool<int>.Shared.Rent(nClasses);
            Array.Clear(classCounts, 0, nClasses);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(sortedLabels, 0, nClasses, rawLabels[i]);
                classIndex[i] = c;
                classCounts[c]++;
            }

            double invN = 1.0 / n;
            double hY = 0.0;
            for (int c = 0; c < nClasses; c++)
            {
                int cnt = classCounts[c];
                if (cnt > 0)
                {
                    double pc = cnt * invN;
                    hY -= pc * Math.Log(pc);
                }
            }

            long jointTargetLenLong = (long)nBins * nClasses;
            if (jointTargetLenLong > MaxDenseTableCells)
                return false;
            int jointTargetLen = (int)jointTargetLenLong;
            binCounts = ArrayPool<int>.Shared.Rent(nBins);
            jointTarget = ArrayPool<int>.Shared.Rent(jointTargetLen);

            var dataSpan = data.AsSpan();
            double binScale = nBins - 1;
            int maxBin = nBins - 1;

            for (int f = 0; f < p; f++)
            {
                int colOff = f * n;
                Array.Clear(binCounts, 0, nBins);
                Array.Clear(jointTarget, 0, jointTargetLen);

                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    double minVal = Unsafe.Add(ref dRef, f);
                    double maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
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
                    if (range > tol)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dRef, i * p + f);
                            double pos = Math.Truncate((v * scale - minVal) / range * binScale);
                            int b = !(pos >= 0.0) ? 0 : (pos >= maxBin ? maxBin : (int)pos);
                            binnedCols[colOff + i] = b;
                            binCounts[b]++;
                            jointTarget[b * nClasses + classIndex[i]]++;
                        }
                    }
                    else
                    {
                        Array.Clear(binnedCols, colOff, n);
                        binCounts[0] = n;
                        for (int c = 0; c < nClasses; c++) jointTarget[c] = classCounts[c];
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    float minVal = Unsafe.Add(ref dRef, f);
                    float maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        float v = Unsafe.Add(ref dRef, i * p + f);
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
                    float tolF = (float)tol;
                    float binScaleF = maxBin;
                    if (range > tolF)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            float v = Unsafe.Add(ref dRef, i * p + f);
                            float scaledPos = (v * scale - minVal) / range * binScaleF;
                            double pos = Math.Truncate(scaledPos);
                            int b = !(pos >= 0.0) ? 0 : (pos >= maxBin ? maxBin : (int)pos);
                            binnedCols[colOff + i] = b;
                            binCounts[b]++;
                            jointTarget[b * nClasses + classIndex[i]]++;
                        }
                    }
                    else
                    {
                        Array.Clear(binnedCols, colOff, n);
                        binCounts[0] = n;
                        for (int c = 0; c < nClasses; c++) jointTarget[c] = classCounts[c];
                    }
                }

                double hx = 0.0;
                double hxy = 0.0;
                for (int b = 0; b < nBins; b++)
                {
                    int bc = binCounts[b];
                    if (bc == 0) continue;
                    double pb = bc * invN;
                    hx -= pb * Math.Log(pb);
                    int bOff = b * nClasses;
                    for (int c = 0; c < nClasses; c++)
                    {
                        int jc = jointTarget[bOff + c];
                        if (jc == 0) continue;
                        double pjc = jc * invN;
                        hxy -= pjc * Math.Log(pjc);
                    }
                }
                relevance[f] = hx + hY - hxy;
            }

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int pairLen = 0;
            int tripleLen = 0;
            Array.Clear(meanInteraction, 0, p);
            Array.Clear(finalScores, 0, p);
            Array.Clear(isSelected, 0, p);
            var selected = new int[numToSelect];

            int firstBest = 0;
            double firstScore = relevance[0];
            for (int f = 1; f < p; f++)
            {
                if (relevance[f] > firstScore)
                {
                    firstScore = relevance[f];
                    firstBest = f;
                }
            }
            selected[0] = firstBest;
            isSelected[firstBest] = 1;
            finalScores[firstBest] = firstScore;

            if (numToSelect > 1)
            {
                long pairLenLong = (long)nBins * nBins;
                long tripleLenLong = pairLenLong * nClasses;
                if (tripleLenLong > MaxDenseTableCells)
                    return false;
                pairLen = (int)pairLenLong;
                tripleLen = (int)tripleLenLong;
                pairCounts = ArrayPool<int>.Shared.Rent(pairLen);
                tripleCounts = ArrayPool<int>.Shared.Rent(tripleLen);
            }
            if (pairCounts is not null && tripleCounts is not null)
            for (int step = 1; step < numToSelect; step++)
            {
                int last = selected[step - 1];
                int lastOff = last * n;
                double relLast = relevance[last];
                double invStep = 1.0 / step;
                int bestIdx = -1;
                double bestScore = double.NegativeInfinity;

                for (int f = 0; f < p; f++)
                {
                    if (isSelected[f] != 0) continue;
                    int fOff = f * n;
                    Array.Clear(pairCounts, 0, pairLen);
                    Array.Clear(tripleCounts, 0, tripleLen);

                    for (int row = 0; row < n; row++)
                    {
                        int pairIdx = binnedCols[fOff + row] * nBins + binnedCols[lastOff + row];
                        pairCounts[pairIdx]++;
                        tripleCounts[pairIdx * nClasses + classIndex[row]]++;
                    }

                    double hPair = 0.0;
                    double hTriple = 0.0;
                    for (int cell = 0; cell < pairLen; cell++)
                    {
                        int pc = pairCounts[cell];
                        if (pc == 0) continue;
                        double pp = pc * invN;
                        hPair -= pp * Math.Log(pp);
                        int tOff = cell * nClasses;
                        for (int c = 0; c < nClasses; c++)
                        {
                            int tc = tripleCounts[tOff + c];
                            if (tc == 0) continue;
                            double pt = tc * invN;
                            hTriple -= pt * Math.Log(pt);
                        }
                    }

                    double jointRel = hPair + hY - hTriple;
                    double interaction = relevance[f] + relLast - jointRel;
                    double mInt = meanInteraction[f] + (interaction - meanInteraction[f]) * invStep;
                    meanInteraction[f] = mInt;
                    double score = relevance[f] - (_preferSynergy ? mInt : Math.Abs(mInt));
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestIdx = f;
                    }
                }

                selected[step] = bestIdx;
                isSelected[bestIdx] = 1;
                finalScores[bestIdx] = bestScore;
            }

            Array.Sort(selected);
            var miVec = new Vector<T>(p);
            var intVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(miVec.AsWritableSpan()));
                ref double iRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(intVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref mRef, f) = relevance[f];
                    Unsafe.Add(ref iRef, f) = finalScores[f];
                }
            }
            else
            {
                ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(miVec.AsWritableSpan()));
                ref float iRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(intVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref mRef, f) = (float)relevance[f];
                    Unsafe.Add(ref iRef, f) = (float)finalScores[f];
                }
            }

            _miScores = miVec;
            _interactionScores = intVec;
            _selectedIndices = selected;
            return true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<int>.Shared.Return(binnedCols);
            ArrayPool<double>.Shared.Return(relevance);
            ArrayPool<double>.Shared.Return(meanInteraction);
            ArrayPool<double>.Shared.Return(finalScores);
            ArrayPool<byte>.Shared.Return(isSelected);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (binCounts is not null) ArrayPool<int>.Shared.Return(binCounts);
            if (jointTarget is not null) ArrayPool<int>.Shared.Return(jointTarget);
            if (pairCounts is not null) ArrayPool<int>.Shared.Return(pairCounts);
            if (tripleCounts is not null) ArrayPool<int>.Shared.Return(tripleCounts);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(selectedIndices), $"Column index {selectedIndices[c]} is out of range [0, {srcCols}).");
        }
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("InteractionInformation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("InteractionInformation has not been fitted.");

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
