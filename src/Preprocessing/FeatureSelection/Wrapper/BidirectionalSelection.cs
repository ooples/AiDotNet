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

namespace AiDotNet.Preprocessing.FeatureSelection.Wrapper;

/// <summary>
/// Bidirectional (Stepwise) feature selection combining forward and backward steps.
/// </summary>
/// <remarks>
/// <para>
/// Alternates between forward selection (adding features) and backward elimination
/// (removing features). This allows correcting early poor choices and often finds
/// better subsets than pure forward or backward methods.
/// </para>
/// <para><b>For Beginners:</b> Pure forward selection can get stuck with a bad early
/// choice. Bidirectional selection can fix this by occasionally removing a feature
/// that's no longer useful after others were added. It's like being able to change
/// your mind as you build the feature set.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BidirectionalSelection<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alphaAdd;
    private readonly double _alphaRemove;
    private readonly Func<Matrix<T>, Vector<T>, int[], T>? _scoringFunction;

    private Vector<T>? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BidirectionalSelection(
        int nFeaturesToSelect = 10,
        double alphaAdd = 0.05,
        double alphaRemove = 0.10,
        Func<Matrix<T>, Vector<T>, int[], T>? scoringFunction = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alphaAdd = alphaAdd;
        _alphaRemove = alphaRemove;
        _scoringFunction = scoringFunction;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BidirectionalSelection requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && _scoringFunction is null && data.Rows > 0 && p > 0)
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var scorer = _scoringFunction ?? DefaultScorer;

        var selected = new HashSet<int>();
        var available = Enumerable.Range(0, p).ToHashSet();
        var importances = new Dictionary<int, T>();
        T alphaAdd = NumOps.FromDouble(_alphaAdd);
        T alphaRemove = NumOps.FromDouble(_alphaRemove);
        T currentScore = NumOps.Zero;
        T negativeInfinity = NumOps.FromDouble(double.NegativeInfinity);

        while (selected.Count < _nFeaturesToSelect && available.Count > 0)
        {
            bool changed = false;

            // Forward step: try to add best feature
            int bestToAdd = -1;
            T bestAddScore = currentScore;

            foreach (int j in available)
            {
                var candidate = selected.Append(j).ToArray();
                T score = scorer(data, target, candidate);
                T improvement = WrapperScoringOps.Subtract(score, currentScore);

                if (WrapperScoringOps.IsAbove(improvement, alphaAdd) && WrapperScoringOps.IsAbove(score, bestAddScore))
                {
                    bestAddScore = score;
                    bestToAdd = j;
                }
            }

            if (bestToAdd >= 0)
            {
                selected.Add(bestToAdd);
                available.Remove(bestToAdd);
                currentScore = bestAddScore;
                importances[bestToAdd] = bestAddScore;
                changed = true;
            }

            // Backward step: try to remove worst feature
            if (selected.Count > 1)
            {
                int worstToRemove = -1;
                T bestRemoveScore = negativeInfinity;

                foreach (int j in selected)
                {
                    var candidate = selected.Where(x => x != j).ToArray();
                    T score = scorer(data, target, candidate);
                    T degradation = WrapperScoringOps.Subtract(currentScore, score);

                    if (WrapperScoringOps.IsBelow(degradation, alphaRemove) && WrapperScoringOps.IsAbove(score, bestRemoveScore))
                    {
                        bestRemoveScore = score;
                        worstToRemove = j;
                    }
                }

                if (worstToRemove >= 0 && WrapperScoringOps.IsAbove(bestRemoveScore, WrapperScoringOps.Subtract(currentScore, alphaRemove)))
                {
                    selected.Remove(worstToRemove);
                    available.Add(worstToRemove);
                    currentScore = bestRemoveScore;
                    changed = true;
                }
            }

            if (!changed)
                break;
        }

        _featureImportances = WrapperScoringOps.ScoresVector(p, NumOps.Zero, importances);
        _selectedIndices = selected.OrderBy(x => x).ToArray();

        if (_selectedIndices.Length == 0)
        {
            // Fall back to top by individual correlation
            var correlations = Engine.TensorAbs(PreprocessingTensorOps.CorrelationsWithDenominatorGuard(
                Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target)));
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(correlations, Math.Min(_nFeaturesToSelect, p));
        }

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = isDouble ? 1e-10 : (double)1e-10f;
        double invN = 1.0 / n;

        var centeredCols = ArrayPool<double>.Shared.Rent(p * n);
        var colNorms = ArrayPool<double>.Shared.Rent(p);
        var targetCorr = ArrayPool<double>.Shared.Rent(p);
        var targetCorrSq = ArrayPool<double>.Shared.Rent(p);
        double[]?[] pairCorrRows = new double[p][];
        var isSelected = ArrayPool<bool>.Shared.Rent(p);
        var selList = ArrayPool<int>.Shared.Rent(p);
        var importances = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(isSelected, 0, p);
            Array.Clear(importances, 0, p);

            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            var yCentered = ArrayPool<double>.Shared.Rent(n);
            try
            {
                double yNorm;
                if (isDouble)
                {
                    ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    double yMean = 0.0;
                    for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                    yMean *= invN;
                    double syy = 0.0;
                    for (int i = 0; i < n; i++) { double dy = Unsafe.Add(ref ySpan, i) - yMean; yCentered[i] = dy; syy += dy * dy; }
                    yNorm = Math.Sqrt(syy);

                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int j = 0; j < p; j++)
                    {
                        int colOff = j * n;
                        double mean = 0.0;
                        for (int i = 0; i < n; i++) { double v = Unsafe.Add(ref dSpan, i * p + j); centeredCols[colOff + i] = v; mean += v; }
                        mean *= invN;
                        double sxx = 0.0, sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = centeredCols[colOff + i] - mean;
                            centeredCols[colOff + i] = dx;
                            sxx += dx * dx;
                            sxy += dx * yCentered[i];
                        }
                        double xn = Math.Sqrt(sxx);
                        colNorms[j] = xn;
                        double denom = xn * yNorm;
                        double r = denom > eps ? sxy / denom : 0.0;
                        targetCorr[j] = r;
                        targetCorrSq[j] = r * r;
                    }
                }
                else
                {
                    ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    double yMean = 0.0;
                    for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                    yMean *= invN;
                    double syy = 0.0;
                    for (int i = 0; i < n; i++) { double dy = Unsafe.Add(ref ySpan, i) - yMean; yCentered[i] = dy; syy += dy * dy; }
                    yNorm = Math.Sqrt(syy);

                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int j = 0; j < p; j++)
                    {
                        int colOff = j * n;
                        double mean = 0.0;
                        for (int i = 0; i < n; i++) { double v = Unsafe.Add(ref dSpan, i * p + j); centeredCols[colOff + i] = v; mean += v; }
                        mean *= invN;
                        double sxx = 0.0, sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = centeredCols[colOff + i] - mean;
                            centeredCols[colOff + i] = dx;
                            sxx += dx * dx;
                            sxy += dx * yCentered[i];
                        }
                        double xn = Math.Sqrt(sxx);
                        colNorms[j] = xn;
                        double denom = xn * yNorm;
                        double r = denom > eps ? sxy / denom : 0.0;
                        targetCorr[j] = r;
                        targetCorrSq[j] = r * r;
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(yCentered);
            }

            double[] GetOrComputePairRow(int featureIdx)
            {
                double[]? existing = pairCorrRows[featureIdx];
                if (existing is not null)
                    return existing;

                double[] row = ArrayPool<double>.Shared.Rent(p);
                row[featureIdx] = 0.0;
                int offI = featureIdx * n;
                double ni = colNorms[featureIdx];
                for (int j = 0; j < p; j++)
                {
                    if (j == featureIdx) continue;
                    double denom = ni * colNorms[j];
                    double r = 0.0;
                    if (denom > eps)
                    {
                        int offJ = j * n;
                        double dot = 0.0;
                        for (int k = 0; k < n; k++)
                            dot += centeredCols[offI + k] * centeredCols[offJ + k];
                        r = Math.Abs(dot / denom);
                    }
                    row[j] = r;
                }
                pairCorrRows[featureIdx] = row;
                return row;
            }

            int selCount = 0;
            int availCount = p;
            double currentScore = 0.0;
            double curSumSq = 0.0;
            double curPairSum = 0.0;
            double alphaAdd = _alphaAdd;
            double alphaRemove = _alphaRemove;

            while (selCount < _nFeaturesToSelect && availCount > 0)
            {
                bool changed = false;

                // Forward step
                int bestToAdd = -1;
                double bestAddScore = currentScore;
                double bestAddPairDelta = 0.0;

                for (int j = 0; j < p; j++)
                {
                    if (isSelected[j]) continue;
                    double newSumSq = curSumSq + targetCorrSq[j];
                    double pairDelta = 0.0;
                    for (int s = 0; s < selCount; s++)
                        pairDelta += GetOrComputePairRow(selList[s])[j];

                    int newCount = selCount + 1;
                    double score = newSumSq;
                    if (newCount > 1)
                    {
                        double red = (curPairSum + pairDelta) / (newCount * (newCount - 1) * 0.5);
                        score = newSumSq - red * newSumSq * 0.5;
                    }

                    double improvement = score - currentScore;
                    if (improvement > alphaAdd && score > bestAddScore)
                    {
                        bestAddScore = score;
                        bestToAdd = j;
                        bestAddPairDelta = pairDelta;
                    }
                }

                if (bestToAdd >= 0)
                {
                    isSelected[bestToAdd] = true;
                    selList[selCount++] = bestToAdd;
                    availCount--;
                    curSumSq += targetCorrSq[bestToAdd];
                    curPairSum += bestAddPairDelta;
                    currentScore = bestAddScore;
                    importances[bestToAdd] = bestAddScore;
                    changed = true;
                }

                // Backward step
                if (selCount > 1)
                {
                    int worstPos = -1;
                    double bestRemoveScore = double.NegativeInfinity;
                    double bestRemovePairDelta = 0.0;

                    for (int s = 0; s < selCount; s++)
                    {
                        int j = selList[s];
                        double newSumSq = curSumSq - targetCorrSq[j];
                        double pairDelta = 0.0;
                        double[] rowJ = GetOrComputePairRow(j);
                        for (int t = 0; t < selCount; t++)
                        {
                            if (t != s) pairDelta += rowJ[selList[t]];
                        }

                        int newCount = selCount - 1;
                        double score = newSumSq;
                        if (newCount > 1)
                        {
                            double red = (curPairSum - pairDelta) / (newCount * (newCount - 1) * 0.5);
                            score = newSumSq - red * newSumSq * 0.5;
                        }

                        double degradation = currentScore - score;
                        if (degradation < alphaRemove && score > bestRemoveScore)
                        {
                            bestRemoveScore = score;
                            worstPos = s;
                            bestRemovePairDelta = pairDelta;
                        }
                    }

                    if (worstPos >= 0 && bestRemoveScore > currentScore - alphaRemove)
                    {
                        int removed = selList[worstPos];
                        isSelected[removed] = false;
                        for (int t = worstPos; t < selCount - 1; t++)
                            selList[t] = selList[t + 1];
                        selCount--;
                        availCount++;
                        curSumSq -= targetCorrSq[removed];
                        curPairSum -= bestRemovePairDelta;
                        currentScore = bestRemoveScore;
                        changed = true;
                    }
                }

                if (!changed)
                    break;
            }

            var impVec = new Vector<T>(p);
            var ivSpan = impVec.AsWritableSpan();
            if (isDouble)
            {
                ref double ivD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ivSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref ivD, j) = importances[j];
            }
            else
            {
                ref float ivF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ivSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref ivF, j) = (float)importances[j];
            }
            _featureImportances = impVec;

            if (selCount > 0)
            {
                var selected = new int[selCount];
                Array.Copy(selList, 0, selected, 0, selCount);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            else
            {
                int k = Math.Min(_nFeaturesToSelect, p);
                for (int j = 0; j < p; j++) idxBuf[j] = j;
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = Math.Abs(targetCorr[b]).CompareTo(Math.Abs(targetCorr[a]));
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                var selected = new int[k];
                Array.Copy(idxBuf, 0, selected, 0, k);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(centeredCols);
            ArrayPool<double>.Shared.Return(colNorms);
            ArrayPool<double>.Shared.Return(targetCorr);
            ArrayPool<double>.Shared.Return(targetCorrSq);
            for (int j = 0; j < p; j++)
            {
                double[]? row = pairCorrRows[j];
                if (row is not null)
                    ArrayPool<double>.Shared.Return(row);
            }
            ArrayPool<bool>.Shared.Return(isSelected);
            ArrayPool<int>.Shared.Return(selList);
            ArrayPool<double>.Shared.Return(importances);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private T DefaultScorer(Matrix<T> data, Vector<T> target, int[] features)
    {
        if (features.Length == 0) return NumOps.Zero;

        // Use sum of squared correlations as default score
        var correlations = PreprocessingTensorOps.CorrelationsWithDenominatorGuard(
            WrapperScoringOps.Columns(data, features), Tensor<T>.FromVector(target));
        T score = PreprocessingTensorOps.SumOfSquares(correlations);

        // Penalize feature redundancy: score (1 - redundancy / 2) with the mean |r| over the feature pairs
        if (features.Length > 1)
        {
            T redundancy = WrapperScoringOps.MeanAbsPairCorrelationWithDenominatorGuard(data, features);
            score = NumOps.Subtract(score, NumOps.Multiply(NumOps.Multiply(redundancy, score), NumOps.FromDouble(0.5)));
        }

        return score;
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
            throw new InvalidOperationException("BidirectionalSelection has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("BidirectionalSelection does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BidirectionalSelection has not been fitted.");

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
