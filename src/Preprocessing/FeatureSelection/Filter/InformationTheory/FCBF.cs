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
/// Fast Correlation-Based Filter (FCBF) for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// FCBF uses Symmetric Uncertainty to evaluate feature-target and feature-feature
/// correlations. It selects features that are highly correlated with the target
/// but not redundant with other selected features, using a fast backwards elimination
/// process.
/// </para>
/// <para><b>For Beginners:</b> Having two features that say the same thing is wasteful.
/// FCBF first picks features that are useful for prediction, then removes features
/// that duplicate what other selected features already tell you. It's like building
/// a team where each member brings unique skills.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FCBF<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _threshold;
    private readonly int _nBins;

    private Vector<T>? _suScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Threshold => _threshold;
    public int NBins => _nBins;
    public Vector<T>? SUScores => _suScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FCBF(
        int nFeaturesToSelect = 10,
        double threshold = 0.0,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _threshold = threshold;
        _nBins = nBins;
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
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        var info = DiscreteInformation<T>.ForTarget(
            FeatureScoringTensorOps.EqualWidthBins(FilterStatisticTensorOps.AsTensor(data), _nBins), _nBins, target);
        var suTarget = info.SymmetricUncertainty();
        _suScores = suTarget.ToVector();

        // Step 2: features whose SU with the target reaches the threshold, by decreasing SU (ties by index)
        var below = Engine.TensorLessThan(suTarget, NumOps.FromDouble(_threshold)).Cast<int>().ToArray();
        var candidates = PreprocessingTensorOps.StableOrder(suTarget, descending: true)
            .Where(j => below[j] == 0)
            .ToList();

        if (candidates.Count == 0)
        {
            // If no features pass threshold, take top features by SU
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(suTarget, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
            return;
        }

        // Step 3: drop every later candidate fj that fi predominates, SU(fi, fj) >= SU(fj, Y)
        var selected = new List<int>();
        int i = 0;
        while (i < candidates.Count && selected.Count < _nFeaturesToSelect)
        {
            int fi = candidates[i];
            selected.Add(fi);
            var kept = Engine.TensorLessThan(info.FeatureSymmetricUncertainty(fi), suTarget).Cast<int>().ToArray();
            int position = i;
            candidates = candidates
                .Where((fj, idx) => idx <= position || kept[fj] == 1)
                .ToList();
            i++;
        }

        _selectedIndices = selected.OrderBy(x => x).ToArray();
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
            throw new InvalidOperationException("FCBF has not been fitted.");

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

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int nBins = _nBins;
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] sortedLabels = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        int[] binnedCols = ArrayPool<int>.Shared.Rent(p * n);
        double[] hX = ArrayPool<double>.Shared.Rent(p);
        double[] suTarget = ArrayPool<double>.Shared.Rent(p);
        int[] candidates = ArrayPool<int>.Shared.Rent(p);
        int[] selectedBuf = ArrayPool<int>.Shared.Rent(p);
        int[]? classCounts = null;
        int[]? binCounts = null;
        int[]? jointTarget = null;
        int[]? jointPair = null;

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

            int jointTargetLen = nBins * nClasses;
            binCounts = ArrayPool<int>.Shared.Rent(nBins);
            jointTarget = ArrayPool<int>.Shared.Rent(jointTargetLen);

            var dataSpan = data.AsSpan();
            int maxBin = nBins - 1;
            int candCount = 0;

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
                    double width = range / nBins;
                    if (width < 1e-10) width = 1.0;
                    for (int i = 0; i < n; i++)
                    {
                        double pos = Math.Truncate((Unsafe.Add(ref dRef, i * p + f) * scale - minVal) / width);
                        int b = !(pos >= 0.0) ? 0 : (pos >= maxBin ? maxBin : (int)pos);
                        binnedCols[colOff + i] = b;
                        binCounts[b]++;
                        jointTarget[b * nClasses + classIndex[i]]++;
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
                    float width = range / nBins;
                    if (width < 1e-10f) width = 1.0f;
                    for (int i = 0; i < n; i++)
                    {
                        double pos = Math.Truncate((Unsafe.Add(ref dRef, i * p + f) * scale - minVal) / width);
                        int b = !(pos >= 0.0) ? 0 : (pos >= maxBin ? maxBin : (int)pos);
                        binnedCols[colOff + i] = b;
                        binCounts[b]++;
                        jointTarget[b * nClasses + classIndex[i]]++;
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

                hX[f] = hx;
                double denom = hx + hY;
                double su = denom > 1e-10 ? 2.0 * (denom - hxy) / denom : 0.0;
                suTarget[f] = su;
                if (!(su < _threshold))
                    candidates[candCount++] = f;
            }

            var suVec = new Vector<T>(p);
            var suSpan = suVec.AsWritableSpan();
            if (isDouble)
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(suSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref sRef, f) = suTarget[f];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(suSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref sRef, f) = (float)suTarget[f];
            }
            _suScores = suVec;

            if (candCount == 0)
            {
                _selectedIndices = SelectTopKIndicesSorted(suTarget, p, Math.Min(_nFeaturesToSelect, p));
                return;
            }

            Array.Sort(candidates, 0, candCount, Comparer<int>.Create((a, b) =>
            {
                int cmp = suTarget[b].CompareTo(suTarget[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            int pairLen = nBins * nBins;
            jointPair = ArrayPool<int>.Shared.Rent(pairLen);
            int selCount = 0;
            int idx = 0;
            while (idx < candCount && selCount < _nFeaturesToSelect)
            {
                int fi = candidates[idx];
                selectedBuf[selCount++] = fi;
                int fiOff = fi * n;
                double hFi = hX[fi];

                int writePos = idx + 1;
                for (int r = idx + 1; r < candCount; r++)
                {
                    int fj = candidates[r];
                    int fjOff = fj * n;
                    Array.Clear(jointPair, 0, pairLen);
                    for (int row = 0; row < n; row++)
                        jointPair[binnedCols[fiOff + row] * nBins + binnedCols[fjOff + row]]++;

                    double hPair = 0.0;
                    for (int cell = 0; cell < pairLen; cell++)
                    {
                        int jc = jointPair[cell];
                        if (jc > 0)
                        {
                            double pCell = jc * invN;
                            hPair -= pCell * Math.Log(pCell);
                        }
                    }

                    double denom = hFi + hX[fj];
                    double suPair = denom > 1e-10 ? 2.0 * (denom - hPair) / denom : 0.0;
                    if (suPair < suTarget[fj])
                        candidates[writePos++] = fj;
                }

                candCount = writePos;
                idx++;
            }

            var selected = new int[selCount];
            Array.Copy(selectedBuf, 0, selected, 0, selCount);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<int>.Shared.Return(binnedCols);
            ArrayPool<double>.Shared.Return(hX);
            ArrayPool<double>.Shared.Return(suTarget);
            ArrayPool<int>.Shared.Return(candidates);
            ArrayPool<int>.Shared.Return(selectedBuf);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (binCounts is not null) ArrayPool<int>.Shared.Return(binCounts);
            if (jointTarget is not null) ArrayPool<int>.Shared.Return(jointTarget);
            if (jointPair is not null) ArrayPool<int>.Shared.Return(jointPair);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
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
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
