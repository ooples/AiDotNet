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
/// Symmetric Uncertainty for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Symmetric Uncertainty is a normalized version of Mutual Information that ranges
/// from 0 to 1. It is symmetric, meaning SU(X,Y) = SU(Y,X), and corrects for the
/// bias toward features with many values.
/// </para>
/// <para><b>For Beginners:</b> Regular Mutual Information can be hard to interpret
/// because its scale depends on the data. Symmetric Uncertainty normalizes it to
/// always be between 0 (no relationship) and 1 (perfect relationship). It treats
/// both variables equally, so it doesn't matter which is the feature and which is
/// the target.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SymmetricUncertainty<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _suScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? SUScores => _suScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SymmetricUncertainty(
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
            "SymmetricUncertainty requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        var scores = info.SymmetricUncertainty();
        _suScores = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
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
            throw new InvalidOperationException("SymmetricUncertainty has not been fitted.");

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
        int[]? classCounts = null;
        int[]? binCounts = null;
        int[]? jointCounts = null;
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var ySpan = target.AsSpan();
            if (typeof(T) == typeof(double))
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

            int jointLen = nBins * nClasses;
            binCounts = ArrayPool<int>.Shared.Rent(nBins);
            jointCounts = ArrayPool<int>.Shared.Rent(jointLen);

            var dataSpan = data.AsSpan();
            int maxBin = nBins - 1;
            bool isDouble = typeof(T) == typeof(double);

            for (int f = 0; f < p; f++)
            {
                double minVal;
                double maxVal;
                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    minVal = Unsafe.Add(ref dRef, f);
                    maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }

                    // Same arithmetic as the reference FeatureScoringTensorOps.EqualWidthBins: a range that overflows
                    // is halved first, the width is range / bins, and the position is truncated (not multiplied by
                    // a rounded reciprocal), so bin membership at the boundaries is unchanged.
                    double scale = 1.0;
                    double lo = minVal;
                    double range = maxVal - minVal;
                    if (double.IsInfinity(range))
                    {
                        scale = 0.5;
                        lo = minVal * 0.5;
                        range = maxVal * 0.5 - lo;
                    }
                    double width = range / nBins;
                    if (width < 1e-10) width = 1.0;

                    Array.Clear(binCounts, 0, nBins);
                    Array.Clear(jointCounts, 0, jointLen);
                    for (int i = 0; i < n; i++)
                    {
                        double pos = Math.Truncate((Unsafe.Add(ref dRef, i * p + f) * scale - lo) / width);
                        int b = !(pos >= 0.0) ? 0 : (pos >= maxBin ? maxBin : (int)pos);
                        binCounts[b]++;
                        jointCounts[b * nClasses + classIndex[i]]++;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    minVal = Unsafe.Add(ref dRef, f);
                    maxVal = minVal;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }

                    // Float arithmetic in the reference order (FeatureScoringTensorOps.EqualWidthBins on float).
                    float scaleF = 1.0f;
                    float loF = (float)minVal;
                    float hiF = (float)maxVal;
                    float rangeF = hiF - loF;
                    if (float.IsInfinity(rangeF))
                    {
                        scaleF = 0.5f;
                        loF *= 0.5f;
                        hiF *= 0.5f;
                        rangeF = hiF - loF;
                    }
                    float widthF = rangeF / nBins;
                    if (widthF < (float)1e-10) widthF = 1.0f;

                    Array.Clear(binCounts, 0, nBins);
                    Array.Clear(jointCounts, 0, jointLen);
                    for (int i = 0; i < n; i++)
                    {
                        double pos = Math.Truncate((float)((float)(Unsafe.Add(ref dRef, i * p + f) * scaleF - loF) / widthF));
                        int b = !(pos >= 0.0) ? 0 : (pos >= maxBin ? maxBin : (int)pos);
                        binCounts[b]++;
                        jointCounts[b * nClasses + classIndex[i]]++;
                    }
                }

                double hX = 0.0;
                double hXY = 0.0;
                for (int b = 0; b < nBins; b++)
                {
                    int bc = binCounts[b];
                    if (bc == 0) continue;
                    double pb = bc * invN;
                    hX -= pb * Math.Log(pb);
                    int rowOff = b * nClasses;
                    for (int c = 0; c < nClasses; c++)
                    {
                        int jc = jointCounts[rowOff + c];
                        if (jc == 0) continue;
                        double pjc = jc * invN;
                        hXY -= pjc * Math.Log(pjc);
                    }
                }

                double denom = hX + hY;
                double ig = denom - hXY;
                scores[f] = denom > 1e-10 ? 2.0 * ig / denom : 0.0;
            }

            var suVec = new Vector<T>(p);
            var suSpan = suVec.AsWritableSpan();
            if (isDouble)
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(suSpan));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref sRef, f) = scores[f];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(suSpan));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref sRef, f) = (float)scores[f];
            }

            _suScores = suVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<int>.Shared.Return(classIndex);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (binCounts is not null) ArrayPool<int>.Shared.Return(binCounts);
            if (jointCounts is not null) ArrayPool<int>.Shared.Return(jointCounts);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k) =>
        FilterFastPathOps.TopKIndicesSorted<T>(scores, p, k);

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        FilterFastPathOps.ValidateSelectedColumns(selectedIndices, srcCols);
        int dstCols = selectedIndices.Length;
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
        throw new NotSupportedException("SymmetricUncertainty does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SymmetricUncertainty has not been fitted.");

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
