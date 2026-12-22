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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Gain Ratio Feature Selection (normalized Information Gain).
/// </summary>
/// <remarks>
/// <para>
/// Gain Ratio normalizes information gain by the intrinsic information of the
/// feature (split information). This corrects for the bias of information gain
/// towards features with many values.
/// </para>
/// <para><b>For Beginners:</b> Information gain tends to favor features with
/// many unique values (like IDs), even if they're not truly useful. Gain ratio
/// fixes this by dividing the information gain by how "spread out" the feature
/// values are. This gives fairer scores across features with different numbers
/// of unique values.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GainRatioSelection<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _gainRatioScores;
    private Vector<T>? _informationGain;
    private Vector<T>? _splitInfo;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? GainRatioScores => _gainRatioScores;
    public Vector<T>? InformationGain => _informationGain;
    public Vector<T>? SplitInfo => _splitInfo;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GainRatioSelection(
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
            "GainRatioSelection requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        if (n > 0 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        // Target entropy (nats) over the rounded class labels
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        // Counts, entropies and ratios are in double and only the scores cast to T: Half counts past 65504 are
        // infinite (two separated classes of 70,000 rows gave a gain ratio of 0 instead of 1)
        var classOneHot = PreprocessingTensorOps.ClassOneHot<T>(classIndex, classes.Length).Cast<double>();
        double targetEntropy = FeatureScoringTensorOps.ClassEntropyNats(classOneHot);

        // Discretize features: min(trunc((x - min) / range * (bins - 1)), bins - 1), 0 for a constant feature
        var featureBins = PreprocessingTensorOps.RangeScaledBinOneHot(Tensor<T>.FromMatrix(data), _nBins).Cast<double>();
        var joint = FeatureScoringTensorOps.JointBinCounts(featureBins, classOneHot, _nBins);

        // IG = H(Y) - H(Y|X), split info H(X), gain ratio IG / split info (0 when split info is not above 1e-10)
        var splitInfo = FeatureScoringTensorOps.BinEntropyNats(joint, n, out var conditionalEntropy);
        var informationGain = engine.TensorNegate(engine.TensorAddScalar(conditionalEntropy, -targetEntropy));
        var usable = engine.TensorGreaterThan(splitInfo, 1e-10);
        var gainRatioScores = engine.TensorWhere(usable, engine.TensorDivide(informationGain,
            engine.TensorWhere(usable, splitInfo, PreprocessingTensorOps.Filled(new[] { p }, 1.0))),
            new Tensor<double>(new[] { p })).Cast<T>();
        _informationGain = informationGain.Cast<T>().ToVector();
        _splitInfo = splitInfo.Cast<T>().ToVector();
        _gainRatioScores = gainRatioScores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(gainRatioScores, numToSelect);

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
            throw new InvalidOperationException("GainRatioSelection has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        double tol = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        int nBins = _nBins;
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] sortedLabels = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        int[]? classCounts = null;
        int[]? binCounts = null;
        int[]? jointCounts = null;
        double[] igArr = ArrayPool<double>.Shared.Rent(p);
        double[] siArr = ArrayPool<double>.Shared.Rent(p);
        double[] grArr = ArrayPool<double>.Shared.Rent(p);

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
            double targetEntropy = 0.0;
            for (int c = 0; c < nClasses; c++)
            {
                int cnt = classCounts[c];
                if (cnt > 0)
                {
                    double pc = cnt * invN;
                    targetEntropy -= pc * Math.Log(pc);
                }
            }

            int jointLen = nBins * nClasses;
            binCounts = ArrayPool<int>.Shared.Rent(nBins);
            jointCounts = ArrayPool<int>.Shared.Rent(jointLen);

            var dataSpan = data.AsSpan();
            double binScale = nBins - 1;
            int maxBin = nBins - 1;
            bool isDouble = typeof(T) == typeof(double);

            for (int f = 0; f < p; f++)
            {
                Array.Clear(binCounts, 0, nBins);
                Array.Clear(jointCounts, 0, jointLen);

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
                        minVal *= scale;
                        maxVal *= scale;
                        range = maxVal - minVal;
                    }
                    if (range > tol)
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dRef, i * p + f);
                            int b = (int)Math.Floor((v * scale - minVal) / range * binScale);
                            if (b < 0) b = 0;
                            else if (b > maxBin) b = maxBin;
                            binCounts[b]++;
                            jointCounts[b * nClasses + classIndex[i]]++;
                        }
                    }
                    else
                    {
                        binCounts[0] = n;
                        for (int c = 0; c < nClasses; c++) jointCounts[c] = classCounts[c];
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
                    float fScale = 1f;
                    float range = maxVal - minVal;
                    if (float.IsInfinity(range))
                    {
                        fScale = 0.5f;
                        minVal *= fScale;
                        maxVal *= fScale;
                        range = maxVal - minVal;
                    }
                    if (range > (float)tol)
                    {
                        float binScaleF = maxBin;
                        for (int i = 0; i < n; i++)
                        {
                            float v = Unsafe.Add(ref dRef, i * p + f);
                            float pos = ((v * fScale - minVal) / range) * binScaleF;
                            int b = (int)Math.Floor(pos);
                            if (b < 0) b = 0;
                            else if (b > maxBin) b = maxBin;
                            binCounts[b]++;
                            jointCounts[b * nClasses + classIndex[i]]++;
                        }
                    }
                    else
                    {
                        binCounts[0] = n;
                        for (int c = 0; c < nClasses; c++) jointCounts[c] = classCounts[c];
                    }
                }

                double splitInfo = 0.0;
                double condEntropy = 0.0;
                for (int b = 0; b < nBins; b++)
                {
                    int bc = binCounts[b];
                    if (bc == 0) continue;
                    double pb = bc * invN;
                    splitInfo -= pb * Math.Log(pb);
                    double invBc = 1.0 / bc;
                    double hBin = 0.0;
                    int bOff = b * nClasses;
                    for (int c = 0; c < nClasses; c++)
                    {
                        int jc = jointCounts[bOff + c];
                        if (jc == 0) continue;
                        double pCond = jc * invBc;
                        hBin -= pCond * Math.Log(pCond);
                    }
                    condEntropy += pb * hBin;
                }

                double ig = targetEntropy - condEntropy;
                igArr[f] = ig;
                siArr[f] = splitInfo;
                grArr[f] = splitInfo > 1e-10 ? ig / splitInfo : 0.0;
            }

            var igVec = new Vector<T>(p);
            var siVec = new Vector<T>(p);
            var grVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double igRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(igVec.AsWritableSpan()));
                ref double siRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(siVec.AsWritableSpan()));
                ref double grRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(grVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref igRef, f) = igArr[f];
                    Unsafe.Add(ref siRef, f) = siArr[f];
                    Unsafe.Add(ref grRef, f) = grArr[f];
                }
            }
            else
            {
                ref float igRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(igVec.AsWritableSpan()));
                ref float siRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(siVec.AsWritableSpan()));
                ref float grRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(grVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref igRef, f) = (float)igArr[f];
                    Unsafe.Add(ref siRef, f) = (float)siArr[f];
                    Unsafe.Add(ref grRef, f) = (float)grArr[f];
                }
            }

            _informationGain = igVec;
            _splitInfo = siVec;
            _gainRatioScores = grVec;
            _selectedIndices = SelectTopKIndicesSorted(grArr, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<int>.Shared.Return(classIndex);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (binCounts is not null) ArrayPool<int>.Shared.Return(binCounts);
            if (jointCounts is not null) ArrayPool<int>.Shared.Return(jointCounts);
            ArrayPool<double>.Shared.Return(igArr);
            ArrayPool<double>.Shared.Return(siArr);
            ArrayPool<double>.Shared.Return(grArr);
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
                throw new ArgumentOutOfRangeException(nameof(data),
                    $"Selected column index {selectedIndices[c]} is out of range for input with {srcCols} columns.");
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
        throw new NotSupportedException("GainRatioSelection does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GainRatioSelection has not been fitted.");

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
