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
/// Adjusted Mutual Information correcting for chance agreement.
/// </summary>
/// <remarks>
/// <para>
/// Adjusted Mutual Information (AMI) corrects for the fact that random
/// labelings have non-zero expected MI. It accounts for the number of
/// clusters to give a more accurate measure of agreement.
/// </para>
/// <para><b>For Beginners:</b> Just by chance, two random groupings will
/// share some information. AMI subtracts this expected chance agreement
/// to give a cleaner measure of true dependency.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class AdjustedMutualInformation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _amiScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? AMIScores => _amiScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public AdjustedMutualInformation(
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
            "AdjustedMutualInformation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Discretize target (distinct values) and features (range-scaled bins, one bin for a constant feature)
        var y = Tensor<T>.FromVector(target);
        var classLabels = PreprocessingTensorOps.SortedUnique(y);
        int k = classLabels.Length;
        // Counted in int (a Half sum of the 0/1 one-hot stops at 2048); the class totals, contingency counts and
        // every entropy are in double and only the scores cast to T (Half counts past 65504 are infinite)
        var classOneHot = engine.TensorOneHot<double>(PreprocessingTensorOps.LookupSorted(classLabels, y, out _), k);
        var classCounts = engine.ReduceSum(classOneHot.Cast<int>(), new[] { 0 }, false).Cast<double>();
        var featureBins = PreprocessingTensorOps.RangeScaledBinOneHot(Tensor<T>.FromMatrix(data), _nBins).Cast<double>();
        var joint = FeatureScoringTensorOps.JointBinCounts(featureBins, classOneHot, _nBins);

        // MI = H(Y) - H(Y|X), expected MI under permutation, and AMI = (MI - EMI) / (max(H(X), H(Y)) - EMI)
        double hY = FeatureScoringTensorOps.ClassEntropyNats(classOneHot);
        var hX = FeatureScoringTensorOps.BinEntropyNats(joint, n, out var conditionalEntropy);
        var mi = engine.TensorNegate(engine.TensorAddScalar(conditionalEntropy, -hY));
        var emi = FeatureScoringTensorOps.ExpectedMutualInformation(
            engine.Reshape(engine.ReduceSum(joint, new[] { 2 }, false), new[] { p, _nBins }), classCounts, n);
        var denominator = engine.TensorSubtract(engine.TensorMax(hX, hY), emi);
        var usable = engine.TensorGreaterThan(engine.TensorAbs(denominator), 1e-10);
        var amiScores = engine.TensorWhere(usable, engine.TensorDivide(engine.TensorSubtract(mi, emi),
            engine.TensorWhere(usable, denominator, PreprocessingTensorOps.Filled(new[] { p }, 1.0))),
            new Tensor<double>(new[] { p })).Cast<T>();
        _amiScores = amiScores.ToVector();

        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(amiScores, nToSelect);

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
            throw new InvalidOperationException("AdjustedMutualInformation has not been fitted.");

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
        double[] yRaw = ArrayPool<double>.Shared.Rent(n);
        double[] ySorted = ArrayPool<double>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        double[] logFact = ArrayPool<double>.Shared.Rent(n + 1);
        int[]? classCounts = null;
        double[]? logChooseNb = null;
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
                    double v = Unsafe.Add(ref yRef, i);
                    yRaw[i] = v;
                    ySorted[i] = v;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    yRaw[i] = v;
                    ySorted[i] = v;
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
                int c = Array.BinarySearch(ySorted, 0, k, yRaw[i]);
                classIndex[i] = c;
                classCounts[c]++;
            }

            logFact[0] = 0.0;
            for (int i = 1; i <= n; i++)
                logFact[i] = logFact[i - 1] + Math.Log(i);

            logChooseNb = ArrayPool<double>.Shared.Rent(k);
            double invN = 1.0 / n;
            double hY = 0.0;
            for (int c = 0; c < k; c++)
            {
                int bc = classCounts[c];
                logChooseNb[c] = logFact[n] - logFact[bc] - logFact[n - bc];
                if (bc > 0)
                {
                    double pc = bc * invN;
                    hY -= pc * Math.Log(pc);
                }
            }

            int jointLen = nBins * k;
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
                            binCounts[b]++;
                            jointCounts[b * k + classIndex[i]]++;
                        }
                    }
                    else
                    {
                        binCounts[0] = n;
                        for (int c = 0; c < k; c++) jointCounts[c] = classCounts[c];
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
                            binCounts[b]++;
                            jointCounts[b * k + classIndex[i]]++;
                        }
                    }
                    else
                    {
                        binCounts[0] = n;
                        for (int c = 0; c < k; c++) jointCounts[c] = classCounts[c];
                    }
                }

                double hX = 0.0;
                double condEntropy = 0.0;
                double emi = 0.0;
                for (int b = 0; b < nBins; b++)
                {
                    int a = binCounts[b];
                    if (a == 0) continue;
                    double pb = a * invN;
                    hX -= pb * Math.Log(pb);
                    double invA = 1.0 / a;
                    double hBin = 0.0;
                    int bOff = b * k;
                    double logFa = logFact[a] + logFact[n - a];
                    for (int c = 0; c < k; c++)
                    {
                        int jc = jointCounts[bOff + c];
                        if (jc > 0)
                        {
                            double pCond = jc * invA;
                            hBin -= pCond * Math.Log(pCond);
                        }

                        int bc = classCounts[c];
                        if (bc == 0) continue;
                        int start = a + bc - n;
                        if (start < 1) start = 1;
                        int end = a < bc ? a : bc;
                        if (start > end) continue;
                        double invAb = (double)n / ((double)a * bc);
                        double baseLog = logFa - logChooseNb[c];
                        int nMinusA = n - a;
                        for (int nij = start; nij <= end; nij++)
                        {
                            double logP = baseLog - logFact[nij] - logFact[a - nij] - logFact[bc - nij] - logFact[nMinusA - bc + nij];
                            emi += (nij * invN) * Math.Log(nij * invAb) * Math.Exp(logP);
                        }
                    }
                    condEntropy += pb * hBin;
                }

                double mi = hY - condEntropy;
                double maxH = hX > hY ? hX : hY;
                double denom = maxH - emi;
                scores[f] = Math.Abs(denom) > 1e-10 ? (mi - emi) / denom : 0.0;
            }

            var amiVec = new Vector<T>(p);
            var amiSpan = amiVec.AsWritableSpan();
            if (isDouble)
            {
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(amiSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref aRef, f) = scores[f];
            }
            else
            {
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(amiSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref aRef, f) = (float)scores[f];
            }

            _amiScores = amiVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yRaw);
            ArrayPool<double>.Shared.Return(ySorted);
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(logFact);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (logChooseNb is not null) ArrayPool<double>.Shared.Return(logChooseNb);
            if (binCounts is not null) ArrayPool<int>.Shared.Return(binCounts);
            if (jointCounts is not null) ArrayPool<int>.Shared.Return(jointCounts);
            ArrayPool<double>.Shared.Return(scores);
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
        throw new NotSupportedException("AdjustedMutualInformation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("AdjustedMutualInformation has not been fitted.");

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
