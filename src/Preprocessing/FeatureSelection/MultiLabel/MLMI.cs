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

namespace AiDotNet.Preprocessing.FeatureSelection.MultiLabel;

/// <summary>
/// Multi-Label Mutual Information (ML-MI) for multi-label feature selection.
/// </summary>
/// <remarks>
/// <para>
/// ML-MI extends mutual information to handle multi-label problems by computing
/// the mutual information between each feature and the entire label set. It can
/// consider label correlations and dependencies.
/// </para>
/// <para><b>For Beginners:</b> Mutual information measures how much knowing one
/// thing tells you about another. In multi-label problems, ML-MI measures how
/// much each feature tells you about the entire combination of labels an instance
/// might have.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MLMI<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly bool _considerLabelCorrelations;

    private Vector<T>? _mutualInformation;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public bool ConsiderLabelCorrelations => _considerLabelCorrelations;
    public Vector<T>? MutualInformation => _mutualInformation;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MLMI(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        bool considerLabelCorrelations = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _considerLabelCorrelations = considerLabelCorrelations;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MLMI requires label matrix. Use Fit(Matrix<T> data, Matrix<T> labels) instead.");
    }

    public void Fit(Matrix<T> data, Matrix<T> labels)
    {
        if (data.Rows != labels.Rows)
            throw new ArgumentException("Number of samples must match between data and labels.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        int numLabels = labels.Columns;

        var engine = Engine;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0 &&
            numLabels > 0)
        {
            FitCpuDirect(data, labels, n, p, numLabels);
            IsFitted = true;
            return;
        }

        // Convert labels to binary, and discretize the features into nBins equal-width bins
        // (numpy.histogram bins; a constant feature is one bin)
        var binaryLabels = engine.TensorGreaterThan(Tensor<T>.FromMatrix(labels), NumOps.FromDouble(0.5)).Cast<int>();
        var discretized = FeatureSelectionInformationOps.EqualWidthBinsExactRange(Tensor<T>.FromMatrix(data), _nBins);

        Tensor<T> mutualInformation;
        if (_considerLabelCorrelations)
        {
            // Compute MI (nats) with the label powerset: each distinct label combination is one class
            var combination = new Tensor<int>(new[] { n });
            int combinations = 1;
            for (int l = 0; l < numLabels; l++)
            {
                var label = engine.Reshape(engine.TensorSlice(binaryLabels, new[] { 0, l }, new[] { n, 1 }), new[] { n });
                var code = engine.TensorAdd(engine.TensorMultiplyScalar(combination, 2), label);
                var (values, inverse, _) = engine.TensorUniqueWithInfo(code, true, true, false);
                combination = inverse ?? throw new InvalidOperationException("The unique label combinations were not returned.");
                combinations = values.Length;
            }

            mutualInformation = FeatureSelectionInformationOps.MutualInformation(
                FeatureSelectionInformationOps.JointCounts<T>(discretized, _nBins, combination, combinations), n);
        }
        else
        {
            // Mean over the labels of the MI (nats) with each single label
            var total = new Tensor<T>(new[] { p });
            for (int l = 0; l < numLabels; l++)
            {
                var label = engine.TensorSlice(binaryLabels, new[] { 0, l }, new[] { n, 1 });
                total = engine.TensorAdd(total, FeatureSelectionInformationOps.MutualInformation(
                    FeatureSelectionInformationOps.JointCounts<T>(discretized, _nBins, label, 2), n));
            }

            mutualInformation = engine.TensorDivideScalar(total, FeatureSelectionTensorOps.Count<T>(numLabels));
        }

        _mutualInformation = mutualInformation.ToVector();

        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(mutualInformation, numToSelect);

        IsFitted = true;
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        // Convert single-label to multi-label format: one indicator column per distinct (rounded) label, ascending
        var classIds = FeatureSelectionInformationOps.ClassIndices(Engine.TensorRound(Tensor<T>.FromVector(target)), out int numLabels);
        var indicators = Engine.TensorOneHot<T>(classIds, numLabels);
        Fit(data, indicators.ToMatrix());
    }

    public Matrix<T> FitTransform(Matrix<T> data, Matrix<T> labels)
    {
        Fit(data, labels);
        return Transform(data);
    }

    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MLMI has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, Matrix<T> labels, int n, int p, int numLabels)
    {
        var scores = ArrayPool<double>.Shared.Rent(p);
        var colVals = ArrayPool<double>.Shared.Rent(n);
        var bins = ArrayPool<int>.Shared.Rent(n);
        var binCounts = ArrayPool<int>.Shared.Rent(_nBins);
        double invN = 1.0 / n;

        try
        {
            var dataSpan = data.AsSpan();
            var labelSpan = labels.AsSpan();
            if (_considerLabelCorrelations)
            {
                var comb = ArrayPool<int>.Shared.Rent(n);
                try
                {
                    int combinations = BuildLabelCombinations(labelSpan, n, numLabels, comb);
                    var combCounts = ArrayPool<int>.Shared.Rent(combinations);
                    int jointLen = _nBins * combinations;
                    var joint = ArrayPool<int>.Shared.Rent(jointLen);
                    try
                    {
                        Array.Clear(combCounts, 0, combinations);
                        for (int i = 0; i < n; i++)
                            combCounts[comb[i]]++;

                        for (int j = 0; j < p; j++)
                        {
                            DiscretizeColumn(dataSpan, n, p, j, colVals, bins, binCounts);
                            Array.Clear(joint, 0, jointLen);
                            for (int i = 0; i < n; i++)
                                joint[bins[i] * combinations + comb[i]]++;

                            double mi = 0.0;
                            for (int b = 0; b < _nBins; b++)
                            {
                                int bc = binCounts[b];
                                if (bc == 0)
                                    continue;
                                int rowBase = b * combinations;
                                for (int c = 0; c < combinations; c++)
                                {
                                    int jc = joint[rowBase + c];
                                    if (jc > 0)
                                        mi += (jc * invN) * Math.Log(((double)jc * n) / ((double)bc * combCounts[c]));
                                }
                            }
                            scores[j] = mi;
                        }
                    }
                    finally
                    {
                        ArrayPool<int>.Shared.Return(combCounts);
                        ArrayPool<int>.Shared.Return(joint);
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(comb);
                }
            }
            else
            {
                var binLabels = ArrayPool<byte>.Shared.Rent(n * numLabels);
                var posCounts = ArrayPool<int>.Shared.Rent(numLabels);
                var joint1 = ArrayPool<int>.Shared.Rent(_nBins);
                try
                {
                    Array.Clear(posCounts, 0, numLabels);
                    if (typeof(T) == typeof(double))
                    {
                        ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labelSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int rowBase = i * numLabels;
                            for (int l = 0; l < numLabels; l++)
                            {
                                byte b = Unsafe.Add(ref lRef, rowBase + l) > 0.5 ? (byte)1 : (byte)0;
                                binLabels[rowBase + l] = b;
                                posCounts[l] += b;
                            }
                        }
                    }
                    else
                    {
                        ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labelSpan));
                        for (int i = 0; i < n; i++)
                        {
                            int rowBase = i * numLabels;
                            for (int l = 0; l < numLabels; l++)
                            {
                                byte b = Unsafe.Add(ref lRef, rowBase + l) > 0.5f ? (byte)1 : (byte)0;
                                binLabels[rowBase + l] = b;
                                posCounts[l] += b;
                            }
                        }
                    }

                    double invLabels = 1.0 / numLabels;
                    for (int j = 0; j < p; j++)
                    {
                        DiscretizeColumn(dataSpan, n, p, j, colVals, bins, binCounts);
                        double totalMi = 0.0;
                        for (int l = 0; l < numLabels; l++)
                        {
                            int c1Total = posCounts[l];
                            int c0Total = n - c1Total;
                            if (c1Total == 0 || c0Total == 0)
                                continue;

                            Array.Clear(joint1, 0, _nBins);
                            for (int i = 0; i < n; i++)
                            {
                                if (binLabels[i * numLabels + l] != 0)
                                    joint1[bins[i]]++;
                            }

                            double mi = 0.0;
                            for (int b = 0; b < _nBins; b++)
                            {
                                int bc = binCounts[b];
                                if (bc == 0)
                                    continue;
                                int j1 = joint1[b];
                                int j0 = bc - j1;
                                if (j0 > 0)
                                    mi += (j0 * invN) * Math.Log(((double)j0 * n) / ((double)bc * c0Total));
                                if (j1 > 0)
                                    mi += (j1 * invN) * Math.Log(((double)j1 * n) / ((double)bc * c1Total));
                            }
                            totalMi += mi;
                        }
                        scores[j] = totalMi * invLabels;
                    }
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(binLabels);
                    ArrayPool<int>.Shared.Return(posCounts);
                    ArrayPool<int>.Shared.Return(joint1);
                }
            }

            var miVec = new Vector<T>(p);
            var miSpan = miVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(miSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref outRef, j) = scores[j];
            }
            else
            {
                ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(miSpan));
                for (int j = 0; j < p; j++)
                {
                    float s = (float)scores[j];
                    scores[j] = s;
                    Unsafe.Add(ref outRef, j) = s;
                }
            }

            _mutualInformation = miVec;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = TopKIndicesSortedDirect(scores, p, numToSelect);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(bins);
            ArrayPool<int>.Shared.Return(binCounts);
        }
    }

    private void DiscretizeColumn(ReadOnlySpan<T> dataSpan, int n, int p, int col, double[] colVals, int[] bins, int[] binCounts)
    {
        double min = double.PositiveInfinity;
        double max = double.NegativeInfinity;
        if (typeof(T) == typeof(double))
        {
            ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref xRef, i * p + col);
                colVals[i] = v;
                if (v < min) min = v;
                if (v > max) max = v;
            }
        }
        else
        {
            ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref xRef, i * p + col);
                colVals[i] = v;
                if (v < min) min = v;
                if (v > max) max = v;
            }
        }

        Array.Clear(binCounts, 0, _nBins);
        double range = max - min;
        if (range <= 1e-10)
        {
            Array.Clear(bins, 0, n);
            binCounts[0] = n;
            return;
        }

        int maxBin = _nBins - 1;
        for (int i = 0; i < n; i++)
        {
            int b = (int)Math.Floor(((colVals[i] - min) / range) * _nBins);
            if (b > maxBin) b = maxBin;
            else if (b < 0) b = 0;
            bins[i] = b;
            binCounts[b]++;
        }
    }

    private static int BuildLabelCombinations(ReadOnlySpan<T> labelSpan, int n, int numLabels, int[] comb)
    {
        if (numLabels <= 10)
        {
            int tableSize = 1 << numLabels;
            var map = ArrayPool<int>.Shared.Rent(tableSize);
            try
            {
                for (int k = 0; k < tableSize; k++)
                    map[k] = -1;
                int nextId = 0;
                if (typeof(T) == typeof(double))
                {
                    ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labelSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * numLabels;
                        int code = 0;
                        for (int l = 0; l < numLabels; l++)
                            code = (code << 1) | (Unsafe.Add(ref lRef, rowBase + l) > 0.5 ? 1 : 0);
                        int id = map[code];
                        if (id < 0)
                        {
                            id = nextId++;
                            map[code] = id;
                        }
                        comb[i] = id;
                    }
                }
                else
                {
                    ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labelSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int rowBase = i * numLabels;
                        int code = 0;
                        for (int l = 0; l < numLabels; l++)
                            code = (code << 1) | (Unsafe.Add(ref lRef, rowBase + l) > 0.5f ? 1 : 0);
                        int id = map[code];
                        if (id < 0)
                        {
                            id = nextId++;
                            map[code] = id;
                        }
                        comb[i] = id;
                    }
                }
                return nextId;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(map);
            }
        }

        if (numLabels <= 62)
        {
            var map = new Dictionary<long, int>();
            int nextId = 0;
            if (typeof(T) == typeof(double))
            {
                ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labelSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * numLabels;
                    long code = 0;
                    for (int l = 0; l < numLabels; l++)
                        code = (code << 1) | (Unsafe.Add(ref lRef, rowBase + l) > 0.5 ? 1L : 0L);
                    if (!map.TryGetValue(code, out int id))
                    {
                        id = nextId++;
                        map[code] = id;
                    }
                    comb[i] = id;
                }
            }
            else
            {
                ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labelSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * numLabels;
                    long code = 0;
                    for (int l = 0; l < numLabels; l++)
                        code = (code << 1) | (Unsafe.Add(ref lRef, rowBase + l) > 0.5f ? 1L : 0L);
                    if (!map.TryGetValue(code, out int id))
                    {
                        id = nextId++;
                        map[code] = id;
                    }
                    comb[i] = id;
                }
            }
            return nextId;
        }

        // General path for > 62 labels: iterative code compression matching the tensor path
        Array.Clear(comb, 0, n);
        int combinations = 1;
        var stepMap = new Dictionary<long, int>();
        for (int l = 0; l < numLabels; l++)
        {
            stepMap.Clear();
            int nextId = 0;
            if (typeof(T) == typeof(double))
            {
                ref double lRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labelSpan));
                for (int i = 0; i < n; i++)
                {
                    long code = ((long)comb[i] << 1) | (Unsafe.Add(ref lRef, i * numLabels + l) > 0.5 ? 1L : 0L);
                    if (!stepMap.TryGetValue(code, out int id))
                    {
                        id = nextId++;
                        stepMap[code] = id;
                    }
                    comb[i] = id;
                }
            }
            else
            {
                ref float lRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labelSpan));
                for (int i = 0; i < n; i++)
                {
                    long code = ((long)comb[i] << 1) | (Unsafe.Add(ref lRef, i * numLabels + l) > 0.5f ? 1L : 0L);
                    if (!stepMap.TryGetValue(code, out int id))
                    {
                        id = nextId++;
                        stepMap[code] = id;
                    }
                    comb[i] = id;
                }
            }
            combinations = nextId;
        }
        return combinations;
    }

    private static int[] TopKIndicesSortedDirect(double[] scores, int p, int k)
    {
        if (k <= 0 || p <= 0)
            return Array.Empty<int>();
        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heapVal = ArrayPool<double>.Shared.Rent(k);
        var heapIdx = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int i = 0; i < k; i++)
            {
                double v = scores[i];
                int pos = i;
                while (pos > 0)
                {
                    int parent = (pos - 1) >> 1;
                    double pv = heapVal[parent];
                    int pi = heapIdx[parent];
                    if (pv < v || (pv == v && pi > i))
                        break;
                    heapVal[pos] = pv;
                    heapIdx[pos] = pi;
                    pos = parent;
                }
                heapVal[pos] = v;
                heapIdx[pos] = i;
            }

            for (int i = k; i < p; i++)
            {
                double v = scores[i];
                double rootV = heapVal[0];
                int rootI = heapIdx[0];
                if (v > rootV || (v == rootV && i < rootI))
                {
                    int pos = 0;
                    while (true)
                    {
                        int left = (pos << 1) + 1;
                        if (left >= k)
                            break;
                        int smallest = left;
                        int right = left + 1;
                        if (right < k && (heapVal[right] < heapVal[left] || (heapVal[right] == heapVal[left] && heapIdx[right] > heapIdx[left])))
                            smallest = right;
                        double sv = heapVal[smallest];
                        int si = heapIdx[smallest];
                        if (v < sv || (v == sv && i > si))
                            break;
                        heapVal[pos] = sv;
                        heapIdx[pos] = si;
                        pos = smallest;
                    }
                    heapVal[pos] = v;
                    heapIdx[pos] = i;
                }
            }

            var result = new int[k];
            Array.Copy(heapIdx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heapVal);
            ArrayPool<int>.Shared.Return(heapIdx);
        }
    }

    private static Matrix<T> SelectColumnsDirect(Matrix<T> data, int[] columns)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = columns.Length;
        for (int k = 0; k < dstCols; k++)
        {
            if ((uint)columns[k] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(data), $"Column index {columns[k]} is out of range [0, {srcCols}).");
        }
        var result = new Matrix<T>(rows, dstCols);
        if (rows == 0 || dstCols == 0)
            return result;

        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();
        for (int i = 0; i < rows; i++)
        {
            int srcRow = i * srcCols;
            int dstRow = i * dstCols;
            for (int j = 0; j < dstCols; j++)
                dstSpan[dstRow + j] = srcSpan[srcRow + columns[j]];
        }
        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MLMI does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MLMI has not been fitted.");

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
