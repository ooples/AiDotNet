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
/// Multi-Label Mutual Information for multi-label classification feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Extends mutual information to handle multiple target labels simultaneously.
/// Aggregates MI scores across all labels to identify features relevant to
/// multiple prediction targets.
/// </para>
/// <para><b>For Beginners:</b> In multi-label classification, each sample can
/// have multiple labels at once. This method finds features that are informative
/// for predicting multiple labels, not just one.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MultiLabelMutualInformation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly AggregationMethod _aggregation;

    public enum AggregationMethod { Sum, Average, Max, Min }

    private Vector<T>? _miScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? MIScores => _miScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MultiLabelMutualInformation(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        AggregationMethod aggregation = AggregationMethod.Sum,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _aggregation = aggregation;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MultiLabelMutualInformation requires target values. Use Fit(Matrix<T> data, Matrix<T> targets) instead.");
    }

    public void Fit(Matrix<T> data, Matrix<T> targets)
    {
        if (data.Rows != targets.Rows)
            throw new ArgumentException("Target rows must match data rows.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        int nLabels = targets.Columns;
        if (n == 0 && p > 0)
            throw new InvalidOperationException("Sequence contains no elements");
        if (nLabels == 0 && p > 0 && _aggregation != AggregationMethod.Sum)
            throw new InvalidOperationException("Sequence contains no elements");

        var engine = Engine;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            n > 0 &&
            p > 0 &&
            nLabels > 0)
        {
            FitCpuDirect(data, targets, n, p, nLabels);
            IsFitted = true;
            return;
        }

        // Discretize features into nBins equal-width bins (numpy.histogram bins; a constant feature is one bin)
        // and the labels into binary values (> 0.5)
        var xDiscrete = FeatureSelectionInformationOps.EqualWidthBinsExactRange(Tensor<T>.FromMatrix(data), _nBins);
        var yDiscrete = engine.TensorGreaterThan(Tensor<T>.FromMatrix(targets), NumOps.FromDouble(0.5)).Cast<int>();

        // Compute MI (nats) for each feature-label pair, as [p, nLabels]
        var miScores = new Tensor<T>(new[] { p });
        if (nLabels > 0 && p > 0)
        {
            var columns = new Tensor<T>[nLabels];
            for (int l = 0; l < nLabels; l++)
            {
                var label = engine.TensorSlice(yDiscrete, new[] { 0, l }, new[] { n, 1 });
                columns[l] = engine.Reshape(FeatureSelectionInformationOps.MutualInformation(
                    FeatureSelectionInformationOps.JointCounts<T>(xDiscrete, _nBins, label, 2), n), new[] { p, 1 });
            }

            // Aggregate across labels
            var miMatrix = engine.TensorConcatenate(columns, 1);
            miScores = _aggregation switch
            {
                AggregationMethod.Average => engine.ReduceMean(miMatrix, new[] { 1 }, false),
                AggregationMethod.Max => PreprocessingTensorOps.ColumnMax(engine.TensorTranspose(miMatrix)),
                AggregationMethod.Min => PreprocessingTensorOps.ColumnMin(engine.TensorTranspose(miMatrix)),
                _ => engine.ReduceSum(miMatrix, new[] { 1 }, false)
            };
        }

        _miScores = miScores.ToVector();

        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(miScores, nToSelect);

        IsFitted = true;
    }

    public Matrix<T> FitTransform(Matrix<T> data, Matrix<T> targets)
    {
        Fit(data, targets);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MultiLabelMutualInformation has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            return SelectColumnsDirect(data, _selectedIndices);

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuDirect(Matrix<T> data, Matrix<T> targets, int n, int p, int nLabels)
    {
        var scores = ArrayPool<double>.Shared.Rent(p);
        var colVals = ArrayPool<double>.Shared.Rent(n);
        var bins = ArrayPool<int>.Shared.Rent(n);
        var binCounts = ArrayPool<int>.Shared.Rent(_nBins);
        var binLabels = ArrayPool<byte>.Shared.Rent(n * nLabels);
        var posCounts = ArrayPool<int>.Shared.Rent(nLabels);
        var joint1 = ArrayPool<int>.Shared.Rent(_nBins);

        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = targets.AsSpan();
            Array.Clear(posCounts, 0, nLabels);
            if (typeof(T) == typeof(double))
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * nLabels;
                    for (int l = 0; l < nLabels; l++)
                    {
                        byte b = Unsafe.Add(ref tRef, rowBase + l) > 0.5 ? (byte)1 : (byte)0;
                        binLabels[rowBase + l] = b;
                        posCounts[l] += b;
                    }
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * nLabels;
                    for (int l = 0; l < nLabels; l++)
                    {
                        byte b = Unsafe.Add(ref tRef, rowBase + l) > 0.5f ? (byte)1 : (byte)0;
                        binLabels[rowBase + l] = b;
                        posCounts[l] += b;
                    }
                }
            }

            double invN = 1.0 / n;
            double invLabels = 1.0 / nLabels;
            int maxBin = _nBins - 1;

            for (int j = 0; j < p; j++)
            {
                double min = double.PositiveInfinity;
                double max = double.NegativeInfinity;
                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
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
                        double v = Unsafe.Add(ref xRef, i * p + j);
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
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        int b = (int)Math.Floor(((colVals[i] - min) / range) * _nBins);
                        if (b > maxBin) b = maxBin;
                        else if (b < 0) b = 0;
                        bins[i] = b;
                        binCounts[b]++;
                    }
                }

                double agg = _aggregation == AggregationMethod.Max
                    ? double.NegativeInfinity
                    : _aggregation == AggregationMethod.Min
                        ? double.PositiveInfinity
                        : 0.0;

                for (int l = 0; l < nLabels; l++)
                {
                    int c1Total = posCounts[l];
                    int c0Total = n - c1Total;
                    double mi = 0.0;

                    if (c1Total > 0 && c0Total > 0)
                    {
                        Array.Clear(joint1, 0, _nBins);
                        for (int i = 0; i < n; i++)
                        {
                            if (binLabels[i * nLabels + l] != 0)
                                joint1[bins[i]]++;
                        }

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
                    }

                    if (_aggregation == AggregationMethod.Max)
                    {
                        if (mi > agg) agg = mi;
                    }
                    else if (_aggregation == AggregationMethod.Min)
                    {
                        if (mi < agg) agg = mi;
                    }
                    else
                    {
                        agg += mi;
                    }
                }

                if (_aggregation == AggregationMethod.Average)
                    agg *= invLabels;

                scores[j] = agg;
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

            _miScores = miVec;
            int nToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = TopKIndicesSortedDirect(scores, p, nToSelect);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(colVals);
            ArrayPool<int>.Shared.Return(bins);
            ArrayPool<int>.Shared.Return(binCounts);
            ArrayPool<byte>.Shared.Return(binLabels);
            ArrayPool<int>.Shared.Return(posCounts);
            ArrayPool<int>.Shared.Return(joint1);
        }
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
        throw new NotSupportedException("MultiLabelMutualInformation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MultiLabelMutualInformation has not been fitted.");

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
