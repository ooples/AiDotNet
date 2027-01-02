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

namespace AiDotNet.Preprocessing.FeatureSelection.Distribution;

/// <summary>
/// Modality based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on the estimated number of modes (peaks) in their
/// distributions, using a histogram-based peak detection approach.
/// </para>
/// <para><b>For Beginners:</b> Modality refers to how many peaks a distribution has.
/// Unimodal = 1 peak, bimodal = 2 peaks, multimodal = many peaks. Features with
/// multiple modes often indicate natural groupings or distinct populations in the data.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ModalitySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;
    private readonly int _targetModality;

    private int[]? _modalityCounts;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public int TargetModality => _targetModality;
    public int[]? ModalityCounts => _modalityCounts;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ModalitySelector(
        int nFeaturesToSelect = 10,
        int nBins = 30,
        int targetModality = 2,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 3)
            throw new ArgumentException("Number of bins must be at least 3.", nameof(nBins));
        if (targetModality < 1)
            throw new ArgumentException("Target modality must be at least 1.", nameof(targetModality));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
        _targetModality = targetModality;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCoreCpuDirect(data, n, p);
            return;
        }

        if (p == 0)
        {
            _modalityCounts = Array.Empty<int>();
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        _modalityCounts = new int[p];
        if (n == 0)
        {
            int emptySelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = Enumerable.Range(0, emptySelect).ToArray();
            IsFitted = true;
            return;
        }

        double[] xFlat = ConversionsHelper.ToDoubles<T>(data.AsSpan());
        var binCounts = new double[_nBins];
        var smoothed = new double[_nBins];
        int lastBin = _nBins - 1;

        for (int j = 0; j < p; j++)
        {
            double min = double.PositiveInfinity;
            double max = double.NegativeInfinity;
            bool hasValid = false;
            for (int i = 0; i < n; i++)
            {
                double val = xFlat[i * p + j];
                if (double.IsNaN(val)) continue;
                hasValid = true;
                if (val < min) min = val;
                if (val > max) max = val;
            }

            double range = max - min;
            if (!hasValid || range < 1e-10 || double.IsNaN(range) || double.IsInfinity(range))
            {
                _modalityCounts[j] = 1; // Constant = unimodal
                continue;
            }

            // Create histogram
            Array.Clear(binCounts, 0, _nBins);
            for (int i = 0; i < n; i++)
            {
                double val = xFlat[i * p + j];
                if (double.IsNaN(val)) continue;
                int bin = (int)((val - min) / range * lastBin);
                if (bin < 0) bin = 0;
                else if (bin > lastBin) bin = lastBin;
                binCounts[bin]++;
            }

            _modalityCounts[j] = CountSmoothedPeaks(binCounts, smoothed, _nBins);
        }

        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        // Select features closest to target modality
        _selectedIndices = Enumerable.Range(0, p)
            .OrderBy(j => Math.Abs(_modalityCounts[j] - _targetModality))
            .ThenByDescending(j => _modalityCounts[j]) // Tie-break: prefer higher modality
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        var dataSpan = data.AsSpan();
        int nBins = _nBins;
        int lastBin = nBins - 1;
        var counts = new int[p];

        double[] binCounts = ArrayPool<double>.Shared.Rent(nBins);
        double[] smoothed = ArrayPool<double>.Shared.Rent(nBins);

        try
        {
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    double first = Unsafe.Add(ref xRef, idx);
                    double min = first;
                    double max = first;
                    idx += p;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        if (v < min) min = v;
                        if (v > max) max = v;
                        idx += p;
                    }

                    double range = max - min;
                    if (range < 1e-10)
                    {
                        counts[j] = 1;
                        continue;
                    }

                    Array.Clear(binCounts, 0, nBins);
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        int bin = (int)((Unsafe.Add(ref xRef, idx) - min) / range * lastBin);
                        if (bin > lastBin) bin = lastBin;
                        binCounts[bin]++;
                        idx += p;
                    }

                    counts[j] = CountSmoothedPeaks(binCounts, smoothed, nBins);
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    double first = Unsafe.Add(ref xRef, idx);
                    double min = first;
                    double max = first;
                    idx += p;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        if (v < min) min = v;
                        if (v > max) max = v;
                        idx += p;
                    }

                    double range = max - min;
                    if (range < 1e-10)
                    {
                        counts[j] = 1;
                        continue;
                    }

                    Array.Clear(binCounts, 0, nBins);
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        int bin = (int)((Unsafe.Add(ref xRef, idx) - min) / range * lastBin);
                        if (bin > lastBin) bin = lastBin;
                        binCounts[bin]++;
                        idx += p;
                    }

                    counts[j] = CountSmoothedPeaks(binCounts, smoothed, nBins);
                }
            }

            _modalityCounts = counts;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = SelectTopKModalityIndicesSorted(counts, p, numToSelect, _targetModality);
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(binCounts);
            ArrayPool<double>.Shared.Return(smoothed);
        }
    }

    private static int CountSmoothedPeaks(double[] binCounts, double[] smoothed, int nBins)
    {
        int lastBin = nBins - 1;
        smoothed[0] = (binCounts[0] + binCounts[1]) * 0.5;
        double maxSmooth = smoothed[0];
        for (int b = 1; b < lastBin; b++)
        {
            double s = (binCounts[b - 1] + binCounts[b] + binCounts[b + 1]) / 3.0;
            smoothed[b] = s;
            if (s > maxSmooth) maxSmooth = s;
        }
        smoothed[lastBin] = (binCounts[lastBin - 1] + binCounts[lastBin]) * 0.5;
        if (smoothed[lastBin] > maxSmooth) maxSmooth = smoothed[lastBin];

        int peaks = 0;
        for (int b = 1; b < lastBin; b++)
        {
            if (smoothed[b] > smoothed[b - 1] && smoothed[b] > smoothed[b + 1] && smoothed[b] > 0.0)
                peaks++;
        }

        if (peaks == 0 && maxSmooth > 0.0)
            peaks = 1;
        return peaks;
    }

    private static int[] SelectTopKModalityIndicesSorted(int[] counts, int p, int k, int targetModality)
    {
        if (k <= 0)
            return [];

        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heap = new int[k];
        for (int i = 0; i < k; i++)
            heap[i] = i;

        for (int i = (k >> 1) - 1; i >= 0; i--)
            SiftDownWorst(heap, counts, k, i, targetModality);

        for (int j = k; j < p; j++)
        {
            if (IsBetter(counts[j], j, counts[heap[0]], heap[0], targetModality))
            {
                heap[0] = j;
                SiftDownWorst(heap, counts, k, 0, targetModality);
            }
        }

        Array.Sort(heap);
        return heap;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetter(int countA, int idxA, int countB, int idxB, int targetModality)
    {
        int distA = Math.Abs(countA - targetModality);
        int distB = Math.Abs(countB - targetModality);
        if (distA != distB) return distA < distB;
        if (countA != countB) return countA > countB;
        return idxA < idxB;
    }

    private static void SiftDownWorst(int[] heap, int[] counts, int size, int pos, int targetModality)
    {
        int item = heap[pos];
        int itemCount = counts[item];
        int half = size >> 1;

        while (pos < half)
        {
            int child = (pos << 1) + 1;
            int right = child + 1;
            if (right < size && IsBetter(counts[heap[child]], heap[child], counts[heap[right]], heap[right], targetModality))
                child = right;

            if (IsBetter(counts[heap[child]], heap[child], itemCount, item, targetModality))
                break;

            heap[pos] = heap[child];
            pos = child;
        }

        heap[pos] = item;
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        Fit(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ModalitySelector has not been fitted.");

        foreach (int column in _selectedIndices)
        {
            if ((uint)column >= (uint)data.Columns)
                throw new ArgumentOutOfRangeException(nameof(data), $"Selected feature index {column} is outside the input columns [0, {data.Columns}).");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            if (rows == 0 || dstCols == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            int[] cols = _selectedIndices;

            for (int i = 0; i < rows; i++)
            {
                int srcRow = i * srcCols;
                int dstRow = i * dstCols;
                for (int j = 0; j < dstCols; j++)
                    dstSpan[dstRow + j] = srcSpan[srcRow + cols[j]];
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ModalitySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ModalitySelector has not been fitted.");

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
