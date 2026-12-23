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

namespace AiDotNet.Preprocessing.FeatureSelection.Frequency;

/// <summary>
/// Fourier Magnitude based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their spectral energy in the frequency domain,
/// identifying features with strong periodic components.
/// </para>
/// <para><b>For Beginners:</b> The Fourier transform reveals periodic patterns
/// in data. Features with high spectral energy contain strong repeating patterns
/// that may be useful for prediction.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FourierMagnitudeSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _spectralEnergies;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? SpectralEnergies => _spectralEnergies;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FourierMagnitudeSelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        var engine = Engine;

        // master averaged each column with LINQ, which throws on an empty sequence
        if (n == 0 && p > 0)
            throw new InvalidOperationException("Sequence contains no elements");

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, n, p);
            return;
        }

        // Remove the mean (DC component) of every feature
        var centered = FilterStatisticTensorOps.CenterColumns(FilterStatisticTensorOps.AsTensor(data));

        // DFT energy over every positive frequency below Nyquist (k = 1 .. ceil(n/2) - 1, the non-DC bins of
        // numpy.fft.rfft without an even length's Nyquist bin), divided by n
        int frequencies = FilterStatisticTensorOps.PositiveFrequencyCount(n);
        var energies = frequencies > 0
            ? engine.TensorDivideScalar(
                engine.ReduceSum(FilterStatisticTensorOps.ColumnDftPower(centered, frequencies), new[] { 0 }, false),
                NumOps.FromDouble(n))
            : FilterStatisticTensorOps.Filled(new[] { p }, NumOps.Zero);
        _spectralEnergies = energies.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(energies, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        bool isEven = (n & 1) == 0;
        int frequencies = FilterStatisticTensorOps.PositiveFrequencyCount(n);

        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        double[] means = ArrayPool<double>.Shared.Rent(p);
        double[] sumSq = ArrayPool<double>.Shared.Rent(p);
        double[] nyquist = ArrayPool<double>.Shared.Rent(p);
        double[] energies = ArrayPool<double>.Shared.Rent(p);

        try
        {
            if (frequencies == 0)
            {
                Array.Clear(energies, 0, p);
            }
            else
            {
                // Exact O(n * p) Parseval identity for centered DFT positive-frequency energy:
                // (1/n) * sum_{k=1}^{ceil(n/2)-1} |X_k|^2 = 0.5 * (sum c_t^2 - (isEven ? X_{n/2}^2 / n : 0))
                Array.Clear(means, 0, p);
                Array.Clear(sumSq, 0, p);
                Array.Clear(nyquist, 0, p);

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double sign = (i & 1) == 0 ? 1.0 : -1.0;
                    if (isDouble)
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref dData, rowOff + j);
                            means[j] += v;
                            if (isEven) nyquist[j] += sign * v;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref fData, rowOff + j);
                            means[j] += v;
                            if (isEven) nyquist[j] += sign * v;
                        }
                    }
                }

                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                {
                    means[j] *= invN;
                    if (isEven) nyquist[j] *= invN;
                }

                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double sign = (i & 1) == 0 ? 1.0 : -1.0;
                    if (isDouble)
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double c = Unsafe.Add(ref dData, rowOff + j) - means[j];
                            double r = isEven ? c - sign * nyquist[j] : c;
                            sumSq[j] += r * r;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < p; j++)
                        {
                            double c = Unsafe.Add(ref fData, rowOff + j) - means[j];
                            double r = isEven ? c - sign * nyquist[j] : c;
                            sumSq[j] += r * r;
                        }
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    energies[j] = 0.5 * sumSq[j];
                }
            }

            var energyVec = new Vector<T>(p);
            var energySpan = energyVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(energySpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = energies[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(energySpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)energies[j];
            }
            _spectralEnergies = energyVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = Comparer<T>.Default.Compare(energyVec[bIdx], energyVec[aIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                }));
                var selected = new int[numToSelect];
                Array.Copy(order, 0, selected, 0, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(order);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(means);
            ArrayPool<double>.Shared.Return(sumSq);
            ArrayPool<double>.Shared.Return(nyquist);
            ArrayPool<double>.Shared.Return(energies);
        }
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
            throw new InvalidOperationException("FourierMagnitudeSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            return result;
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("FourierMagnitudeSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FourierMagnitudeSelector has not been fitted.");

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
