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
/// Power Spectral Density based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their power spectral density, identifying features
/// with concentrated power in specific frequency bands.
/// </para>
/// <para><b>For Beginners:</b> Power spectral density shows how signal power
/// is distributed across frequencies. Features with high spectral density
/// ratios have power concentrated in meaningful frequency ranges.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PowerSpectralDensitySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _lowFreqCutoff;
    private readonly double _highFreqCutoff;

    private Vector<T>? _psdScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double LowFreqCutoff => _lowFreqCutoff;
    public double HighFreqCutoff => _highFreqCutoff;
    public Vector<T>? PSDScores => _psdScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public PowerSpectralDensitySelector(
        int nFeaturesToSelect = 10,
        double lowFreqCutoff = 0.0,
        double highFreqCutoff = 0.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _lowFreqCutoff = lowFreqCutoff;
        _highFreqCutoff = highFreqCutoff;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;

        // Periodogram over every positive frequency below Nyquist (k = 1 .. ceil(n/2) - 1, the non-DC bins of
        // numpy.fft.rfft without an even length's Nyquist bin)
        int frequencies = FilterStatisticTensorOps.PositiveFrequencyCount(n);
        Tensor<T> scores;
        if (frequencies == 0)
        {
            scores = FilterStatisticTensorOps.Filled(new[] { p }, NumOps.Zero);
        }
        else
        {
            // Apply Hann window w[i] = 0.5 (1 - cos(2 pi i / (n - 1)))
            var window = engine.TensorMultiplyScalar(
                PreprocessingTensorOps.OneMinus(engine.TensorCos(engine.TensorMultiplyScalar(
                    engine.TensorArange<T>(0, n, 1), NumOps.FromDouble(2 * Math.PI / (n - 1))))),
                NumOps.FromDouble(0.5));
            var windowed = engine.TensorMultiply(
                FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.ColumnBroadcast(window, p));

            // Power |X_k|^2 / n of every frequency ([frequencies, p])
            var power = engine.TensorDivideScalar(
                FilterStatisticTensorOps.ColumnDftPower(windowed, frequencies), NumOps.FromDouble(n));
            var totalPower = engine.ReduceSum(power, new[] { 0 }, false);

            // Power inside the [lowFreqCutoff n, highFreqCutoff n] frequency band
            int lowIdx = (int)(_lowFreqCutoff * n);
            int highIdx = (int)(_highFreqCutoff * n);
            int first = Math.Max(1, lowIdx);
            int last = Math.Min(frequencies, highIdx);
            var bandPower = last >= first
                ? engine.ReduceSum(
                    engine.TensorIndexSelect(
                        power, new Tensor<int>(Enumerable.Range(first - 1, last - first + 1).ToArray(), new[] { last - first + 1 }), 0),
                    new[] { 0 }, false)
                : FilterStatisticTensorOps.Filled(new[] { p }, NumOps.Zero);

            // Score is ratio of band power to total power
            scores = FilterStatisticTensorOps.GuardedDivide(bandPower, totalPower, 1e-10, NumOps.Zero);
        }

        _psdScores = scores.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, int n, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        int frequencies = FilterStatisticTensorOps.PositiveFrequencyCount(n);

        if (p == 0)
        {
            _psdScores = scoresVec;
            _selectedIndices = Array.Empty<int>();
            return true;
        }

        if (frequencies == 0)
        {
            scoresArr.Clear();
            _psdScores = scoresVec;
            _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
            return true;
        }

        int lowIdx = (int)(_lowFreqCutoff * n);
        int highIdx = (int)(_highFreqCutoff * n);
        int first = Math.Max(1, lowIdx);
        int last = Math.Min(frequencies, highIdx);
        int bandCount = last >= first ? (last - first + 1) : 0;

        if (bandCount == 0)
        {
            scoresArr.Clear();
            _psdScores = scoresVec;
            _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
            return true;
        }

        bool fullBand = (first == 1 && last == frequencies);
        bool useComplement = !fullBand && (bandCount > (frequencies - bandCount));
        int evalBins = fullBand ? 0 : (useComplement ? (frequencies - bandCount) : bandCount);

        var dataSpan = data.AsSpan();
        double[] windowPool = ArrayPool<double>.Shared.Rent(n);
        double[] colPool = ArrayPool<double>.Shared.Rent(n);
        double[]? coeffPool = evalBins > 0 ? ArrayPool<double>.Shared.Rent(evalBins) : null;

        try
        {
            double invNm1 = 2.0 * Math.PI / (n - 1);
            for (int i = 0; i < n; i++)
            {
                windowPool[i] = 0.5 * (1.0 - Math.Cos(invNm1 * i));
            }

            if (coeffPool is not null)
            {
                double twoPiOverN = 2.0 * Math.PI / n;
                int idx = 0;
                if (useComplement)
                {
                    for (int k = 1; k < first; k++)
                    {
                        coeffPool[idx++] = 2.0 * Math.Cos(twoPiOverN * k);
                    }

                    for (int k = last + 1; k <= frequencies; k++)
                    {
                        coeffPool[idx++] = 2.0 * Math.Cos(twoPiOverN * k);
                    }
                }
                else
                {
                    for (int k = first; k <= last; k++)
                    {
                        coeffPool[idx++] = 2.0 * Math.Cos(twoPiOverN * k);
                    }
                }
            }

            bool isEven = (n & 1) == 0;
            double invN = 1.0 / n;

            if (isDouble)
            {
                ref double dataRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double scoreRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double sumSq = 0.0;
                    double dc = 0.0;
                    double nyq = 0.0;

                    for (int i = 0; i < n; i++)
                    {
                        double wv = Unsafe.Add(ref dataRef, i * p + j) * windowPool[i];
                        colPool[i] = wv;
                        sumSq += wv * wv;
                        dc += wv;
                        if (isEven)
                        {
                            nyq += (i & 1) == 0 ? wv : -wv;
                        }
                    }

                    double totalPower = 0.5 * (
                        sumSq - dc * (dc * invN)
                        - (isEven ? nyq * (nyq * invN) : 0.0));
                    if (totalPower <= 1e-10)
                    {
                        Unsafe.Add(ref scoreRef, j) = 0.0;
                        continue;
                    }

                    if (fullBand)
                    {
                        Unsafe.Add(ref scoreRef, j) = 1.0;
                        continue;
                    }

                    double evalPower = 0.0;
                    if (coeffPool is not null)
                    {
                        for (int b = 0; b < evalBins; b++)
                        {
                            double coeff = coeffPool[b];
                            double s1 = 0.0;
                            double s2 = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double s0 = colPool[i] + coeff * s1 - s2;
                                s2 = s1;
                                s1 = s0;
                            }

                            evalPower += (s1 * s1 + s2 * s2 - coeff * s1 * s2) * invN;
                        }
                    }

                    double bandPower = useComplement ? Math.Max(0.0, totalPower - evalPower) : evalPower;
                    Unsafe.Add(ref scoreRef, j) = bandPower / totalPower;
                }
            }
            else
            {
                ref float dataRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float scoreRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double sumSq = 0.0;
                    double dc = 0.0;
                    double nyq = 0.0;

                    for (int i = 0; i < n; i++)
                    {
                        double wv = Unsafe.Add(ref dataRef, i * p + j) * windowPool[i];
                        colPool[i] = wv;
                        sumSq += wv * wv;
                        dc += wv;
                        if (isEven)
                        {
                            nyq += (i & 1) == 0 ? wv : -wv;
                        }
                    }

                    double totalPower = 0.5 * (
                        sumSq - dc * (dc * invN)
                        - (isEven ? nyq * (nyq * invN) : 0.0));
                    if (totalPower <= 1e-10)
                    {
                        Unsafe.Add(ref scoreRef, j) = 0f;
                        continue;
                    }

                    if (fullBand)
                    {
                        Unsafe.Add(ref scoreRef, j) = 1f;
                        continue;
                    }

                    double evalPower = 0.0;
                    if (coeffPool is not null)
                    {
                        for (int b = 0; b < evalBins; b++)
                        {
                            double coeff = coeffPool[b];
                            double s1 = 0.0;
                            double s2 = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double s0 = colPool[i] + coeff * s1 - s2;
                                s2 = s1;
                                s1 = s0;
                            }

                            evalPower += (s1 * s1 + s2 * s2 - coeff * s1 * s2) * invN;
                        }
                    }

                    double bandPower = useComplement ? Math.Max(0.0, totalPower - evalPower) : evalPower;
                    Unsafe.Add(ref scoreRef, j) = (float)(bandPower / totalPower);
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(windowPool);
            ArrayPool<double>.Shared.Return(colPool);
            if (coeffPool is not null)
            {
                ArrayPool<double>.Shared.Return(coeffPool);
            }
        }

        _psdScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static int[] SelectTopKDirect(Vector<T> scores, int k)
    {
        int p = scores.Length;
        if (k <= 0 || p == 0)
        {
            return Array.Empty<int>();
        }

        var idx = ArrayPool<int>.Shared.Rent(p);
        var vals = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var span = scores.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }

            Array.Sort(idx, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vals[b].CompareTo(vals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var result = new int[k];
            Array.Copy(idx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(vals);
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
            throw new InvalidOperationException("PowerSpectralDensitySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)srcCols)
                    throw new ArgumentOutOfRangeException(nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }

            return result;
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("PowerSpectralDensitySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PowerSpectralDensitySelector has not been fitted.");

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
