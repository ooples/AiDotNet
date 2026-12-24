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

namespace AiDotNet.Preprocessing.FeatureSelection.TimeSeries;

/// <summary>
/// Seasonality-based feature selection for time series data.
/// </summary>
/// <remarks>
/// <para>
/// Seasonality feature selection identifies features with periodic patterns at specified
/// frequencies. It uses spectral analysis to detect features with strong seasonal
/// components, which can be valuable for forecasting cyclical phenomena.
/// </para>
/// <para><b>For Beginners:</b> Many real-world patterns repeat: daily traffic peaks,
/// monthly sales cycles, yearly temperature changes. This method finds features that
/// have such repeating patterns. It uses frequency analysis (like detecting musical
/// notes in sound) to identify periodic behavior in data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SeasonalityFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int[] _seasonalPeriods;

    private Vector<T>? _seasonalityScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int[] SeasonalPeriods => _seasonalPeriods;
    public Vector<T>? SeasonalityScores => _seasonalityScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SeasonalityFS(
        int nFeaturesToSelect = 10,
        int[]? seasonalPeriods = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _seasonalPeriods = seasonalPeriods ?? [7, 12, 24, 52]; // Common periods: weekly, monthly, hourly, yearly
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

        // Centre every column and compute its population variance
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var variance = SelectorTensorOps.ColumnMeanOfSquares(centered, n);
        var varying = PreprocessingTensorOps.AtLeast(variance, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var safeVariance = Engine.TensorWhere(varying, variance, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));

        // Spectral power |sum_t (x_t - mean) e^(-2 pi i t / period)|^2 / n^2 at each usable seasonal period
        var periods = _seasonalPeriods.Where(period => period >= 2 && period <= n / 2).ToArray();
        var maxPower = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (periods.Length > 0)
        {
            var frequencies = Engine.TensorReciprocal(new Tensor<int>(periods, new[] { periods.Length }).Cast<T>());
            var power = SelectorTensorOps.FrequencyPowerPerSquaredLength(centered, frequencies);
            maxPower = Engine.TensorMax(PreprocessingTensorOps.ColumnMax(power), NumOps.Zero);
        }

        // Normalize by variance to get proportion of variance explained
        var scores = SelectorTensorOps.ZeroUnless(varying,
            Engine.TensorDivide(Engine.TensorMultiplyScalar(maxPower, NumOps.FromDouble(2)), safeVariance));
        _seasonalityScores = scores.ToVector();

        // Select top features by seasonality score
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        int halfN = n / 2;
        int usableCount = 0;
        for (int idx = 0; idx < _seasonalPeriods.Length; idx++)
        {
            int per = _seasonalPeriods[idx];
            if (per >= 2 && per <= halfN)
                usableCount++;
        }

        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        double[] cosTable = usableCount > 0 ? ArrayPool<double>.Shared.Rent(usableCount * n) : Array.Empty<double>();
        double[] sinTable = usableCount > 0 ? ArrayPool<double>.Shared.Rent(usableCount * n) : Array.Empty<double>();

        try
        {
            if (usableCount > 0)
            {
                int slot = 0;
                for (int idx = 0; idx < _seasonalPeriods.Length; idx++)
                {
                    int per = _seasonalPeriods[idx];
                    if (per < 2 || per > halfN)
                        continue;

                    double omega = 2.0 * Math.PI / per;
                    int rowBase = slot * n;
                    for (int t = 0; t < n; t++)
                    {
                        double angle = omega * t;
                        cosTable[rowBase + t] = Math.Cos(angle);
                        sinTable[rowBase + t] = Math.Sin(angle);
                    }
                    slot++;
                }
            }

            var dataSpan = data.AsSpan();
            double invN = 1.0 / n;
            double invN2 = invN * invN;
            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    double sum = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colBuf[i] = v;
                        sum += v;
                        idx += p;
                    }

                    double mean = sum * invN;
                    double sumSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = colBuf[i] - mean;
                        colBuf[i] = d;
                        sumSq += d * d;
                    }

                    double variance = sumSq * invN;
                    double sc = 0.0;
                    if (variance >= 1e-10 && usableCount > 0)
                    {
                        double maxPow = 0.0;
                        for (int k = 0; k < usableCount; k++)
                        {
                            int rowBase = k * n;
                            double re = 0.0;
                            double im = 0.0;
                            for (int t = 0; t < n; t++)
                            {
                                double xt = colBuf[t];
                                re += xt * cosTable[rowBase + t];
                                im += xt * sinTable[rowBase + t];
                            }
                            double pow = (re * re + im * im) * invN2;
                            if (pow > maxPow)
                                maxPow = pow;
                        }
                        sc = (2.0 * maxPow) / variance;
                    }

                    scores[j] = sc;
                    Unsafe.Add(ref dstRef, j) = sc;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    double sum = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        colBuf[i] = v;
                        sum += v;
                        idx += p;
                    }

                    double mean = sum * invN;
                    double sumSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double d = colBuf[i] - mean;
                        colBuf[i] = d;
                        sumSq += d * d;
                    }

                    double variance = sumSq * invN;
                    double sc = 0.0;
                    if (variance >= 1e-10 && usableCount > 0)
                    {
                        double maxPow = 0.0;
                        for (int k = 0; k < usableCount; k++)
                        {
                            int rowBase = k * n;
                            double re = 0.0;
                            double im = 0.0;
                            for (int t = 0; t < n; t++)
                            {
                                double xt = colBuf[t];
                                re += xt * cosTable[rowBase + t];
                                im += xt * sinTable[rowBase + t];
                            }
                            double pow = (re * re + im * im) * invN2;
                            if (pow > maxPow)
                                maxPow = pow;
                        }
                        sc = (2.0 * maxPow) / variance;
                    }

                    scores[j] = sc;
                    Unsafe.Add(ref dstRef, j) = (float)sc;
                }
            }

            _seasonalityScores = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scores);
            if (usableCount > 0)
            {
                ArrayPool<double>.Shared.Return(cosTable);
                ArrayPool<double>.Shared.Return(sinTable);
            }
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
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
            SiftDownWorst(heap, scores, k, i);

        for (int j = k; j < p; j++)
        {
            if (IsBetter(scores[j], j, scores[heap[0]], heap[0]))
            {
                heap[0] = j;
                SiftDownWorst(heap, scores, k, 0);
            }
        }

        Array.Sort(heap);
        return heap;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetter(double scoreA, int idxA, double scoreB, int idxB)
    {
        if (double.IsNaN(scoreA))
            return double.IsNaN(scoreB) && idxA < idxB;
        if (double.IsNaN(scoreB))
            return true;
        return scoreA > scoreB || (scoreA == scoreB && idxA < idxB);
    }

    private static void SiftDownWorst(int[] heap, double[] scores, int size, int pos)
    {
        int item = heap[pos];
        double itemScore = scores[item];
        int half = size >> 1;

        while (pos < half)
        {
            int child = (pos << 1) + 1;
            int right = child + 1;
            if (right < size && IsBetter(scores[heap[child]], heap[child], scores[heap[right]], heap[right]))
                child = right;

            if (IsBetter(scores[heap[child]], heap[child], itemScore, item))
                break;

            heap[pos] = heap[child];
            pos = child;
        }

        heap[pos] = item;
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SeasonalityFS has not been fitted.");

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
        throw new NotSupportedException("SeasonalityFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SeasonalityFS has not been fitted.");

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
