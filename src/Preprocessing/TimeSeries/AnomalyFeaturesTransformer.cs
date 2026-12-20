using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Preprocessing.TimeSeries;

/// <summary>
/// Computes rolling anomaly detection features for time series data.
/// </summary>
/// <remarks>
/// <para>
/// This transformer calculates features that help identify unusual patterns,
/// including Z-scores, IQR-based outlier detection, CUSUM control charts, and isolation scores.
/// </para>
/// <para><b>For Beginners:</b> Anomaly detection helps find unusual or unexpected values in your data.
///
/// This is useful for:
/// - Fraud detection (unusual transactions)
/// - Equipment failure prediction (abnormal sensor readings)
/// - Quality control (out-of-specification products)
/// - Financial monitoring (unusual market movements)
///
/// The transformer creates several types of anomaly features:
/// - Z-score: How many standard deviations from normal
/// - IQR outliers: Values outside the typical range
/// - CUSUM: Detects gradual shifts in the data
/// - Isolation score: Machine learning-based anomaly scoring
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class AnomalyFeaturesTransformer<T> : TimeSeriesTransformerBase<T>
{
    #region Fields

    /// <summary>
    /// The enabled anomaly features.
    /// </summary>
    private readonly AnomalyFeatures _enabledFeatures;

    /// <summary>
    /// Z-score threshold for anomaly flagging.
    /// </summary>
    private readonly double _zScoreThreshold;

    /// <summary>
    /// IQR multiplier for outlier detection.
    /// </summary>
    private readonly double _iqrMultiplier;

    /// <summary>
    /// CUSUM sensitivity parameter (k).
    /// </summary>
    private readonly double _cusumK;

    /// <summary>
    /// CUSUM decision threshold (h).
    /// </summary>
    private readonly double _cusumH;

    /// <summary>
    /// Cached operation names.
    /// </summary>
    private readonly string[] _operationNames;

    /// <summary>
    /// Random number generator for isolation forest.
    /// </summary>
    private readonly Random _random;

    #endregion

    #region Constructor

    /// <summary>
    /// Creates a new anomaly features transformer with the specified options.
    /// </summary>
    /// <param name="options">Configuration options, or null for defaults.</param>
    public AnomalyFeaturesTransformer(TimeSeriesFeatureOptions? options = null)
        : base(options)
    {
        _enabledFeatures = Options.EnabledAnomalyFeatures;
        _zScoreThreshold = Options.ZScoreThreshold;
        _iqrMultiplier = Options.IqrMultiplier;
        _cusumK = Options.CusumK;
        _cusumH = Options.CusumH;
        _random = RandomHelper.CreateSeededRandom(42); // Fixed seed for reproducibility

        _operationNames = BuildOperationNames();
    }

    #endregion

    #region Properties

    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    #endregion

    #region Core Implementation

    /// <inheritdoc />
    protected override void FitCore(Tensor<T> data)
    {
        // Anomaly features don't need to learn parameters
    }

    /// <inheritdoc />
    protected override Tensor<T> TransformCore(Tensor<T> data)
    {
        int inputTimeSteps = GetTimeSteps(data);
        int inputFeatures = InputFeatureCount;
        int outputFeatures = OutputFeatureCount;

        int outputTimeSteps = GetOutputTimeSteps(inputTimeSteps);
        int startIndex = GetOutputStartIndex();

        if (outputTimeSteps <= 0)
        {
            return new Tensor<T>(new[] { 0, outputFeatures });
        }

        if (data.Rank <= 2
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return TransformCoreFastDouble(data, inputFeatures, outputTimeSteps, outputFeatures, startIndex);
            if (typeof(T) == typeof(float))
                return TransformCoreFastFloat(data, inputFeatures, outputTimeSteps, outputFeatures, startIndex);
        }

        var output = new Tensor<T>(new[] { outputTimeSteps, outputFeatures });

        int maxWindow = GetMaxWindowSize();
        int firstValidIndex = -1;

        for (int outT = 0; outT < outputTimeSteps; outT++)
        {
            int t = outT + startIndex;
            int outputIdx = 0;

            foreach (int windowSize in WindowSizes)
            {
                bool isEdge = IsEdgeRegion(t, windowSize);

                if (isEdge && Options.EdgeHandling == EdgeHandling.NaN)
                {
                    int measuresCount = CountEnabledFeatures() * inputFeatures;
                    for (int i = 0; i < measuresCount; i++)
                    {
                        output[outT, outputIdx++] = GetNaN();
                    }
                    continue;
                }

                if (firstValidIndex < 0 && !IsEdgeRegion(t, maxWindow))
                {
                    firstValidIndex = outT;
                }

                int effectiveWindow = ShouldComputePartialWindows() && isEdge
                    ? GetEffectiveWindowSize(t, windowSize)
                    : windowSize;

                for (int f = 0; f < inputFeatures; f++)
                {
                    var window = ExtractWindow(data, t, f, effectiveWindow);
                    double currentValue = window[^1];
                    ComputeAnomalyFeatures(window, currentValue, output, outT, ref outputIdx);
                }
            }
        }

        if (Options.EdgeHandling == EdgeHandling.ForwardFill && firstValidIndex > 0)
        {
            ApplyForwardFill(output, firstValidIndex);
        }

        return output;
    }

    private Tensor<T> TransformCoreFastDouble(Tensor<T> data, int inputFeatures, int outputTimeSteps, int outputFeatures, int startIndex)
    {
        var output = new Tensor<T>(new[] { outputTimeSteps, outputFeatures });
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));

        int maxWindow = Math.Max(1, GetMaxWindowSize());
        double[] validBuf = ArrayPool<double>.Shared.Rent(maxWindow);
        double[] sortBuf = ArrayPool<double>.Shared.Rent(maxWindow);
        double[] devBuf = ArrayPool<double>.Shared.Rent(maxWindow);
        try
        {
            int firstValidIndex = -1;
            var edgeHandling = Options.EdgeHandling;
            bool computePartial = ShouldComputePartialWindows();
            int featuresPerCell = CountEnabledFeatures();
            int[] windows = WindowSizes;

            for (int outT = 0; outT < outputTimeSteps; outT++)
            {
                int t = outT + startIndex;
                int rowOff = outT * outputFeatures;
                int outCol = 0;

                for (int wi = 0; wi < windows.Length; wi++)
                {
                    int windowSize = windows[wi];
                    bool isEdge = IsEdgeRegion(t, windowSize);
                    if (isEdge && edgeHandling == EdgeHandling.NaN)
                    {
                        int fillCount = featuresPerCell * inputFeatures;
                        for (int i = 0; i < fillCount; i++)
                            Unsafe.Add(ref dst, rowOff + outCol++) = double.NaN;
                        continue;
                    }

                    if (firstValidIndex < 0 && !IsEdgeRegion(t, maxWindow))
                        firstValidIndex = outT;

                    int effectiveWindow = computePartial && isEdge ? GetEffectiveWindowSize(t, windowSize) : windowSize;
                    int actualSize = Math.Max(1, Math.Min(effectiveWindow, t + 1));
                    int startTime = t - actualSize + 1;

                    for (int f = 0; f < inputFeatures; f++)
                    {
                        int n = 0;
                        double sum = 0.0;
                        double minVal = double.PositiveInfinity;
                        double maxVal = double.NegativeInfinity;
                        double currentValue = double.NaN;
                        for (int i = 0; i < actualSize; i++)
                        {
                            int srcT = startTime + i;
                            double v = srcT < 0 ? double.NaN : Unsafe.Add(ref src, srcT * inputFeatures + f);
                            currentValue = v;
                            if (!double.IsNaN(v))
                            {
                                validBuf[n++] = v;
                                sum += v;
                                if (v < minVal) minVal = v;
                                if (v > maxVal) maxVal = v;
                            }
                        }

                        WriteAnomalyFeaturesDouble(validBuf, sortBuf, devBuf, n, sum, minVal, maxVal, currentValue, featuresPerCell, ref dst, rowOff, ref outCol);
                    }
                }
            }

            if (edgeHandling == EdgeHandling.ForwardFill && firstValidIndex > 0)
                ApplyForwardFill(output, firstValidIndex);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(validBuf);
            ArrayPool<double>.Shared.Return(sortBuf);
            ArrayPool<double>.Shared.Return(devBuf);
        }
        return output;
    }

    private Tensor<T> TransformCoreFastFloat(Tensor<T> data, int inputFeatures, int outputTimeSteps, int outputFeatures, int startIndex)
    {
        var output = new Tensor<T>(new[] { outputTimeSteps, outputFeatures });
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));

        int maxWindow = Math.Max(1, GetMaxWindowSize());
        int featuresPerCell = CountEnabledFeatures();
        double[] validBuf = ArrayPool<double>.Shared.Rent(maxWindow);
        double[] sortBuf = ArrayPool<double>.Shared.Rent(maxWindow);
        double[] devBuf = ArrayPool<double>.Shared.Rent(maxWindow);
        double[] outBuf = ArrayPool<double>.Shared.Rent(Math.Max(1, featuresPerCell));
        try
        {
            int firstValidIndex = -1;
            var edgeHandling = Options.EdgeHandling;
            bool computePartial = ShouldComputePartialWindows();
            int[] windows = WindowSizes;
            ref double outBufRef = ref MemoryMarshal.GetReference(outBuf.AsSpan());

            for (int outT = 0; outT < outputTimeSteps; outT++)
            {
                int t = outT + startIndex;
                int rowOff = outT * outputFeatures;
                int outCol = 0;

                for (int wi = 0; wi < windows.Length; wi++)
                {
                    int windowSize = windows[wi];
                    bool isEdge = IsEdgeRegion(t, windowSize);
                    if (isEdge && edgeHandling == EdgeHandling.NaN)
                    {
                        int fillCount = featuresPerCell * inputFeatures;
                        for (int i = 0; i < fillCount; i++)
                            Unsafe.Add(ref dst, rowOff + outCol++) = float.NaN;
                        continue;
                    }

                    if (firstValidIndex < 0 && !IsEdgeRegion(t, maxWindow))
                        firstValidIndex = outT;

                    int effectiveWindow = computePartial && isEdge ? GetEffectiveWindowSize(t, windowSize) : windowSize;
                    int actualSize = Math.Max(1, Math.Min(effectiveWindow, t + 1));
                    int startTime = t - actualSize + 1;

                    for (int f = 0; f < inputFeatures; f++)
                    {
                        int n = 0;
                        double sum = 0.0;
                        double minVal = double.PositiveInfinity;
                        double maxVal = double.NegativeInfinity;
                        double currentValue = double.NaN;
                        for (int i = 0; i < actualSize; i++)
                        {
                            int srcT = startTime + i;
                            double v = srcT < 0 ? double.NaN : (double)Unsafe.Add(ref src, srcT * inputFeatures + f);
                            currentValue = v;
                            if (!double.IsNaN(v))
                            {
                                validBuf[n++] = v;
                                sum += v;
                                if (v < minVal) minVal = v;
                                if (v > maxVal) maxVal = v;
                            }
                        }

                        int tmpCol = 0;
                        WriteAnomalyFeaturesDouble(validBuf, sortBuf, devBuf, n, sum, minVal, maxVal, currentValue, featuresPerCell, ref outBufRef, 0, ref tmpCol);
                        for (int k = 0; k < tmpCol; k++)
                            Unsafe.Add(ref dst, rowOff + outCol++) = (float)outBuf[k];
                    }
                }
            }

            if (edgeHandling == EdgeHandling.ForwardFill && firstValidIndex > 0)
                ApplyForwardFill(output, firstValidIndex);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(validBuf);
            ArrayPool<double>.Shared.Return(sortBuf);
            ArrayPool<double>.Shared.Return(devBuf);
            ArrayPool<double>.Shared.Return(outBuf);
        }
        return output;
    }

    private void WriteAnomalyFeaturesDouble(
        double[] validBuf, double[] sortBuf, double[] devBuf, int n,
        double sum, double minVal, double maxVal, double currentValue, int featuresPerCell,
        ref double dst, int rowOff, ref int outCol)
    {
        if (n < 2)
        {
            for (int i = 0; i < featuresPerCell; i++)
                Unsafe.Add(ref dst, rowOff + outCol++) = double.NaN;
            return;
        }

        var enabled = _enabledFeatures;
        double mean = sum / n;
        double sumSq = 0.0;
        for (int i = 0; i < n; i++)
        {
            double d = validBuf[i] - mean;
            sumSq += d * d;
        }
        double std = Math.Sqrt(sumSq / (n - 1));

        double median = 0.0;
        double mad = 0.0;
        double q1 = 0.0;
        double q3 = 0.0;
        double iqr = 0.0;
        bool needsSort = (enabled & (AnomalyFeatures.ModifiedZScore | AnomalyFeatures.IqrOutlierScore | AnomalyFeatures.IqrOutlierFlag)) != 0;
        if (needsSort)
        {
            Array.Copy(validBuf, 0, sortBuf, 0, n);
            Array.Sort(sortBuf, 0, n);
            median = (n & 1) == 0 ? (sortBuf[(n >> 1) - 1] + sortBuf[n >> 1]) * 0.5 : sortBuf[n >> 1];
            if ((enabled & AnomalyFeatures.ModifiedZScore) != 0)
            {
                for (int i = 0; i < n; i++) devBuf[i] = Math.Abs(validBuf[i] - median);
                Array.Sort(devBuf, 0, n);
                mad = (n & 1) == 0 ? (devBuf[(n >> 1) - 1] + devBuf[n >> 1]) * 0.5 : devBuf[n >> 1];
            }
            if ((enabled & (AnomalyFeatures.IqrOutlierScore | AnomalyFeatures.IqrOutlierFlag)) != 0)
            {
                q1 = SortedPercentileSpan(sortBuf, n, 0.25);
                q3 = SortedPercentileSpan(sortBuf, n, 0.75);
                iqr = q3 - q1;
            }
        }

        double zScore = std > 1e-10 ? (currentValue - mean) / std : 0.0;
        if ((enabled & AnomalyFeatures.ZScore) != 0)
            Unsafe.Add(ref dst, rowOff + outCol++) = zScore;

        if ((enabled & AnomalyFeatures.ZScoreFlag) != 0)
            Unsafe.Add(ref dst, rowOff + outCol++) = Math.Abs(zScore) > _zScoreThreshold ? 1.0 : 0.0;

        if ((enabled & AnomalyFeatures.ModifiedZScore) != 0)
            Unsafe.Add(ref dst, rowOff + outCol++) = mad > 1e-10 ? 0.6745 * (currentValue - median) / mad : 0.0;

        if ((enabled & AnomalyFeatures.IqrOutlierScore) != 0)
        {
            double lowerBound = q1 - _iqrMultiplier * iqr;
            double upperBound = q3 + _iqrMultiplier * iqr;
            double iqrScore = 0.0;
            if (currentValue < lowerBound)
                iqrScore = (lowerBound - currentValue) / (iqr > 1e-10 ? iqr : 1.0);
            else if (currentValue > upperBound)
                iqrScore = (currentValue - upperBound) / (iqr > 1e-10 ? iqr : 1.0);
            Unsafe.Add(ref dst, rowOff + outCol++) = iqrScore;
        }

        if ((enabled & AnomalyFeatures.IqrOutlierFlag) != 0)
        {
            double lowerBound = q1 - _iqrMultiplier * iqr;
            double upperBound = q3 + _iqrMultiplier * iqr;
            Unsafe.Add(ref dst, rowOff + outCol++) = (currentValue < lowerBound || currentValue > upperBound) ? 1.0 : 0.0;
        }

        double cusum = 0.0;
        bool needCusum = (enabled & (AnomalyFeatures.CusumStatistic | AnomalyFeatures.CusumFlag)) != 0;
        // Mirror ComputeCusum exactly: `!(std < 1e-10)` lets a NaN std through (the reference
        // only short-circuits on a finite tiny std), divide rather than multiply by a reciprocal
        // (bit-identical z), and Math.Max so a NaN z propagates to a NaN statistic.
        if (needCusum && !(std < 1e-10))
        {
            double cHigh = 0.0;
            double cLow = 0.0;
            double ck = _cusumK;
            for (int i = 0; i < n; i++)
            {
                double z = (validBuf[i] - mean) / std;
                cHigh = Math.Max(0.0, cHigh + z - ck);
                cLow = Math.Max(0.0, cLow - z - ck);
            }
            cusum = Math.Max(cHigh, cLow);
        }

        if ((enabled & AnomalyFeatures.CusumStatistic) != 0)
            Unsafe.Add(ref dst, rowOff + outCol++) = cusum;

        if ((enabled & AnomalyFeatures.CusumFlag) != 0)
        {
            double threshold = _cusumH * (std > 1e-10 ? std : 1.0);
            Unsafe.Add(ref dst, rowOff + outCol++) = cusum > threshold ? 1.0 : 0.0;
        }

        if ((enabled & AnomalyFeatures.IsolationScore) != 0)
        {
            double isoScore = 0.5;
            double range = maxVal - minVal;
            // `!(... < tol)` matches ComputeIsolationScore: a NaN range (e.g. +Inf - +Inf) is not
            // treated as constant, so the NaN propagates instead of yielding 0.5.
            if (!(Math.Abs(range) < 1e-10))
            {
                double normalized = (currentValue - minVal) / range;
                double distFromCenter = Math.Abs(normalized - 0.5) * 2.0;
                bool curAboveMean = currentValue > mean;
                int sameDir = 0;
                for (int i = 0; i < n; i++)
                {
                    if ((validBuf[i] > mean) == curAboveMean) sameDir++;
                }
                double prop = (double)sameDir / n;
                isoScore = 0.5 + 0.5 * distFromCenter * (1.0 - prop);
                if (isoScore > 1.0) isoScore = 1.0;
                else if (isoScore < 0.0) isoScore = 0.0;
            }
            Unsafe.Add(ref dst, rowOff + outCol++) = isoScore;
        }

        if ((enabled & AnomalyFeatures.PercentileRank) != 0)
        {
            int countBelow = 0;
            for (int i = 0; i < n; i++)
            {
                if (validBuf[i] < currentValue) countBelow++;
            }
            Unsafe.Add(ref dst, rowOff + outCol++) = (double)countBelow / n;
        }
    }

    private static double SortedPercentileSpan(double[] sorted, int n, double percentile)
    {
        if (n == 1) return sorted[0];
        double index = percentile * (n - 1);
        int lower = (int)Math.Floor(index);
        int upper = (int)Math.Ceiling(index);
        if (lower == upper) return sorted[lower];
        return sorted[lower] + (sorted[upper] - sorted[lower]) * (index - lower);
    }

    /// <inheritdoc />
    protected override Tensor<T> TransformParallel(Tensor<T> data)
    {
        int inputTimeSteps = GetTimeSteps(data);
        int inputFeatures = InputFeatureCount;
        int outputFeatures = OutputFeatureCount;

        int outputTimeSteps = GetOutputTimeSteps(inputTimeSteps);
        int startIndex = GetOutputStartIndex();
        int maxWindow = GetMaxWindowSize();

        if (outputTimeSteps <= 0)
        {
            return new Tensor<T>(new[] { 0, outputFeatures });
        }

        var output = new Tensor<T>(new[] { outputTimeSteps, outputFeatures });
        int featuresPerWindow = CountEnabledFeatures();

        int firstValidIndex = -1;
        object lockObj = new object();

        Parallel.For(0, outputTimeSteps, outT =>
        {
            int t = outT + startIndex;
            int outputIdx = 0;

            foreach (int windowSize in WindowSizes)
            {
                bool isEdge = IsEdgeRegion(t, windowSize);

                if (isEdge && Options.EdgeHandling == EdgeHandling.NaN)
                {
                    int measuresCount = featuresPerWindow * inputFeatures;
                    for (int i = 0; i < measuresCount; i++)
                    {
                        output[outT, outputIdx++] = GetNaN();
                    }
                    continue;
                }

                if (!IsEdgeRegion(t, maxWindow))
                {
                    lock (lockObj)
                    {
                        if (firstValidIndex < 0 || outT < firstValidIndex)
                            firstValidIndex = outT;
                    }
                }

                int effectiveWindow = ShouldComputePartialWindows() && isEdge
                    ? GetEffectiveWindowSize(t, windowSize)
                    : windowSize;

                for (int f = 0; f < inputFeatures; f++)
                {
                    var window = ExtractWindow(data, t, f, effectiveWindow);
                    double currentValue = window[^1];
                    int localIdx = outputIdx;
                    ComputeAnomalyFeaturesThreadSafe(window, currentValue, output, outT, localIdx);
                    outputIdx += featuresPerWindow;
                }
            }
        });

        if (Options.EdgeHandling == EdgeHandling.ForwardFill && firstValidIndex > 0)
        {
            ApplyForwardFill(output, firstValidIndex);
        }

        return output;
    }

    #endregion

    #region Feature Naming

    /// <inheritdoc />
    protected override string[] GenerateFeatureNames()
    {
        var names = new List<string>();
        var inputNames = GetInputFeatureNames();
        var sep = GetSeparator();
        var ops = GetOperationNames();

        foreach (int windowSize in WindowSizes)
        {
            foreach (string inputName in inputNames)
            {
                foreach (string op in ops)
                {
                    names.Add($"{inputName}{sep}{op}{sep}{windowSize}");
                }
            }
        }

        return [.. names];
    }

    /// <inheritdoc />
    protected override string[] GetOperationNames()
    {
        return _operationNames;
    }

    private string[] BuildOperationNames()
    {
        var ops = new List<string>();

        if (_enabledFeatures.HasFlag(AnomalyFeatures.ZScore))
            ops.Add("z_score");

        if (_enabledFeatures.HasFlag(AnomalyFeatures.ZScoreFlag))
            ops.Add("z_score_flag");

        if (_enabledFeatures.HasFlag(AnomalyFeatures.ModifiedZScore))
            ops.Add("mod_z_score");

        if (_enabledFeatures.HasFlag(AnomalyFeatures.IqrOutlierScore))
            ops.Add("iqr_score");

        if (_enabledFeatures.HasFlag(AnomalyFeatures.IqrOutlierFlag))
            ops.Add("iqr_flag");

        if (_enabledFeatures.HasFlag(AnomalyFeatures.CusumStatistic))
            ops.Add("cusum");

        if (_enabledFeatures.HasFlag(AnomalyFeatures.CusumFlag))
            ops.Add("cusum_flag");

        if (_enabledFeatures.HasFlag(AnomalyFeatures.IsolationScore))
            ops.Add("isolation_score");

        if (_enabledFeatures.HasFlag(AnomalyFeatures.PercentileRank))
            ops.Add("percentile_rank");

        return [.. ops];
    }

    private int CountEnabledFeatures()
    {
        return _operationNames.Length;
    }

    #endregion

    #region Window Extraction

    private double[] ExtractWindow(Tensor<T> data, int endTime, int feature, int windowSize)
    {
        int actualSize = Math.Min(windowSize, endTime + 1);
        actualSize = Math.Max(1, actualSize);

        int startTime = endTime - actualSize + 1;
        var window = new double[actualSize];

        for (int i = 0; i < actualSize; i++)
        {
            int t = startTime + i;
            window[i] = t < 0 ? double.NaN : NumOps.ToDouble(GetValue(data, t, feature));
        }

        return window;
    }

    #endregion

    #region Anomaly Calculations

    private void ComputeAnomalyFeatures(double[] window, double currentValue, Tensor<T> output, int outT, ref int outputIdx)
    {
        var validValues = window.Where(v => !double.IsNaN(v)).ToArray();

        if (validValues.Length < 2)
        {
            int numFeatures = CountEnabledFeatures();
            for (int i = 0; i < numFeatures; i++)
            {
                output[outT, outputIdx++] = GetNaN();
            }
            return;
        }

        double mean = validValues.Average();
        double std = ComputeStdDev(validValues);
        double median = ComputeMedian(validValues);
        double mad = ComputeMAD(validValues, median);

        // Create a sorted copy for percentile calculations
        // Keep original validValues in temporal order for CUSUM
        var sortedValues = (double[])validValues.Clone();
        Array.Sort(sortedValues);
        double q1 = ComputePercentile(sortedValues, 0.25);
        double q3 = ComputePercentile(sortedValues, 0.75);
        double iqr = q3 - q1;

        // Z-score
        if (_enabledFeatures.HasFlag(AnomalyFeatures.ZScore))
        {
            double zScore = std > 1e-10 ? (currentValue - mean) / std : 0;
            output[outT, outputIdx++] = NumOps.FromDouble(zScore);
        }

        // Z-score flag
        if (_enabledFeatures.HasFlag(AnomalyFeatures.ZScoreFlag))
        {
            double zScore = std > 1e-10 ? (currentValue - mean) / std : 0;
            double flag = Math.Abs(zScore) > _zScoreThreshold ? 1.0 : 0.0;
            output[outT, outputIdx++] = NumOps.FromDouble(flag);
        }

        // Modified Z-score (using MAD)
        if (_enabledFeatures.HasFlag(AnomalyFeatures.ModifiedZScore))
        {
            // Modified Z-score = 0.6745 * (x - median) / MAD
            double modZScore = mad > 1e-10 ? 0.6745 * (currentValue - median) / mad : 0;
            output[outT, outputIdx++] = NumOps.FromDouble(modZScore);
        }

        // IQR outlier score
        if (_enabledFeatures.HasFlag(AnomalyFeatures.IqrOutlierScore))
        {
            double lowerBound = q1 - _iqrMultiplier * iqr;
            double upperBound = q3 + _iqrMultiplier * iqr;
            double iqrScore = 0;

            if (currentValue < lowerBound)
                iqrScore = (lowerBound - currentValue) / (iqr > 1e-10 ? iqr : 1);
            else if (currentValue > upperBound)
                iqrScore = (currentValue - upperBound) / (iqr > 1e-10 ? iqr : 1);

            output[outT, outputIdx++] = NumOps.FromDouble(iqrScore);
        }

        // IQR outlier flag
        if (_enabledFeatures.HasFlag(AnomalyFeatures.IqrOutlierFlag))
        {
            double lowerBound = q1 - _iqrMultiplier * iqr;
            double upperBound = q3 + _iqrMultiplier * iqr;
            double flag = (currentValue < lowerBound || currentValue > upperBound) ? 1.0 : 0.0;
            output[outT, outputIdx++] = NumOps.FromDouble(flag);
        }

        // CUSUM statistic
        if (_enabledFeatures.HasFlag(AnomalyFeatures.CusumStatistic))
        {
            double cusum = ComputeCusum(validValues, mean, std);
            output[outT, outputIdx++] = NumOps.FromDouble(cusum);
        }

        // CUSUM flag
        if (_enabledFeatures.HasFlag(AnomalyFeatures.CusumFlag))
        {
            double cusum = ComputeCusum(validValues, mean, std);
            double threshold = _cusumH * (std > 1e-10 ? std : 1);
            double flag = cusum > threshold ? 1.0 : 0.0;
            output[outT, outputIdx++] = NumOps.FromDouble(flag);
        }

        // Isolation score
        if (_enabledFeatures.HasFlag(AnomalyFeatures.IsolationScore))
        {
            double isolationScore = ComputeIsolationScore(currentValue, validValues);
            output[outT, outputIdx++] = NumOps.FromDouble(isolationScore);
        }

        // Percentile rank
        if (_enabledFeatures.HasFlag(AnomalyFeatures.PercentileRank))
        {
            int countBelow = validValues.Count(v => v < currentValue);
            double percentileRank = (double)countBelow / validValues.Length;
            output[outT, outputIdx++] = NumOps.FromDouble(percentileRank);
        }
    }

    private void ComputeAnomalyFeaturesThreadSafe(double[] window, double currentValue, Tensor<T> output, int outT, int startIdx)
    {
        int outputIdx = startIdx;

        var validValues = window.Where(v => !double.IsNaN(v)).ToArray();

        if (validValues.Length < 2)
        {
            int numFeatures = CountEnabledFeatures();
            for (int i = 0; i < numFeatures; i++)
            {
                output[outT, outputIdx++] = GetNaN();
            }
            return;
        }

        double mean = validValues.Average();
        double std = ComputeStdDev(validValues);
        double median = ComputeMedian(validValues);
        double mad = ComputeMAD(validValues, median);

        var sortedValues = (double[])validValues.Clone();
        Array.Sort(sortedValues);
        double q1 = ComputePercentile(sortedValues, 0.25);
        double q3 = ComputePercentile(sortedValues, 0.75);
        double iqr = q3 - q1;

        if (_enabledFeatures.HasFlag(AnomalyFeatures.ZScore))
        {
            double zScore = std > 1e-10 ? (currentValue - mean) / std : 0;
            output[outT, outputIdx++] = NumOps.FromDouble(zScore);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.ZScoreFlag))
        {
            double zScore = std > 1e-10 ? (currentValue - mean) / std : 0;
            double flag = Math.Abs(zScore) > _zScoreThreshold ? 1.0 : 0.0;
            output[outT, outputIdx++] = NumOps.FromDouble(flag);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.ModifiedZScore))
        {
            double modZScore = mad > 1e-10 ? 0.6745 * (currentValue - median) / mad : 0;
            output[outT, outputIdx++] = NumOps.FromDouble(modZScore);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.IqrOutlierScore))
        {
            double lowerBound = q1 - _iqrMultiplier * iqr;
            double upperBound = q3 + _iqrMultiplier * iqr;
            double iqrScore = 0;

            if (currentValue < lowerBound)
                iqrScore = (lowerBound - currentValue) / (iqr > 1e-10 ? iqr : 1);
            else if (currentValue > upperBound)
                iqrScore = (currentValue - upperBound) / (iqr > 1e-10 ? iqr : 1);

            output[outT, outputIdx++] = NumOps.FromDouble(iqrScore);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.IqrOutlierFlag))
        {
            double lowerBound = q1 - _iqrMultiplier * iqr;
            double upperBound = q3 + _iqrMultiplier * iqr;
            double flag = (currentValue < lowerBound || currentValue > upperBound) ? 1.0 : 0.0;
            output[outT, outputIdx++] = NumOps.FromDouble(flag);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.CusumStatistic))
        {
            double cusum = ComputeCusum(validValues, mean, std);
            output[outT, outputIdx++] = NumOps.FromDouble(cusum);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.CusumFlag))
        {
            double cusum = ComputeCusum(validValues, mean, std);
            double threshold = _cusumH * (std > 1e-10 ? std : 1);
            double flag = cusum > threshold ? 1.0 : 0.0;
            output[outT, outputIdx++] = NumOps.FromDouble(flag);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.IsolationScore))
        {
            double isolationScore = ComputeIsolationScore(currentValue, validValues);
            output[outT, outputIdx++] = NumOps.FromDouble(isolationScore);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.PercentileRank))
        {
            int countBelow = validValues.Count(v => v < currentValue);
            double percentileRank = (double)countBelow / validValues.Length;
            output[outT, outputIdx++] = NumOps.FromDouble(percentileRank);
        }
    }

    #endregion

    #region Incremental Computation

    /// <summary>
    /// Computes anomaly features incrementally from the circular buffer.
    /// </summary>
    protected override T[] ComputeIncrementalFeatures(IncrementalState<T> state, T[] newDataPoint)
    {
        var features = new T[OutputFeatureCount];
        int featureIdx = 0;

        foreach (int windowSize in WindowSizes)
        {
            for (int f = 0; f < InputFeatureCount; f++)
            {
                // Extract window data from the circular buffer
                var windowData = ExtractIncrementalWindow(state, f, windowSize);
                double currentValue = windowData[^1];

                // Compute anomaly features
                ComputeAnomalyFeaturesIncremental(windowData, currentValue, features, ref featureIdx);
            }
        }

        return features;
    }

    /// <summary>
    /// Computes anomaly features for a window of data incrementally.
    /// </summary>
    private void ComputeAnomalyFeaturesIncremental(double[] window, double currentValue, T[] features, ref int featureIdx)
    {
        var validValues = window.Where(v => !double.IsNaN(v)).ToArray();

        if (validValues.Length < 2)
        {
            int numFeatures = CountEnabledFeatures();
            for (int i = 0; i < numFeatures; i++)
            {
                features[featureIdx++] = GetNaN();
            }
            return;
        }

        double mean = validValues.Average();
        double std = ComputeStdDev(validValues);
        double median = ComputeMedian(validValues);
        double mad = ComputeMAD(validValues, median);

        var sortedValues = (double[])validValues.Clone();
        Array.Sort(sortedValues);
        double q1 = ComputePercentile(sortedValues, 0.25);
        double q3 = ComputePercentile(sortedValues, 0.75);
        double iqr = q3 - q1;

        if (_enabledFeatures.HasFlag(AnomalyFeatures.ZScore))
        {
            double zScore = std > 1e-10 ? (currentValue - mean) / std : 0;
            features[featureIdx++] = NumOps.FromDouble(zScore);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.ZScoreFlag))
        {
            double zScore = std > 1e-10 ? (currentValue - mean) / std : 0;
            double flag = Math.Abs(zScore) > _zScoreThreshold ? 1.0 : 0.0;
            features[featureIdx++] = NumOps.FromDouble(flag);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.ModifiedZScore))
        {
            double modZScore = mad > 1e-10 ? 0.6745 * (currentValue - median) / mad : 0;
            features[featureIdx++] = NumOps.FromDouble(modZScore);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.IqrOutlierScore))
        {
            double lowerBound = q1 - _iqrMultiplier * iqr;
            double upperBound = q3 + _iqrMultiplier * iqr;
            double iqrScore = 0;

            if (currentValue < lowerBound)
                iqrScore = (lowerBound - currentValue) / (iqr > 1e-10 ? iqr : 1);
            else if (currentValue > upperBound)
                iqrScore = (currentValue - upperBound) / (iqr > 1e-10 ? iqr : 1);

            features[featureIdx++] = NumOps.FromDouble(iqrScore);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.IqrOutlierFlag))
        {
            double lowerBound = q1 - _iqrMultiplier * iqr;
            double upperBound = q3 + _iqrMultiplier * iqr;
            double flag = (currentValue < lowerBound || currentValue > upperBound) ? 1.0 : 0.0;
            features[featureIdx++] = NumOps.FromDouble(flag);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.CusumStatistic))
        {
            double cusum = ComputeCusum(validValues, mean, std);
            features[featureIdx++] = NumOps.FromDouble(cusum);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.CusumFlag))
        {
            double cusum = ComputeCusum(validValues, mean, std);
            double threshold = _cusumH * (std > 1e-10 ? std : 1);
            double flag = cusum > threshold ? 1.0 : 0.0;
            features[featureIdx++] = NumOps.FromDouble(flag);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.IsolationScore))
        {
            double isolationScore = ComputeIsolationScore(currentValue, validValues);
            features[featureIdx++] = NumOps.FromDouble(isolationScore);
        }

        if (_enabledFeatures.HasFlag(AnomalyFeatures.PercentileRank))
        {
            int countBelow = validValues.Count(v => v < currentValue);
            double percentileRank = (double)countBelow / validValues.Length;
            features[featureIdx++] = NumOps.FromDouble(percentileRank);
        }
    }

    #endregion

    #region Serialization

    /// <summary>
    /// Exports transformer-specific parameters for serialization.
    /// </summary>
    protected override Dictionary<string, object> ExportParameters()
    {
        return new Dictionary<string, object>
        {
            ["EnabledFeatures"] = (int)_enabledFeatures,
            ["ZScoreThreshold"] = _zScoreThreshold,
            ["IqrMultiplier"] = _iqrMultiplier,
            ["CusumK"] = _cusumK,
            ["CusumH"] = _cusumH,
            ["OperationNames"] = _operationNames
        };
    }

    /// <summary>
    /// Imports transformer-specific parameters for validation.
    /// </summary>
    protected override void ImportParameters(Dictionary<string, object> parameters)
    {
        if (parameters.TryGetValue("EnabledFeatures", out var featuresObj))
        {
            int savedFeatures = Convert.ToInt32(featuresObj);
            if (savedFeatures != (int)_enabledFeatures)
            {
                throw new ArgumentException(
                    $"Saved EnabledFeatures ({savedFeatures}) does not match current configuration ({(int)_enabledFeatures}).");
            }
        }
    }

    #endregion

    #region Statistical Helpers

    private static double ComputeStdDev(double[] values)
    {
        if (values.Length < 2) return 0;
        double mean = values.Average();
        double sumSq = values.Select(x => (x - mean) * (x - mean)).Sum();
        return Math.Sqrt(sumSq / (values.Length - 1));
    }

    private static double ComputeMedian(double[] values)
    {
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        int n = sorted.Length;
        return n % 2 == 0
            ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2
            : sorted[n / 2];
    }

    private static double ComputeMAD(double[] values, double median)
    {
        var deviations = values.Select(v => Math.Abs(v - median)).ToArray();
        return ComputeMedian(deviations);
    }

    private static double ComputePercentile(double[] sortedValues, double percentile)
    {
        if (sortedValues.Length == 0) return double.NaN;
        if (sortedValues.Length == 1) return sortedValues[0];

        double index = percentile * (sortedValues.Length - 1);
        int lower = (int)Math.Floor(index);
        int upper = (int)Math.Ceiling(index);

        if (lower == upper)
            return sortedValues[lower];

        return sortedValues[lower] + (sortedValues[upper] - sortedValues[lower]) * (index - lower);
    }

    /// <summary>
    /// Computes two-sided CUSUM statistic.
    /// </summary>
    private double ComputeCusum(double[] values, double mean, double std)
    {
        if (std < 1e-10) return 0;

        double cusumHigh = 0;
        double cusumLow = 0;

        foreach (double value in values)
        {
            double z = (value - mean) / std;
            cusumHigh = Math.Max(0, cusumHigh + z - _cusumK);
            cusumLow = Math.Max(0, cusumLow - z - _cusumK);
        }

        return Math.Max(cusumHigh, cusumLow);
    }

    /// <summary>
    /// Computes a simplified isolation score based on how easily a point can be isolated.
    /// </summary>
    /// <remarks>
    /// This is a simplified version that approximates isolation forest behavior
    /// using the statistical properties of the window rather than building actual trees.
    /// </remarks>
    private double ComputeIsolationScore(double currentValue, double[] values)
    {
        if (values.Length < 2) return 0.5;

        // Calculate isolation score based on deviation from distribution center
        // and how many values would need to be eliminated to isolate this point
        double min = values.Min();
        double max = values.Max();

        if (Math.Abs(max - min) < 1e-10) return 0.5; // No variation

        // Normalize value to [0, 1] range
        double normalized = (currentValue - min) / (max - min);

        // Score based on distance from center (0.5)
        // Points near edges get higher isolation scores
        double distanceFromCenter = Math.Abs(normalized - 0.5) * 2;

        // Count how many values are on the same side as current
        int sameDirection = 0;
        foreach (double v in values)
        {
            if ((currentValue > values.Average()) == (v > values.Average()))
                sameDirection++;
        }

        double proportionOnSameSide = (double)sameDirection / values.Length;

        // Combine factors: isolated points are far from center and have few neighbors
        double isolationScore = 0.5 + 0.5 * distanceFromCenter * (1 - proportionOnSameSide);

        return Math.Min(1.0, Math.Max(0.0, isolationScore));
    }

    #endregion
}
