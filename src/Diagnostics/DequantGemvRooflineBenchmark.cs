using System;
using System.Diagnostics;
using AiDotNet.Validation;

namespace AiDotNet.Diagnostics;

/// <summary>
/// Describes a quantized matrix-vector multiplication (dequant-GEMV) kernel format for roofline analysis.
/// </summary>
public sealed class QuantizedKernelSpec
{
    /// <summary>
    /// Initializes a new instance of <see cref="QuantizedKernelSpec"/>.
    /// </summary>
    /// <param name="formatName">Format identifier (for example, <c>"INT4_Blk64"</c>, <c>"INT2_Blk64"</c>, <c>"FP16_Dense"</c>).</param>
    /// <param name="effectiveBitsPerWeight">Effective bits stored per weight, including codebooks/indices.</param>
    /// <param name="unpackOpsPerWeight">Estimated scalar unpack operations per weight element.</param>
    /// <param name="scaleReadBytesPerRow">Additional per-row scale/zero-point metadata bytes read during GEMV.</param>
    public QuantizedKernelSpec(
        string formatName,
        double effectiveBitsPerWeight,
        double unpackOpsPerWeight,
        double scaleReadBytesPerRow)
    {
        Guard.NotNullOrWhiteSpace(formatName);
        if (double.IsNaN(effectiveBitsPerWeight) || double.IsInfinity(effectiveBitsPerWeight) || effectiveBitsPerWeight <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(effectiveBitsPerWeight), effectiveBitsPerWeight, "effectiveBitsPerWeight must be positive and finite.");
        }
        if (double.IsNaN(unpackOpsPerWeight) || double.IsInfinity(unpackOpsPerWeight) || unpackOpsPerWeight < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(unpackOpsPerWeight), unpackOpsPerWeight, "unpackOpsPerWeight must be non-negative and finite.");
        }
        if (double.IsNaN(scaleReadBytesPerRow) || double.IsInfinity(scaleReadBytesPerRow) || scaleReadBytesPerRow < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(scaleReadBytesPerRow), scaleReadBytesPerRow, "scaleReadBytesPerRow must be non-negative and finite.");
        }

        FormatName = formatName;
        EffectiveBitsPerWeight = effectiveBitsPerWeight;
        UnpackOpsPerWeight = unpackOpsPerWeight;
        ScaleReadBytesPerRow = scaleReadBytesPerRow;
    }

    /// <summary>Gets the format identifier.</summary>
    public string FormatName { get; }

    /// <summary>Gets the effective bits per weight.</summary>
    public double EffectiveBitsPerWeight { get; }

    /// <summary>Gets the unpack instruction count per weight.</summary>
    public double UnpackOpsPerWeight { get; }

    /// <summary>Gets the metadata scale bytes read per output row.</summary>
    public double ScaleReadBytesPerRow { get; }
}

/// <summary>
/// Roofline analysis result for a quantized dequant-GEMV kernel.
/// </summary>
public sealed class RooflineBenchmarkResult
{
    /// <summary>
    /// Initializes a new instance of <see cref="RooflineBenchmarkResult"/>.
    /// </summary>
    public RooflineBenchmarkResult(
        string formatName,
        int outDim,
        int inDim,
        double effectiveBitsPerWeight,
        long bytesReadWeights,
        long bytesReadInputOutput,
        long totalBytesRead,
        double arithmeticIntensityFlopPerByte,
        double measuredMedianMicroseconds,
        double achievedGbPerSec,
        double percentOfPeakBandwidth,
        double theoreticalMinMicroseconds,
        string bottleneckClassification)
    {
        Guard.NotNull(formatName);
        Guard.NotNull(bottleneckClassification);

        FormatName = formatName;
        OutDim = outDim;
        InDim = inDim;
        EffectiveBitsPerWeight = effectiveBitsPerWeight;
        BytesReadWeights = bytesReadWeights;
        BytesReadInputOutput = bytesReadInputOutput;
        TotalBytesRead = totalBytesRead;
        ArithmeticIntensityFlopPerByte = arithmeticIntensityFlopPerByte;
        MeasuredMedianMicroseconds = measuredMedianMicroseconds;
        AchievedGbPerSec = achievedGbPerSec;
        PercentOfPeakBandwidth = percentOfPeakBandwidth;
        TheoreticalMinMicroseconds = theoreticalMinMicroseconds;
        BottleneckClassification = bottleneckClassification;
    }

    /// <summary>Gets the format identifier.</summary>
    public string FormatName { get; }

    /// <summary>Gets the output dimension <c>M</c>.</summary>
    public int OutDim { get; }

    /// <summary>Gets the input dimension <c>N</c>.</summary>
    public int InDim { get; }

    /// <summary>Gets the effective bits per weight.</summary>
    public double EffectiveBitsPerWeight { get; }

    /// <summary>Gets the weight and scale bytes read.</summary>
    public long BytesReadWeights { get; }

    /// <summary>Gets the input and output activation bytes read/written.</summary>
    public long BytesReadInputOutput { get; }

    /// <summary>Gets the total memory traffic in bytes.</summary>
    public long TotalBytesRead { get; }

    /// <summary>Gets the arithmetic intensity in FLOPs per byte.</summary>
    public double ArithmeticIntensityFlopPerByte { get; }

    /// <summary>Gets the raw unscaled median elapsed latency in microseconds.</summary>
    public double MeasuredMedianMicroseconds { get; }

    /// <summary>Gets the achieved effective memory bandwidth in GB/s.</summary>
    public double AchievedGbPerSec { get; }

    /// <summary>Gets the achieved bandwidth as a percentage of the reference peak memory bandwidth.</summary>
    public double PercentOfPeakBandwidth { get; }

    /// <summary>Gets the theoretical bandwidth-limited minimum latency in microseconds.</summary>
    public double TheoreticalMinMicroseconds { get; }

    /// <summary>Gets the roofline bottleneck classification.</summary>
    public string BottleneckClassification { get; }
}

/// <summary>
/// Analytical and raw-<see cref="Stopwatch"/> measured roofline benchmark harness for quantized dequant-GEMV kernels.
/// </summary>
public static class DequantGemvRooflineBenchmark
{
    /// <summary>
    /// Computes exact memory traffic, arithmetic intensity, achieved GB/s, peak bandwidth utilization, and
    /// bottleneck classification for a quantized GEMV kernel against a hardware roofline.
    /// </summary>
    public static RooflineBenchmarkResult EvaluateRoofline(
        QuantizedKernelSpec spec,
        int outDim,
        int inDim,
        double measuredMedianMicroseconds,
        double peakTflopsFp32 = 35.6,
        double peakBandwidthGbPerSec = 936.0)
    {
        Guard.NotNull(spec);
        if (outDim <= 0) throw new ArgumentOutOfRangeException(nameof(outDim), outDim, "outDim must be positive.");
        if (inDim <= 0) throw new ArgumentOutOfRangeException(nameof(inDim), inDim, "inDim must be positive.");
        if (double.IsNaN(measuredMedianMicroseconds) || double.IsInfinity(measuredMedianMicroseconds) || measuredMedianMicroseconds < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(measuredMedianMicroseconds), measuredMedianMicroseconds, "Latency must be non-negative and finite.");
        }
        if (double.IsNaN(peakBandwidthGbPerSec) || double.IsInfinity(peakBandwidthGbPerSec) || peakBandwidthGbPerSec <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(peakBandwidthGbPerSec), peakBandwidthGbPerSec, "peakBandwidthGbPerSec must be positive and finite.");
        }

        long weightBytes = (long)Math.Ceiling((double)outDim * inDim * spec.EffectiveBitsPerWeight / 8.0)
                           + (long)Math.Ceiling(outDim * spec.ScaleReadBytesPerRow);
        long ioBytes = (long)(inDim + outDim) * sizeof(float);
        long totalBytes = weightBytes + ioBytes;

        double totalOps = (double)outDim * inDim * (2.0 + spec.UnpackOpsPerWeight);
        double arithmeticIntensity = totalBytes > 0 ? totalOps / totalBytes : 0.0;

        double achievedGbS = measuredMedianMicroseconds > 0.0
            ? (totalBytes / 1e9) / (measuredMedianMicroseconds / 1e6)
            : 0.0;
        double pctPeak = 100.0 * achievedGbS / peakBandwidthGbPerSec;
        double minUs = (totalBytes / 1e9) / peakBandwidthGbPerSec * 1e6;

        double ridgePoint = (peakTflopsFp32 * 1000.0) / peakBandwidthGbPerSec;
        string bottleneck = arithmeticIntensity > ridgePoint
            ? "COMPUTE_OR_UNPACK_BOUND"
            : (pctPeak >= 65.0 ? "MEMORY_BANDWIDTH_BOUND" : "UNPACK_LATENCY_OR_OCCUPANCY_BOUND");

        return new RooflineBenchmarkResult(
            spec.FormatName,
            outDim,
            inDim,
            spec.EffectiveBitsPerWeight,
            weightBytes,
            ioBytes,
            totalBytes,
            arithmeticIntensity,
            measuredMedianMicroseconds,
            achievedGbS,
            pctPeak,
            minUs,
            bottleneck);
    }

    /// <summary>
    /// Runs a live CPU raw <see cref="Stopwatch.GetTimestamp"/> packed 2-bit dequant-GEMV micro-benchmark and
    /// returns its roofline metrics.
    /// </summary>
    /// <param name="outDim">Number of output rows (must be positive).</param>
    /// <param name="inDim">Number of input columns (must be positive and divisible by 4).</param>
    /// <param name="iterations">Number of timed iterations (must be positive).</param>
    /// <param name="peakBandwidthGbPerSec">Reference peak memory bandwidth in GB/s for utilization reporting.</param>
    /// <returns>The measured roofline benchmark result.</returns>
    public static RooflineBenchmarkResult MeasureCpuInt2Gemv(
        int outDim = 1024,
        int inDim = 1024,
        int iterations = 15,
        double peakBandwidthGbPerSec = 50.0)
    {
        if (outDim <= 0) throw new ArgumentOutOfRangeException(nameof(outDim), outDim, "outDim must be positive.");
        if (inDim <= 0 || (inDim & 3) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(inDim), inDim, "inDim must be positive and a multiple of 4.");
        }
        if (iterations <= 0) throw new ArgumentOutOfRangeException(nameof(iterations), iterations, "iterations must be positive.");

        int packedBytes = (outDim * inDim) / 4;
        var packedInt2 = new byte[packedBytes];
        var x = new float[inDim];
        var y = new float[outDim];
        var scales = new float[outDim];

        var rng = new Random(101);
        rng.NextBytes(packedInt2);
        for (int j = 0; j < inDim; j++) x[j] = (float)(rng.NextDouble() - 0.5);
        for (int i = 0; i < outDim; i++) scales[i] = 0.02f;

        // Warmup pass.
        RunCpuInt2Gemv(packedInt2, scales, x, y, outDim, inDim);

        var ticks = new long[iterations];
        for (int it = 0; it < iterations; it++)
        {
            long t0 = Stopwatch.GetTimestamp();
            RunCpuInt2Gemv(packedInt2, scales, x, y, outDim, inDim);
            ticks[it] = Stopwatch.GetTimestamp() - t0;
        }

        Array.Sort(ticks);
        double medianUs = ticks[iterations / 2] * (1_000_000.0 / Stopwatch.Frequency);

        var spec = new QuantizedKernelSpec(
            "INT2_Packed_CPU",
            effectiveBitsPerWeight: 2.0,
            unpackOpsPerWeight: 3.5,
            scaleReadBytesPerRow: sizeof(float));

        return EvaluateRoofline(spec, outDim, inDim, medianUs, peakTflopsFp32: 1.0, peakBandwidthGbPerSec: peakBandwidthGbPerSec);
    }

    private static void RunCpuInt2Gemv(byte[] packed, float[] scales, float[] x, float[] y, int outDim, int inDim)
    {
        int bytesPerRow = inDim >> 2;
        for (int r = 0; r < outDim; r++)
        {
            int rowOff = r * bytesPerRow;
            float acc = 0.0f;
            for (int b = 0; b < bytesPerRow; b++)
            {
                byte p = packed[rowOff + b];
                int c = b << 2;
                acc += ((p & 3) - 1.5f) * x[c]
                     + (((p >> 2) & 3) - 1.5f) * x[c + 1]
                     + (((p >> 4) & 3) - 1.5f) * x[c + 2]
                     + (((p >> 6) & 3) - 1.5f) * x[c + 3];
            }
            y[r] = acc * scales[r];
        }
    }
}
