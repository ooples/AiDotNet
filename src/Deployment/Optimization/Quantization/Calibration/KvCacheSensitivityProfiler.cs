using System;
using System.Collections.Generic;
using AiDotNet.Validation;

namespace AiDotNet.Deployment.Optimization.Quantization.Calibration;

/// <summary>
/// Per-head K-cache and V-cache quantization sensitivity measurements for a single attention layer.
/// </summary>
public sealed class KvHeadSensitivity
{
    /// <summary>
    /// Initializes a new instance of <see cref="KvHeadSensitivity"/>.
    /// </summary>
    public KvHeadSensitivity(
        int layerIdx,
        int headIdx,
        double keyDeltaKlInt4,
        double keyDeltaKlInt2,
        double valDeltaKlInt4,
        double valDeltaKlInt2,
        double keyRhtInt4RelMse,
        double valRhtInt4RelMse)
    {
        LayerIdx = layerIdx;
        HeadIdx = headIdx;
        KeyDeltaKlInt4 = keyDeltaKlInt4;
        KeyDeltaKlInt2 = keyDeltaKlInt2;
        ValDeltaKlInt4 = valDeltaKlInt4;
        ValDeltaKlInt2 = valDeltaKlInt2;
        KeyRhtInt4RelMse = keyRhtInt4RelMse;
        ValRhtInt4RelMse = valRhtInt4RelMse;
    }

    /// <summary>Gets the zero-based layer index.</summary>
    public int LayerIdx { get; }

    /// <summary>Gets the zero-based KV head index.</summary>
    public int HeadIdx { get; }

    /// <summary>Gets the estimated Key-cache KL increase under INT4 quantization.</summary>
    public double KeyDeltaKlInt4 { get; }

    /// <summary>Gets the estimated Key-cache KL increase under INT2 quantization.</summary>
    public double KeyDeltaKlInt2 { get; }

    /// <summary>Gets the estimated Value-cache KL increase under INT4 quantization.</summary>
    public double ValDeltaKlInt4 { get; }

    /// <summary>Gets the estimated Value-cache KL increase under INT2 quantization.</summary>
    public double ValDeltaKlInt2 { get; }

    /// <summary>Gets the Key-cache randomized-Hadamard INT4 relative MSE.</summary>
    public double KeyRhtInt4RelMse { get; }

    /// <summary>Gets the Value-cache randomized-Hadamard INT4 relative MSE.</summary>
    public double ValRhtInt4RelMse { get; }
}

/// <summary>
/// Aggregated K-cache and V-cache quantization sensitivity for one attention layer.
/// </summary>
public sealed class KvLayerSensitivity
{
    /// <summary>
    /// Initializes a new instance of <see cref="KvLayerSensitivity"/>.
    /// </summary>
    public KvLayerSensitivity(
        int layerIdx,
        int kvHeads,
        int headDim,
        double keyDeltaKlFp16,
        double keyDeltaKlInt4,
        double keyDeltaKlInt2,
        double valDeltaKlFp16,
        double valDeltaKlInt4,
        double valDeltaKlInt2,
        IReadOnlyList<KvHeadSensitivity> heads)
    {
        Guard.NotNull(heads);
        LayerIdx = layerIdx;
        KvHeads = kvHeads;
        HeadDim = headDim;
        KeyDeltaKlFp16 = keyDeltaKlFp16;
        KeyDeltaKlInt4 = keyDeltaKlInt4;
        KeyDeltaKlInt2 = keyDeltaKlInt2;
        ValDeltaKlFp16 = valDeltaKlFp16;
        ValDeltaKlInt4 = valDeltaKlInt4;
        ValDeltaKlInt2 = valDeltaKlInt2;
        Heads = heads;
    }

    /// <summary>Gets the zero-based layer index.</summary>
    public int LayerIdx { get; }

    /// <summary>Gets the number of KV attention heads in this layer.</summary>
    public int KvHeads { get; }

    /// <summary>Gets the per-head hidden dimension.</summary>
    public int HeadDim { get; }

    /// <summary>Gets the Key-cache KL increase at FP16.</summary>
    public double KeyDeltaKlFp16 { get; }

    /// <summary>Gets the Key-cache KL increase at INT4.</summary>
    public double KeyDeltaKlInt4 { get; }

    /// <summary>Gets the Key-cache KL increase at INT2.</summary>
    public double KeyDeltaKlInt2 { get; }

    /// <summary>Gets the Value-cache KL increase at FP16.</summary>
    public double ValDeltaKlFp16 { get; }

    /// <summary>Gets the Value-cache KL increase at INT4.</summary>
    public double ValDeltaKlInt4 { get; }

    /// <summary>Gets the Value-cache KL increase at INT2.</summary>
    public double ValDeltaKlInt2 { get; }

    /// <summary>Gets the per-head sensitivity breakdown.</summary>
    public IReadOnlyList<KvHeadSensitivity> Heads { get; }
}

/// <summary>
/// Assigned mixed-precision bit widths for one layer's Key and Value caches.
/// </summary>
public sealed class KvLayerBitAssignment
{
    /// <summary>
    /// Initializes a new instance of <see cref="KvLayerBitAssignment"/>.
    /// </summary>
    public KvLayerBitAssignment(
        int layerIdx,
        int keyBits,
        int valBits,
        double keyBytes,
        double valBytes,
        double layerDeltaKl)
    {
        LayerIdx = layerIdx;
        KeyBits = keyBits;
        ValBits = valBits;
        KeyBytes = keyBytes;
        ValBytes = valBytes;
        LayerDeltaKl = layerDeltaKl;
    }

    /// <summary>Gets the zero-based layer index.</summary>
    public int LayerIdx { get; }

    /// <summary>Gets the assigned bit width for the Key cache (2, 4, or 16).</summary>
    public int KeyBits { get; }

    /// <summary>Gets the assigned bit width for the Value cache (2, 4, or 16).</summary>
    public int ValBits { get; }

    /// <summary>Gets the allocated Key-cache byte footprint.</summary>
    public double KeyBytes { get; }

    /// <summary>Gets the allocated Value-cache byte footprint.</summary>
    public double ValBytes { get; }

    /// <summary>Gets the total layer KL distortion for this assignment.</summary>
    public double LayerDeltaKl { get; }
}

/// <summary>
/// Exact mixed-precision KV-cache allocation plan under a hard byte budget.
/// </summary>
public sealed class KvCacheBudgetPlan
{
    /// <summary>
    /// Initializes a new instance of <see cref="KvCacheBudgetPlan"/>.
    /// </summary>
    public KvCacheBudgetPlan(
        string modelName,
        int contextLength,
        double budgetBytes,
        double assignedBytes,
        double optimalTotalDeltaKl,
        double uniformFp16Bytes,
        double uniformInt4Bytes,
        double uniformInt4DeltaKl,
        double uniformInt2Bytes,
        double uniformInt2DeltaKl,
        double reductionVsUniformInt4Pct,
        double reductionVsUniformInt2Pct,
        IReadOnlyList<KvLayerBitAssignment> assignments)
    {
        Guard.NotNull(modelName);
        Guard.NotNull(assignments);

        ModelName = modelName;
        ContextLength = contextLength;
        BudgetBytes = budgetBytes;
        AssignedBytes = assignedBytes;
        OptimalTotalDeltaKl = optimalTotalDeltaKl;
        UniformFp16Bytes = uniformFp16Bytes;
        UniformInt4Bytes = uniformInt4Bytes;
        UniformInt4DeltaKl = uniformInt4DeltaKl;
        UniformInt2Bytes = uniformInt2Bytes;
        UniformInt2DeltaKl = uniformInt2DeltaKl;
        ReductionVsUniformInt4Pct = reductionVsUniformInt4Pct;
        ReductionVsUniformInt2Pct = reductionVsUniformInt2Pct;
        Assignments = assignments;
    }

    /// <summary>Gets the model identifier.</summary>
    public string ModelName { get; }

    /// <summary>Gets the target context length in tokens.</summary>
    public int ContextLength { get; }

    /// <summary>Gets the hard KV-cache byte budget.</summary>
    public double BudgetBytes { get; }

    /// <summary>Gets the total bytes assigned by the optimal plan.</summary>
    public double AssignedBytes { get; }

    /// <summary>Gets the optimal total KL distortion.</summary>
    public double OptimalTotalDeltaKl { get; }

    /// <summary>Gets the uniform FP16 KV-cache byte footprint.</summary>
    public double UniformFp16Bytes { get; }

    /// <summary>Gets the uniform INT4 KV-cache byte footprint.</summary>
    public double UniformInt4Bytes { get; }

    /// <summary>Gets the uniform INT4 total KL distortion.</summary>
    public double UniformInt4DeltaKl { get; }

    /// <summary>Gets the uniform INT2 KV-cache byte footprint.</summary>
    public double UniformInt2Bytes { get; }

    /// <summary>Gets the uniform INT2 total KL distortion.</summary>
    public double UniformInt2DeltaKl { get; }

    /// <summary>Gets the percentage distortion reduction compared to uniform INT4.</summary>
    public double ReductionVsUniformInt4Pct { get; }

    /// <summary>Gets the percentage distortion reduction compared to uniform INT2.</summary>
    public double ReductionVsUniformInt2Pct { get; }

    /// <summary>Gets the per-layer (Key, Value) bit assignments.</summary>
    public IReadOnlyList<KvLayerBitAssignment> Assignments { get; }
}

/// <summary>
/// Per-layer and per-head Key-vs-Value quantization sensitivity profiler and exact mixed-precision KV-cache
/// budget allocator for multi-head and grouped-query attention (MHA/GQA) transformers.
/// </summary>
public static class KvCacheSensitivityProfiler
{
    private const int HadamardBlockSize = 16;
    private const int QuantGroupSize = 64;

    /// <summary>
    /// Computes the byte footprint of a single Key or Value cache tensor for a given precision, including
    /// block-64 FP16 scale overhead (+0.25 bits per element) for sub-byte formats.
    /// </summary>
    public static double ComputeKvTensorBytes(int kvHeads, int headDim, int seqLen, int bits)
    {
        if (kvHeads <= 0) throw new ArgumentOutOfRangeException(nameof(kvHeads), kvHeads, "kvHeads must be positive.");
        if (headDim <= 0) throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be positive.");
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(seqLen), seqLen, "seqLen must be positive.");
        if (bits <= 0) throw new ArgumentOutOfRangeException(nameof(bits), bits, "bits must be positive.");

        double effBits = bits >= 16 ? 16.0 : (bits + 0.25);
        return (double)kvHeads * headDim * seqLen * effBits / 8.0;
    }

    /// <summary>
    /// Profiles per-head Key and Value quantization sensitivity from activation tensors laid out as
    /// <c>[kvHeads, seqLen, headDim]</c> using block-16 randomized Hadamard transforms and block-64 symmetric
    /// INT4/INT2 reconstruction error.
    /// </summary>
    public static KvLayerSensitivity ProfileLayerFromActivations(
        int layerIdx,
        int kvHeads,
        int headDim,
        ReadOnlySpan<float> keyTensor,
        ReadOnlySpan<float> valTensor,
        double klScalePerRelMse = 0.05)
    {
        if (kvHeads <= 0) throw new ArgumentOutOfRangeException(nameof(kvHeads), kvHeads, "kvHeads must be positive.");
        if (headDim <= 0) throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "headDim must be positive.");
        if (keyTensor.Length != valTensor.Length)
        {
            throw new ArgumentException("keyTensor and valTensor must have identical length.");
        }

        int elemsPerHead = keyTensor.Length / kvHeads;
        var heads = new List<KvHeadSensitivity>(kvHeads);
        double k4Sum = 0.0;
        double k2Sum = 0.0;
        double v4Sum = 0.0;
        double v2Sum = 0.0;

        for (int h = 0; h < kvHeads; h++)
        {
            var kSlice = keyTensor.Slice(h * elemsPerHead, elemsPerHead);
            var vSlice = valTensor.Slice(h * elemsPerHead, elemsPerHead);
            var (kMse4, kMse2) = MeasureRhtBlockQuantRelMse(kSlice, seed: 101 + layerIdx * 17 + h);
            var (vMse4, vMse2) = MeasureRhtBlockQuantRelMse(vSlice, seed: 307 + layerIdx * 17 + h);

            // Keys are typically 2-3x more KL-sensitive than Values due to softmax exponentiation.
            double kKl4 = klScalePerRelMse * 2.5 * kMse4;
            double kKl2 = klScalePerRelMse * 2.5 * kMse2;
            double vKl4 = klScalePerRelMse * 1.0 * vMse4;
            double vKl2 = klScalePerRelMse * 1.0 * vMse2;

            k4Sum += kKl4;
            k2Sum += kKl2;
            v4Sum += vKl4;
            v2Sum += vKl2;

            heads.Add(new KvHeadSensitivity(layerIdx, h, kKl4, kKl2, vKl4, vKl2, kMse4, vMse4));
        }

        return new KvLayerSensitivity(
            layerIdx, kvHeads, headDim,
            0.0, k4Sum, k2Sum,
            0.0, v4Sum, v2Sum,
            heads);
    }

    /// <summary>
    /// Solves the exact optimal per-layer <c>(KeyBits, ValBits)</c> assignment in <c>{2, 4, 16}</c> under a hard
    /// KV-cache byte budget using <see cref="MixedPrecisionKnapsackSolver.SolveExact"/>.
    /// </summary>
    public static KvCacheBudgetPlan SolveOptimalAllocation(
        string modelName,
        IReadOnlyList<KvLayerSensitivity> layers,
        int contextLength,
        double budgetBytes)
    {
        Guard.NotNull(modelName);
        Guard.NotNull(layers);
        if (contextLength <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(contextLength), contextLength, "contextLength must be positive.");
        }

        var groups = new List<MixedPrecisionGroup>(layers.Count * 2);
        double unifFp16Bytes = 0.0;
        double unifInt4Bytes = 0.0;
        double unifInt4Kl = 0.0;
        double unifInt2Bytes = 0.0;
        double unifInt2Kl = 0.0;

        for (int i = 0; i < layers.Count; i++)
        {
            var l = layers[i];
            double b16 = ComputeKvTensorBytes(l.KvHeads, l.HeadDim, contextLength, 16);
            double b4 = ComputeKvTensorBytes(l.KvHeads, l.HeadDim, contextLength, 4);
            double b2 = ComputeKvTensorBytes(l.KvHeads, l.HeadDim, contextLength, 2);

            unifFp16Bytes += 2.0 * b16;
            unifInt4Bytes += 2.0 * b4;
            unifInt4Kl += l.KeyDeltaKlInt4 + l.ValDeltaKlInt4;
            unifInt2Bytes += 2.0 * b2;
            unifInt2Kl += l.KeyDeltaKlInt2 + l.ValDeltaKlInt2;

            groups.Add(new MixedPrecisionGroup(
                $"L{l.LayerIdx:D2}_K",
                new[]
                {
                    new MixedPrecisionOption("INT2", b2, l.KeyDeltaKlInt2),
                    new MixedPrecisionOption("INT4", b4, l.KeyDeltaKlInt4),
                    new MixedPrecisionOption("FP16", b16, l.KeyDeltaKlFp16)
                }));

            groups.Add(new MixedPrecisionGroup(
                $"L{l.LayerIdx:D2}_V",
                new[]
                {
                    new MixedPrecisionOption("INT2", b2, l.ValDeltaKlInt2),
                    new MixedPrecisionOption("INT4", b4, l.ValDeltaKlInt4),
                    new MixedPrecisionOption("FP16", b16, l.ValDeltaKlFp16)
                }));
        }

        var sol = MixedPrecisionKnapsackSolver.SolveExact(groups, budgetBytes);

        var assignments = new List<KvLayerBitAssignment>(layers.Count);
        for (int i = 0; i < layers.Count; i++)
        {
            var kOpt = groups[2 * i].Options[sol.SelectedOptionIndices[2 * i]];
            var vOpt = groups[2 * i + 1].Options[sol.SelectedOptionIndices[2 * i + 1]];
            int kBits = ParseBits(kOpt.FormatName);
            int vBits = ParseBits(vOpt.FormatName);
            assignments.Add(new KvLayerBitAssignment(
                layers[i].LayerIdx, kBits, vBits, kOpt.Bytes, vOpt.Bytes, kOpt.DeltaKl + vOpt.DeltaKl));
        }

        double redVs4 = unifInt4Kl > 1e-15 ? 100.0 * (1.0 - sol.TotalDeltaKl / unifInt4Kl) : 0.0;
        double redVs2 = unifInt2Kl > 1e-15 ? 100.0 * (1.0 - sol.TotalDeltaKl / unifInt2Kl) : 0.0;

        return new KvCacheBudgetPlan(
            modelName,
            contextLength,
            budgetBytes,
            sol.TotalBytes,
            sol.TotalDeltaKl,
            unifFp16Bytes,
            unifInt4Bytes,
            unifInt4Kl,
            unifInt2Bytes,
            unifInt2Kl,
            redVs4,
            redVs2,
            assignments);
    }

    private static (double Int4RelMse, double Int2RelMse) MeasureRhtBlockQuantRelMse(ReadOnlySpan<float> data, int seed)
    {
        int n = data.Length;
        if (n == 0) return (0.0, 0.0);

        // Apply deterministic block-16 randomized Hadamard transform (orthogonal, energy-preserving).
        var rng = new Random(seed);
        var signs = new double[HadamardBlockSize];
        for (int i = 0; i < HadamardBlockSize; i++)
        {
            signs[i] = rng.Next(2) == 0 ? 1.0 : -1.0;
        }

        var rotated = new double[n];
        double energy = 0.0;
        int fullBlocks = n / HadamardBlockSize;
        double invSqrtBlock = 1.0 / Math.Sqrt(HadamardBlockSize);

        for (int b = 0; b < fullBlocks; b++)
        {
            int off = b * HadamardBlockSize;
            for (int i = 0; i < HadamardBlockSize; i++)
            {
                double v = data[off + i];
                energy += v * v;
                rotated[off + i] = v * signs[i];
            }

            FwhtInPlace(rotated, off, HadamardBlockSize);
            for (int i = 0; i < HadamardBlockSize; i++)
            {
                rotated[off + i] *= invSqrtBlock;
            }
        }

        for (int i = fullBlocks * HadamardBlockSize; i < n; i++)
        {
            double v = data[i];
            energy += v * v;
            rotated[i] = v;
        }

        if (energy <= 1e-30) return (0.0, 0.0);

        double err4 = MeasureSymmetricGroupQuantSqError(rotated, bits: 4);
        double err2 = MeasureSymmetricGroupQuantSqError(rotated, bits: 2);
        return (err4 / energy, err2 / energy);
    }

    private static double MeasureSymmetricGroupQuantSqError(double[] values, int bits)
    {
        double qMax = (1 << (bits - 1)) - 1.0;
        if (qMax < 1.0) qMax = 1.0;
        double sqErr = 0.0;
        int n = values.Length;

        for (int start = 0; start < n; start += QuantGroupSize)
        {
            int end = Math.Min(n, start + QuantGroupSize);
            double maxAbs = 0.0;
            for (int i = start; i < end; i++)
            {
                double a = Math.Abs(values[i]);
                if (a > maxAbs) maxAbs = a;
            }
            if (maxAbs <= 1e-30) continue;

            double scale = maxAbs / qMax;
            double invScale = 1.0 / scale;
            for (int i = start; i < end; i++)
            {
                double q = Math.Round(values[i] * invScale);
                if (q > qMax) q = qMax;
                else if (q < -qMax) q = -qMax;
                double diff = values[i] - q * scale;
                sqErr += diff * diff;
            }
        }

        return sqErr;
    }

    private static void FwhtInPlace(double[] buf, int offset, int length)
    {
        for (int step = 1; step < length; step <<= 1)
        {
            int jump = step << 1;
            for (int i = 0; i < length; i += jump)
            {
                for (int j = i; j < i + step; j++)
                {
                    double u = buf[offset + j];
                    double v = buf[offset + j + step];
                    buf[offset + j] = u + v;
                    buf[offset + j + step] = u - v;
                }
            }
        }
    }

    private static int ParseBits(string fmt) => fmt switch
    {
        "INT2" => 2,
        "INT4" => 4,
        _ => 16
    };
}
