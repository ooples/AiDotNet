using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// Provides SSM-specific quantization utilities for reducing memory and accelerating inference.
/// </summary>
/// <remarks>
/// <para>
/// SSM models like Mamba have unique quantization characteristics compared to Transformers:
/// - The A, B, C projection weights are the most impactful for compression (they dominate parameter count)
/// - The D skip connection parameter is very sensitive and should usually be kept in full precision
/// - Hidden states can be quantized during inference for memory-constrained deployment
/// - The Conv1D weights are small and benefit less from quantization
/// </para>
/// <para>
/// This utility works with the existing <see cref="QuantizationConfiguration"/> and
/// <see cref="IQuantizer{T,TInput,TOutput}"/> infrastructure to provide SSM-aware quantization.
/// It applies quantization at the parameter level (via GetParameters/SetParameters) rather than
/// creating wrapped layer types, keeping the architecture clean.
/// </para>
/// <para><b>For Beginners:</b> Quantization makes the model smaller and faster by using less precise numbers.
///
/// Think of it like rounding numbers:
/// - Full precision: 3.14159265 (32-bit float, 4 bytes per number)
/// - INT8 quantized: 3.14 (8-bit integer with scale, 1 byte per number)
/// - The model gets 4x smaller and often runs 2-4x faster
///
/// For SSM models specifically:
/// - The A, B, C weight matrices benefit the most from quantization (biggest savings)
/// - The D parameter (skip connection) is sensitive - we protect it
/// - Hidden states can also be quantized during generation to save memory
///
/// This class provides tools to quantize SSM layers intelligently, knowing which parts
/// are safe to compress and which need protection.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
public static class SSMQuantizationHelper<T>
{
    private static INumericOperations<T> NumOps => MathHelper.GetNumericOperations<T>();

    private static bool CanUseDirectCpuReal()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    /// <summary>
    /// Quantizes an SSM layer's parameters using the provided configuration.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method extracts the layer's parameters via GetParameters(), applies min-max quantization
    /// at the configured bit width, then sets the quantized parameters back. The D parameter and
    /// any parameters below a minimum size threshold are optionally protected from quantization.
    /// </para>
    /// <para><b>For Beginners:</b> This compresses a Mamba layer's weights by rounding them to
    /// fewer bits. The layer becomes smaller in memory but may lose a tiny bit of accuracy.</para>
    /// </remarks>
    /// <param name="layer">The SSM layer to quantize (e.g., MambaBlock).</param>
    /// <param name="config">Quantization configuration specifying bit width and strategy.</param>
    /// <param name="protectDParameter">
    /// Whether to keep the D skip connection parameter in full precision. Default: true.
    /// <para><b>For Beginners:</b> The D parameter is important for the skip connection.
    /// Quantizing it can cause more accuracy loss than quantizing larger weight matrices.</para>
    /// </param>
    public static void QuantizeSSMLayer(ILayer<T> layer, QuantizationConfiguration config, bool protectDParameter = true)
    {
        if (layer == null) throw new ArgumentNullException(nameof(layer));
        if (config == null) throw new ArgumentNullException(nameof(config));

        var parameters = layer.GetParameters();
        int bitWidth = config.EffectiveBitWidth;

        // Quantize all parameters using min-max quantization
        var quantized = QuantizeVector(parameters, bitWidth);

        // Capture D BEFORE the write, then restore it through the block afterwards. The previous
        // approach patched D inside the flat vector at an offset computed by hand from the layer's
        // dimensions; that arithmetic disagreed with the parameter registry's real ordering, so it
        // overwrote some other slice and left D quantized (a D of 1 came back as 0.94967109).
        var protectedBlock = protectDParameter ? layer as MambaBlock<T> : null;
        var originalD = protectedBlock?.GetDParameter();

        layer.SetParameters(quantized);

        if (protectedBlock is not null && originalD is not null)
        {
            protectedBlock.SetDParameter(originalD);
        }
    }

    /// <summary>
    /// Creates a new SSM state cache with precision-reduced states migrated from the source cache.
    /// </summary>
    /// <remarks>
    /// <para>
    /// During autoregressive generation, the state cache can grow large for deep models.
    /// This method creates a new cache configured for quantized storage and migrates all
    /// existing SSM states and conv buffers from the source cache into it. The states are
    /// stored with reduced precision (quantize-then-dequantize), which reduces the effective
    /// precision of cached values but does not yet reduce in-memory footprint since values
    /// are still stored as Tensor&lt;T&gt;. Future implementations may use packed byte storage
    /// for true memory compression.
    /// </para>
    /// <para><b>For Beginners:</b> When generating long text, the model's memory (hidden states)
    /// can use a lot of RAM. This creates a new cache that stores states with reduced precision,
    /// which is useful on devices with limited RAM (phones, edge devices).</para>
    /// </remarks>
    /// <param name="cache">The source state cache whose states will be migrated to the new cache.</param>
    /// <param name="bitWidth">Target bit width for state values. Default: 8.</param>
    /// <returns>A new <see cref="SSMStateCache{T}"/> with precision-reduced states.</returns>
    public static SSMStateCache<T> QuantizeStateCache(SSMStateCache<T> cache, int bitWidth = 8)
    {
        if (cache == null) throw new ArgumentNullException(nameof(cache));
        if (bitWidth <= 0 || bitWidth > 32)
            throw new ArgumentException($"Bit width ({bitWidth}) must be between 1 and 32.", nameof(bitWidth));

        // Create a new cache with compression enabled and migrate existing states
        var compressed = new SSMStateCache<T>(enableCompression: true, compressionBitWidth: bitWidth);

        // Migrate all existing SSM states into the compressed cache
        // The compressed cache's CacheSSMState will apply quantization automatically
        foreach (int layerIndex in cache.GetSSMStateLayerIndices().ToList())
        {
            var state = cache.GetSSMState(layerIndex);
            if (state != null)
            {
                compressed.CacheSSMState(layerIndex, state);
            }
        }

        // Migrate all existing conv buffers
        foreach (int layerIndex in cache.GetConvBufferLayerIndices().ToList())
        {
            var buffer = cache.GetConvBuffer(layerIndex);
            if (buffer != null)
            {
                compressed.CacheConvBuffer(layerIndex, buffer);
            }
        }

        return compressed;
    }

    /// <summary>
    /// Estimates the memory savings from quantizing an SSM layer at the specified bit width.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Tells you how much smaller the model will be after quantization.
    /// For example, quantizing from 32-bit to 8-bit gives roughly 4x compression.</para>
    /// </remarks>
    /// <param name="layer">The layer to analyze.</param>
    /// <param name="targetBitWidth">Target quantization bit width.</param>
    /// <returns>A tuple of (originalBytes, quantizedBytes, compressionRatio).</returns>
    public static (long OriginalBytes, long QuantizedBytes, double CompressionRatio) EstimateMemorySavings(
        ILayer<T> layer, int targetBitWidth)
    {
        if (layer == null) throw new ArgumentNullException(nameof(layer));

        int paramCount = checked((int)layer.ParameterCount);
        long originalBytes = paramCount * (long)Unsafe.SizeOf<T>();
        long quantizedBytes = (long)Math.Ceiling((double)paramCount * targetBitWidth / 8.0);

        // Add overhead for scale/zero-point per group (if per-channel)
        int numGroups = Math.Max(1, paramCount / 128); // Assume group size 128
        quantizedBytes += numGroups * 8L; // 4 bytes for scale + 4 bytes for zero-point

        double ratio = originalBytes > 0 ? (double)originalBytes / quantizedBytes : 1.0;

        return (originalBytes, quantizedBytes, ratio);
    }

    /// <summary>
    /// Computes the quantization error (mean absolute error) that would result from quantizing a layer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Measures how much accuracy you'd lose from quantization without
    /// actually applying it. Useful for deciding which bit width to use.</para>
    /// </remarks>
    /// <param name="layer">The layer to analyze.</param>
    /// <param name="bitWidth">Target bit width to simulate.</param>
    /// <returns>Mean absolute error between original and quantized parameters.</returns>
    public static T ComputeQuantizationError(ILayer<T> layer, int bitWidth)
    {
        if (layer == null) throw new ArgumentNullException(nameof(layer));

        var original = layer.GetParameters();
        int n = original.Length;
        if (n == 0) return NumOps.Zero;

        if (CanUseDirectCpuReal())
        {
            // 32-bit is a no-op, so finite weights have zero error. A nonfinite weight falls through to the
            // subtraction below (inf - inf = NaN), as on the tape path, instead of reporting zero error.
            if (bitWidth >= 32 && TryFindMinMax(original.AsSpan(), out _, out _)) return NumOps.Zero;
            if (bitWidth > 0 && bitWidth < 32 && TryComputeQuantizationErrorDirect(original, bitWidth, out double mae))
            {
                return NumOps.FromDouble(mae);
            }
        }

        var quantized = QuantizeVector(original, bitWidth);

        var engine = AiDotNetEngine.Current;
        return NumOps.FromDouble(engine.TensorMean(engine.TensorAbs(engine.TensorSubtract(
            original.AsTensor().Cast<double>(), quantized.AsTensor().Cast<double>()))));
    }

    private static Vector<T> QuantizeVector(Vector<T> parameters, int bitWidth)
    {
        if (parameters.Length == 0)
            return parameters;

        // 32-bit is a no-op: quantize-dequantize would not meaningfully change values. Checked before the double
        // round trip below, which would change decimal and long values double cannot hold.
        if (bitWidth >= 32)
        {
            return parameters.Clone();
        }

        if (bitWidth > 0 && CanUseDirectCpuReal() && TryQuantizeVectorDirect(parameters, bitWidth, out var direct))
        {
            return direct;
        }

        // Find min and max for scaling
        if (typeof(T) != typeof(double))
            return SSMQuantizationHelper<double>.QuantizeVector(parameters.AsTensor().Cast<double>().ToVector(), bitWidth)
                .AsTensor().Cast<T>().ToVector();

        var engine = AiDotNetEngine.Current;
        var values = parameters.AsTensor();
        T minVal = engine.TensorMinValue(values);
        T maxVal = engine.TensorMaxValue(values);

        T range = NumOps.Subtract(maxVal, minVal);
        if (NumOps.LessThan(range, NumOps.FromDouble(1e-10)))
        {
            // All values are essentially the same, nothing to quantize
            return parameters.Clone();
        }

        // Min-max uniform quantization: level = round((x - min) / range * L), x' = level / L * range + min.
        T levels = NumOps.FromDouble((1L << bitWidth) - 1);
        var normalized = engine.TensorDivideScalar(engine.TensorAddScalar(values, NumOps.Negate(minVal)), range);
        var level = engine.TensorRound(engine.TensorMultiplyScalar(normalized, levels));
        var dequantized = engine.TensorAddScalar(
            engine.TensorMultiplyScalar(engine.TensorDivideScalar(level, levels), range), minVal);
        return dequantized.ToVector();
    }

    private static bool TryFindMinMax(ReadOnlySpan<T> span, out double minVal, out double maxVal)
    {
        int n = span.Length;
        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            double min = Unsafe.Add(ref sRef, 0);
            double max = min;
            if (double.IsNaN(min) || double.IsInfinity(min))
            {
                minVal = 0.0;
                maxVal = 0.0;
                return false;
            }

            for (int i = 1; i < n; i++)
            {
                double v = Unsafe.Add(ref sRef, i);
                if (double.IsNaN(v) || double.IsInfinity(v))
                {
                    minVal = 0.0;
                    maxVal = 0.0;
                    return false;
                }

                if (v < min) min = v;
                if (v > max) max = v;
            }

            minVal = min;
            maxVal = max;
            return true;
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            double min = Unsafe.Add(ref sRef, 0);
            double max = min;
            if (double.IsNaN(min) || double.IsInfinity(min))
            {
                minVal = 0.0;
                maxVal = 0.0;
                return false;
            }

            for (int i = 1; i < n; i++)
            {
                double v = Unsafe.Add(ref sRef, i);
                if (double.IsNaN(v) || double.IsInfinity(v))
                {
                    minVal = 0.0;
                    maxVal = 0.0;
                    return false;
                }

                if (v < min) min = v;
                if (v > max) max = v;
            }

            minVal = min;
            maxVal = max;
            return true;
        }
    }

    private static bool TryComputeQuantizationErrorDirect(Vector<T> original, int bitWidth, out double mae)
    {
        var span = original.AsSpan();
        int n = span.Length;
        if (!TryFindMinMax(span, out double minVal, out double maxVal))
        {
            mae = 0.0;
            return false;
        }

        double range = maxVal - minVal;
        if (range < 1e-10)
        {
            mae = 0.0;
            return true;
        }

        // level = round((x - min) / range * L), x' = level / L * range + min, in the fallback's operation order:
        // multiplying by precomputed reciprocals moves exact midpoints (237 / 474 * 3 = 1.5) off the tie.
        double levels = (1L << bitWidth) - 1;
        double sumAbs = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref sRef, i);
                double level = Math.Round((x - minVal) / range * levels);
                double deq = level / levels * range + minVal;
                sumAbs += Math.Abs(x - deq);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref sRef, i);
                double level = Math.Round((x - minVal) / range * levels);
                float deqF = (float)(level / levels * range + minVal);
                sumAbs += Math.Abs(x - deqF);
            }
        }

        mae = sumAbs / n;
        return true;
    }

    private static bool TryQuantizeVectorDirect(Vector<T> parameters, int bitWidth, out Vector<T> result)
    {
        var span = parameters.AsSpan();
        int n = span.Length;
        if (!TryFindMinMax(span, out double minVal, out double maxVal))
        {
            result = parameters;
            return false;
        }

        double range = maxVal - minVal;
        if (range < 1e-10)
        {
            result = parameters.Clone();
            return true;
        }

        double levels = (1L << bitWidth) - 1;
        result = new Vector<T>(n);
        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref sRef, i);
                double level = Math.Round((x - minVal) / range * levels);
                Unsafe.Add(ref dRef, i) = level / levels * range + minVal;
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref sRef, i);
                double level = Math.Round((x - minVal) / range * levels);
                Unsafe.Add(ref dRef, i) = (float)(level / levels * range + minVal);
            }
        }

        return true;
    }

}
