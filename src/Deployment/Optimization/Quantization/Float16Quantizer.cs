using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Deployment.Optimization.Quantization;

/// <summary>
/// FP16 (half-precision) quantizer for model optimization.
/// Properly integrates with IFullModel architecture.
/// </summary>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Float16Quantizer provides AI safety functionality. Default values follow the original paper settings.</para>
/// </remarks>
public class Float16Quantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{
    private readonly QuantizationConfiguration _config;

    /// <summary>
    /// Creates the quantizer. <paramref name="config"/> is optional: when omitted, industry-standard Float16 defaults
    /// are used. The mode is always Float16 for this quantizer.
    /// </summary>
    /// <param name="config">Optional configuration (calibration, granularity, quantization-aware training).</param>
    public Float16Quantizer(QuantizationConfiguration? config = null)
    {
        _config = config ?? new QuantizationConfiguration();
        _config.Mode = QuantizationMode.Float16;
    }

    /// <inheritdoc />
    public QuantizationConfiguration Configuration => _config;

    /// <inheritdoc/>
    public QuantizationMode Mode => QuantizationMode.Float16;

    /// <inheritdoc/>
    public int BitWidth => 16;

    /// <inheritdoc/>
    public IFullModel<T, TInput, TOutput> Quantize(IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        // Get current parameters via IParameterizable<T, TInput, TOutput>
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();

        // Quantize to FP16 and back
        var quantizedParams = QuantizeParametersToFp16(parameters);

        // Create new model with quantized parameters using WithParameters
        var quantizedModel = InterfaceGuard.Parameterizable(model).WithParameters(quantizedParams);

        return quantizedModel;
    }

    /// <inheritdoc/>
    public void Calibrate(IFullModel<T, TInput, TOutput> model, IEnumerable<TInput> calibrationData)
    {
        // FP16 quantization doesn't require calibration as it's a direct type conversion
        // This is a no-op
    }

    /// <inheritdoc/>
    public double GetScaleFactor(string layerName)
    {
        // FP16 doesn't use scale factors
        return 1.0;
    }

    /// <inheritdoc/>
    public int GetZeroPoint(string layerName)
    {
        // FP16 doesn't use zero points
        return 0;
    }

    private Vector<T> QuantizeParametersToFp16(Vector<T> parameters)
    {
        int len = parameters.Length;
        var quantizedValues = new T[len];

        if (len > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            QuantizeFp16DirectCpu(parameters.AsSpan(), quantizedValues);
            return new Vector<T>(quantizedValues);
        }

        var sourceValues = ConversionsHelper.ToDoubles<T>(parameters.AsSpan());

        for (int i = 0; i < len; i++)
        {
            // Convert to FP16 (Half) and back to simulate precision loss. Both this path and the direct CPU path
            // share RoundTripFloat16, so they round identically (round-to-nearest-even, subnormals preserved).
            var fp32Value = RoundTripFloat16((float)sourceValues[i]);
            quantizedValues[i] = (T)Convert.ChangeType(fp32Value, typeof(T));
        }

        return new Vector<T>(quantizedValues);
    }

    private static void QuantizeFp16DirectCpu(ReadOnlySpan<T> srcSpan, T[] dstArr)
    {
        int len = srcSpan.Length;
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
            for (int i = 0; i < len; i++)
            {
                Unsafe.Add(ref dst, i) = RoundTripFloat16((float)Unsafe.Add(ref src, i));
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
            for (int i = 0; i < len; i++)
            {
                Unsafe.Add(ref dst, i) = RoundTripFloat16(Unsafe.Add(ref src, i));
            }
        }
    }

    /// <summary>
    /// Rounds a float to the nearest IEEE 754 binary16 value (round-to-nearest-even, subnormals and signed zero
    /// preserved, overflow to infinity) and widens it back to float.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float RoundTripFloat16(float floatValue)
    {
#if NET5_0_OR_GREATER
        return (float)(Half)floatValue;
#else
        return HalfBitsToFloat(FloatToHalfBits(floatValue));
#endif
    }

    /// <summary>
    /// Encodes a float as IEEE 754 binary16 bits with round-to-nearest-even, including subnormal results and the
    /// carry of a rounded mantissa into the exponent. Used on targets without <c>System.Half</c>.
    /// </summary>
    internal static ushort FloatToHalfBits(float floatValue)
    {
        uint bits = (uint)BitConverter.ToInt32(BitConverter.GetBytes(floatValue), 0);
        uint sign = (bits >> 16) & 0x8000u;
        uint abs = bits & 0x7FFFFFFFu;

        if (abs >= 0x7F800000u)
        {
            // Infinity keeps a zero mantissa; NaN keeps its payload's top bits and stays quiet.
            return abs == 0x7F800000u
                ? (ushort)(sign | 0x7C00u)
                : (ushort)(sign | 0x7C00u | 0x200u | ((abs & 0x7FFFFFu) >> 13));
        }

        // 65520 is the midpoint between the largest finite half (65504, odd mantissa) and 65536; ties go to infinity.
        if (abs >= 0x477FF000u)
        {
            return (ushort)(sign | 0x7C00u);
        }

        if (abs < 0x38800000u)
        {
            // Below the smallest normal half (2^-14): the result is a subnormal m * 2^-24 or zero.
            // 2^-25 is the midpoint between zero and the smallest subnormal; the tie rounds to even (zero).
            if (abs <= 0x33000000u)
            {
                return (ushort)sign;
            }

            int exp = (int)(abs >> 23);
            uint mant = (abs & 0x7FFFFFu) | 0x800000u;
            int shift = 126 - exp;
            uint m = mant >> shift;
            uint rem = mant & ((1u << shift) - 1u);
            uint halfway = 1u << (shift - 1);
            if (rem > halfway || (rem == halfway && (m & 1u) != 0))
            {
                m++; // m == 0x400 encodes the smallest normal, which is the correct carry.
            }

            return (ushort)(sign | m);
        }

        uint h = ((abs >> 23) - 127u + 15u) << 10 | ((abs & 0x7FFFFFu) >> 13);
        uint r = abs & 0x1FFFu;
        if (r > 0x1000u || (r == 0x1000u && (h & 1u) != 0))
        {
            h++; // A mantissa carry correctly increments the exponent.
        }

        return (ushort)(sign | h);
    }

    /// <summary>
    /// Widens IEEE 754 binary16 bits to float exactly, including subnormals.
    /// </summary>
    internal static float HalfBitsToFloat(ushort fp16)
    {
        int sign = (fp16 >> 15) & 0x1;
        int exponent = (fp16 >> 10) & 0x1F;
        int mantissa = fp16 & 0x3FF;

        if (exponent == 0x1F)
        {
            return mantissa != 0 ? float.NaN : (sign != 0 ? float.NegativeInfinity : float.PositiveInfinity);
        }

        if (exponent == 0)
        {
            // Zero or subnormal: mantissa * 2^-24 is exact in float.
            float sub = mantissa * 5.9604644775390625E-8f;
            return sign != 0 ? -sub : sub;
        }

        int outBits = (sign << 31) | ((exponent - 15 + 127) << 23) | (mantissa << 13);
        return BitConverter.ToSingle(BitConverter.GetBytes(outBits), 0);
    }
}
