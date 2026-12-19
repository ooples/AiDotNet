using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Helpers;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Deployment.Optimization.Quantization.Formats;

/// <summary>
/// FP8 (8-bit Floating Point) quantizer supporting E4M3 and E5M2 formats.
/// Provides better outlier handling than INT8 while maintaining 8-bit efficiency.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> FP8 is a newer 8-bit format that uses floating-point representation
/// instead of integers. It's better at handling outliers (extreme values) and requires less
/// calibration than INT8.</para>
///
/// <para><b>FP8 Formats:</b></para>
/// <list type="bullet">
/// <item><description><b>E4M3:</b> 4 exponent bits, 3 mantissa bits. Better precision, smaller range. Best for weights.</description></item>
/// <item><description><b>E5M2:</b> 5 exponent bits, 2 mantissa bits. Larger range, less precision. Best for gradients/activations.</description></item>
/// </list>
///
/// <para><b>Key Features:</b></para>
/// <list type="bullet">
/// <item><description>Native support on H100, MI300x, and newer GPUs</description></item>
/// <item><description>Better outlier handling than INT8 (no clipping needed)</description></item>
/// <item><description>Less calibration sensitive than integer quantization</description></item>
/// <item><description>99-100% accuracy preservation even at 405B+ scale</description></item>
/// </list>
///
/// <para><b>Reference:</b> NVIDIA FP8 specification and various hardware vendor implementations</para>
/// </remarks>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
public class FP8Quantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{
    private readonly QuantizationConfiguration _config;
    private readonly FP8Format _format;
    private readonly Dictionary<string, double> _scaleFactors = new();
    private readonly Dictionary<string, int> _zeroPoints = new();
    private bool _isCalibrated;

    // FP8 E4M3 constants (for weights)
    private const int E4M3_EXPONENT_BITS = 4;
    private const int E4M3_MANTISSA_BITS = 3;
    private const int E4M3_EXPONENT_BIAS = 7;
    private const double E4M3_MAX_VALUE = 448.0;    // Max representable value
    private const double E4M3_MIN_SUBNORMAL = 0.001953125; // Smallest subnormal

    // FP8 E5M2 constants (for gradients/activations)
    private const int E5M2_EXPONENT_BITS = 5;
    private const int E5M2_MANTISSA_BITS = 2;
    private const int E5M2_EXPONENT_BIAS = 15;
    private const double E5M2_MAX_VALUE = 57344.0;  // Max representable value
    private const double E5M2_MIN_SUBNORMAL = 0.0000152587890625;

    /// <inheritdoc/>
    public QuantizationMode Mode => QuantizationMode.Float16; // Closest mode

    /// <inheritdoc/>
    public int BitWidth => 8;

    /// <inheritdoc />
    public QuantizationConfiguration Configuration => _config;

    /// <summary>
    /// Gets the FP8 format being used (E4M3 or E5M2).
    /// </summary>
    public FP8Format Format => _format;

    /// <summary>
    /// Initializes a new instance of the FP8Quantizer.
    /// </summary>
    /// <param name="format">FP8 format to use (default: E4M3 for weights)</param>
    /// <param name="config">Quantization configuration</param>
    public FP8Quantizer(FP8Format format = FP8Format.E4M3, QuantizationConfiguration? config = null)
    {
        _format = format;
        _config = config ?? new QuantizationConfiguration
        {
            Mode = QuantizationMode.Float16,
            CalibrationMethod = CalibrationMethod.MinMax,
            UseSymmetricQuantization = true
        };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Note: The FP8 format (E4M3 or E5M2) is determined by the configuration passed to the constructor,
    /// not by the config parameter here. This is because the format affects how calibration is performed,
    /// so it must be consistent throughout the quantizer's lifecycle.
    /// </remarks>
    public IFullModel<T, TInput, TOutput> Quantize(IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));

        // Use provided config for any overridable settings (currently uses instance format/calibration)
        var effectiveConfig = config ?? _config;
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        var quantizedParams = QuantizeToFP8(parameters, effectiveConfig);
        return InterfaceGuard.Parameterizable(model).WithParameters(quantizedParams);
    }

    /// <inheritdoc/>
    public void Calibrate(IFullModel<T, TInput, TOutput> model, IEnumerable<TInput> calibrationData)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));
        if (calibrationData == null) throw new ArgumentNullException(nameof(calibrationData));

        var dataList = calibrationData.ToList();
        if (dataList.Count == 0)
        {
            throw new ArgumentException("Calibration data cannot be empty", nameof(calibrationData));
        }

        // Collect activation statistics using calibration data for optimal scaling
        var calibrationHelper = new CalibrationHelper<T, TInput, TOutput>(_config);
        var activationStats = calibrationHelper.CollectActivationStatistics(model, dataList);

        // Collect parameter statistics
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        var sourceValues = ConversionsHelper.ToDoubles<T>(parameters.AsSpan());
        double paramMaxAbs = 0;

        for (int i = 0; i < parameters.Length; i++)
        {
            paramMaxAbs = Math.Max(paramMaxAbs, Math.Abs(sourceValues[i]));
        }

        // Also consider activation max values for scaling
        double activationMaxAbs = 0;
        if (activationStats.GlobalMaxAbsActivations != null)
        {
            foreach (var val in activationStats.GlobalMaxAbsActivations)
            {
                activationMaxAbs = Math.Max(activationMaxAbs, val);
            }
        }

        // Use the maximum of parameter and activation ranges
        double maxAbs = Math.Max(paramMaxAbs, activationMaxAbs);

        // Compute optimal scale to fit values within FP8 range
        double fp8Max = _format == FP8Format.E4M3 ? E4M3_MAX_VALUE : E5M2_MAX_VALUE;
        double scale = maxAbs > 0 ? fp8Max / maxAbs : 1.0;

        _scaleFactors["global"] = scale;
        _zeroPoints["global"] = 0; // FP8 uses symmetric representation

        _isCalibrated = true;
    }

    /// <inheritdoc/>
    public double GetScaleFactor(string layerName)
    {
        return _scaleFactors.TryGetValue(layerName, out var scale) ? scale :
               _scaleFactors.TryGetValue("global", out var globalScale) ? globalScale : 1.0;
    }

    /// <inheritdoc/>
    public int GetZeroPoint(string layerName)
    {
        return 0; // FP8 doesn't use zero point
    }

    /// <summary>
    /// Quantizes parameters to FP8 format.
    /// </summary>
    private Vector<T> QuantizeToFP8(Vector<T> parameters, QuantizationConfiguration config)
    {
        int n = parameters.Length;

        if (n > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new T[n];
            QuantizeToFP8DirectCpu(parameters.AsSpan(), result);
            return new Vector<T>(result);
        }

        var sourceValues = ConversionsHelper.ToDoubles<T>(parameters.AsSpan());
        var resultValues = new double[n];

        // Get or compute scale factor
        double scale = _scaleFactors.TryGetValue("global", out var s) ? s : 1.0;

        double fp8Max = _format == FP8Format.E4M3 ? E4M3_MAX_VALUE : E5M2_MAX_VALUE;

        // If not calibrated, compute scale now
        if (!_isCalibrated)
        {
            double maxAbs = 0;
            for (int i = 0; i < n; i++)
            {
                maxAbs = Math.Max(maxAbs, Math.Abs(sourceValues[i]));
            }
            scale = maxAbs > 0 ? fp8Max / maxAbs : 1.0;
            _scaleFactors["global"] = scale;
        }

        for (int i = 0; i < n; i++)
        {
            double value = sourceValues[i];

            // Scale value to FP8 range
            double scaled = value * scale;

            // Convert to FP8 representation and back
            double fp8Value = ToFP8(scaled);

            // Scale back
            double dequantized = fp8Value / scale;

            resultValues[i] = dequantized;
        }

        // One bulk conversion: the same value per element as NumOps.FromDouble.
        return new Vector<T>(ConversionsHelper.FromDoubles<T>(resultValues));
    }

    /// <summary>
    /// Converts a double to FP8 representation and back (simulating FP8 precision loss).
    /// </summary>
    private double ToFP8(double value)
    {
        if (double.IsNaN(value))
            // Preserve NaN for consistent behavior across all E4M3/E5M2 conversion paths.
            // Callers should handle NaN values before quantization if they want different behavior.
            return double.NaN;

        return _format == FP8Format.E4M3 ? ToE4M3(value) : ToE5M2(value);
    }

    /// <summary>
    /// Converts to E4M3 format (4 exponent bits, 3 mantissa bits).
    /// </summary>
    private double ToE4M3(double value)
    {
        // Use epsilon comparison for floating-point zero check
        if (Math.Abs(value) < double.Epsilon) return 0;

        bool negative = value < 0;
        double absValue = Math.Abs(value);

        // Clamp to E4M3 range
        if (absValue > E4M3_MAX_VALUE)
        {
            absValue = E4M3_MAX_VALUE;
        }

        if (absValue < E4M3_MIN_SUBNORMAL)
        {
            return 0; // Underflow to zero
        }

        // Extract exponent and mantissa
        int exponent = (int)Math.Floor(Math.Log(absValue) / Math.Log(2));
        exponent = MathHelper.Clamp(exponent, -6, 8); // E4M3 exponent range with bias 7

        // Compute mantissa
        double mantissa = absValue / Math.Pow(2, exponent);

        // Quantize mantissa to 3 bits (8 levels: 1.0 to 1.875)
        int mantissaInt = (int)Math.Round((mantissa - 1.0) * 8);
        // A mantissa that rounds up to 8 carries into the next binade (1 + 8/8 = 2), not down to 1.875.
        mantissaInt = MathHelper.Clamp(mantissaInt, 0, 8);

        // Reconstruct
        double quantizedMantissa = 1.0 + mantissaInt / 8.0;
        double result = quantizedMantissa * Math.Pow(2, exponent);

        return negative ? -result : result;
    }

    /// <summary>
    /// Converts to E5M2 format (5 exponent bits, 2 mantissa bits).
    /// </summary>
    private double ToE5M2(double value)
    {
        // Use epsilon comparison for floating-point zero check
        if (Math.Abs(value) < double.Epsilon) return 0;

        bool negative = value < 0;
        double absValue = Math.Abs(value);

        // Handle infinity
        if (double.IsInfinity(absValue))
        {
            return negative ? -E5M2_MAX_VALUE : E5M2_MAX_VALUE;
        }

        // Clamp to E5M2 range
        if (absValue > E5M2_MAX_VALUE)
        {
            absValue = E5M2_MAX_VALUE;
        }

        if (absValue < E5M2_MIN_SUBNORMAL)
        {
            return 0; // Underflow to zero
        }

        // Extract exponent and mantissa
        int exponent = (int)Math.Floor(Math.Log(absValue) / Math.Log(2));
        exponent = MathHelper.Clamp(exponent, -14, 15); // E5M2 exponent range with bias 15

        // Compute mantissa
        double mantissa = absValue / Math.Pow(2, exponent);

        // Quantize mantissa to 2 bits (4 levels: 1.0, 1.25, 1.5, 1.75)
        int mantissaInt = (int)Math.Round((mantissa - 1.0) * 4);
        // A mantissa that rounds up to 4 carries into the next binade (1 + 4/4 = 2), not down to 1.75.
        mantissaInt = MathHelper.Clamp(mantissaInt, 0, 4);

        // Reconstruct
        double quantizedMantissa = 1.0 + mantissaInt / 4.0;
        double result = quantizedMantissa * Math.Pow(2, exponent);

        return negative ? -result : result;
    }

    private void QuantizeToFP8DirectCpu(ReadOnlySpan<T> srcSpan, T[] dstArr)
    {
        int n = srcSpan.Length;
        bool isDouble = typeof(T) == typeof(double);
        bool isE4M3 = _format == FP8Format.E4M3;
        double fp8Max = isE4M3 ? E4M3_MAX_VALUE : E5M2_MAX_VALUE;
        double scale = _scaleFactors.TryGetValue("global", out var s) ? s : 1.0;

        if (!_isCalibrated)
        {
            double maxAbs = 0.0;
            if (isDouble)
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                for (int i = 0; i < n; i++)
                {
                    double a = Math.Abs(Unsafe.Add(ref src, i));
                    maxAbs = Math.Max(maxAbs, a);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                for (int i = 0; i < n; i++)
                {
                    double a = Math.Abs((double)Unsafe.Add(ref src, i));
                    maxAbs = Math.Max(maxAbs, a);
                }
            }

            scale = maxAbs > 0.0 ? fp8Max / maxAbs : 1.0;
            _scaleFactors["global"] = scale;
        }

        if (isDouble)
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
            if (isE4M3)
            {
                for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = ToE4M3Fast(Unsafe.Add(ref src, i) * scale) / scale;
            }
            else
            {
                for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = ToE5M2Fast(Unsafe.Add(ref src, i) * scale) / scale;
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
            if (isE4M3)
            {
                for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = (float)(ToE4M3Fast(Unsafe.Add(ref src, i) * scale) / scale);
            }
            else
            {
                for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = (float)(ToE5M2Fast(Unsafe.Add(ref src, i) * scale) / scale);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToE4M3Fast(double value)
    {
        if (double.IsNaN(value)) return double.NaN;
        bool negative = value < 0.0;
        double absValue = negative ? -value : value;
        if (absValue < E4M3_MIN_SUBNORMAL) return 0.0;
        if (absValue > E4M3_MAX_VALUE) absValue = E4M3_MAX_VALUE;

        long bits = Unsafe.As<double, long>(ref absValue);
        int exponent = (int)((bits >> 52) & 0x7FFL) - 1023;
        if (exponent < -6) exponent = -6;
        else if (exponent > 8) exponent = 8;

        long pow2Bits = (long)(exponent + 1023) << 52;
        double pow2 = Unsafe.As<long, double>(ref pow2Bits);
        int mantissaInt = (int)Math.Round(((absValue / pow2) - 1.0) * 8.0);
        if (mantissaInt < 0) mantissaInt = 0;
        else if (mantissaInt > 8) mantissaInt = 8;

        double res = (1.0 + mantissaInt * 0.125) * pow2;
        return negative ? -res : res;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToE5M2Fast(double value)
    {
        if (double.IsNaN(value)) return double.NaN;
        bool negative = value < 0.0;
        double absValue = negative ? -value : value;
        if (double.IsInfinity(absValue) || absValue > E5M2_MAX_VALUE) absValue = E5M2_MAX_VALUE;
        if (absValue < E5M2_MIN_SUBNORMAL) return 0.0;

        long bits = Unsafe.As<double, long>(ref absValue);
        int exponent = (int)((bits >> 52) & 0x7FFL) - 1023;
        if (exponent < -14) exponent = -14;
        else if (exponent > 15) exponent = 15;

        long pow2Bits = (long)(exponent + 1023) << 52;
        double pow2 = Unsafe.As<long, double>(ref pow2Bits);
        int mantissaInt = (int)Math.Round(((absValue / pow2) - 1.0) * 4.0);
        if (mantissaInt < 0) mantissaInt = 0;
        else if (mantissaInt > 4) mantissaInt = 4;

        double res = (1.0 + mantissaInt * 0.25) * pow2;
        return negative ? -res : res;
    }

    /// <summary>
    /// Converts a byte to E4M3 double value.
    /// </summary>
    public static double ByteToE4M3(byte b)
    {
        if (b == 0) return 0;

        bool sign = (b & 0x80) != 0;
        int exp = (b >> 3) & 0x0F;
        int mantissa = b & 0x07;

        double value;
        if (exp == 0)
        {
            // Subnormal
            value = mantissa / 8.0 * Math.Pow(2, -6);
        }
        else if (exp == 15)
        {
            // E4M3 supports NaN but not Infinity per NVIDIA spec
            // NaN is encoded when exp=15 and mantissa=7 (0x7F or 0xFF)
            if (mantissa == 7)
            {
                return double.NaN;
            }
            // exp=15 with mantissa 0-6 are valid normal values (actual exponent = 15 - 7 = 8)
            value = (1.0 + mantissa / 8.0) * Math.Pow(2, exp - E4M3_EXPONENT_BIAS);
        }
        else
        {
            // Normal
            value = (1.0 + mantissa / 8.0) * Math.Pow(2, exp - E4M3_EXPONENT_BIAS);
        }

        return sign ? -value : value;
    }

    /// <summary>
    /// Converts an E4M3 double value to byte.
    /// </summary>
    public static byte E4M3ToByte(double value)
    {
        // Handle NaN - per NVIDIA spec, NaN is exp=15, mantissa=7
        if (double.IsNaN(value))
        {
            return 0x7F; // NaN (positive encoding, sign doesn't matter for NaN)
        }

        // Use epsilon comparison for floating-point zero check
        if (Math.Abs(value) < double.Epsilon) return 0;

        bool sign = value < 0;
        double absValue = Math.Abs(value);

        if (absValue >= E4M3_MAX_VALUE)
        {
            // Max value uses exp=15, mantissa=6 (0x7E/0xFE)
            // Note: 0x7F/0xFF are reserved for NaN (exp=15, mantissa=7)
            return (byte)(sign ? 0xFE : 0x7E);
        }

        if (absValue < E4M3_MIN_SUBNORMAL)
        {
            return 0; // Zero
        }

        int exp = (int)Math.Floor(Math.Log(absValue) / Math.Log(2)) + E4M3_EXPONENT_BIAS;

        if (exp <= 0)
        {
            // Subnormal
            int mantissa = (int)Math.Round(absValue / Math.Pow(2, -6) * 8);
            mantissa = MathHelper.Clamp(mantissa, 0, 7);
            return (byte)((sign ? 0x80 : 0) | mantissa);
        }

        exp = MathHelper.Clamp(exp, 1, 15);
        double mantissaD = absValue / Math.Pow(2, exp - E4M3_EXPONENT_BIAS) - 1.0;
        int mant = (int)Math.Round(mantissaD * 8);
        mant = MathHelper.Clamp(mant, 0, 7);

        // Guard against NaN encoding: exp=15, mantissa=7 is NaN per NVIDIA spec
        if (exp == 15 && mant >= 7)
        {
            mant = 6;
        }

        return (byte)((sign ? 0x80 : 0) | (exp << 3) | mant);
    }

    /// <summary>
    /// Converts a byte to E5M2 double value.
    /// </summary>
    public static double ByteToE5M2(byte b)
    {
        if (b == 0) return 0;

        bool sign = (b & 0x80) != 0;
        int exp = (b >> 2) & 0x1F;
        int mantissa = b & 0x03;

        double value;
        if (exp == 0)
        {
            // Subnormal
            value = mantissa / 4.0 * Math.Pow(2, -14);
        }
        else if (exp == 31)
        {
            // Infinity or NaN
            value = mantissa == 0 ? double.PositiveInfinity : double.NaN;
        }
        else
        {
            // Normal
            value = (1.0 + mantissa / 4.0) * Math.Pow(2, exp - E5M2_EXPONENT_BIAS);
        }

        return sign ? -value : value;
    }

    /// <summary>
    /// Converts an E5M2 double value to byte.
    /// </summary>
    public static byte E5M2ToByte(double value)
    {
        // Use epsilon comparison for floating-point zero check
        if (Math.Abs(value) < double.Epsilon) return 0;
        if (double.IsNaN(value)) return 0x7F; // NaN pattern
        if (double.IsPositiveInfinity(value)) return 0x7C;
        if (double.IsNegativeInfinity(value)) return 0xFC;

        bool sign = value < 0;
        double absValue = Math.Abs(value);

        if (absValue >= E5M2_MAX_VALUE)
        {
            return (byte)(sign ? 0xFB : 0x7B); // Max finite value
        }

        if (absValue < E5M2_MIN_SUBNORMAL)
        {
            return 0;
        }

        int exp = (int)Math.Floor(Math.Log(absValue) / Math.Log(2)) + E5M2_EXPONENT_BIAS;

        if (exp <= 0)
        {
            // Subnormal
            int mantissa = (int)Math.Round(absValue / Math.Pow(2, -14) * 4);
            mantissa = MathHelper.Clamp(mantissa, 0, 3);
            return (byte)((sign ? 0x80 : 0) | mantissa);
        }

        exp = MathHelper.Clamp(exp, 1, 30);
        double mantissaD = absValue / Math.Pow(2, exp - E5M2_EXPONENT_BIAS) - 1.0;
        int mant = (int)Math.Round(mantissaD * 4);
        mant = MathHelper.Clamp(mant, 0, 3);

        return (byte)((sign ? 0x80 : 0) | (exp << 2) | mant);
    }
}

/// <summary>
/// Specifies the FP8 format variant to use.
/// </summary>
public enum FP8Format
{
    /// <summary>
    /// E4M3: 4 exponent bits, 3 mantissa bits. Better precision, smaller range.
    /// Best for weights. Max value: 448.
    /// </summary>
    E4M3,

    /// <summary>
    /// E5M2: 5 exponent bits, 2 mantissa bits. Larger range, less precision.
    /// Best for gradients and activations. Max value: 57344.
    /// </summary>
    E5M2
}
