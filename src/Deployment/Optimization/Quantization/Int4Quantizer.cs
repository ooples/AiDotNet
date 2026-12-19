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
/// INT4 (4-bit) quantizer for model optimization — the simple MinMax counterpart to
/// <see cref="Int8Quantizer{T, TInput, TOutput}"/>, used for QLoRA-style low-bit base weights.
/// </summary>
/// <typeparam name="T">The numeric type used in the model.</typeparam>
/// <typeparam name="TInput">The input type for the model.</typeparam>
/// <typeparam name="TOutput">The output type for the model.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> 4-bit quantization snaps each weight to one of only 16 levels, so the
/// base model is ~8x smaller than FP32. That loses precision, which is exactly why QLoRA keeps a
/// small full-precision LoRA adapter on top — the adapter absorbs what the 4-bit base can't represent.</para>
/// <para>Symmetric quantization on the signed 4-bit grid [-8, 7] with <c>scale = absMax / 7</c>. Like
/// <see cref="Int8Quantizer{T, TInput, TOutput}"/> this is simulated (fake) quantization: values are
/// rounded onto the 4-bit grid and stored dequantized in <typeparamref name="T"/>, so the precision
/// loss is modeled without changing the parameter container.</para>
/// </remarks>
public class Int4Quantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{
    private readonly QuantizationConfiguration _config;

    /// <summary>
    /// Creates the quantizer. <paramref name="config"/> is optional: when omitted, industry-standard Int4 defaults
    /// are used. The mode is always Int4 for this quantizer.
    /// </summary>
    /// <param name="config">Optional configuration (calibration, granularity, quantization-aware training).</param>
    public Int4Quantizer(QuantizationConfiguration? config = null)
    {
        _config = config ?? new QuantizationConfiguration();
        _config.Mode = QuantizationMode.Int4;
    }

    /// <inheritdoc />
    public QuantizationConfiguration Configuration => _config;

    private readonly Dictionary<string, double> _scaleFactors = new();
    private readonly Dictionary<string, int> _zeroPoints = new();
    private bool _isCalibrated = false;

    // Signed symmetric 4-bit grid: 16 levels, magnitude up to 7 (mirrors INT8's 127).
    private const int MaxLevel = 7;
    private const int MinLevel = -8;

    /// <inheritdoc/>
    public QuantizationMode Mode => QuantizationMode.Int4;

    /// <inheritdoc/>
    public int BitWidth => 4;

    /// <inheritdoc/>
    public IFullModel<T, TInput, TOutput> Quantize(IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        if (!_isCalibrated && config.CalibrationMethod != CalibrationMethod.None)
        {
            throw new InvalidOperationException(
                "Quantizer must be calibrated before quantizing. Call Calibrate() with sample data first.");
        }

        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        var quantizedParams = config.HasPerLayerBitWidths && model is ILayeredModel<T> layeredModel
            ? Calibration.LayerSensitivityProfiler<T>.QuantizeByLayerBitWidths(parameters, layeredModel, config)
            : QuantizeParameters(parameters, config);
        var quantizedModel = InterfaceGuard.Parameterizable(model).WithParameters(quantizedParams);

        return quantizedModel;
    }

    /// <inheritdoc/>
    public void Calibrate(IFullModel<T, TInput, TOutput> model, IEnumerable<TInput> calibrationData)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));
        if (calibrationData == null || !calibrationData.Any())
            throw new ArgumentException("Calibration data cannot be null or empty", nameof(calibrationData));

        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        bool useDirectCpu = parameters.Length > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

        double min;
        double max;
        if (useDirectCpu)
        {
            ComputeMinMaxDirectCpu(parameters.AsSpan(), out min, out max);
        }
        else
        {
            var sourceValues = ConversionsHelper.ToDoubles<T>(parameters.AsSpan());
            var paramValues = new List<double>();
            for (int i = 0; i < parameters.Length; i++)
            {
                paramValues.Add(sourceValues[i]);
            }

            min = paramValues.Min();
            max = paramValues.Max();
        }
        if (Math.Abs(max - min) < 1e-10)
        {
            min -= 0.1;
            max += 0.1;
        }

        // Symmetric quantization on the 4-bit grid.
        double absMax = Math.Max(Math.Abs(min), Math.Abs(max));
        double scale = Math.Max(absMax / MaxLevel, 1e-6);

        _scaleFactors["global"] = scale;
        _zeroPoints["global"] = 0; // symmetric

        if (model is IModel<TInput, TOutput, object> inferenceModel)
        {
            double actMin = double.PositiveInfinity;
            double actMax = double.NegativeInfinity;
            bool hasActivations = false;
            var activations = useDirectCpu ? null : new List<double>();
            foreach (var sample in calibrationData.Take(100))
            {
                try
                {
                    var output = inferenceModel.Predict(sample);
                    if (output is T[] outputArray && outputArray.Length > 0)
                    {
                        if (useDirectCpu)
                        {
                            ComputeMinMaxDirectCpu(outputArray.AsSpan(), out double sMin, out double sMax);
                            // Math.Min propagates a sample's NaN minimum, matching Enumerable.Min over all outputs.
                            actMin = Math.Min(actMin, sMin);
                            if (sMax > actMax) actMax = sMax;
                            hasActivations = true;
                        }
                        else if (activations is not null)
                        {
                            foreach (var val in outputArray)
                                activations.Add(Convert.ToDouble(val));
                        }
                    }
                }
                catch
                {
                    continue;
                }
            }

            if (useDirectCpu)
            {
                if (hasActivations)
                {
                    double actAbsMax = Math.Max(Math.Abs(actMin), Math.Abs(actMax));
                    double actScale = Math.Max(actAbsMax / MaxLevel, 1e-6);
                    _scaleFactors["global"] = (scale + actScale) / 2.0;
                }
            }
            else if (activations is not null && activations.Count > 0)
            {
                double actAbsMax = Math.Max(Math.Abs(activations.Min()), Math.Abs(activations.Max()));
                double actScale = Math.Max(actAbsMax / MaxLevel, 1e-6);
                _scaleFactors["global"] = (scale + actScale) / 2.0;
            }
        }

        _isCalibrated = true;
    }

    /// <inheritdoc/>
    public double GetScaleFactor(string layerName) =>
        _scaleFactors.TryGetValue(layerName, out var scale) ? scale
            : (_scaleFactors.TryGetValue("global", out var sf1) ? sf1 : 1.0);

    /// <inheritdoc/>
    public int GetZeroPoint(string layerName) =>
        _zeroPoints.TryGetValue(layerName, out var zeroPoint) ? zeroPoint
            : (_zeroPoints.TryGetValue("global", out var zp1) ? zp1 : 0);

    private Vector<T> QuantizeParameters(Vector<T> parameters, QuantizationConfiguration config)
    {
        int len = parameters.Length;
        bool useDirectCpu = len > 0
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

        double[]? sourceValues = useDirectCpu ? null : ConversionsHelper.ToDoubles<T>(parameters.AsSpan());
        double scaleFactor;
        if (_scaleFactors.TryGetValue("global", out var sf1))
        {
            scaleFactor = sf1;
        }
        else if (useDirectCpu)
        {
            ComputeMinMaxDirectCpu(parameters.AsSpan(), out double min, out double max);
            double absMax = Math.Max(1e-6, Math.Max(Math.Abs(min), Math.Abs(max)));
            scaleFactor = absMax / MaxLevel;
        }
        else
        {
            // No external calibration — derive a symmetric scale from the weights themselves
            // (weight-only MinMax), so a bare Mode=Int4 still quantizes sensibly instead of using 1.0.
            double absMax = 1e-6;
            if (useDirectCpu)
            {
                ComputeMinMaxDirectCpu(parameters.AsSpan(), out double minVal, out double maxVal);
                absMax = Math.Max(absMax, Math.Max(Math.Abs(minVal), Math.Abs(maxVal)));
            }
            else if (sourceValues is not null)
            {
                for (int i = 0; i < len; i++)
                    absMax = Math.Max(absMax, Math.Abs(sourceValues[i]));
            }
            scaleFactor = absMax / MaxLevel;
        }
        var zeroPoint = _zeroPoints.TryGetValue("global", out var zp1) ? zp1 : 0;

        var quantizedValues = new T[len];
        if (useDirectCpu)
        {
            QuantizeDirectCpu(parameters.AsSpan(), quantizedValues, scaleFactor, zeroPoint);
            return new Vector<T>(quantizedValues);
        }

        sourceValues ??= ConversionsHelper.ToDoubles<T>(parameters.AsSpan());
        for (int i = 0; i < len; i++)
        {
            var value = sourceValues[i];

            // Quantize onto the 4-bit grid, then dequantize for storage (simulated quantization).
            var quantizedValue = Math.Round(value / scaleFactor) + zeroPoint;
            quantizedValue = MathHelper.Clamp(quantizedValue, MinLevel, MaxLevel);
            var dequantizedValue = (quantizedValue - zeroPoint) * scaleFactor;

            quantizedValues[i] = (T)Convert.ChangeType(dequantizedValue, typeof(T));
        }

        return new Vector<T>(quantizedValues);
    }

    /// <summary>
    /// Min/max with the fallback's LINQ NaN semantics, independent of NaN position: the minimum is NaN when any
    /// element is NaN (<c>Enumerable.Min</c>), and the maximum skips NaN unless every element is NaN
    /// (<c>Enumerable.Max</c>). Propagating the NaN minimum also matches the weight-only <c>Math.Max</c> reduction,
    /// whose absolute maximum is NaN whenever any element is NaN.
    /// </summary>
    private static void ComputeMinMaxDirectCpu(ReadOnlySpan<T> span, out double min, out double max)
    {
        int len = span.Length;
        double lo = double.PositiveInfinity;
        double hi = double.NegativeInfinity;
        bool sawNaN = false;
        bool sawNumber = false;
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < len; i++)
            {
                double v = Unsafe.Add(ref src, i);
                if (double.IsNaN(v))
                {
                    sawNaN = true;
                    continue;
                }

                sawNumber = true;
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < len; i++)
            {
                double v = Unsafe.Add(ref src, i);
                if (double.IsNaN(v))
                {
                    sawNaN = true;
                    continue;
                }

                sawNumber = true;
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
        }

        min = sawNaN ? double.NaN : lo;
        max = sawNumber ? hi : double.NaN;
    }

    private static void QuantizeDirectCpu(ReadOnlySpan<T> srcSpan, T[] dstArr, double scaleFactor, int zeroPoint)
    {
        int len = srcSpan.Length;
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
            for (int i = 0; i < len; i++)
            {
                double q = Math.Round(Unsafe.Add(ref src, i) / scaleFactor) + zeroPoint;
                if (q < MinLevel) q = MinLevel;
                else if (q > MaxLevel) q = MaxLevel;
                Unsafe.Add(ref dst, i) = (q - zeroPoint) * scaleFactor;
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstArr.AsSpan()));
            for (int i = 0; i < len; i++)
            {
                double q = Math.Round(Unsafe.Add(ref src, i) / scaleFactor) + zeroPoint;
                if (q < MinLevel) q = MinLevel;
                else if (q > MaxLevel) q = MaxLevel;
                Unsafe.Add(ref dst, i) = (float)((q - zeroPoint) * scaleFactor);
            }
        }
    }
}
