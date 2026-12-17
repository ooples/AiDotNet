using AiDotNet.Helpers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;


namespace AiDotNet.Deployment.Optimization.Quantization;

/// <summary>
/// INT8 quantizer for model optimization.
/// Properly integrates with IFullModel architecture.
/// </summary>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Int8Quantizer provides AI safety functionality. Default values follow the original paper settings.</para>
/// </remarks>
public class Int8Quantizer<T, TInput, TOutput> : IQuantizer<T, TInput, TOutput>
{
    private readonly QuantizationConfiguration _config;

    /// <summary>
    /// Creates the quantizer. <paramref name="config"/> is optional: when omitted, industry-standard Int8 defaults
    /// are used. The mode is always Int8 for this quantizer.
    /// </summary>
    /// <param name="config">Optional configuration (calibration, granularity, quantization-aware training).</param>
    public Int8Quantizer(QuantizationConfiguration? config = null)
    {
        _config = config ?? new QuantizationConfiguration();
        _config.Mode = QuantizationMode.Int8;
    }

    /// <inheritdoc />
    public QuantizationConfiguration Configuration => _config;

    private readonly Dictionary<string, double> _scaleFactors = new();
    private readonly Dictionary<string, int> _zeroPoints = new();
    private bool _isCalibrated = false;

    /// <inheritdoc/>
    public QuantizationMode Mode => QuantizationMode.Int8;

    /// <inheritdoc/>
    public int BitWidth => 8;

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

        // Get current parameters via IParameterizable<T, TInput, TOutput>
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();

        // Quantize the parameters (honoring per-layer bit-width overrides when present on layered models)
        var quantizedParams = config.HasPerLayerBitWidths && model is ILayeredModel<T> layeredModel
            ? Calibration.LayerSensitivityProfiler<T>.QuantizeByLayerBitWidths(parameters, layeredModel, config)
            : QuantizeParameters(parameters, model, config);

        // Create new model with quantized parameters using WithParameters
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

        // Weight statistics, honoring the configured granularity and symmetry. The same blocks and
        // math are used by Quantize, so GetScaleFactor/GetZeroPoint report what Quantize applies.
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();
        var values = Strategies.TransformQuantizationHelper.ToDoubles(parameters);
        ComputeBlockParameters(values, model, _config, apply: false);

        // If model supports inference (IModel interface), collect activation statistics
        if (model is IModel<TInput, TOutput, object> inferenceModel)
        {
            var activations = new List<double>();
            int samplesProcessed = 0;

            foreach (var sample in calibrationData.Take(100)) // Limit calibration samples
            {
                try
                {
                    var output = inferenceModel.Predict(sample);

                    // If output is an array type, collect statistics from it
                    if (output is T[] outputArray)
                    {
                        foreach (var val in outputArray)
                        {
                            activations.Add(Convert.ToDouble(val));
                        }
                    }

                    samplesProcessed++;
                }
                catch
                {
                    // Skip samples that fail inference
                    continue;
                }
            }

            // Compute activation statistics if we collected any
            if (activations.Count > 0)
            {
                double actMin = activations.Min();
                double actMax = activations.Max();
                double actAbsMax = Math.Max(Math.Abs(actMin), Math.Abs(actMax));
                double actScale = actAbsMax / 127.0;

                // Activation ranges are recorded under their own key. Mixing them into the weight
                // scale would quantize the weights on a grid unrelated to the weights' own range.
                _scaleFactors["activations"] = Math.Max(actScale, _config.MinScaleFactor);
                _zeroPoints["activations"] = 0;
            }
        }

        _isCalibrated = true;
    }

    /// <inheritdoc/>
    public double GetScaleFactor(string layerName)
    {
        if (_scaleFactors.TryGetValue(layerName, out var scale))
            return scale;

        return (_scaleFactors.TryGetValue("global", out var sf1) ? sf1 : 1.0);
    }

    /// <inheritdoc/>
    public int GetZeroPoint(string layerName)
    {
        if (_zeroPoints.TryGetValue(layerName, out var zeroPoint))
            return zeroPoint;

        return (_zeroPoints.TryGetValue("global", out var zp1) ? zp1 : 0);
    }

    private Vector<T> QuantizeParameters(Vector<T> parameters, IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config)
    {
        if (parameters.Length == 0)
            return parameters;

        var values = Strategies.TransformQuantizationHelper.ToDoubles(parameters);
        ComputeBlockParameters(values, model, config, apply: true);
        return Strategies.TransformQuantizationHelper.FromPadded<T>(values, values.Length);
    }

    /// <summary>
    /// Splits the flat parameter vector into quantization blocks according to
    /// <see cref="QuantizationConfiguration.Granularity"/>, computes each block's scale and zero point
    /// (symmetric INT8 [-128, 127] with zero point 0, or asymmetric UINT8 [0, 255] whose range always
    /// contains 0, as PyTorch's MinMax observers do) and, when <paramref name="apply"/> is true,
    /// fake-quantizes the values in place.
    /// </summary>
    /// <remarks>
    /// PerTensor uses one block. PerChannel uses one block per output channel of every weight tensor
    /// of a layered model, along the axis the owning layer declares (LayerBase.OutputChannelAxis: axis 1 of a
    /// Dense <c>[in, out]</c> weight, axis 0 of <c>[out, in]</c> linear and recurrent weights and of
    /// <c>[outC, ...]</c> kernels, axis 1 of transposed-convolution kernels); rank-1 tensors (biases, norms) and segments without tensor layout
    /// get one block each. PerGroup splits every tensor segment into contiguous groups of
    /// <see cref="QuantizationConfiguration.GroupSize"/>. Models without layer information fall back
    /// to contiguous groups of <c>GroupSize</c> for PerChannel/PerGroup.
    /// </remarks>
    private void ComputeBlockParameters(double[] values, IFullModel<T, TInput, TOutput> model, QuantizationConfiguration config, bool apply)
    {
        // Activation statistics recorded by Calibrate are kept; weight blocks are recomputed.
        foreach (var key in _scaleFactors.Keys.Where(k => k != "activations").ToList())
            _scaleFactors.Remove(key);
        foreach (var key in _zeroPoints.Keys.Where(k => k != "activations").ToList())
            _zeroPoints.Remove(key);
        int total = values.Length;
        if (total == 0)
            return;

        bool symmetric = config.UseSymmetricQuantization;
        double minScale = config.MinScaleFactor > 0 ? config.MinScaleFactor : 1e-6;
        int groupSize = Math.Max(1, config.GroupSize);

        if (config.Granularity == QuantizationGranularity.PerTensor)
        {
            var (scale, zp) = QuantizeBlock(values, 0, total, 1, symmetric, minScale, apply);
            _scaleFactors["global"] = scale;
            _zeroPoints["global"] = zp;
            return;
        }

        // Per-tensor summary of the whole vector (reported as "global"), independent of the blocks.
        var (globalScale, globalZp) = QuantizeBlock(values, 0, total, 1, symmetric, minScale, apply: false);
        _scaleFactors["global"] = globalScale;
        _zeroPoints["global"] = globalZp;

        var segments = CollectSegments(model, total);
        int blockIndex = 0;
        foreach (var (offset, length, shape, channelAxis) in segments)
        {
            if (config.Granularity == QuantizationGranularity.PerChannel && shape is { Length: >= 2 }
                && channelAxis >= 0 && channelAxis < shape.Length)
            {
                // The owning layer names its output-channel axis (Dense [in, out] -> 1, linear / recurrent [out, in]
                // -> 0, conv [outC, ...] -> 0, transposed conv [inC, outC, ...] -> 1). In row-major order channel c is
                // `outer` runs of `inner` contiguous values, one run every channels * inner values.
                int channels = shape[channelAxis];
                long outerLong = 1, innerLong = 1;
                for (int d = 0; d < channelAxis; d++) outerLong *= shape[d];
                for (int d = channelAxis + 1; d < shape.Length; d++) innerLong *= shape[d];
                if (channels > 0 && outerLong * channels * innerLong == length)
                {
                    int outer = (int)outerLong, inner = (int)innerLong;
                    for (int c = 0; c < channels; c++)
                        Record(QuantizeBlock(values, offset + c * inner, outer, inner, channels * inner, symmetric, minScale, apply), ref blockIndex);
                    continue;
                }
            }

            bool grouped = config.Granularity == QuantizationGranularity.PerGroup || shape is null;
            int step = grouped ? groupSize : length;
            for (int start = 0; start < length; start += step)
            {
                int count = Math.Min(step, length - start);
                Record(QuantizeBlock(values, offset + start, count, 1, symmetric, minScale, apply), ref blockIndex);
            }
        }
    }

    private void Record((double Scale, int ZeroPoint) block, ref int blockIndex)
    {
        _scaleFactors[$"block_{blockIndex}"] = block.Scale;
        _zeroPoints[$"block_{blockIndex}"] = block.ZeroPoint;
        blockIndex++;
    }

    /// <summary>
    /// Returns (offset, length, shape) segments covering the flat parameter vector, in order. Shape is
    /// null where no tensor layout is known (non-layered model or non-tensor storage).
    /// </summary>
    private static List<(int Offset, int Length, int[]? Shape, int ChannelAxis)> CollectSegments(IFullModel<T, TInput, TOutput> model, int total)
    {
        var segments = new List<(int Offset, int Length, int[]? Shape, int ChannelAxis)>();
        int covered = 0;
        if (model is ILayeredModel<T> layered)
        {
            foreach (var info in layered.GetAllLayerInfo())
            {
                if (info.ParameterCount <= 0)
                    continue;
                int offset = Math.Max(0, info.ParameterOffset);
                int count = (int)Math.Min(info.ParameterCount, total - offset);
                if (count <= 0 || offset < covered)
                    continue;
                if (offset > covered)
                    segments.Add((covered, offset - covered, null, -1));

                int cursor = offset;
                if (info.Layer is AiDotNet.NeuralNetworks.Layers.LayerBase<T> layerBase)
                {
                    var layout = new List<(Tensor<T>? Tensor, int Length, int ChannelAxis)>();
                    layerBase.AppendFlatParameterChannelLayout(layout);
                    int layoutTotal = 0;
                    foreach (var seg in layout)
                        layoutTotal += seg.Length;
                    if (layoutTotal == count)
                    {
                        foreach (var seg in layout)
                        {
                            if (seg.Length <= 0)
                                continue;
                            int[]? shape = seg.Tensor is not null && seg.Tensor.Length == seg.Length
                                ? seg.Tensor.Shape.ToArray()
                                : null;
                            segments.Add((cursor, seg.Length, shape, shape is null ? -1 : seg.ChannelAxis));
                            cursor += seg.Length;
                        }
                    }
                }

                if (cursor == offset)
                {
                    segments.Add((offset, count, null, -1));
                    cursor = offset + count;
                }

                covered = cursor;
            }
        }

        if (covered < total)
            segments.Add((covered, total - covered, null, -1));
        return segments;
    }

    /// <summary>
    /// Computes the scale/zero point of the <paramref name="count"/> values at
    /// <c>start, start + stride, ...</c> and, when <paramref name="apply"/> is true, fake-quantizes them in place.
    /// </summary>
    private static (double Scale, int ZeroPoint) QuantizeBlock(double[] values, int start, int count, int stride,
        bool symmetric, double minScale, bool apply)
        => QuantizeBlock(values, start, count, 1, stride, symmetric, minScale, apply);

    /// <summary>
    /// The block made of <paramref name="runCount"/> runs of <paramref name="runLength"/> contiguous values, the
    /// first at <paramref name="start"/> and each next one <paramref name="runStride"/> values further on.
    /// </summary>
    private static (double Scale, int ZeroPoint) QuantizeBlock(double[] values, int start, int runCount, int runLength,
        int runStride, bool symmetric, double minScale, bool apply)
    {
        double min = double.MaxValue;
        double max = double.MinValue;
        for (int r = 0, runStart = start; r < runCount; r++, runStart += runStride)
        {
            for (int i = runStart; i < runStart + runLength; i++)
            {
                double v = values[i];
                if (v < min) min = v;
                if (v > max) max = v;
            }
        }

        double qMin, qMax, scale;
        int zeroPoint;
        if (symmetric)
        {
            qMin = -128;
            qMax = 127;
            scale = Math.Max(Math.Max(Math.Abs(min), Math.Abs(max)) / 127.0, minScale);
            zeroPoint = 0;
        }
        else
        {
            // UINT8 with the range extended to contain 0 so 0.0 is exactly representable.
            double low = Math.Min(min, 0.0);
            double high = Math.Max(max, 0.0);
            qMin = 0;
            qMax = 255;
            scale = Math.Max((high - low) / 255.0, minScale);
            zeroPoint = (int)MathHelper.Clamp(Math.Round(-low / scale, MidpointRounding.ToEven), qMin, qMax);
        }

        if (apply)
        {
            for (int r = 0, runStart = start; r < runCount; r++, runStart += runStride)
            {
                for (int i = runStart; i < runStart + runLength; i++)
                {
                    double q = MathHelper.Clamp(Math.Round(values[i] / scale, MidpointRounding.ToEven) + zeroPoint, qMin, qMax);
                    values[i] = (q - zeroPoint) * scale;
                }
            }
        }

        return (scale, zeroPoint);
    }
}
