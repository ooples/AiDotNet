using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx.Protobuf;

namespace AiDotNet.Onnx;

/// <summary>
/// The one layer-by-layer ONNX export path. <see cref="OnnxExporter"/> and the deployment
/// <c>OnnxModelExporter</c> both walk a network's layers through each layer's
/// <see cref="LayerBase{T}.ConvertToOnnx"/> here, so every exporter emits the same operators, weights and
/// activations, and an unsupported layer fails the export instead of being dropped or replaced by Identity.
/// </summary>
internal static class OnnxLayerGraphExport
{
    /// <summary>
    /// Writes <paramref name="layers"/> as one ONNX graph and returns the serialized ModelProto.
    /// </summary>
    /// <param name="layers">The network's layers, in forward order.</param>
    /// <param name="options">Opset, producer and description of the model.</param>
    /// <param name="inputName">Name of the graph input.</param>
    /// <param name="inputAxes">Shape of the graph input, batch axis included; symbolic axes become <c>dim_param</c>.</param>
    /// <param name="outputName">
    /// Name of the graph output. The last layer's tensor is renamed to it with an Identity node when the names differ.
    /// </param>
    /// <exception cref="OnnxExportUnsupportedException">A layer or embedded activation has no ONNX mapping.</exception>
    internal static byte[] Export<T>(
        IReadOnlyList<ILayer<T>> layers,
        OnnxExportOptions options,
        string inputName,
        OnnxAxisSpec[] inputAxes,
        string outputName)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (options is null) throw new ArgumentNullException(nameof(options));
        if (inputAxes is null) throw new ArgumentNullException(nameof(inputAxes));
        if (string.IsNullOrWhiteSpace(inputName)) throw new ArgumentNullException(nameof(inputName));
        if (string.IsNullOrWhiteSpace(outputName)) throw new ArgumentNullException(nameof(outputName));
        if (layers.Count == 0)
            throw new InvalidOperationException("Cannot export to ONNX: the model has no layers.");

        var builder = new OnnxGraphBuilder(options);
        builder.AddFloatInput(inputName, inputAxes);

        string current = inputName;
        foreach (var layer in layers)
        {
            if (layer is not LayerBase<T> convertible)
            {
                throw new OnnxExportUnsupportedException(
                    layer.GetType().Name,
                    "Only layers derived from LayerBase<T> provide ConvertToOnnx.");
            }

            var outputs = convertible.ConvertToOnnx(builder, new OnnxLayerInputs(current))
                ?? throw new InvalidOperationException($"{layer.GetType().Name}.ConvertToOnnx returned no outputs.");
            current = outputs.Primary;
        }

        var outputAxes = builder.TryGetTensorShape(current);
        if (!string.Equals(current, outputName, StringComparison.Ordinal))
        {
            builder.AddOp("Identity", new[] { current }, new[] { outputName });
            if (outputAxes is not null) builder.SetTensorShape(outputName, outputAxes);
        }

        builder.AddFloatOutput(outputName, outputAxes);

        using var stream = new MemoryStream();
        builder.WriteTo(stream);
        return stream.ToArray();
    }

    /// <summary>
    /// Emits <c>y = x·W + b</c> for weights stored <c>[inputSize, outputSize]</c> and returns <c>y</c>'s name. A rank-2
    /// input uses <c>Gemm</c>; any other or unknown rank uses <c>MatMul</c> + broadcast <c>Add</c>, which accept the
    /// unbatched <c>[in]</c> and the higher-rank <c>[..., in]</c> inputs the layers' forward passes accept (Gemm takes
    /// rank 2 only).
    /// </summary>
    internal static string EmitLinear(
        OnnxGraphBuilder builder, string input, float[] weights, float[] bias, int inputSize, int outputSize, string prefix)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        var weightsName = builder.AddFloatInitializer(prefix + "_W", weights, new[] { inputSize, outputSize });
        var biasName = builder.AddFloatInitializer(prefix + "_B", bias, new[] { outputSize });
        var output = builder.NextTensorName(prefix + "_out");

        var inputAxes = builder.TryGetTensorShape(input);
        if (inputAxes is { Length: 2 })
        {
            builder.AddOp("Gemm", new[] { input, weightsName, biasName }, new[] { output });
        }
        else
        {
            var product = builder.NextTensorName(prefix + "_matmul");
            builder.AddOp("MatMul", new[] { input, weightsName }, new[] { product });
            builder.AddOp("Add", new[] { product, biasName }, new[] { output });
        }

        builder.SetFeatureTensorShape(input, output, outputSize);
        return output;
    }

    /// <summary>
    /// Emits the ONNX operator for <paramref name="activation"/> applied to <paramref name="input"/> and returns the
    /// tensor that holds the activated values (<paramref name="input"/> itself for the identity or no activation).
    /// </summary>
    /// <param name="builder">Graph to write into.</param>
    /// <param name="activation">A scalar (<c>IActivationFunction&lt;T&gt;</c>) or vector (<c>IVectorActivationFunction&lt;T&gt;</c>) activation, or <see langword="null"/>.</param>
    /// <param name="input">Tensor the activation reads.</param>
    /// <param name="owner">Describes the layer for the error message, for example <c>"DenseLayer"</c>.</param>
    /// <exception cref="OnnxExportUnsupportedException">The activation has no exact ONNX operator here.</exception>
    internal static string EmitActivation<T>(OnnxGraphBuilder builder, object? activation, string input, string owner)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (activation is null) return input;

        // Match the library's own implementations by type identity: a user type that merely shares a name (or a
        // subclass that overrides the maths) is not known to compute the same function.
        var type = activation.GetType();
        string? opType;
        if (type == typeof(AiDotNet.ActivationFunctions.IdentityActivation<T>)) opType = null;
        else if (type == typeof(AiDotNet.ActivationFunctions.ReLUActivation<T>)) opType = "Relu";
        else if (type == typeof(AiDotNet.ActivationFunctions.SigmoidActivation<T>)) opType = "Sigmoid";
        else if (type == typeof(AiDotNet.ActivationFunctions.TanhActivation<T>)) opType = "Tanh";
        else if (type == typeof(AiDotNet.ActivationFunctions.SoftmaxActivation<T>)) opType = "Softmax";
        else
        {
            var name = type.Name;
            int tick = name.IndexOf('`');
            if (tick > 0) name = name.Substring(0, tick);
            throw new OnnxExportUnsupportedException(
                $"{owner} (activation {name})",
                "ONNX export maps AiDotNet's Identity, ReLU, Sigmoid, Tanh and Softmax activations. " +
                $"Got '{type.FullName}'.");
        }

        if (opType is null) return input;

        var output = builder.NextTensorName(opType.ToLowerInvariant() + "_out");
        var node = builder.AddOp(opType, new[] { input }, new[] { output });
        if (opType == "Softmax")
        {
            // AiDotNet's softmax normalizes over the last axis. Saying so explicitly keeps that meaning at every
            // opset: before opset 13 the default axis is 1 and the input is coerced to 2-D around it.
            node.Attribute.Add(new AttributeProto
            {
                Name = "axis",
                Type = AttributeProto.Types.AttributeType.Int,
                I = -1,
            });
        }

        builder.PropagateTensorShape(input, output);
        return output;
    }
}
