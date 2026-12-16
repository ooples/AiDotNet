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
    /// Emits the ONNX operator for <paramref name="activation"/> applied to <paramref name="input"/> and returns the
    /// tensor that holds the activated values (<paramref name="input"/> itself for the identity or no activation).
    /// </summary>
    /// <param name="builder">Graph to write into.</param>
    /// <param name="activation">A scalar (<c>IActivationFunction&lt;T&gt;</c>) or vector (<c>IVectorActivationFunction&lt;T&gt;</c>) activation, or <see langword="null"/>.</param>
    /// <param name="input">Tensor the activation reads.</param>
    /// <param name="owner">Describes the layer for the error message, for example <c>"DenseLayer"</c>.</param>
    /// <exception cref="OnnxExportUnsupportedException">The activation has no exact ONNX operator here.</exception>
    internal static string EmitActivation(OnnxGraphBuilder builder, object? activation, string input, string owner)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (activation is null) return input;

        var name = activation.GetType().Name;
        int tick = name.IndexOf('`');
        if (tick > 0) name = name.Substring(0, tick);

        string? opType = name switch
        {
            "IdentityActivation" => null,
            "ReLUActivation" or "RELUActivation" => "Relu",
            "SigmoidActivation" => "Sigmoid",
            "TanhActivation" => "Tanh",
            "SoftmaxActivation" => "Softmax",
            _ => throw new OnnxExportUnsupportedException(
                $"{owner} (activation {name})",
                "ONNX export maps the Identity, ReLU, Sigmoid, Tanh and Softmax activations. " +
                $"Got '{name}'."),
        };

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
