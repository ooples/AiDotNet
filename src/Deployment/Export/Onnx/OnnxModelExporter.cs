using System.Text;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Deployment.Export.Onnx;

/// <summary>
/// Exports AiDotNet models to ONNX format for cross-platform deployment.
/// Properly integrates with IFullModel architecture.
/// </summary>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> OnnxModelExporter provides AI safety functionality. Default values follow the original paper settings.</para>
/// </remarks>
public class OnnxModelExporter<T, TInput, TOutput> : ModelExporterBase<T, TInput, TOutput>
{
    /// <inheritdoc/>
    public override string ExportFormat => "ONNX";

    /// <inheritdoc/>
    public override string FileExtension => ".onnx";

    /// <inheritdoc/>
    public override byte[] ExportToBytes(IFullModel<T, TInput, TOutput> model, ExportConfiguration config)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        // Build ONNX graph based on model type
        // IFullModel can be cast to more specific types for specialized export logic
        // A model that writes its own operators (the classical regressors) needs no layer walk.
        if (model is AiDotNet.Onnx.IOnnxExportableModel selfDescribing)
        {
            return AiDotNet.Onnx.OnnxClassicalModelExport.ToBytes(
                selfDescribing,
                new AiDotNet.Onnx.OnnxExportOptions { OpsetVersion = Math.Max(config.OpsetVersion, 13), ModelDescription = config.ModelDescription },
                config.SelectedFeatureIndices);
        }

        if (model is not INeuralNetworkModel<T> neuralNetwork)
        {
            throw new NotSupportedException($"Model type {model.GetType().Name} is not supported for ONNX export");
        }

        return ExportNeuralNetwork(neuralNetwork, config);
    }

    /// <inheritdoc/>
    public override IReadOnlyList<string> GetValidationErrors(IFullModel<T, TInput, TOutput> model)
    {
        var errors = new List<string>();

        if (model == null)
        {
            errors.Add("Model is null");
            return errors;
        }

        if (model is AiDotNet.Onnx.IOnnxExportableModel selfDescribing)
        {
            if (selfDescribing.OnnxInputFeatureCount < 1)
            {
                errors.Add($"Model type {model.GetType().Name} has not been fitted; train it before exporting");
            }
            else if (!AiDotNet.Onnx.OnnxClassicalModelExport.CanExport(selfDescribing, out var reason))
            {
                errors.Add(reason);
            }

            return errors;
        }

        if (model is not INeuralNetworkModel<T> nn)
        {
            errors.Add($"Model type {model.GetType().Name} is not supported for ONNX export");
            return errors;
        }

        var unsupportedLayers = GetUnsupportedLayers(nn);
        if (unsupportedLayers.Count > 0)
        {
            errors.Add($"Model contains unsupported layers: {string.Join(", ", unsupportedLayers)}");
        }

        return errors;
    }

    /// <summary>
    /// Writes the network through the shared layer-level ONNX path: each layer's <c>ConvertToOnnx</c> emits its real
    /// operators and weights, and a layer without an ONNX mapping fails the export.
    /// </summary>
    private static byte[] ExportNeuralNetwork(INeuralNetworkModel<T> model, ExportConfiguration config)
    {
        var layers = GetLayersFromModel(model);
        if (layers.Count == 0)
        {
            throw new InvalidOperationException(
                "Cannot export to ONNX: the model has no layers. Build and train the model first.");
        }

        var perSampleShape = GetPerSampleInputShape(model, layers[0], config);
        var inputAxes = new AiDotNet.Onnx.OnnxAxisSpec[perSampleShape.Length + 1];
        inputAxes[0] = config.UseDynamicShapes
            ? AiDotNet.Onnx.OnnxAxisSpec.Symbolic("batch")
            : AiDotNet.Onnx.OnnxAxisSpec.Fixed(config.BatchSize);
        for (int i = 0; i < perSampleShape.Length; i++)
        {
            inputAxes[i + 1] = AiDotNet.Onnx.OnnxAxisSpec.Fixed(perSampleShape[i]);
        }

        // The configured opset is the target, not a floor: the layer converters write opset-13 operators (Softmax
        // over an explicit axis, BatchNormalization without spatial), so an older target is rejected, not raised.
        if (config.OpsetVersion < MinimumNeuralNetworkOpset)
        {
            throw new NotSupportedException(
                $"ONNX export of neural networks needs opset {MinimumNeuralNetworkOpset} or later; " +
                $"ExportConfiguration.OpsetVersion is {config.OpsetVersion}.");
        }

        var options = new AiDotNet.Onnx.OnnxExportOptions
        {
            OpsetVersion = config.OpsetVersion,
            ModelDescription = config.ModelDescription,
        };

        return AiDotNet.Onnx.OnnxLayerGraphExport.Export(layers, options, "input", inputAxes, "output");
    }

    /// <summary>The oldest opset whose operator semantics the layer converters write.</summary>
    private const int MinimumNeuralNetworkOpset = 13;

    private static List<ILayer<T>> GetLayersFromModel(INeuralNetworkModel<T> model)
    {
        var layers = new List<ILayer<T>>();

        // Use reflection to get layers from the model
        var layersProperty = model.GetType().GetProperty("Layers");
        if (layersProperty != null && layersProperty.GetValue(model) is IEnumerable<ILayer<T>> layerList)
        {
            layers.AddRange(layerList);
        }

        return layers;
    }

    /// <summary>
    /// Names the layers whose ONNX conversion reports <see cref="AiDotNet.Onnx.OnnxExportUnsupportedException"/>,
    /// probing each layer's converter (embedded activations included) on a scratch graph.
    /// </summary>
    private static List<string> GetUnsupportedLayers(INeuralNetworkModel<T> model)
    {
        var unsupported = new List<string>();
        var layers = GetLayersFromModel(model);
        if (layers.Count == 0)
        {
            unsupported.Add("(the model has no layers; build and train the model first)");
            return unsupported;
        }

        foreach (var layer in layers)
        {
            // A fresh scratch graph per layer: whatever a converter writes (weights included) is released as soon
            // as that layer has been probed, so the probe never holds more than one layer's initializers.
            var probe = new AiDotNet.Onnx.OnnxGraphBuilder(new AiDotNet.Onnx.OnnxExportOptions());
            if (layer is not LayerBase<T> convertible)
            {
                unsupported.Add(layer.GetType().Name);
                continue;
            }

            try
            {
                _ = convertible.ConvertToOnnx(probe, new AiDotNet.Onnx.OnnxLayerInputs("probe"));
            }
            catch (AiDotNet.Onnx.OnnxExportUnsupportedException ex)
            {
                unsupported.Add($"{layer.GetType().Name} ({ex.Message})");
            }
            catch (Exception ex) when (ex is InvalidOperationException or ArgumentException)
            {
                // Other failures (for example weights not allocated yet) are not "unsupported"; the export itself
                // reports them with their own message.
            }
        }

        return unsupported;
    }

    /// <summary>
    /// The input shape of one sample: <see cref="ExportConfiguration.InputShape"/> when given, else the first layer's
    /// resolved input shape, else the network architecture's input shape.
    /// </summary>
    private static int[] GetPerSampleInputShape(INeuralNetworkModel<T> model, ILayer<T> firstLayer, ExportConfiguration config)
    {
        if (config.InputShape is { Length: > 0 } configured)
        {
            return configured;
        }

        var layerShape = firstLayer.GetInputShape();
        if (layerShape is { Length: > 0 } && layerShape.All(d => d > 0))
        {
            return layerShape;
        }

        var architectureShape = model.GetArchitecture().GetInputShape();
        if (architectureShape is { Length: > 0 } && architectureShape.All(d => d > 0))
        {
            return architectureShape;
        }

        throw new InvalidOperationException(
            "Could not determine the model's input shape. Set ExportConfiguration.InputShape (one sample, no batch axis).");
    }
}
