using AiDotNet.Deployment.Export;
using AiDotNet.Deployment.Export.Onnx;
using AiDotNet.Interfaces;

namespace AiDotNet.Deployment.Mobile.CoreML;

/// <summary>
/// Exports models to CoreML format for iOS deployment.
/// Properly integrates with IFullModel architecture.
/// </summary>
/// <typeparam name="T">The numeric type used in the model</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> CoreMLExporter provides AI safety functionality. Default values follow the original paper settings.</para>
/// </remarks>
public class CoreMLExporter<T, TInput, TOutput> : ModelExporterBase<T, TInput, TOutput>
{
    private readonly OnnxModelExporter<T, TInput, TOutput> _onnxExporter;

    public CoreMLExporter()
    {
        _onnxExporter = new OnnxModelExporter<T, TInput, TOutput>();
    }

    /// <inheritdoc/>
    public override string ExportFormat => "CoreML";

    /// <inheritdoc/>
    public override string FileExtension => ".mlmodel";

    /// <inheritdoc/>
    public override byte[] ExportToBytes(IFullModel<T, TInput, TOutput> model, ExportConfiguration config)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        if (config == null)
            throw new ArgumentNullException(nameof(config));

        // A model that writes its own operators (the classical regressors): the Core ML model is written from the
        // same graph the ONNX export writes, a neural network for most of them and a tree ensemble regressor for the
        // tree models. Core ML trees compare doubles, so those take the trees' own split and leaf values.
        if (model is AiDotNet.Onnx.IOnnxExportableModel selfDescribing)
        {
            var builder = AiDotNet.Onnx.OnnxClassicalModelExport.Build(
                selfDescribing,
                new AiDotNet.Onnx.OnnxExportOptions
                {
                    OpsetVersion = Math.Max(config.OpsetVersion, AiDotNet.Onnx.OnnxClassicalModelExport.MinimumOpsetVersion),
                    ModelDescription = config.ModelDescription,
                },
                config.SelectedFeatureIndices);
            return OnnxToCoreMLConverter.Convert(builder.Build(), CoreMLConfigurationFor(config), builder.TreeEnsembles);
        }

        // Any other model: export to ONNX first, then write that graph as a Core ML model.
        var onnxBytes = _onnxExporter.ExportToBytes(model, config);

        // Step 2: Convert ONNX to CoreML format
        var coreMLBytes = ConvertOnnxToCoreML(onnxBytes, config);

        return coreMLBytes;
    }

    /// <summary>
    /// Exports model directly to CoreML file.
    /// </summary>
    public void ExportToCoreML(IFullModel<T, TInput, TOutput> model, string outputPath, CoreMLConfiguration config)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));
        if (config == null)
            throw new ArgumentNullException(nameof(config));
        if (string.IsNullOrWhiteSpace(outputPath))
            throw new ArgumentException("Output path cannot be null or empty", nameof(outputPath));

        var exportConfig = config.ToExportConfiguration();

        // Preserve CoreML-specific configuration in PlatformSpecificOptions
        exportConfig.PlatformSpecificOptions["CoreMLConfiguration"] = config;

        Export(model, outputPath, exportConfig);
    }

    private byte[] ConvertOnnxToCoreML(byte[] onnxBytes, ExportConfiguration config)
    {
        if (config == null)
            throw new ArgumentNullException(nameof(config));

        return OnnxToCoreMLConverter.Convert(onnxBytes, CoreMLConfigurationFor(config));
    }

    // The Core ML configuration ExportToCoreML preserved in PlatformSpecificOptions, or one made from the general
    // export configuration.
    private static CoreMLConfiguration CoreMLConfigurationFor(ExportConfiguration config)
    {
        return config.PlatformSpecificOptions.TryGetValue("CoreMLConfiguration", out var configObj) &&
            configObj is CoreMLConfiguration preservedConfig
            ? preservedConfig
            : new CoreMLConfiguration
            {
                ModelName = config.ModelName,
                ModelDescription = config.ModelDescription,
                OptimizeForSize = true,
                QuantizationBits = config.QuantizationMode switch
                {
                    QuantizationMode.Int8 => 8,
                    QuantizationMode.Float16 => 16,
                    _ => 32
                }
            };
    }
}
