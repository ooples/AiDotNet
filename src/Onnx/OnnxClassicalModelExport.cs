namespace AiDotNet.Onnx;

/// <summary>
/// Builds the ONNX model of an <see cref="IOnnxExportableModel"/>: the declared input, an optional selection of the
/// columns the model was fitted on, the model's own operators, and the declared output.
/// </summary>
internal static class OnnxClassicalModelExport
{
    /// <summary>
    /// Serializes <paramref name="model"/> to ONNX bytes.
    /// </summary>
    /// <param name="model">The fitted model.</param>
    /// <param name="options">Export options; <c>null</c> uses the defaults.</param>
    /// <param name="selectedFeatures">
    /// The columns of the caller's input the model reads, in the order it reads them, when the model was fitted on a
    /// subset of the features; <c>null</c> or empty when it reads the input as given.
    /// </param>
    /// <exception cref="InvalidOperationException">The model has not been fitted.</exception>
    /// <exception cref="OnnxExportUnsupportedException">The fitted model uses something with no ONNX form yet.</exception>
    /// <summary>The lowest ONNX opset the classical-model graphs are valid in.</summary>
    internal const int MinimumOpsetVersion = 13;

    internal static byte[] ToBytes(IOnnxExportableModel model, OnnxExportOptions? options, IReadOnlyList<int>? selectedFeatures)
    {
        using var stream = new MemoryStream();
        Build(model, options, selectedFeatures).WriteTo(stream);
        return stream.ToArray();
    }

    /// <summary>
    /// Builds the graph <see cref="ToBytes"/> writes and returns its builder, which also holds what the ONNX form
    /// rounds (a tree ensemble's double split and leaf values) for an exporter to another format.
    /// </summary>
    internal static OnnxGraphBuilder Build(IOnnxExportableModel model, OnnxExportOptions? options, IReadOnlyList<int>? selectedFeatures)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        options ??= new OnnxExportOptions();
        int features = model.OnnxInputFeatureCount;
        if (features < 1)
        {
            throw new InvalidOperationException(
                $"Cannot export {model.GetType().Name} to ONNX: the model has not been fitted. Train it first.");
        }

        if (options.OpsetVersion < MinimumOpsetVersion)
        {
            throw new ArgumentException(
                $"Cannot export {model.GetType().Name} to ONNX opset {options.OpsetVersion}: the graph uses operator " +
                $"forms introduced in opset {MinimumOpsetVersion} (ReduceSum and Unsqueeze with the axes as an input). " +
                $"Use opset {MinimumOpsetVersion} or later.",
                nameof(options));
        }

        var builder = new OnnxGraphBuilder(options);
        var inputName = options.InputNames?.Count > 0 ? options.InputNames[0] : "input";
        string current = inputName;
        if (selectedFeatures is not null && selectedFeatures.Count > 0)
        {
            // Every selection is applied, an identity or a prefix included: the result's Predict accepts every
            // original column and picks the model's own, and the exported graph must accept the same input.
            if (selectedFeatures.Count != features)
            {
                throw new InvalidOperationException(
                    $"Cannot export {model.GetType().Name} to ONNX: the model reads {features} features but " +
                    $"{selectedFeatures.Count} were selected for it.");
            }

            // The caller passes every original column; only the model's own are read, so the width is left open.
            builder.AddFloatInput(inputName, new[] { -1, -1 });
            var columns = new long[selectedFeatures.Count];
            for (int i = 0; i < columns.Length; i++) columns[i] = selectedFeatures[i];
            current = OnnxClassicalModelWriter.SelectColumns(builder, inputName, columns);
        }
        else
        {
            builder.AddFloatInput(inputName, new[] { -1, features });
        }

        var prediction = model.ConvertToOnnx(builder, new OnnxLayerInputs(current)).Primary;
        var outputName = options.OutputNames?.Count > 0 ? options.OutputNames[0] : "output";
        builder.AddOp("Identity", new[] { prediction }, new[] { outputName });
        builder.AddFloatOutput(outputName, new[] { -1, 1 });
        return builder;
    }

    /// <summary>
    /// Whether <paramref name="model"/> exports: it is fitted and everything it uses has an ONNX form.
    /// </summary>
    internal static bool CanExport(IOnnxExportableModel model) => CanExport(model, out _);

    /// <summary>
    /// Whether <paramref name="model"/> exports, with the reason when it does not.
    /// </summary>
    internal static bool CanExport(IOnnxExportableModel model, out string reason)
    {
        reason = string.Empty;
        if (model is null || model.OnnxInputFeatureCount < 1)
        {
            reason = "The model has not been fitted.";
            return false;
        }

        try
        {
            var builder = new OnnxGraphBuilder(new OnnxExportOptions());
            builder.AddFloatInput("input", new[] { -1, model.OnnxInputFeatureCount });
            model.ConvertToOnnx(builder, new OnnxLayerInputs("input"));
            return true;
        }
        catch (OnnxExportUnsupportedException unsupported)
        {
            // The model named what it cannot express; that is the answer to "can it export".
            reason = unsupported.Message;
            return false;
        }
    }

}
