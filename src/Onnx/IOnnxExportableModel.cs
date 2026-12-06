namespace AiDotNet.Onnx;

/// <summary>
/// A fitted model that can write its own prediction as ONNX operators: the model-level counterpart of a layer's
/// <c>ConvertToOnnx</c>.
/// </summary>
/// <remarks>
/// <para>
/// Classical models have no layers, so the layer-by-layer exporter has nothing to walk. A model implements this
/// interface to say how its fitted state maps to operators: a linear model to one <c>MatMul</c> and <c>Add</c>, a tree
/// ensemble to <c>TreeEnsembleRegressor</c>, a kernel machine to the kernel against its support vectors.
/// </para>
/// <para>
/// The graph is float32, as scikit-learn's own converters produce by default. A model fitted in double precision is
/// exported with its values rounded to float32, so predictions agree to float32 accuracy rather than bit for bit.
/// </para>
/// <para><b>For Beginners:</b> ONNX is a file format other tools and languages can run. This interface is how a model
/// describes itself in that format, so a model trained here can be used from Python, a browser or a phone.</para>
/// </remarks>
public interface IOnnxExportableModel
{
    /// <summary>
    /// Gets the number of input features the fitted model reads, or a value below 1 when the model has not been
    /// fitted.
    /// </summary>
    int OnnxInputFeatureCount { get; }

    /// <summary>
    /// Appends the operators that compute this model's prediction.
    /// </summary>
    /// <param name="builder">The graph being built.</param>
    /// <param name="inputs">The model's input: a float32 tensor of shape <c>[batch, features]</c>.</param>
    /// <returns>The prediction: a float32 tensor of shape <c>[batch, 1]</c>.</returns>
    /// <exception cref="OnnxExportUnsupportedException">
    /// The fitted model uses something that has no ONNX form yet, such as a kernel or activation outside the
    /// supported set. The message names it.
    /// </exception>
    OnnxLayerOutputs ConvertToOnnx(OnnxGraphBuilder builder, OnnxLayerInputs inputs);
}
