namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the NeuralCVaR model.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> These options set the size of the neural network that
/// predicts CVaR (expected shortfall). More layers or larger layers increase
/// model capacity but can overfit if you don’t have enough data.
/// </para>
/// </remarks>
public class NeuralCVaROptions<T> : RiskModelOptions<T>
{
    /// <summary>
    /// Number of hidden layers in the network.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each hidden layer adds another step of processing.
    /// More layers allow more complex patterns but slow training.
    /// </para>
    /// </remarks>
    /// <value>Three, the depth of the reference quantile regressor of Barrera et al.</value>
    public int HiddenLayers { get; set; } = 3;

    /// <summary>
    /// Size of hidden layers. A value of zero selects twice the input dimension,
    /// matching the reference implementation used by the cited paper.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the width of each hidden layer.
    /// Larger values make the model stronger but more expensive.
    /// </para>
    /// </remarks>
    /// <value>Zero (twice the input dimension).</value>
    public int HiddenDimension { get; set; } = 0;
}
