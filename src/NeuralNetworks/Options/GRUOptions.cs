using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the GRUNeuralNetwork.
/// </summary>
public class GRUOptions : ModelHyperparameterOptions
{
    /// <summary>Creates the options with their defaults.</summary>
    /// <remarks>
    /// Gradients are not clipped by default, as in other libraries. Set <see cref="ModelHyperparameterOptions.MaxGradNorm"/> to a
    /// positive value to clip them.
    /// </remarks>
    public GRUOptions()
    {
        MaxGradNorm = 0;
    }


    /// <summary>
    /// Gets or sets learning rate. Default: <c>0.001</c>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How big a step the model takes when it corrects itself.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 0.001;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    public void Validate()
    {
        Require(LearningRate, nameof(LearningRate));
    }
}
