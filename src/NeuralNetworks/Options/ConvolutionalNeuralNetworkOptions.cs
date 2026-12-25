using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the ConvolutionalNeuralNetwork.
/// </summary>
public class ConvolutionalNeuralNetworkOptions : ModelHyperparameterOptions
{
    /// <summary>Creates the options with their defaults.</summary>
    /// <remarks>
    /// Gradients are not clipped by default, as in other libraries. Set <see cref="ModelHyperparameterOptions.MaxGradNorm"/> to a
    /// positive value to clip them.
    /// </remarks>
    public ConvolutionalNeuralNetworkOptions()
    {
        MaxGradNorm = 0;
    }
}
