using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the ConvolutionalNeuralNetwork.
/// </summary>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Standard CNN training without global gradient norm clipping")]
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

    /// <summary>
    /// Gets or sets learning rate of the default optimizer. Default: <c>0.001</c>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How big a step the model takes when it corrects itself.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 0.001;

    /// <summary>
    /// Gets or sets how many convolution and pooling stages the default stack has. Default: <c>2</c>.
    /// </summary>
    /// <remarks>
    /// <para>Used only when the architecture supplies no layers of its own.</para>
    /// </remarks>
    public int ConvolutionLayerCount { get; set; } = 2;

    /// <summary>
    /// Gets or sets how many filters each convolution has. Default: <c>32</c>.
    /// </summary>
    /// <remarks>
    /// <para>Used only when the architecture supplies no layers of its own.</para>
    /// </remarks>
    public int FilterCount { get; set; } = 32;

    /// <summary>
    /// Gets or sets the height and width of each filter. An odd size keeps the image size. Default: <c>3</c>.
    /// </summary>
    /// <remarks>
    /// <para>Used only when the architecture supplies no layers of its own.</para>
    /// </remarks>
    public int KernelSize { get; set; } = 3;

    /// <summary>
    /// Gets or sets how many hidden dense layers follow the convolutions. Default: <c>1</c>.
    /// </summary>
    /// <remarks>
    /// <para>Used only when the architecture supplies no layers of its own.</para>
    /// </remarks>
    public int DenseLayerCount { get; set; } = 1;

    /// <summary>
    /// Gets or sets the width of each hidden dense layer. Default: <c>64</c>.
    /// </summary>
    /// <remarks>
    /// <para>Used only when the architecture supplies no layers of its own.</para>
    /// </remarks>
    public int DenseLayerSize { get; set; } = 64;

    /// <summary>
    /// Gets or sets the share of values dropped after each hidden dense layer during training. Default: <c>0</c>.
    /// </summary>
    /// <remarks>
    /// <para>Used only when the architecture supplies no layers of its own.</para>
    /// </remarks>
    public double DropoutRate { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    public void Validate()
    {
        Require(LearningRate, nameof(LearningRate));
        Require(ConvolutionLayerCount, nameof(ConvolutionLayerCount));
        Require(FilterCount, nameof(FilterCount));
        Require(KernelSize, nameof(KernelSize));
        Require(DenseLayerCount, nameof(DenseLayerCount));
        Require(DenseLayerSize, nameof(DenseLayerSize));
        RequireDecayCoefficient(DropoutRate, nameof(DropoutRate));
    }
}
