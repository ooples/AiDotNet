using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Settings of the <see cref="CapsuleNetwork{T}"/>. The defaults are those of Sabour et al. 2017 and the authors' code.
/// </summary>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Sabour et al. 2017 (CapsNet): authors' recipe does not apply global gradient norm clipping")]
public class CapsuleNetworkOptions : ModelHyperparameterOptions
{
    /// <summary>Creates the paper's settings. The authors' code does not clip gradients, so MaxGradNorm starts at 0.</summary>
    public CapsuleNetworkOptions()
    {
        MaxGradNorm = 0.0;
    }

    /// <summary>Number of filters of the first convolution. Default: 256.</summary>
    [PaperDefault(256, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 4")]
    public int ConvolutionFilters { get; set; } = 256;

    /// <summary>Kernel size of the first convolution. Default: 9.</summary>
    [PaperDefault(9, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 4")]
    public int ConvolutionKernelSize { get; set; } = 9;

    /// <summary>Number of primary capsule types at every position. Default: 32.</summary>
    [PaperDefault(32, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 4")]
    public int PrimaryCapsuleChannels { get; set; } = 32;

    /// <summary>Length of a primary capsule's vector. Default: 8.</summary>
    [PaperDefault(8, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 4")]
    public int PrimaryCapsuleDimension { get; set; } = 8;

    /// <summary>Kernel size of the primary capsules. Default: 9.</summary>
    [PaperDefault(9, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 4")]
    public int PrimaryCapsuleKernelSize { get; set; } = 9;

    /// <summary>Stride of the primary capsules. Default: 2.</summary>
    [PaperDefault(2, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 4")]
    public int PrimaryCapsuleStride { get; set; } = 2;

    /// <summary>Length of a class capsule's vector. Default: 16.</summary>
    [PaperDefault(16, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 4")]
    public int ClassCapsuleDimension { get; set; } = 16;

    /// <summary>Number of routing iterations between primary and class capsules. Default: 3.</summary>
    [PaperDefault(3, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, Table 1, MNIST with reconstruction")]
    public int RoutingIterations { get; set; } = 3;

    /// <summary>The margin loss wants the true class's capsule at least this long. Default: 0.9.</summary>
    [PaperDefault(0.9, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 3, equation 4")]
    public double PositiveMargin { get; set; } = 0.9;

    /// <summary>The margin loss wants every other class's capsule at most this long. Default: 0.1.</summary>
    [PaperDefault(0.1, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 3, equation 4")]
    public double NegativeMargin { get; set; } = 0.1;

    /// <summary>Weight of the margin loss for absent classes. Default: 0.5.</summary>
    [PaperDefault(0.5, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 3, equation 4")]
    public double AbsentClassWeight { get; set; } = 0.5;

    /// <summary>Whether the network has a decoder that redraws the image from the true class's capsule. Default: true.</summary>
    [PaperDefault(true, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, Table 1, MNIST with reconstruction")]
    public bool UseReconstruction { get; set; } = true;

    /// <summary>Weight of the decoder's summed squared error in the training loss. Default: 0.0005.</summary>
    [PaperDefault(0.0005, Source = "Sabour et al. (2017), Dynamic Routing Between Capsules, section 4.1")]
    public double ReconstructionWeight { get; set; } = 0.0005;

    /// <summary>Width of the decoder's first hidden layer. Default: 512.</summary>
    public int DecoderFirstHiddenSize { get; set; } = 512;

    /// <summary>Width of the decoder's second hidden layer. Default: 1024.</summary>
    public int DecoderSecondHiddenSize { get; set; } = 1024;

    /// <summary>Starting learning rate of the default Adam optimizer. Default: 0.001.</summary>
    public double LearningRate { get; set; } = 0.001;

    /// <summary>Factor the learning rate falls by over <see cref="LearningRateDecaySteps"/> steps. Default: 0.96.</summary>
    public double LearningRateDecayRate { get; set; } = 0.96;

    /// <summary>Number of training steps over which the learning rate falls by <see cref="LearningRateDecayRate"/>. Default: 2000.</summary>
    public int LearningRateDecaySteps { get; set; } = 2000;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is outside its range.</exception>
    public void Validate()
    {
        Positive(ConvolutionFilters, nameof(ConvolutionFilters));
        Positive(ConvolutionKernelSize, nameof(ConvolutionKernelSize));
        Positive(PrimaryCapsuleChannels, nameof(PrimaryCapsuleChannels));
        Positive(PrimaryCapsuleDimension, nameof(PrimaryCapsuleDimension));
        Positive(PrimaryCapsuleKernelSize, nameof(PrimaryCapsuleKernelSize));
        Positive(PrimaryCapsuleStride, nameof(PrimaryCapsuleStride));
        Positive(ClassCapsuleDimension, nameof(ClassCapsuleDimension));
        Positive(RoutingIterations, nameof(RoutingIterations));
        Positive(DecoderFirstHiddenSize, nameof(DecoderFirstHiddenSize));
        Positive(DecoderSecondHiddenSize, nameof(DecoderSecondHiddenSize));
        Positive(LearningRateDecaySteps, nameof(LearningRateDecaySteps));
        InRange(PositiveMargin, 0.0, 1.0, nameof(PositiveMargin));
        InRange(NegativeMargin, 0.0, 1.0, nameof(NegativeMargin));
        InRange(AbsentClassWeight, 0.0, double.MaxValue, nameof(AbsentClassWeight));
        InRange(ReconstructionWeight, 0.0, double.MaxValue, nameof(ReconstructionWeight));
        InRange(LearningRate, double.Epsilon, double.MaxValue, nameof(LearningRate));
        InRange(LearningRateDecayRate, double.Epsilon, 1.0, nameof(LearningRateDecayRate));
    }

    private static void Positive(int value, string name)
    {
        if (value < 1) throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least 1.");
    }

    private static void InRange(double value, double lowest, double highest, string name)
    {
        // Written so that NaN fails too.
        if (!(value >= lowest && value <= highest))
            throw new ArgumentOutOfRangeException(name, value, $"{name} must lie between {lowest} and {highest}.");
    }
}
