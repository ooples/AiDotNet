using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the MobileNetV3Network.
/// </summary>
public class MobileNetV3Options : ImageClassifierOptions
{
    /// <summary>Creates the published settings.</summary>
    public MobileNetV3Options()
    {
        LabelSmoothing = 0.1;
    }

    /// <summary>Copies every setting.</summary>
    /// <param name="other">The settings to copy.</param>
    public MobileNetV3Options(MobileNetV3Options other)
        : base(other)
    {
        DropoutRate = other.DropoutRate;
        StemStride = other.StemStride;
        ReducedTail = other.ReducedTail;
    }

    /// <summary>The share of the features dropped before the final layer while training; 0.2 by default.</summary>
    [PaperDefault(0.2, Source = "Official training command (tensorflow/models, slim/nets/mobilenet): dropout_keep_prob 0.8")]
    public double DropoutRate { get; set; } = 0.2;

    /// <summary>The stride of the first convolution: 2 as published. For images of 64 pixels or less, 1 keeps more detail.</summary>
    [PaperDefault(2, Source = "Tables 1 and 2: the first convolution has stride 2")]
    public int StemStride { get; set; } = 2;

    /// <summary>Whether the last blocks and the final layers have half the channels, as torchvision's <c>reduced_tail</c> does
    /// for detection and segmentation backbones. False by default.</summary>
    public bool ReducedTail { get; set; }

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        ValidateRate(DropoutRate, nameof(DropoutRate));
        if (StemStride is not (1 or 2)) throw new ArgumentOutOfRangeException(nameof(StemStride), StemStride, "The stem's stride is 1 or 2.");
    }
}
