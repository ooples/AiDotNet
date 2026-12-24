using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the DenseNetNetwork.
/// </summary>
/// <remarks>
/// <para>DenseNet-161 is the custom variant with blocks of 6, 12, 36 and 24 layers and a growth rate of 48.</para>
/// <para><b>For Beginners:</b> For images of about 64 pixels or less, turn on <see cref="SmallImageStem"/>: the network then
/// keeps the image's detail at its start instead of shrinking it four times. A network with that setting can't load
/// torchvision's checkpoints, which are for larger images.</para>
/// </remarks>
public class DenseNetOptions : ImageClassifierOptions
{
    /// <summary>Creates the published ImageNet settings.</summary>
    public DenseNetOptions()
    {
    }

    /// <summary>Copies every setting.</summary>
    /// <param name="other">The settings to copy.</param>
    public DenseNetOptions(DenseNetOptions other)
        : base(other)
    {
        DropRate = other.DropRate;
        StemChannels = other.StemChannels;
        SmallImageStem = other.SmallImageStem;
    }

    /// <summary>The share of each dense layer's new features dropped while training; 0 by default. The paper uses 0.2 for
    /// small data sets without augmentation.</summary>
    [PaperDefault(0.0, Source = "Sec. 4.2: a dropout layer of rate 0.2 only for the data sets without augmentation; torchvision's drop_rate is 0")]
    public double DropRate { get; set; }

    /// <summary>The channels of the first convolution; null, the default, for twice the growth rate.</summary>
    /// <remarks>Twice the growth rate is Table 1's value, and gives torchvision's 64 channels at growth rate 32 and 96 at 48.</remarks>
    public int? StemChannels { get; set; }

    /// <summary>Whether to start with one 3x3 convolution that keeps the image's size, as the paper does for CIFAR, instead of
    /// a 7x7 convolution and a pooling that shrink the image four times. False by default.</summary>
    public bool SmallImageStem { get; set; }

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        ValidateRate(DropRate, nameof(DropRate));
        if (StemChannels < 1) throw new ArgumentOutOfRangeException(nameof(StemChannels), StemChannels, "The first convolution needs at least 1 channel.");
    }
}
