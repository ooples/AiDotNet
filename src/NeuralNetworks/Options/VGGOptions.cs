using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the VGGNetwork.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The published classifier alone holds more than 100 million weights. For small images, such as
/// 32x32, a <see cref="ClassifierPoolSize"/> of 1 and a <see cref="ClassifierWidth"/> of 512 give a far smaller network;
/// it can't load the published classifier.</para>
/// </remarks>
public class VGGOptions : ImageClassifierOptions
{
    /// <summary>Creates the published settings.</summary>
    public VGGOptions()
    {
    }

    /// <summary>Copies every setting.</summary>
    /// <param name="other">The settings to copy.</param>
    public VGGOptions(VGGOptions other)
        : base(other)
    {
        ClassifierPoolSize = other.ClassifierPoolSize;
        ClassifierWidth = other.ClassifierWidth;
    }

    /// <summary>The height and width that the features are averaged to before the classifier; 7 by default.</summary>
    [PaperDefault(7, Source = "Table 1 with 224x224 images: five poolings leave 7x7; torchvision averages other image sizes to it")]
    public int ClassifierPoolSize { get; set; } = 7;

    /// <summary>The outputs of each of the two hidden layers of the classifier; 4096 by default.</summary>
    [PaperDefault(4096, Source = "Table 1: FC-4096, twice")]
    public int ClassifierWidth { get; set; } = 4096;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        if (ClassifierPoolSize < 1) throw new ArgumentOutOfRangeException(nameof(ClassifierPoolSize), ClassifierPoolSize, "The pooled size must be at least 1.");
        if (ClassifierWidth < 1) throw new ArgumentOutOfRangeException(nameof(ClassifierWidth), ClassifierWidth, "The hidden layers need at least 1 output.");
    }
}
