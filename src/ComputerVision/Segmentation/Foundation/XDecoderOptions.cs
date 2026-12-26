using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the X-Decoder model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> X-Decoder is a generalist vision decoder that handles referring
/// segmentation, open-vocabulary segmentation, and image captioning in one model.
/// Options inherit from NeuralNetworkOptions.
/// </para>
/// </remarks>
public class XDecoderOptions : CustomBackboneSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public XDecoderOptions()
    {
        NumClasses = 150;   // ADE20K
        NumQueries = 101;   // 100 object queries + the grounding/caption query
        DropRate = 0.3;     // backbone drop-path rate of the official configs
        ModelSize = XDecoderModelSize.Tiny;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public XDecoderOptions(XDecoderOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        NumStuffClasses = other.NumStuffClasses;
        NumClasses = other.NumClasses;
        NumQueries = other.NumQueries;
        DropRate = other.DropRate;
        CustomLayerRole = other.CustomLayerRole;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        ArchitectureOverride = other.ArchitectureOverride;
        ClassNames = other.ClassNames?.ToArray();
        ArchitectureScale = other.ArchitectureScale;
    }

    /// <summary>
    /// Gets or sets the class names a supplied text encoder embeds (one per class, in class order), or null for
    /// "class 0" to "class N-1". Unused without a text encoder.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> X-Decoder recognizes classes by comparing each object with the text embedding of
    /// its class name, so naming the classes ("person", "car", ...) is what makes the model open-vocabulary.</para>
    /// </remarks>
    public string[]? ClassNames { get; set; }

    /// <summary>A network configuration that replaces the one <see cref="ModelSize"/> selects (reduced widths for tests).</summary>
    internal XDecoderConfiguration? ArchitectureOverride { get; set; }

    /// <summary>
    /// A proportional reduction of the <see cref="ModelSize"/> configuration (tests): the selected size's paper
    /// configuration is built narrower and shallower, so every size still builds a distinct network. Null builds the
    /// paper size.
    /// </summary>
    internal AiDotNet.ComputerVision.Segmentation.Common.ArchitectureScale? ArchitectureScale { get; set; }

    /// <summary>
    /// Number of stuff (non-countable background) classes for panoptic segmentation.
    /// When null, defaults to numClasses / 3.
    /// </summary>
    public int? NumStuffClasses { get; set; }

    /// <summary>
    /// Gets or sets how many of the supplied layers form the encoder, when
    /// Architecture.Layers supplies the whole network (see <c>CustomLayerRole</c>).
    /// Null (the default) takes half of them. It must be between 1 and one less than the number of layers.
    /// </summary>
    /// <value>The number of encoder layers, or null (the default) to take half of the supplied layers.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Only matters if you pass your own list of layers: the first this many read the image,
    /// and the rest turn what they found into the prediction.</para>
    /// </remarks>
    public int? EncoderLayerCount { get; set; }

    /// <summary>
    /// Gets or sets the backbone size variant. Default: <see cref="XDecoderModelSize.Tiny"/>.
    /// </summary>
    public XDecoderModelSize ModelSize { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is inconsistent.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when <see cref="NumStuffClasses"/> is set but does not leave at least one thing
    /// class, i.e. it is outside 1..NumClasses-1.
    /// </exception>
    /// <remarks>
    /// <para>
    /// The stuff/thing split check moved here from the constructor along with the values it
    /// compares: both NumStuffClasses and NumClasses now live on this class, so the constructor
    /// is no longer where they can be checked against each other.
    /// </para>
    /// </remarks>
    public void Validate()
    {
        ValidateCore();
        ArchitectureScale?.Validate();

        if (NumStuffClasses is int stuff && (stuff <= 0 || stuff >= NumClasses))
        {
            throw new ArgumentOutOfRangeException(
                nameof(NumStuffClasses), "NumStuffClasses must be between 1 and NumClasses-1.");
        }

        if (ClassNames is not null && ClassNames.Length != NumClasses)
            throw new ArgumentException($"ClassNames has {ClassNames.Length} names but NumClasses is {NumClasses}.", nameof(ClassNames));
    }
}
