using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the U2Seg model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> U2Seg is a unified unsupervised segmentation framework that performs
/// instance, semantic, and panoptic segmentation without requiring any human annotations.
/// Options inherit from NeuralNetworkOptions.
/// </para>
/// </remarks>
public class U2SegOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public U2SegOptions()
    {
        NumClasses = 28;    // u2seg_R50_800.yaml SEM_SEG_HEAD.NUM_CLASSES (27 stuff clusters + things)
        DropRate = 0.1;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public U2SegOptions(U2SegOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        MaxGradNorm = other.MaxGradNorm;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        CustomLayerRole = other.CustomLayerRole;
        IgnoreIndex = other.IgnoreIndex;
        ArchitectureOverride = other.ArchitectureOverride;
    }

    /// <summary>
    /// Gets or sets what the layers supplied through the architecture stand for: the whole network (default), or the
    /// model's backbone. Not read when the architecture supplies no layers.
    /// </summary>
    /// <value>The default is <see cref="AiDotNet.Enums.CustomLayerRole.WholeNetwork"/>.</value>
    /// <remarks>
    /// <para>
    /// <see cref="AiDotNet.Enums.CustomLayerRole.WholeNetwork"/>: the layers run as a plain chain whose output is the
    /// per-pixel class scores. <see cref="AiDotNet.Enums.CustomLayerRole.Backbone"/>: U2Seg builds its
    /// feature pyramid, semantic head and cascade mask head
    /// on the layers' feature maps <c>[B, C, H, W]</c>, of any width; missing strides are resized from the maps there are.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Read only when the architecture supplies its own layers; the generated fixtures build the paper's network.")]
    public AiDotNet.Enums.CustomLayerRole CustomLayerRole { get; set; } = AiDotNet.Enums.CustomLayerRole.WholeNetwork;

    /// <summary>A network configuration that replaces the paper's (reduced widths for tests).</summary>
    internal U2SegConfiguration? ArchitectureOverride { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1).
    /// </exception>
    public void Validate() => ValidateSegmentationCore();
}
