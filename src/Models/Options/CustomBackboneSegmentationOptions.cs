namespace AiDotNet.Models.Options;

/// <summary>
/// Shared hyperparameters for the panoptic segmentation models whose decoder runs on any multi-scale backbone, so that
/// layers supplied through the architecture can replace either the backbone or the whole network.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> These models first turn an image into feature maps (the backbone) and then into masks and classes
/// (the decoder). <see cref="CustomLayerRole"/> says which of the two your own layers stand for.
/// </para>
/// </remarks>
public abstract class CustomBackboneSegmentationOptions : PanopticSegmentationOptions
{
    /// <summary>Initializes the shared custom backbone settings with their defaults.</summary>
    protected CustomBackboneSegmentationOptions()
    {
    }

    /// <summary>Copies the shared custom backbone settings and the inherited model settings.</summary>
    /// <param name="other">The source options.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    protected CustomBackboneSegmentationOptions(CustomBackboneSegmentationOptions other) : base(other)
    {
        CustomLayerRole = other.CustomLayerRole;
    }

    /// <summary>
    /// Gets or sets what the layers supplied through the architecture stand for: the whole network (default), or the
    /// model's backbone. Not read when the architecture supplies no layers.
    /// </summary>
    /// <value>The default is <see cref="AiDotNet.Enums.CustomLayerRole.WholeNetwork"/>.</value>
    /// <remarks>
    /// <para>
    /// <see cref="AiDotNet.Enums.CustomLayerRole.WholeNetwork"/>: the layers run as a plain chain whose output is the
    /// per-pixel class scores.
    /// </para>
    /// <para>
    /// <see cref="AiDotNet.Enums.CustomLayerRole.Backbone"/>: the model builds its own decoder and training loss on the
    /// layers' feature maps <c>[B, C, H, W]</c>, of any width; every resolution they pass through is used, and one alone is
    /// enough (missing strides are resized from it).
    /// </para>
    /// <para>
    /// ODISE's option of the same name (<see cref="AiDotNet.ComputerVision.Segmentation.Panoptic.ODISEOptions.CustomLayerRole"/>)
    /// defaults to <see cref="AiDotNet.Enums.CustomLayerRole.Backbone"/> instead. Each default keeps what the model did
    /// before the option existed: ODISE always added its query decoder to custom layers, these models ran them alone.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this alone unless you pass your own layers. Choose Backbone when your layers
    /// only turn an image into feature maps and the model should add its own decoder; choose WholeNetwork when your
    /// layers already produce the class scores.</para>
    /// </remarks>
    public AiDotNet.Enums.CustomLayerRole CustomLayerRole { get; set; } = AiDotNet.Enums.CustomLayerRole.WholeNetwork;
}
