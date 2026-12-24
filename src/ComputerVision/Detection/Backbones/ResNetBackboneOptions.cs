using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.Backbones;

/// <summary>
/// Configuration options for the ResNetBackbone detection backbone.
/// </summary>
/// <remarks>
/// <para>
/// Introduced by issue #2090: these values were constructor parameters, so the backbone advertised
/// no configuration surface at all and nothing could be set through an options object.
/// </para>
/// </remarks>
public class ResNetBackboneOptions : DetectionBackboneOptions
{
    /// <summary>
    /// Gets or sets which published size of the model to build. Default: <c>ResNetVariant.ResNet50</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The same architecture is usually published at several sizes. A bigger
    /// one is more accurate and slower; a smaller one fits where the big one will not. Picking a
    /// variant selects the widths and depths the paper reports for it - it changes the network that
    /// gets built, not merely how it is labelled.
    /// </para>
    /// </remarks>
    public ResNetVariant Variant { get; set; } = ResNetVariant.ResNet50;

    /// <summary>Whether a bottleneck block strides in its first 1x1 convolution (Detectron2) instead of its 3x3.</summary>
    internal bool DownsampleInFirstConvolution { get; set; }

    /// <summary>The "vd" ResNet of RT-DETR: a stem of three 3x3 convolutions and average-pooled shortcuts.</summary>
    internal bool DeepStem { get; set; }

    /// <summary>detectron2's FrozenBatchNorm2d in place of BatchNorm (fixed affine and statistics, never trained), as
    /// the Mask2Former-family R50 configurations use. Internal: set by the networks that embed this backbone.</summary>
    internal bool FrozenBatchNorm { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working backbone.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a dimension or multiplier is not greater than zero.
    /// </exception>
    public void Validate()
    {
        ValidateBackboneCore();
    }
}
