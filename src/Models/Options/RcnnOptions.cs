namespace AiDotNet.Models.Options;

/// <summary>Region-proposal and box-loss settings of the two-stage (R-CNN family) detectors.</summary>
/// <remarks>
/// <para>A setting left null takes the value the model was published with; for Faster R-CNN that is torchvision's
/// <c>fasterrcnn_resnet50_fpn</c>. A model that does not read these settings yet refuses them when it is built.</para>
/// <para><b>For Beginners:</b> a two-stage detector first proposes boxes that may hold an object and then classifies them.
/// These settings decide where it looks for proposals and how many of them it keeps. The defaults suit photographs;
/// smaller <see cref="AnchorSizes"/> help with tiny objects.</para>
/// </remarks>
public sealed class RcnnOptions
{
    /// <summary>
    /// Proposals kept per pyramid level before, and per image after, non-maximum suppression while training. Null: 2000.
    /// </summary>
    public int? TrainingProposals { get; set; }

    /// <summary>
    /// Proposals kept per pyramid level before, and per image after, non-maximum suppression at inference. Null: 1000.
    /// Fewer are faster and may miss objects.
    /// </summary>
    public int? InferenceProposals { get; set; }

    /// <summary>
    /// Overlap (IoU) above which the lower-scored of two proposals of one pyramid level is dropped. Null: 0.7.
    /// </summary>
    public double? ProposalNmsThreshold { get; set; }

    /// <summary>
    /// Side in network-input pixels of the square anchor of each pyramid level, finest first: one value for each of the five
    /// levels. Null: 32, 64, 128, 256, 512.
    /// </summary>
    public double[]? AnchorSizes { get; set; }

    /// <summary>
    /// Height-to-width ratios of the anchors at every position. Their number sets the size of the proposal head, so
    /// published weights load only with three. Null: 0.5, 1, 2.
    /// </summary>
    public double[]? AnchorAspectRatios { get; set; }

    /// <summary>
    /// Error below which the box losses are quadratic instead of linear; 0 makes them plain L1. Null: 1/9.
    /// </summary>
    public double? SmoothL1Beta { get; set; }
}
