namespace AiDotNet.Models.Options;

/// <summary>The project whose published R-CNN configuration and weights a model follows.</summary>
public enum RcnnPreset
{
    /// <summary>torchvision 0.29 (<c>fasterrcnn_resnet50_fpn</c>, <c>maskrcnn_resnet50_fpn</c>). It has no Cascade R-CNN.</summary>
    Torchvision = 0,

    /// <summary>MMDetection 3 (<c>faster-rcnn_r50_fpn</c>, <c>mask-rcnn_r50_fpn</c>, <c>cascade-rcnn_r50_fpn</c>).</summary>
    MMDetection = 1,

    /// <summary>Detectron2 (<c>faster_rcnn_R_50_FPN</c>, <c>mask_rcnn_R_50_FPN</c>, <c>CascadeROIHeads</c>).</summary>
    Detectron2 = 2,
}

/// <summary>Region-proposal, pooling, backbone and box-loss settings of the two-stage (R-CNN family) detectors.</summary>
/// <remarks>
/// <para>A setting left null takes the value of <see cref="Preset"/>, and a setting with a value wins over it. A model that
/// does not read these settings refuses them when it is built.</para>
/// <para><b>For Beginners:</b> a two-stage detector first proposes boxes that may hold an object and then classifies them.
/// These settings decide where it looks for proposals and how many of them it keeps. The defaults suit photographs;
/// smaller <see cref="AnchorSizes"/> help with tiny objects.</para>
/// </remarks>
public sealed class RcnnOptions
{
    /// <summary>Creates the options with every setting left to its published value.</summary>
    public RcnnOptions()
    {
    }

    /// <summary>Copies every setting, null ones included.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public RcnnOptions(RcnnOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Preset = other.Preset;
        TrainingProposals = other.TrainingProposals;
        InferenceProposals = other.InferenceProposals;
        ProposalNmsThreshold = other.ProposalNmsThreshold;
        AnchorSizes = other.AnchorSizes?.ToArray();
        AnchorAspectRatios = other.AnchorAspectRatios?.ToArray();
        SmoothL1Beta = other.SmoothL1Beta;
        ProposalSmoothL1Beta = other.ProposalSmoothL1Beta;
        RoiSamplingRatio = other.RoiSamplingRatio;
        AlignedRoiPooling = other.AlignedRoiPooling;
        DownsampleInFirstConvolution = other.DownsampleInFirstConvolution;
        BgrInput = other.BgrInput;
        ScaleStageGradients = other.ScaleStageGradients;
        TrainBackboneNormWeights = other.TrainBackboneNormWeights;
        IgnoreAnchorsOutsideImage = other.IgnoreAnchorsOutsideImage;
    }

    /// <summary>
    /// The project whose values, checkpoint names and details the model follows. Null: the model's own published values,
    /// torchvision's for Faster and Mask R-CNN and MMDetection's for Cascade R-CNN.
    /// </summary>
    /// <remarks>
    /// <para>The values for Faster and Mask R-CNN on a ResNet-50 feature pyramid. A row that names no option has no setting of
    /// its own and always follows the preset.</para>
    /// <list type="table">
    /// <listheader><term>Setting</term><description>torchvision | MMDetection | Detectron2</description></listheader>
    /// <item><term><see cref="BgrInput"/></term><description>no | no | yes</description></item>
    /// <item><term>Mean of the red, green and blue channel, 0 to 255 (<c>ImageMean</c> of the detection options)</term>
    /// <description>123.675, 116.28, 103.53 in all three</description></item>
    /// <item><term>Standard deviation, 0 to 255 (<c>ImageStd</c> of the detection options)</term>
    /// <description>58.395, 57.12, 57.375 | the same | 1, 1, 1</description></item>
    /// <item><term><see cref="DownsampleInFirstConvolution"/></term><description>no | no | yes</description></item>
    /// <item><term><see cref="TrainBackboneNormWeights"/></term><description>no | yes | no</description></item>
    /// <item><term><see cref="ProposalSmoothL1Beta"/> and <see cref="SmoothL1Beta"/></term>
    /// <description>1/9 | 0 | 0</description></item>
    /// <item><term><see cref="RoiSamplingRatio"/></term><description>2 | 0 | 0</description></item>
    /// <item><term><see cref="AlignedRoiPooling"/></term><description>no | yes | yes</description></item>
    /// <item><term><see cref="TrainingProposals"/>, before and after suppression</term>
    /// <description>2000 and 2000 | 2000 and 1000 | 2000 and 1000</description></item>
    /// <item><term><see cref="InferenceProposals"/>, <see cref="ProposalNmsThreshold"/>, <see cref="AnchorSizes"/>,
    /// <see cref="AnchorAspectRatios"/> and <see cref="IgnoreAnchorsOutsideImage"/></term>
    /// <description>1000, 0.7, 32 to 512, 0.5 to 2 and no in all three</description></item>
    /// <item><term>Resized image side</term><description>rounded down | rounded | rounded</description></item>
    /// <item><term>Image resize</term><description>exact bilinear | OpenCV's 8-bit bilinear | Pillow's 8-bit bilinear, which
    /// averages when it shrinks</description></item>
    /// <item><term>Anchor corners</term><description>whole pixels | not rounded | not rounded</description></item>
    /// <item><term>Anchor spacing</term><description>input size over map size, rounded down | 4 to 64 | 4 to 64</description></item>
    /// <item><term>Anchors that overlap an object the most but below the positive threshold</term>
    /// <description>keep their own best object | are given that object, from an overlap of 0.3 | keep their own best object</description></item>
    /// <item><term>Proposal loss is divided by</term>
    /// <description>the sampled anchors | the sampled anchors | 256 per image, sampled or not</description></item>
    /// <item><term>Box shrinking</term><description>unlimited | at most by 62.5 | unlimited</description></item>
    /// <item><term>Smallest proposal and detection side</term><description>0.001 and 0.01 | any | any</description></item>
    /// <item><term>Mask channels</term><description>classes and background | classes | classes</description></item>
    /// <item><term>Mask targets</term><description>fractions, pooled like the boxes with an adaptive ratio | 0 or 1, cut at 0.5
    /// | 0 or 1, cut at 0.5</description></item>
    /// <item><term>Mask pasting</term><description>resized to whole pixels, a pixel is on above the threshold | sampled at the
    /// pixel centres, on from the threshold | the same as MMDetection</description></item>
    /// <item><term>Classes of the COCO weights</term><description>90, numbered by category id | 80 | 80</description></item>
    /// </list>
    /// <para>Presets do not differ in the box weights (10, 10, 5, 5), class-specific boxes, IoU threshold 0.5, 512 sampled boxes
    /// with 25% foreground, score threshold 0.05, suppression at 0.5, 100 detections, 800/1333 pixel sides and three trainable
    /// backbone layers.</para>
    /// <para><b>For Beginners:</b> three projects publish the same models with small differences. Pick the project whose weights
    /// you load; without published weights the default is a good choice.</para>
    /// </remarks>
    public RcnnPreset? Preset { get; set; }

    /// <summary>
    /// Proposals kept per pyramid level before, and per image after, non-maximum suppression while training. Null: 2000 with
    /// torchvision, 2000 before and 1000 after with MMDetection and Detectron2.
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
    /// Error below which the box losses are quadratic instead of linear; 0 makes them plain L1. Null: 1/9 with torchvision, 0
    /// with MMDetection and Detectron2.
    /// </summary>
    public double? SmoothL1Beta { get; set; }

    /// <summary>
    /// <see cref="SmoothL1Beta"/> for the proposal network alone. Null: <see cref="SmoothL1Beta"/>, or the preset's value when
    /// that is null too.
    /// </summary>
    public double? ProposalSmoothL1Beta { get; set; }

    /// <summary>
    /// Samples per side of each pooled cell; 0 takes as many as the region has feature cells there. Null: 2 with torchvision,
    /// 0 with MMDetection and Detectron2.
    /// </summary>
    public int? RoiSamplingRatio { get; set; }

    /// <summary>
    /// Whether region pooling shifts its samples by half a feature cell, onto the cells' centres. Null: no with torchvision,
    /// yes with MMDetection and Detectron2.
    /// </summary>
    public bool? AlignedRoiPooling { get; set; }

    /// <summary>
    /// Whether a bottleneck block of the backbone halves the resolution in its first (1x1) convolution instead of its second
    /// (3x3). Null: yes with Detectron2, no otherwise. ResNet-18 and 34 have no bottleneck blocks and refuse the setting.
    /// </summary>
    public bool? DownsampleInFirstConvolution { get; set; }

    /// <summary>
    /// Whether the network reads the channels as blue, green, red. Images are given in red, green, blue order either way, and so
    /// are their mean and standard deviation. Null: yes with Detectron2, no otherwise.
    /// </summary>
    public bool? BgrInput { get; set; }

    /// <summary>
    /// Whether each stage of a cascade passes only its share, one over the number of stages, of its gradient on to the feature
    /// pyramid. Models without stages refuse the setting.
    /// </summary>
    public bool? ScaleStageGradients { get; set; }

    /// <summary>
    /// Whether the scale and shift of the backbone's batch norms train after published weights were loaded; their statistics stay
    /// fixed either way. Null: yes with MMDetection, no otherwise. A model trained from random weights always trains them.
    /// </summary>
    public bool? TrainBackboneNormWeights { get; set; }

    /// <summary>
    /// Whether training leaves out the anchors that reach over the image's border. Null: no for Faster and Mask R-CNN.
    /// </summary>
    public bool? IgnoreAnchorsOutsideImage { get; set; }
}
