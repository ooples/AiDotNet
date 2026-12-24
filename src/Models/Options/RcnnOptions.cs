namespace AiDotNet.Models.Options;

/// <summary>The project whose published R-CNN configuration and weights a model follows.</summary>
public enum RcnnPreset
{
    /// <summary>torchvision 0.29 (<c>fasterrcnn_resnet50_fpn</c>, <c>maskrcnn_resnet50_fpn</c>). It has no Cascade R-CNN.</summary>
    Torchvision = 0,

    /// <summary>MMDetection 3 (<c>faster-rcnn_r50_fpn</c>, <c>mask-rcnn_r50_fpn</c>).</summary>
    MMDetection = 1,

    /// <summary>Detectron2 (<c>faster_rcnn_R_50_FPN</c>, <c>mask_rcnn_R_50_FPN</c>).</summary>
    Detectron2 = 2,
}

/// <summary>Proposal, region pooling, backbone and box loss settings for Faster R-CNN and Mask R-CNN.</summary>
/// <remarks>
/// <para><b>Reference:</b> Ren et al., <i>Faster R-CNN: Towards Real-Time Object Detection with Region Proposal
/// Networks</i> (2015), Lin et al., <i>Feature Pyramid Networks for Object Detection</i> (2017), and He et al.,
/// <i>Mask R-CNN</i> (2017).</para>
/// <para>A typical ResNet-50 feature pyramid processes an image resized to an 800-pixel short side with a
/// 1333-pixel maximum long side. The five levels use square anchors from 32 to 512 pixels. The proposal network
/// supplies up to 1000 candidate boxes per image at inference and the detector returns up to 100 detections.</para>
/// <para>Explicit overrides take precedence over <see cref="Preset"/>. <see cref="ModelOptions.Seed"/> overrides
/// the parent seed for weight initialization only. The parent seed still controls training samples.</para>
/// <para><b>For Beginners:</b> The first stage proposes boxes that may contain objects. The second stage classifies
/// them and improves their positions. Mask R-CNN also predicts which pixels belong to each object.</para>
/// </remarks>
public sealed class RcnnOptions : ModelOptions
{
    /// <summary>Creates R-CNN options with all overrides unset.</summary>
    public RcnnOptions() { }

    /// <summary>Copies the seed and all overrides, preserving unset values and copying both anchor arrays.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public RcnnOptions(RcnnOptions other) : base(other)
    {
        Preset = other.Preset;
        TrainingProposals = other.TrainingProposals;
        InferenceProposals = other.InferenceProposals;
        ProposalNmsThreshold = other.ProposalNmsThreshold;
        AnchorSizes = (double[]?)other.AnchorSizes?.Clone();
        AnchorAspectRatios = (double[]?)other.AnchorAspectRatios?.Clone();
        SmoothL1Beta = other.SmoothL1Beta;
        ProposalSmoothL1Beta = other.ProposalSmoothL1Beta;
        RoiSamplingRatio = other.RoiSamplingRatio;
        AlignedRoiPooling = other.AlignedRoiPooling;
        DownsampleInFirstConvolution = other.DownsampleInFirstConvolution;
        BgrInput = other.BgrInput;
        TrainBackboneNormWeights = other.TrainBackboneNormWeights;
        IgnoreAnchorsOutsideImage = other.IgnoreAnchorsOutsideImage;
    }

    /// <summary>Gets or sets which project's configuration and checkpoint names the model follows.</summary>
    /// <value>A supported project, or <see langword="null"/> for torchvision.</value>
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

    /// <summary>Gets or sets how many region proposals survive during training.</summary>
    /// <value>A positive count before suppression per pyramid level and after suppression per image. With
    /// <see langword="null"/>, torchvision keeps 2000 at each step. MMDetection and Detectron2 keep 2000 before
    /// and 1000 after.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Proposals mark likely objects. Keeping more of them can help find crowded
    /// objects at the cost of more work per training step.</para>
    /// </remarks>
    public int? TrainingProposals { get; set; }

    /// <summary>Gets or sets how many proposals survive during prediction.</summary>
    /// <value>A positive count per level before suppression and per image afterwards, or <see langword="null"/>
    /// for 1000.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A lower limit saves time, but a true object may drop out before the model can
    /// classify it.</para>
    /// </remarks>
    public int? InferenceProposals { get; set; }

    /// <summary>Gets or sets the overlap threshold for suppressing duplicate proposals on each pyramid level.</summary>
    /// <value>An intersection-over-union fraction from 0 to 1 inclusive, or <see langword="null"/> for 0.7.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When two boxes overlap more than this amount, the lower-scoring box is dropped.
    /// Reduce the threshold to remove more duplicates.</para>
    /// </remarks>
    public double? ProposalNmsThreshold { get; set; }

    /// <summary>Gets or sets the side lengths of the square reference boxes on the five pyramid levels.</summary>
    /// <value>Five finite positive lengths in input pixels, finest level first, or <see langword="null"/> for 32,
    /// 64, 128, 256 and 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The model adjusts these boxes to fit the objects it sees. Smaller anchors can
    /// help when most objects occupy only a few pixels.</para>
    /// </remarks>
    public double[]? AnchorSizes { get; set; }

    /// <summary>Gets or sets the height-to-width ratios of the anchors at each position.</summary>
    /// <value>One or more finite positive ratios, or <see langword="null"/> for 0.5, 1 and 2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A ratio of 2 describes a box twice as tall as it is wide. The number of ratios
    /// determines the size of the proposal head. Published weights require three.</para>
    /// </remarks>
    public double[]? AnchorAspectRatios { get; set; }

    /// <summary>Gets or sets the box error at which the smooth L1 loss changes from quadratic to linear.</summary>
    /// <value>A finite nonnegative threshold, or <see langword="null"/> for 1/9 with torchvision and 0 with
    /// MMDetection or Detectron2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Smoothing reduces the influence of small box errors during training. Zero uses
    /// the absolute error directly.</para>
    /// </remarks>
    public double? SmoothL1Beta { get; set; }

    /// <summary>Gets or sets the smooth L1 threshold for the proposal network alone.</summary>
    /// <value>A finite nonnegative threshold, or <see langword="null"/> to follow <see cref="SmoothL1Beta"/> and
    /// its preset default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set this separately to change how the first stage learns to place boxes without
    /// changing the second stage.</para>
    /// </remarks>
    public double? ProposalSmoothL1Beta { get; set; }

    /// <summary>Gets or sets the number of samples per side of each pooled region cell.</summary>
    /// <value>A nonnegative count, or <see langword="null"/> for 2 with torchvision and 0 with MMDetection or
    /// Detectron2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A value of 2 averages four samples per output cell. Zero adapts the number of
    /// samples to the size of the region.</para>
    /// </remarks>
    public int? RoiSamplingRatio { get; set; }

    /// <summary>Gets or sets whether region pooling shifts sample positions by half a feature cell.</summary>
    /// <value><see langword="null"/> uses false for torchvision and true for MMDetection or Detectron2. An
    /// explicit value overrides the preset.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Alignment places samples at the centres of feature cells. Use the convention
    /// that was used to train the weights.</para>
    /// </remarks>
    public bool? AlignedRoiPooling { get; set; }

    /// <summary>Gets or sets whether a ResNet bottleneck downsamples in its first 1×1 convolution.</summary>
    /// <value><see langword="true"/> selects the 1×1 convolution and <see langword="false"/> selects the 3×3
    /// convolution. With <see langword="null"/>, only Detectron2 uses the first convolution.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The layer that halves the image resolution affects which details survive.
    /// ResNet-18 and ResNet-34 lack bottleneck blocks and reject an explicit value.</para>
    /// </remarks>
    public bool? DownsampleInFirstConvolution { get; set; }

    /// <summary>Gets or sets whether the network reads blue, green and red channels in that order.</summary>
    /// <value><see langword="true"/> selects BGR and <see langword="false"/> selects RGB. With
    /// <see langword="null"/>, only Detectron2 uses BGR.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Supply images, means and standard deviations in RGB order either way. The
    /// detector handles the conversion for its weights.</para>
    /// </remarks>
    public bool? BgrInput { get; set; }

    /// <summary>Gets or sets whether to train the scale and shift of backbone batch normalization after loading
    /// published weights.</summary>
    /// <value><see langword="null"/> uses true for MMDetection and false for the other presets. An explicit value
    /// overrides this choice.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The stored averages stay fixed for published weights. This setting lets the
    /// model adjust how it scales and shifts normalized features in trainable layers. Training from scratch learns
    /// both parameters.</para>
    /// </remarks>
    public bool? TrainBackboneNormWeights { get; set; }

    /// <summary>Gets or sets whether training excludes anchors that cross an image border.</summary>
    /// <value><see langword="true"/> excludes those anchors, <see langword="false"/> keeps them, and
    /// <see langword="null"/> keeps them in every preset.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Keeping these anchors lets the model learn from candidate boxes that extend
    /// beyond the visible part of the picture.</para>
    /// </remarks>
    public bool? IgnoreAnchorsOutsideImage { get; set; }
}
