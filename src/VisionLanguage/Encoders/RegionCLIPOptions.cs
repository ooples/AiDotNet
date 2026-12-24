namespace AiDotNet.VisionLanguage.Encoders;

/// <summary>
/// Configuration options for the RegionCLIP model.
/// </summary>
/// <remarks>
/// <para>
/// RegionCLIP (Zhong et al., CVPR 2022) extends CLIP to learn region-level (object-level) visual
/// representations rather than just image-level ones. It generates region-text pairs from image
/// captions using object proposals and learns to align individual image regions with their
/// corresponding text descriptions.
/// </para>
/// <para>
/// <b>For Beginners:</b> Regular CLIP understands whole images ("a dog in a park"), but RegionCLIP
/// understands specific parts of images ("the dog" vs "the park" vs "the bench"). This is useful
/// for tasks like object detection, where you need to understand individual objects in an image.
/// </para>
/// </remarks>
public class RegionCLIPOptions : ContrastiveEncoderOptions
{
    // The SGD paper rate is also the initial option value. When the user clears it, the
    // native SGD path resolves this recipe while Adam-family optimizers retain their own defaults.
    internal const double DefaultSgdLearningRate = 0.002;

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public RegionCLIPOptions(RegionCLIPOptions other)
        : base(other)
    {
        LossType = other.LossType;
        Domain = other.Domain;
        MaxRegionsPerImage = other.MaxRegionsPerImage;
        RegionFeatureDim = other.RegionFeatureDim;
        RoIPoolSize = other.RoIPoolSize;
        RegionTextIoUThreshold = other.RegionTextIoUThreshold;
        UsePseudoLabels = other.UsePseudoLabels;
        UseResNet50Backbone = other.UseResNet50Backbone;
        ResNetStageWidths = other.ResNetStageWidths.ToArray();
        ResNetStageDepths = other.ResNetStageDepths.ToArray();
    }

    /// <summary>
    /// Gets or sets the contrastive loss type.
    /// </summary>
    public ContrastiveLossType LossType { get; set; } = ContrastiveLossType.InfoNCE;

    /// <summary>
    /// Gets or sets the domain specialization.
    /// </summary>
    public DomainSpecialization Domain { get; set; } = DomainSpecialization.RegionLevel;

    /// <summary>
    /// Gets or sets the maximum number of region proposals per image.
    /// </summary>
    public int MaxRegionsPerImage { get; set; } = 100;

    /// <summary>
    /// Gets or sets the region feature dimension from the RoI pooling layer.
    /// </summary>
    public int RegionFeatureDim { get; set; } = 1024;

    /// <summary>
    /// Gets or sets the RoI (Region of Interest) pooling output size.
    /// </summary>
    public int RoIPoolSize { get; set; } = 7;

    /// <summary>
    /// Gets or sets the IoU threshold for region-text assignment.
    /// </summary>
    public double RegionTextIoUThreshold { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets whether to use pseudo-labels generated from CLIP for region-text pairs.
    /// </summary>
    public bool UsePseudoLabels { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the native visual encoder uses the paper-default ResNet-50
    /// backbone. Set to <see langword="false"/> to use the configurable ViT path.
    /// </summary>
    public bool UseResNet50Backbone { get; set; } = true;

    /// <summary>
    /// Gets or sets the output widths of the four ResNet bottleneck stages.
    /// </summary>
    public int[] ResNetStageWidths { get; set; } = [256, 512, 1024, 2048];

    /// <summary>
    /// Gets or sets the block counts of the four ResNet bottleneck stages.
    /// </summary>
    public int[] ResNetStageDepths { get; set; } = [3, 4, 6, 3];

    /// <summary>
    /// Initializes default RegionCLIP options.
    /// </summary>
    public RegionCLIPOptions()
    {
        // The paper's default pretraining recipe uses CLIP ResNet-50 encoders,
        // 100 regions per image, SGD at 0.002, and temperature 0.01.
        VisionEncoderVariant = ViTVariant.ViTB32;
        ImageSize = 224;
        VisionEmbeddingDim = 768;
        TextEmbeddingDim = 512;
        ProjectionDim = 512;
        Temperature = 0.01;
        LearningRate = DefaultSgdLearningRate;
        WeightDecay = 0.0;
    }
}
