using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// Configuration options for SAN (Side Adapter Network) open-vocabulary segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the SAN model. The defaults are the official configuration
/// (MendelXu/SAN <c>san_clip_vit_res4_coco.yaml</c>): a CLIP ViT-B/16 image tower, which is frozen, and an 8-block,
/// 240-wide side adapter with 100 mask queries. The CLIP projection always maps to the text encoder's embedding
/// width.</para>
/// </remarks>
public class SANOptions : TextQueriedSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public SANOptions()
    {
        NumClasses = 150;
        DropRate = 0.0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SANOptions(SANOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        CopyTextQuerySettings(other);

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ClipWidth = other.ClipWidth;
        ClipLayers = other.ClipLayers;
        ClipHeads = other.ClipHeads;
        ClipPatchSize = other.ClipPatchSize;
        ClipPretrainingImageSize = other.ClipPretrainingImageSize;
        ClipResolutionScale = other.ClipResolutionScale;
        FeatureLastLayer = other.FeatureLastLayer;
        SideAdapterWidth = other.SideAdapterWidth;
        SideAdapterDepth = other.SideAdapterDepth;
        SideAdapterHeads = other.SideAdapterHeads;
        SideAdapterPatchSize = other.SideAdapterPatchSize;
        NumQueries = other.NumQueries;
        MaskDecoderChannels = other.MaskDecoderChannels;
    }

    /// <summary>Gets or sets the CLIP transformer width.</summary>
    /// <value>768 (CLIP ViT-B/16).</value>
    public int ClipWidth { get; set; } = 768;

    /// <summary>Gets or sets the number of CLIP transformer blocks.</summary>
    /// <value>12 (CLIP ViT-B/16).</value>
    public int ClipLayers { get; set; } = 12;

    /// <summary>Gets or sets the CLIP attention heads.</summary>
    /// <value>12 (CLIP ViT-B/16).</value>
    public int ClipHeads { get; set; } = 12;

    /// <summary>Gets or sets the CLIP patch size.</summary>
    /// <value>16.</value>
    public int ClipPatchSize { get; set; } = 16;

    /// <summary>Gets or sets the image size CLIP's positional embedding was trained at (it is resized bicubically to
    /// other grids).</summary>
    /// <value>224.</value>
    public int ClipPretrainingImageSize { get; set; } = 224;

    /// <summary>Gets or sets the CLIP input's scale relative to the image (<c>CLIP_RESOLUTION</c>).</summary>
    /// <value>0.5: a 640 x 640 image reaches CLIP at 320 x 320.</value>
    public double ClipResolutionScale { get; set; } = 0.5;

    /// <summary>Gets or sets how many CLIP blocks extract features before the recognition head reruns the rest with the
    /// mask attention biases (<c>FEATURE_LAST_LAYER_IDX</c>).</summary>
    /// <value>9.</value>
    public int FeatureLastLayer { get; set; } = 9;

    /// <summary>Gets or sets the side adapter's width.</summary>
    /// <value>240.</value>
    public int SideAdapterWidth { get; set; } = 240;

    /// <summary>Gets or sets the side adapter's number of blocks. The CLIP features fuse into the first four; the last
    /// two are decoded.</summary>
    /// <value>8.</value>
    public int SideAdapterDepth { get; set; } = 8;

    /// <summary>Gets or sets the side adapter's attention heads.</summary>
    /// <value>6.</value>
    public int SideAdapterHeads { get; set; } = 6;

    /// <summary>Gets or sets the side adapter's patch size.</summary>
    /// <value>16.</value>
    public int SideAdapterPatchSize { get; set; } = 16;

    /// <summary>Gets or sets the number of mask queries.</summary>
    /// <value>100.</value>
    public int NumQueries { get; set; } = 100;

    /// <summary>Gets or sets the width of the mask decoder's MLPs.</summary>
    /// <value>256.</value>
    public int MaskDecoderChannels { get; set; } = 256;

    /// <inheritdoc/>
    private protected override bool SupportsIgnoreIndex => true;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), or when an architecture value is
    /// not positive or inconsistent (a width that does not divide by its heads, a side adapter of fewer than three
    /// blocks, or a feature extractor that leaves no CLIP block for the recognition head).
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        ValidateTextQuerySettings();
        Require(ClipWidth, nameof(ClipWidth));
        Require(ClipLayers, nameof(ClipLayers));
        Require(ClipHeads, nameof(ClipHeads));
        Require(ClipPatchSize, nameof(ClipPatchSize));
        Require(ClipPretrainingImageSize, nameof(ClipPretrainingImageSize));
        Require(FeatureLastLayer, nameof(FeatureLastLayer));
        Require(SideAdapterWidth, nameof(SideAdapterWidth));
        Require(SideAdapterDepth, nameof(SideAdapterDepth));
        Require(SideAdapterHeads, nameof(SideAdapterHeads));
        Require(SideAdapterPatchSize, nameof(SideAdapterPatchSize));
        Require(NumQueries, nameof(NumQueries));
        Require(MaskDecoderChannels, nameof(MaskDecoderChannels));
        if (double.IsNaN(ClipResolutionScale) || double.IsInfinity(ClipResolutionScale) || ClipResolutionScale <= 0)
            throw new ArgumentException($"{nameof(ClipResolutionScale)} must be a positive finite number.", OptionsParameterName);
        if (ClipWidth % ClipHeads != 0 || SideAdapterWidth % SideAdapterHeads != 0)
            throw new ArgumentException("Each transformer width must divide by its head count.", OptionsParameterName);
        if (FeatureLastLayer >= ClipLayers)
            throw new ArgumentException($"{nameof(FeatureLastLayer)} must leave at least one CLIP block for recognition.", OptionsParameterName);
        if (SideAdapterDepth < 3)
            throw new ArgumentException($"{nameof(SideAdapterDepth)} must be at least 3: CLIP features fuse into blocks 0 to 3.", OptionsParameterName);
        if (ClipPretrainingImageSize % ClipPatchSize != 0)
            throw new ArgumentException($"{nameof(ClipPretrainingImageSize)} must be a multiple of {nameof(ClipPatchSize)}.", OptionsParameterName);
    }
}
