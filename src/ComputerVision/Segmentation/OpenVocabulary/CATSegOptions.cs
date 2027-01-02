using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// Configuration options for CAT-Seg cost aggregation open-vocabulary segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the CATSeg model. The defaults are the official ViT-B
/// configuration (KU-CVLAB/CAT-Seg <c>configs/vitb_384.yaml</c>): a CLIP ViT-B/16 at 384 x 384, a 128-wide cost
/// aggregator of two layers and a two-stage upsampling decoder. The CLIP projection always maps to the text encoder's
/// embedding width.</para>
/// </remarks>
public class CATSegOptions : TextQueriedSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public CATSegOptions()
    {
        NumClasses = 150;
        DropRate = 0.0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public CATSegOptions(CATSegOptions other)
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
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MaxGradientNorm = other.MaxGradientNorm;
        ClipWidth = other.ClipWidth;
        ClipLayers = other.ClipLayers;
        ClipHeads = other.ClipHeads;
        ClipPatchSize = other.ClipPatchSize;
        ClipPretrainingImageSize = other.ClipPretrainingImageSize;
        ClipResolution = other.ClipResolution;
        HiddenDim = other.HiddenDim;
        GuidanceDim = other.GuidanceDim;
        AggregatorLayers = other.AggregatorLayers;
        AttentionHeads = other.AttentionHeads;
        WindowSize = other.WindowSize;
        PoolingSize = other.PoolingSize;
        ClassPaddingLength = other.ClassPaddingLength;
        DecoderDims = (int[])other.DecoderDims.Clone();
        DecoderGuidanceDims = (int[])other.DecoderGuidanceDims.Clone();
        DecoderGuidanceProjectionDims = (int[])other.DecoderGuidanceProjectionDims.Clone();
    }

    /// <summary>Gets or sets the CLIP transformer width.</summary>
    /// <value>768 (CLIP ViT-B/16).</value>
    public int ClipWidth { get; set; } = 768;

    /// <summary>Gets or sets the number of CLIP transformer blocks. The patch tokens after blocks <c>L/3 - 1</c> and
    /// <c>2L/3 - 1</c> (3 and 7 for ViT-B) guide the decoder.</summary>
    /// <value>12 (CLIP ViT-B/16).</value>
    public int ClipLayers { get; set; } = 12;

    /// <summary>Gets or sets the CLIP attention heads.</summary>
    /// <value>12 (CLIP ViT-B/16).</value>
    public int ClipHeads { get; set; } = 12;

    /// <summary>Gets or sets the CLIP patch size.</summary>
    /// <value>16.</value>
    public int ClipPatchSize { get; set; } = 16;

    /// <summary>Gets or sets the image size CLIP's positional embedding was trained at.</summary>
    /// <value>224.</value>
    public int ClipPretrainingImageSize { get; set; } = 224;

    /// <summary>Gets or sets the side every image is resized to for CLIP.</summary>
    /// <value>384 (a 24 x 24 patch grid).</value>
    public int ClipResolution { get; set; } = 384;

    /// <summary>Gets or sets the cost aggregator's width (<c>HIDDEN_DIMS</c>).</summary>
    /// <value>128.</value>
    public int HiddenDim { get; set; } = 128;

    /// <summary>Gets or sets the width of the projected text and appearance guidance
    /// (<c>TEXT_GUIDANCE_PROJ_DIM</c>, <c>APPEARANCE_GUIDANCE_PROJ_DIM</c>).</summary>
    /// <value>128.</value>
    public int GuidanceDim { get; set; } = 128;

    /// <summary>Gets or sets the number of aggregator layers (spatial then class aggregation).</summary>
    /// <value>2.</value>
    public int AggregatorLayers { get; set; } = 2;

    /// <summary>Gets or sets the aggregator's attention heads.</summary>
    /// <value>4.</value>
    public int AttentionHeads { get; set; } = 4;

    /// <summary>Gets or sets the Swin window size of the spatial aggregation (shifted by half in every second block).</summary>
    /// <value>12.</value>
    public int WindowSize { get; set; } = 12;

    /// <summary>Gets or sets the average-pooling size of the class aggregation.</summary>
    /// <value>2.</value>
    public int PoolingSize { get; set; } = 2;

    /// <summary>Gets or sets the class count the class aggregation pads to with learned tokens; more classes keep only
    /// those with the highest cost.</summary>
    /// <value>256.</value>
    public int ClassPaddingLength { get; set; } = 256;

    /// <summary>Gets or sets the two decoder stages' widths (<c>DECODER_DIMS</c>).</summary>
    /// <value>{ 64, 32 }.</value>
    public int[] DecoderDims { get; set; } = { 64, 32 };

    /// <summary>Gets or sets the widths the intermediate CLIP tokens are upsampled to (<c>DECODER_GUIDANCE_DIMS</c>).</summary>
    /// <value>{ 256, 128 }.</value>
    public int[] DecoderGuidanceDims { get; set; } = { 256, 128 };

    /// <summary>Gets or sets the decoder guidance's projected widths (<c>DECODER_GUIDANCE_PROJ_DIMS</c>).</summary>
    /// <value>{ 32, 16 }.</value>
    public int[] DecoderGuidanceProjectionDims { get; set; } = { 32, 16 };

    /// <inheritdoc/>
    private protected override bool SupportsIgnoreIndex => true;

    /// <summary>
    /// Gets or sets the base AdamW learning rate.
    /// </summary>
    /// <value>Defaults to 0.0002, matching the official CAT-Seg training configuration.</value>
    public double LearningRate { get; set; } = 2e-4;

    /// <summary>
    /// Gets or sets the decoupled AdamW weight decay.
    /// </summary>
    /// <value>Defaults to 0.0001, matching the official CAT-Seg training configuration.</value>
    public double WeightDecay { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the maximum global gradient norm used by AdamW.
    /// </summary>
    /// <value>Defaults to 0.01, matching CAT-Seg's official full-model gradient clipping.</value>
    public double MaxGradientNorm { get; set; } = 0.01;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1).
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
        Require(ClipResolution, nameof(ClipResolution));
        Require(HiddenDim, nameof(HiddenDim));
        Require(GuidanceDim, nameof(GuidanceDim));
        Require(AggregatorLayers, nameof(AggregatorLayers));
        Require(AttentionHeads, nameof(AttentionHeads));
        Require(WindowSize, nameof(WindowSize));
        Require(PoolingSize, nameof(PoolingSize));
        if (ClassPaddingLength < 0)
            throw new ArgumentException($"{nameof(ClassPaddingLength)} cannot be negative.", OptionsParameterName);
        if (ClipLayers < 3)
            throw new ArgumentException($"{nameof(ClipLayers)} must be at least 3: two intermediate blocks guide the decoder.", OptionsParameterName);
        if (ClipWidth % ClipHeads != 0 || HiddenDim % AttentionHeads != 0)
            throw new ArgumentException("Each attention width must divide by its head count.", OptionsParameterName);
        if (ClipResolution % ClipPatchSize != 0)
            throw new ArgumentException($"{nameof(ClipResolution)} must be a multiple of {nameof(ClipPatchSize)}.", OptionsParameterName);
        // The cost map is the CLIP patch grid; the Swin window shrinks to the grid when larger, and must then tile it.
        int grid = ClipResolution / ClipPatchSize, window = Math.Min(WindowSize, grid);
        if (grid % window != 0)
            throw new ArgumentException($"The {grid}x{grid} CLIP patch grid does not tile into {window}x{window} windows: choose a {nameof(ClipResolution)} / {nameof(ClipPatchSize)} that divides by {nameof(WindowSize)}.", OptionsParameterName);
        if (PoolingSize > grid)
            throw new ArgumentException($"{nameof(PoolingSize)} ({PoolingSize}) cannot exceed the {grid}x{grid} CLIP patch grid it pools.", OptionsParameterName);
        if (DecoderDims is not { Length: 2 } || DecoderGuidanceDims is not { Length: 2 } || DecoderGuidanceProjectionDims is not { Length: 2 })
            throw new ArgumentException("CAT-Seg's decoder has two stages: give two widths of each kind.", OptionsParameterName);
        if (DecoderDims.Any(d => d < 16 || d % 16 != 0))
            throw new ArgumentException($"{nameof(DecoderDims)} must be multiples of 16 (GroupNorm of width / 16 groups).", OptionsParameterName);
        if (DecoderGuidanceDims.Any(d => d < 1) || DecoderGuidanceProjectionDims[0] >= HiddenDim
            || DecoderGuidanceProjectionDims[1] >= DecoderDims[0] || DecoderGuidanceProjectionDims.Any(d => d < 1))
            throw new ArgumentException("Each decoder guidance projection must be positive and narrower than the stage it joins.", OptionsParameterName);
    }
}
