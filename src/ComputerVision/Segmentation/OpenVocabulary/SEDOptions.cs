using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// Configuration options for SED simple encoder-decoder open-vocabulary segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the SED model. The defaults are the official ConvNeXt-B configuration (xb534/SED <c>configs/convnextB_768.yaml</c>): an open_clip ConvNeXt-B at 768 x 768, a 128-wide cost embedding and a three-stage gradual fusion decoder. The CLIP projection always maps to the text encoder's embedding width.</para>
/// </remarks>
public class SEDOptions : TextQueriedSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public SEDOptions()
    {
        NumClasses = 150;
        DropRate = 0.0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SEDOptions(SEDOptions other)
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
        ClipDims = (int[])other.ClipDims.Clone();
        ClipDepths = (int[])other.ClipDepths.Clone();
        ClipResolution = other.ClipResolution;
        HiddenDim = other.HiddenDim;
        DecoderDims = (int[])other.DecoderDims.Clone();
        DecoderGuidanceProjectionDims = (int[])other.DecoderGuidanceProjectionDims.Clone();
        AttentionHeads = other.AttentionHeads;
        PoolingSize = other.PoolingSize;
        DecoderKernelSize = other.DecoderKernelSize;
        EarlyRejectionTopK = other.EarlyRejectionTopK;
    }

    /// <summary>Gets or sets the widths of the ConvNeXt CLIP tower's four stages.</summary>
    /// <value>{ 128, 256, 512, 1024 } (open_clip <c>convnext_base_w_320</c>).</value>
    public int[] ClipDims { get; set; } = { 128, 256, 512, 1024 };

    /// <summary>Gets or sets the blocks in each of the ConvNeXt CLIP tower's four stages.</summary>
    /// <value>{ 3, 3, 27, 3 }.</value>
    public int[] ClipDepths { get; set; } = { 3, 3, 27, 3 };

    /// <summary>Gets or sets the side every image is resized to for CLIP (a multiple of 32).</summary>
    /// <value>768 (a 24 x 24 cost map).</value>
    public int ClipResolution { get; set; } = 768;

    /// <summary>Gets or sets the width the cost map is embedded to (<c>HIDDEN_DIMS</c>).</summary>
    /// <value>128.</value>
    public int HiddenDim { get; set; } = 128;

    /// <summary>Gets or sets the three decoder stages' widths (<c>DECODER_DIMS</c>).</summary>
    /// <value>{ 64, 32, 16 }.</value>
    public int[] DecoderDims { get; set; } = { 64, 32, 16 };

    /// <summary>Gets or sets the widths of the image and cost-map guidance joining each decoder stage (<c>DECODER_GUIDANCE_PROJ_DIMS</c>).</summary>
    /// <value>{ 32, 16, 8 }.</value>
    public int[] DecoderGuidanceProjectionDims { get; set; } = { 32, 16, 8 };

    /// <summary>Gets or sets the class aggregation's attention heads.</summary>
    /// <value>4.</value>
    public int AttentionHeads { get; set; } = 4;

    /// <summary>Gets or sets the class aggregation's average-pooling size.</summary>
    /// <value>2.</value>
    public int PoolingSize { get; set; } = 2;

    /// <summary>Gets or sets the kernel of the decoder's ConvNeXt blocks.</summary>
    /// <value>9.</value>
    public int DecoderKernelSize { get; set; } = 9;

    /// <summary>Gets or sets category early rejection's top-K: when set, inference decodes only the classes in some pixel's top K of each auxiliary map (<c>TEST.FAST_INFERENCE</c> with <c>TEST.TOPK</c>).</summary>
    /// <value>null, decoding every class, as the paper's reported results do (<c>FAST_INFERENCE: False</c>).</value>
    public int? EarlyRejectionTopK { get; set; } = null;

    /// <inheritdoc/>
    private protected override bool SupportsIgnoreIndex => true;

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
        if (ClipDims is not { Length: 4 } || ClipDepths is not { Length: 4 } || ClipDims.Any(d => d < 1) || ClipDepths.Any(d => d < 1))
            throw new ArgumentException("The ConvNeXt tower has four stages of positive width and depth.", OptionsParameterName);
        if (ClipResolution < 32 || ClipResolution % 32 != 0)
            throw new ArgumentException($"{nameof(ClipResolution)} must be a positive multiple of 32.", OptionsParameterName);
        Require(HiddenDim, nameof(HiddenDim));
        Require(AttentionHeads, nameof(AttentionHeads));
        Require(PoolingSize, nameof(PoolingSize));
        if (PoolingSize > ClipResolution / 32)
            throw new ArgumentException($"{nameof(PoolingSize)} ({PoolingSize}) cannot exceed the {ClipResolution / 32}x{ClipResolution / 32} stride-32 CLIP map the first decoder stage pools.", OptionsParameterName);
        Require(DecoderKernelSize, nameof(DecoderKernelSize));
        if (DecoderKernelSize % 2 == 0)
            throw new ArgumentException($"{nameof(DecoderKernelSize)} must be odd.", OptionsParameterName);
        if (DecoderDims is not { Length: 3 } || DecoderGuidanceProjectionDims is not { Length: 3 })
            throw new ArgumentException("SED's decoder has three stages: give three widths of each kind.", OptionsParameterName);
        if (DecoderDims.Any(d => d < 16 || d % 16 != 0))
            throw new ArgumentException($"{nameof(DecoderDims)} must be multiples of 16 (GroupNorm of width / 16 groups).", OptionsParameterName);
        int inputs = HiddenDim;
        for (int i = 0; i < 3; i++)
        {
            if (DecoderGuidanceProjectionDims[i] < 1 || DecoderGuidanceProjectionDims[i] >= inputs || inputs % AttentionHeads != 0)
                throw new ArgumentException("Each guidance width must be positive and narrower than its stage, and each stage width must divide by the heads.", OptionsParameterName);
            inputs = DecoderDims[i];
        }
        if (EarlyRejectionTopK is int k && k < 1)
            throw new ArgumentException($"{nameof(EarlyRejectionTopK)} must be positive when set.", OptionsParameterName);
    }
}
