using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// Configuration options for Mask-Adapter open-vocabulary segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the MaskAdapter model. The defaults are the official configuration (hustvl/MaskAdapter <c>mask_adapter_convnext_large_cocopan_eval_ade20k.yaml</c>): a frozen open_clip ConvNeXt-L at 768 x 768 and a 768-wide adapter of three ConvNeXt blocks giving 16 activation maps per mask. The CLIP projection always maps to the text encoder's embedding width.</para>
/// </remarks>
public class MaskAdapterOptions : TextQueriedSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public MaskAdapterOptions()
    {
        NumClasses = 150;
        DropRate = 0.0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MaskAdapterOptions(MaskAdapterOptions other)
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
        ClipMlpHead = other.ClipMlpHead;
        ClipResolution = other.ClipResolution;
        MaskInChannels = other.MaskInChannels;
        AdapterChannels = other.AdapterChannels;
        NumOutputMaps = other.NumOutputMaps;
        AdapterBlocks = other.AdapterBlocks;
    }

    /// <summary>Gets or sets the widths of the frozen ConvNeXt CLIP tower's four stages.</summary>
    /// <value>{ 192, 384, 768, 1536 } (open_clip <c>convnext_large_d_320</c>).</value>
    public int[] ClipDims { get; set; } = { 192, 384, 768, 1536 };

    /// <summary>Gets or sets the blocks in each of the ConvNeXt CLIP tower's four stages.</summary>
    /// <value>{ 3, 3, 27, 3 }.</value>
    public int[] ClipDepths { get; set; } = { 3, 3, 27, 3 };

    /// <summary>Gets or sets whether CLIP's head is open_clip's MLP projection (the <c>_d</c> models) rather than a linear one.</summary>
    /// <value>true.</value>
    public bool ClipMlpHead { get; set; } = true;

    /// <summary>Gets or sets the side every image is resized to for CLIP (a multiple of 32).</summary>
    /// <value>768.</value>
    public int ClipResolution { get; set; } = 768;

    /// <summary>Gets or sets the width of the mask downscaling (<c>MASK_IN_CHANNELS</c>).</summary>
    /// <value>16.</value>
    public int MaskInChannels { get; set; } = 16;

    /// <summary>Gets or sets the adapter's width (<c>NUM_CHANNELS</c>).</summary>
    /// <value>768.</value>
    public int AdapterChannels { get; set; } = 768;

    /// <summary>Gets or sets the semantic activation maps per mask (<c>NUM_OUTPUT_MAPS</c>).</summary>
    /// <value>16.</value>
    public int NumOutputMaps { get; set; } = 16;

    /// <summary>Gets or sets the adapter's ConvNeXt blocks.</summary>
    /// <value>3.</value>
    public int AdapterBlocks { get; set; } = 3;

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
        if (MaskInChannels < 4 || MaskInChannels % 4 != 0)
            throw new ArgumentException($"{nameof(MaskInChannels)} must be a positive multiple of 4.", OptionsParameterName);
        Require(AdapterChannels, nameof(AdapterChannels));
        Require(NumOutputMaps, nameof(NumOutputMaps));
        Require(AdapterBlocks, nameof(AdapterBlocks));
    }
}
