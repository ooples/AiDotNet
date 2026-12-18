using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Diffusion;

/// <summary>
/// Configuration options for MedSegDiff-V2 (Wu et al. 2024), as the official repository's README trains and samples it.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> MedSegDiff-V2 segments by denoising: it starts from random noise beside the image and
/// removes it over <see cref="DiffusionSteps"/> steps, guided by the image. The defaults are the authors' ISIC and BraTS
/// commands (<c>--num_channels 128 --num_res_blocks 2 --num_heads 1 --learn_sigma True --use_scale_shift_norm False
/// --attention_resolutions 16 --diffusion_steps 1000 --noise_schedule linear --num_ensemble 5</c>). Sampling runs every
/// step for every ensemble member, so a smaller <see cref="DiffusionSteps"/> or <see cref="EnsembleSize"/> makes
/// prediction much faster at some cost in accuracy.</para>
/// <para><see cref="SegmentationModelOptions.NumClasses"/> is the number of mask channels: 1 (the default) is the
/// released binary setting, where every non-zero target pixel is foreground.</para>
/// </remarks>
public class MedSegDiffV2SegmentationOptions : SegmentationModelOptions, IMedSegDiffV2Settings
{
    /// <summary>Initializes a new instance with default values.</summary>
    public MedSegDiffV2SegmentationOptions()
    {
        NumClasses = 1;
        DropRate = 0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MedSegDiffV2SegmentationOptions(MedSegDiffV2SegmentationOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        MaxGradNorm = other.MaxGradNorm;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelChannels = other.ModelChannels;
        ChannelMultipliers = other.ChannelMultipliers is null ? null : (int[])other.ChannelMultipliers.Clone();
        ResBlocksPerLevel = other.ResBlocksPerLevel;
        AttentionResolutions = (int[])other.AttentionResolutions.Clone();
        AttentionHeads = other.AttentionHeads;
        UseScaleShiftNorm = other.UseScaleShiftNorm;
        DiffusionSteps = other.DiffusionSteps;
        EnsembleSize = other.EnsembleSize;
    }

    /// <summary>The denoising U-Net's base width (<c>--num_channels</c>, 128). A multiple of 32; the highway's base width
    /// is a quarter of it.</summary>
    public int ModelChannels { get; set; } = 128;

    /// <summary>Width multipliers per U-Net level, starting at 1. Null (the default) takes the repository's choice for the
    /// input height: (1, 1, 2, 2, 4, 4) from 256, (1, 1, 2, 3, 4) from 128, (1, 2, 3, 4) below.</summary>
    public int[]? ChannelMultipliers { get; set; }

    /// <summary>Residual blocks per U-Net level (<c>--num_res_blocks</c>, 2).</summary>
    public int ResBlocksPerLevel { get; set; } = 2;

    /// <summary>The feature-map sides, for the input height, that get self-attention (<c>--attention_resolutions</c>,
    /// 16): a level attends when the input height divided by its downsampling rate is listed.</summary>
    public int[] AttentionResolutions { get; set; } = { 16 };

    /// <summary>Attention heads (<c>--num_heads</c>, 1).</summary>
    public int AttentionHeads { get; set; } = 1;

    /// <summary>Whether the timestep scales and shifts the normalized features instead of being added
    /// (<c>--use_scale_shift_norm</c>, false).</summary>
    public bool UseScaleShiftNorm { get; set; }

    /// <summary>Diffusion steps for training and sampling (<c>--diffusion_steps</c>, 1000, linear schedule; at least 21, since
    /// the schedule ends at beta = 20 / steps, which must stay below 1).</summary>
    public int DiffusionSteps { get; set; } = 1000;

    /// <summary>Independent samples fused per prediction (<c>--num_ensemble</c>, 5).</summary>
    public int EnsembleSize { get; set; } = 5;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive,
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), or a MedSegDiff-V2 setting is out of
    /// range.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        MedSegDiffV2Settings.Validate(this, GetType().Name);
    }
}
