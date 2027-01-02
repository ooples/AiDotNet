using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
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
[PaperDefault(nameof(NumClasses), 1, Source = "ImprintLab/MedSegDiff 28b343f, guided_diffusion/gaussian_diffusion.py, training_losses_segmentation uses one binary mask")]
[PaperDefault(nameof(DropRate), 0.0, Source = "ImprintLab/MedSegDiff 28b343f, guided_diffusion/script_util.py, model_and_diffusion_defaults dropout")]
public class MedSegDiffV2SegmentationOptions : SegmentationModelOptions, IMedSegDiffV2Settings, AiDotNet.Models.ISavedOptionsUpgrade
{
    void AiDotNet.Models.ISavedOptionsUpgrade.UpgradeSaved(ICollection<string> savedNames)
    {
        // Earlier models always predicted the noise and used a 0.5 channel dropout rate.
        // An existing receiver can have different settings from that historical graph.
        if (!savedNames.Contains(nameof(PredictionType))) PredictionType = DiffusionPredictionType.Epsilon;
        if (!savedNames.Contains(nameof(HighwayDropoutRate))) HighwayDropoutRate = 0.5;
    }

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
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        HighwayDropoutRate = other.HighwayDropoutRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelChannels = other.ModelChannels;
        ChannelMultipliers = other.ChannelMultipliers is null ? null : (int[])other.ChannelMultipliers.Clone();
        ResBlocksPerLevel = other.ResBlocksPerLevel;
        AttentionResolutions = (int[])other.AttentionResolutions.Clone();
        AttentionHeads = other.AttentionHeads;
        UseScaleShiftNorm = other.UseScaleShiftNorm;
        DiffusionSteps = other.DiffusionSteps;
        PredictionType = other.PredictionType;
        EnsembleSize = other.EnsembleSize;
    }

    /// <summary>The denoising U-Net's base width (<c>--num_channels</c>, 128). A multiple of 32; the highway's base width
    /// is a quarter of it.</summary>
    [PaperDefault(128, Source = "ImprintLab/MedSegDiff 28b343f, README.md, MedSegDiff-B --num_channels")]
    public int ModelChannels { get; set; } = 128;

    /// <summary>Probability of dropping an entire channel before batch normalization in the image encoder.
    /// The authors use 0.5. Set this to zero to disable channel dropout on the highway while keeping
    /// <see cref="SegmentationModelOptions.DropRate"/> independent for denoising residual blocks.</summary>
    [PaperDefault(0.5, Source = "ImprintLab/MedSegDiff 28b343f, guided_diffusion/unet.py, Generic_UNet dropout_op_kwargs")]
    public double HighwayDropoutRate { get; set; } = 0.5;

    /// <summary>Width multipliers per U-Net level, starting at 1. Null (the default) takes the repository's choice for the
    /// input height: (1, 1, 2, 2, 4, 4) from 256, (1, 1, 2, 3, 4) from 128, (1, 2, 3, 4) below.</summary>
    public int[]? ChannelMultipliers { get; set; }

    /// <summary>Residual blocks per U-Net level (<c>--num_res_blocks</c>, 2).</summary>
    [PaperDefault(2, Source = "ImprintLab/MedSegDiff 28b343f, README.md, MedSegDiff-B --num_res_blocks")]
    public int ResBlocksPerLevel { get; set; } = 2;

    /// <summary>The feature-map sides, for the input height, that get self-attention (<c>--attention_resolutions</c>,
    /// 16): a level attends when the input height divided by its downsampling rate is listed.</summary>
    [PaperDefault(new[] { 16 }, Source = "ImprintLab/MedSegDiff 28b343f, README.md, MedSegDiff-B --attention_resolutions")]
    public int[] AttentionResolutions { get; set; } = { 16 };

    /// <summary>Attention heads (<c>--num_heads</c>, 1).</summary>
    [PaperDefault(1, Source = "ImprintLab/MedSegDiff 28b343f, README.md, MedSegDiff-B --num_heads")]
    public int AttentionHeads { get; set; } = 1;

    /// <summary>Whether the timestep scales and shifts the normalized features instead of being added
    /// (<c>--use_scale_shift_norm</c>, false).</summary>
    [PaperDefault(false, Source = "ImprintLab/MedSegDiff 28b343f, README.md, MedSegDiff-B --use_scale_shift_norm")]
    public bool UseScaleShiftNorm { get; set; }

    /// <summary>Diffusion steps for training and sampling (<c>--diffusion_steps</c>, 1000, linear schedule; at least 21, since
    /// the schedule ends at beta = 20 / steps, which must stay below 1).</summary>
    [PaperDefault(1000, Source = "ImprintLab/MedSegDiff 28b343f, README.md, MedSegDiff-B --diffusion_steps")]
    public int DiffusionSteps { get; set; } = 1000;

    /// <summary>What the denoiser predicts at every step. <see cref="DiffusionPredictionType.Epsilon"/>
    /// learns the added noise, as in the authors' training command. <see cref="DiffusionPredictionType.Sample"/>
    /// learns the clean mask directly (<c>--predict_xstart True</c>). The same choice governs training
    /// and reverse diffusion and must match imported weights. Both modes learn the posterior variance.</summary>
    [PaperDefault(DiffusionPredictionType.Epsilon, Source = "ImprintLab/MedSegDiff 28b343f, guided_diffusion/script_util.py, predict_xstart defaults to False")]
    public DiffusionPredictionType PredictionType { get; set; } = DiffusionPredictionType.Epsilon;

    /// <summary>Independent samples fused per prediction (<c>--num_ensemble</c>, 5).</summary>
    [PaperDefault(5, Source = "ImprintLab/MedSegDiff 28b343f, README.md, MedSegDiff-B --num_ensemble")]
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
