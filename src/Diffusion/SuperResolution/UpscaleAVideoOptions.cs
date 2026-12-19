using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.SuperResolution;

/// <summary>
/// Options for <see cref="UpscaleAVideoModel{T}"/>: the shared diffusion options with the released checkpoint's
/// sampling schedule as defaults, plus the low-resolution noise-level bound.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The defaults are the release's <c>upscale_a_video/scheduler/scheduler_config.json</c> (DDIMScheduler, linear betas
/// 0.0001-0.02 over 1000 steps, v_prediction, steps_offset 1, diffusers' default leading spacing) and its
/// <c>model_index.json</c> <c>max_noise_level</c> of 200.
/// </para>
/// <para>
/// <b>For Beginners:</b> These are the settings Upscale-A-Video was trained and released with. Change
/// <see cref="MaxNoiseLevel"/> only to allow stronger low-resolution noise than the release accepts.
/// </para>
/// </remarks>
[PaperDefault(nameof(TrainTimesteps), 1000, Source = "release scheduler_config.json: num_train_timesteps")]
[PaperDefault(nameof(BetaStart), 0.0001, Source = "release scheduler_config.json: beta_start")]
[PaperDefault(nameof(BetaEnd), 0.02, Source = "release scheduler_config.json: beta_end")]
[PaperDefault(nameof(BetaSchedule), BetaSchedule.Linear, Source = "release scheduler_config.json: beta_schedule")]
[PaperDefault(nameof(PredictionType), DiffusionPredictionType.VPrediction, Source = "release scheduler_config.json: prediction_type")]
[PaperDefault(nameof(StepsOffset), 1, Source = "release scheduler_config.json: steps_offset")]
public class UpscaleAVideoOptions<T> : DiffusionModelOptions<T>
{
    private int _maxNoiseLevel = 200;

    /// <summary>
    /// Initializes the options with the released checkpoint's defaults.
    /// </summary>
    public UpscaleAVideoOptions()
    {
        TrainTimesteps = 1000;
        BetaStart = 0.0001;
        BetaEnd = 0.02;
        BetaSchedule = BetaSchedule.Linear;
        PredictionType = DiffusionPredictionType.VPrediction;
        TimestepSpacing = TimestepSpacing.Leading;
        StepsOffset = 1;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance: every diffusion option, and
    /// <see cref="MaxNoiseLevel"/> when <paramref name="other"/> is an <see cref="UpscaleAVideoOptions{T}"/>
    /// (otherwise the release's default limit).
    /// </summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public UpscaleAVideoOptions(DiffusionModelOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        if (other is UpscaleAVideoOptions<T> upscale)
            MaxNoiseLevel = upscale.MaxNoiseLevel;
    }

    /// <summary>
    /// The largest low-resolution noise level (the low-res scheduler timestep the condition is noised to, and the
    /// U-Net's noise-level class) that generation and training accept. Default: 200, the release's
    /// <c>max_noise_level</c>.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative or not below the low-res scheduler's 1000 timesteps.</exception>
    [PaperDefault(200, Source = "release model_index.json: max_noise_level")]
    public int MaxNoiseLevel
    {
        get => _maxNoiseLevel;
        set
        {
            if (value < 0 || value >= 1000)
                throw new ArgumentOutOfRangeException(nameof(value), value,
                    "The maximum noise level must be in [0, 999], the low-res scheduler's timesteps.");
            _maxNoiseLevel = value;
        }
    }
}
