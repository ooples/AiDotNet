using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>Options for <see cref="StableDiffusion15Model{T}"/>: the shared diffusion options plus Stable Diffusion 1.5's own.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Set <see cref="Pretrained"/> to use the published model. Without it the network starts with random
/// weights and must be trained before its images mean anything.</para>
/// </remarks>
public class StableDiffusion15Options<T> : DiffusionModelOptions<T>, AiDotNet.Models.IConfigurationCopyCompletion
{
    private double _unconditionalProbability = 0.1;

    /// <summary>Initializes the options with the published noise schedule.</summary>
    public StableDiffusion15Options()
    {
        TrainTimesteps = 1000;
        BetaStart = 0.00085;
        BetaEnd = 0.012;
        BetaSchedule = BetaSchedule.ScaledLinear;
        TimestepSpacing = TimestepSpacing.Leading;
        StepsOffset = 1;
    }

    /// <summary>
    /// Copies every diffusion option of <paramref name="other"/>, and Stable Diffusion 1.5's own when it has them. Shared options
    /// of another type keep the published noise schedule, except for the schedule settings that were changed in them.
    /// </summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public StableDiffusion15Options(DiffusionModelOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        if (other is StableDiffusion15Options<T> options)
        {
            Pretrained = options.Pretrained;
            UnconditionalProbability = options.UnconditionalProbability;
            Published = options.Published;
            return;
        }
        if (other.GetType() != typeof(DiffusionModelOptions<T>)) return;

        var shared = new DiffusionModelOptions<T>();
        var published = new StableDiffusion15Options<T>();
        if (BetaStart == shared.BetaStart) BetaStart = published.BetaStart;
        if (BetaEnd == shared.BetaEnd) BetaEnd = published.BetaEnd;
        if (BetaSchedule == shared.BetaSchedule) BetaSchedule = published.BetaSchedule;
        if (TimestepSpacing == shared.TimestepSpacing) TimestepSpacing = published.TimestepSpacing;
        if (StepsOffset == shared.StepsOffset) StepsOffset = published.StepsOffset;
    }

    /// <summary>
    /// The published model to load, such as <c>PretrainedSource.HuggingFace("stable-diffusion-v1-5/stable-diffusion-v1-5")</c> or a
    /// local copy of it: the U-Net, the VAE, the text encoder, the tokenizer and the noise schedule, with their sizes. Default:
    /// null, random weights.
    /// </summary>
    /// <remarks>
    /// A part passed to the model's constructor is used instead of the published one, which is then not read. The published noise
    /// schedule replaces the one in these options.
    /// </remarks>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>
    /// The share of captions training replaces by the empty prompt, so that the model also learns to predict without a text, which
    /// guidance needs. Default: 0.1.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not between 0 and 1.</exception>
    [PaperDefault(0.1, Source = "Stable Diffusion v1-5 model card: 10 % dropping of the text-conditioning")]
    public double UnconditionalProbability
    {
        get => _unconditionalProbability;
        set => _unconditionalProbability = value >= 0 && value <= 1
            ? value
            : throw new ArgumentOutOfRangeException(nameof(value), value, "A probability lies between 0 and 1.");
    }

    /// <summary>The published configuration, read when the model is built, so that a copy of the model gets the same sizes.</summary>
    internal StableDiffusionCheckpoint? Published { get; set; }

    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source) =>
        Published = ((StableDiffusion15Options<T>)source).Published;
}
