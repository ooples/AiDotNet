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
public class StableDiffusion15Options<T> : TextToImageOptions<T>, AiDotNet.Models.IConfigurationCopyCompletion
{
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
            Published = options.Published;
            return;
        }
        if (other.GetType() != typeof(DiffusionModelOptions<T>) && other.GetType() != typeof(TextToImageOptions<T>)) return;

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
    /// <para>A part passed to the model's constructor is used instead of the published one, which is then not read. The noise
    /// schedule is the published one: a schedule setting changed to another value is an error, and so is a size.</para>
    /// <para><b>Files:</b> diffusers' layout, local or on the hub, with one folder per part: <c>unet</c>, <c>vae</c>,
    /// <c>text_encoder</c>, <c>tokenizer</c> and <c>scheduler</c>, the weights as <c>.safetensors</c> or PyTorch <c>.bin</c>
    /// files. A single <c>.ckpt</c> file with the whole model is not read.</para>
    /// <para><b>Licence:</b> the library contains no copy of these weights and downloads nothing unless this is set. Stable
    /// Diffusion 1.5 is published under the CreativeML Open RAIL-M licence, which restricts some uses.</para>
    /// </remarks>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>The published configuration, read when the model is built, so that a copy of the model gets the same sizes.</summary>
    internal StableDiffusionCheckpoint? Published { get; set; }

    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source) =>
        Published = ((StableDiffusion15Options<T>)source).Published;
}
