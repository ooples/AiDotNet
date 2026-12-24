using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>Options for <see cref="SDXLModel{T}"/>: the shared diffusion options plus SDXL's own.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class SDXLOptions<T> : DiffusionModelOptions<T>
{
    /// <summary>Initializes the options with SDXL's published noise schedule.</summary>
    public SDXLOptions()
    {
        TrainTimesteps = 1000;
        BetaStart = 0.00085;
        BetaEnd = 0.012;
        BetaSchedule = BetaSchedule.ScaledLinear;
    }

    /// <summary>Copies every diffusion option of <paramref name="other"/>, and SDXL's own when it has them.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public SDXLOptions(DiffusionModelOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        if (other is SDXLOptions<T> options) ForceZerosForEmptyPrompt = options.ForceZerosForEmptyPrompt;
    }

    /// <summary>
    /// Whether guidance without a negative prompt steers away from zeros instead of the encoded empty prompt. Default: true.
    /// An empty negative prompt is always encoded.
    /// </summary>
    [PaperDefault(true, Source = "stabilityai/stable-diffusion-xl-base-1.0 model_index.json: force_zeros_for_empty_prompt")]
    public bool ForceZerosForEmptyPrompt { get; set; } = true;
}
