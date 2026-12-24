using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>Options for <see cref="SDXLRefiner{T}"/>.</summary>
public class SDXLRefinerOptions : ModelOptions
{
    /// <summary>
    /// Whether guidance without a negative prompt steers away from zeros instead of the encoded empty prompt. Default: false,
    /// the opposite of SDXL's base model. An empty negative prompt is always encoded.
    /// </summary>
    [PaperDefault(false, Source = "stabilityai/stable-diffusion-xl-refiner-1.0 model_index.json: force_zeros_for_empty_prompt")]
    public bool ForceZerosForEmptyPrompt { get; set; }
}
