using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.ImageEditing;

/// <summary>Options of BrushNet and the models built on it: how strongly the network that reads the masked image acts.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> BrushNet draws with an ordinary text-to-image network. A second network looks at the image with the
/// hole in it and tells the first one, layer by layer, what is around the hole. These options say how loudly it speaks and during
/// which part of the drawing.</para>
/// </remarks>
public class BrushNetOptions<T> : TextToImageOptions<T>
{
    private double _conditioningScale = 1.0;
    private double _conditioningStart;
    private double _conditioningEnd = 1.0;

    /// <summary>
    /// Initializes the options with the published defaults.
    /// </summary>
    /// <remarks>
    /// Training images without masks get random masks, but none that covers the whole image
    /// (<see cref="DiffusionInpaintingOptions.FullTrainingMaskProbability"/> is 0 here, not 0.25): the official BrushNet training
    /// uses object masks and random brush strokes only.
    /// </remarks>
    public BrushNetOptions()
    {
        Inpainting.FullTrainingMaskProbability = 0.0;
    }

    /// <summary>Copies every option of <paramref name="other"/>, and the BrushNet options when it has them.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public BrushNetOptions(DiffusionModelOptions<T> other)
        : base(other)
    {
        if (other is not BrushNetOptions<T> options) return;
        ConditioningScale = options.ConditioningScale;
        ConditioningStart = options.ConditioningStart;
        ConditioningEnd = options.ConditioningEnd;
        GuessMode = options.GuessMode;
        TrainBaseNetwork = options.TrainBaseNetwork;
    }

    /// <summary>
    /// The weight of what the second network adds, the paper's preservation scale w. Lower values keep less of the surroundings,
    /// 0 turns the network off. Default: 1. Training always uses 1.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative, infinite or not a number.</exception>
    public double ConditioningScale
    {
        get => _conditioningScale;
        set => _conditioningScale = value >= 0 && !double.IsInfinity(value)
            ? value
            : throw new ArgumentOutOfRangeException(nameof(value), value, "The scale must be finite and not negative.");
    }

    /// <summary>The share of the denoising steps before the second network starts. Default: 0, from the first step.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not between 0 and 1.</exception>
    public double ConditioningStart
    {
        get => _conditioningStart;
        set => _conditioningStart = Share(value);
    }

    /// <summary>The share of the denoising steps after which the second network stops. Default: 1, after the last step.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not between 0 and 1.</exception>
    public double ConditioningEnd
    {
        get => _conditioningEnd;
        set => _conditioningEnd = Share(value);
    }

    /// <summary>
    /// Whether the second network helps only the prediction with the prompt, and less in the early layers (0.1 rising to 1), so
    /// that it can guess the content without a prompt. Default: false.
    /// </summary>
    public bool GuessMode { get; set; }

    /// <summary>
    /// Whether training also changes the text-to-image network. Default: false, as published: only the second network learns, so
    /// it can be used with other versions of the same text-to-image model.
    /// </summary>
    public bool TrainBaseNetwork { get; set; }

    private static double Share(double value) => value >= 0 && value <= 1
        ? value
        : throw new ArgumentOutOfRangeException(nameof(value), value, "A share of the steps lies between 0 and 1.");
}
