using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>Options for a model that draws images from a text: the shared diffusion options plus caption training.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Guidance makes an image follow its prompt more closely by comparing two predictions, one with the
/// prompt and one without. The model can only predict without a prompt if it practised that, so training hides some captions.
/// <see cref="UnconditionalProbability"/> says how many.</para>
/// </remarks>
public class TextToImageOptions<T> : DiffusionModelOptions<T>
{
    private double? _unconditionalProbability;

    /// <summary>Initializes the options with the shared defaults.</summary>
    public TextToImageOptions()
    {
    }

    /// <summary>Copies every diffusion option of <paramref name="other"/>, and the caption training options when it has them.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public TextToImageOptions(DiffusionModelOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        if (other is TextToImageOptions<T> options) UnconditionalProbability = options.UnconditionalProbability;
    }

    /// <summary>
    /// The share of captions training replaces by the unconditional text, so that the model also learns to predict without a
    /// prompt, which guidance needs. Default: null, the model's own rate: the published one, 0 for a model that samples without
    /// guidance, and otherwise 0.1.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not between 0 and 1.</exception>
    public double? UnconditionalProbability
    {
        get => _unconditionalProbability;
        set => _unconditionalProbability = value is null || (value >= 0 && value <= 1)
            ? value
            : throw new ArgumentOutOfRangeException(nameof(value), value, "A probability lies between 0 and 1.");
    }

    /// <summary>The rate of the encoder a model reads, for a model whose encoders each have their own.</summary>
    internal double RateFor(IConditioningModule<T>? conditioner, double clip, double t5) => UnconditionalProbability is null
        ? conditioner is Conditioning.CLIPTextConditioner<T> ? clip : t5
        : throw new InvalidOperationException(
            $"{GetType().Name} has one rate per text encoder. Set those instead of {nameof(UnconditionalProbability)}.");

    internal static double RequireProbability(double value) => value >= 0 && value <= 1
        ? value
        : throw new ArgumentOutOfRangeException(nameof(value), value, "A probability lies between 0 and 1.");
}
