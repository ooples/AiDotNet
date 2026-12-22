using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>Options for <see cref="HunyuanDiTModel{T}"/>: the shared text-to-image options, with one caption rate per text encoder.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// The model reads the states of one encoder, so one of the two rates applies: <see cref="ClipUnconditionalProbability"/> when its
/// conditioner is a <see cref="AiDotNet.Diffusion.Conditioning.CLIPTextConditioner{T}"/>, and otherwise
/// <see cref="T5UnconditionalProbability"/>. Setting <see cref="TextToImageOptions{T}.UnconditionalProbability"/> is an error.
/// </remarks>
public class HunyuanDiTOptions<T> : TextToImageOptions<T>
{
    private double _clip = 0.2;
    private double _t5 = 0.2;

    /// <summary>Initializes the options with the noise schedule the model has by default.</summary>
    public HunyuanDiTOptions()
    {
        TrainTimesteps = 1000;
        BetaStart = 0.00085;
        BetaEnd = 0.018;
        BetaSchedule = BetaSchedule.ScaledLinear;
        PredictionType = DiffusionPredictionType.VPrediction;
        TimestepSpacing = TimestepSpacing.Leading;
        StepsOffset = 1;
    }

    /// <summary>Copies every diffusion option of <paramref name="other"/>, and Hunyuan-DiT's own when it has them.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public HunyuanDiTOptions(DiffusionModelOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        if (other is not HunyuanDiTOptions<T> options) return;
        ClipUnconditionalProbability = options.ClipUnconditionalProbability;
        T5UnconditionalProbability = options.T5UnconditionalProbability;
    }

    /// <summary>The share of captions training replaces by the unconditional text when the model reads CLIP. Default: 0.2.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not between 0 and 1.</exception>
    [PaperDefault(0.2, Source = "Tencent/HunyuanDiT, hydit/config.py: uncond-p")]
    public double ClipUnconditionalProbability
    {
        get => _clip;
        set => _clip = RequireProbability(value);
    }

    /// <summary>The share of captions training replaces by the unconditional text when the model reads T5. Default: 0.2.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not between 0 and 1.</exception>
    [PaperDefault(0.2, Source = "Tencent/HunyuanDiT, hydit/config.py: uncond-p-t5")]
    public double T5UnconditionalProbability
    {
        get => _t5;
        set => _t5 = RequireProbability(value);
    }

    internal double RateFor(Interfaces.IConditioningModule<T>? conditioner) =>
        RateFor(conditioner, ClipUnconditionalProbability, T5UnconditionalProbability);
}
