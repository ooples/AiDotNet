using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>Options of the CatVTON virtual try-on model.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The defaults are the paper's (arXiv:2407.15886): AdamW with a learning rate of 1e-5, only the self-attention layers trained,
/// DREAM with 10, 10% of the samples without the garment, and Stable Diffusion's noise schedule, since the model starts from
/// Stable Diffusion 1.5. The paper doesn't give the number of denoising steps; 50 is this library's choice.
/// </para>
/// <para><b>For Beginners:</b> You can leave everything as it is. To train on your own pictures, the learning rate and the
/// trained layers are the first settings to look at.</para>
/// </remarks>
/// <example>
/// <code>
/// var options = new CatVTONOptions&lt;float&gt; { TrainedLayers = CatVTONTrainedLayers.TransformerBlocks };
/// var model = new CatVTONModel&lt;float&gt;(options: options);
/// </code>
/// </example>
public class CatVTONOptions<T> : DiffusionModelOptions<T>
{
    /// <summary>Initializes the options with the defaults of the paper.</summary>
    public CatVTONOptions()
    {
        LearningRate = 1e-5;
        TrainTimesteps = 1000;
        BetaStart = 0.00085;
        BetaEnd = 0.012;
        BetaSchedule = BetaSchedule.ScaledLinear;
        DefaultInferenceSteps = 50;
    }

    /// <summary>Copies every option of <paramref name="other"/>, and the CatVTON options when it has them.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public CatVTONOptions(DiffusionModelOptions<T> other)
        : base(other)
    {
        if (other is not CatVTONOptions<T> options) return;
        GarmentUnconditionalProbability = options.GarmentUnconditionalProbability;
        DreamStrength = options.DreamStrength;
        TrainedLayers = options.TrainedLayers;
        GarmentPlacement = options.GarmentPlacement;
    }

    /// <summary>
    /// The share of training samples that lose their garment, so that the model also learns to draw without one, which guidance
    /// needs. Default: 0.1.
    /// </summary>
    public double GarmentUnconditionalProbability { get; set; } = 0.1;

    /// <summary>
    /// The paper's DREAM parameter: training first asks the denoiser for the noise, then mixes part of its error into the sample
    /// and the target. Default: 10. Null trains without DREAM.
    /// </summary>
    /// <remarks>
    /// It is the exponent p of the DREAM paper (arXiv:2312.00210): the error's weight at timestep t is
    /// (1 - alpha_bar_t)^(p / 2). So 0 mixes in the whole error, which gives smooth pictures, and larger values less of it; the
    /// CatVTON paper calls infinity "no DREAM", which is null here.
    /// </remarks>
    public double? DreamStrength { get; set; } = 10.0;

    /// <summary>The layers of the denoiser that training changes. Default: the self-attention layers.</summary>
    public CatVTONTrainedLayers TrainedLayers { get; set; } = CatVTONTrainedLayers.SelfAttention;

    /// <summary>
    /// Where the garment is put next to the person. Default: beside it. Trained weights for one placement also work with the other.
    /// </summary>
    public CatVTONGarmentPlacement GarmentPlacement { get; set; } = CatVTONGarmentPlacement.Beside;

    /// <summary>Checks that every option has a value the model can use.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A number is out of its range or an enum value isn't defined.</exception>
    /// <exception cref="InvalidOperationException">Options that can't be used together, or that this model doesn't read, are set.</exception>
    public void Validate()
    {
        if (!(GarmentUnconditionalProbability >= 0.0 && GarmentUnconditionalProbability <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(GarmentUnconditionalProbability), GarmentUnconditionalProbability,
                "A probability lies between 0 and 1.");
        if (DreamStrength is { } strength && (!(strength >= 0.0) || double.IsInfinity(strength)))
            throw new ArgumentOutOfRangeException(nameof(DreamStrength), strength,
                "DREAM's parameter must be finite and not negative. Use null to train without DREAM.");
        if (TrainedLayers is not (CatVTONTrainedLayers.SelfAttention or CatVTONTrainedLayers.TransformerBlocks
            or CatVTONTrainedLayers.WholeNetwork))
            throw new ArgumentOutOfRangeException(nameof(TrainedLayers), TrainedLayers, "This set of layers isn't defined.");
        if (GarmentPlacement is not (CatVTONGarmentPlacement.Beside or CatVTONGarmentPlacement.Below))
            throw new ArgumentOutOfRangeException(nameof(GarmentPlacement), GarmentPlacement, "This placement isn't defined.");
        if (!(LearningRate > 0.0) || double.IsInfinity(LearningRate))
            throw new ArgumentOutOfRangeException(nameof(LearningRate), LearningRate, "The learning rate must be positive and finite.");
        if (DefaultInferenceSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(DefaultInferenceSteps), DefaultInferenceSteps, "The number of steps can't be negative.");
        if (DreamStrength is not null && PredictionType != DiffusionPredictionType.Epsilon)
            throw new InvalidOperationException(
                $"DREAM is defined for a denoiser that predicts the noise, not for {PredictionType}. Set {nameof(DreamStrength)} to null.");
        if (ImageGuidanceScale is not null)
            throw new InvalidOperationException(
                $"CatVTON doesn't read {nameof(ImageGuidanceScale)}: its one guidance scale is the garment's, the guidanceScale of a generation.");
        Inpainting.Validate();
    }
}
