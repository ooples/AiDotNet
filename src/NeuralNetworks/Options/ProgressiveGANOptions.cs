using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the progressive GAN (Karras et al. 2018).
/// </summary>
/// <remarks>
/// The defaults are those of the paper's 1024x1024 model.
/// <para><b>For Beginners:</b> Start with <see cref="MaxResolutionLevel"/>: 3 makes 32x32 images, 4 makes 64x64 ones. Then set
/// <see cref="FadeImages"/> and <see cref="StabilizationImages"/> so that all sizes fit into your training run.</para>
/// </remarks>
[PaperDefault(nameof(LatentSize), 512, Source = "Karras et al. 2018, Table 2: latent vector 512x1x1")]
[PaperDefault(nameof(GradientPenaltyWeight), 10.0, Source = "Karras et al. 2018, Appendix A.1: WGAN-GP loss with lambda = 10 (Gulrajani et al. 2017)")]
[PaperDefault(nameof(DriftPenalty), 0.001, Source = "Karras et al. 2018, Appendix A.1: epsilon_drift = 0.001")]
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Karras et al. 2018 (ProGAN): authors' recipe does not apply global gradient norm clipping")]
public class ProgressiveGANOptions : GanOptions
{
    /// <summary>Initializes the options with the paper's settings.</summary>
    public ProgressiveGANOptions()
    {
        LatentSize = 512;
        GeneratorChannels = 512;
        DiscriminatorChannels = 512;
        CriticIterations = 1;
        InitialLearningRate = 0.001;
        MaxGradNorm = 0.0;
    }

    /// <summary>Gets or sets the level of the final images, which have 4 * 2^level pixels a side. Default: 8, for 1024x1024.</summary>
    public int MaxResolutionLevel { get; set; } = 8;

    /// <summary>Gets or sets the level training starts at. Default: 0, for 4x4 images.</summary>
    public int StartResolutionLevel { get; set; }

    /// <summary>Gets or sets whether the networks grow with the number of images seen. Default: true.</summary>
    /// <remarks>Set it to false to call <c>Grow()</c> and set <c>Alpha</c> yourself.</remarks>
    [OptionBehaviourExempt("Runs shorter than the first growth do not reach it. Covered by ProgressiveGANPaperTests.")]
    public bool AutomaticGrowth { get; set; } = true;

    /// <summary>Gets or sets how many images a new size takes to fade in. Default: 800,000.</summary>
    [OptionBehaviourExempt("Runs shorter than the first growth do not reach it. Covered by ProgressiveGANPaperTests.")]
    public long FadeImages { get; set; } = 800_000;

    /// <summary>Gets or sets how many images the networks train on at a size once it has faded in. Default: 800,000.</summary>
    public long StabilizationImages { get; set; } = 800_000;

    /// <summary>
    /// Gets or sets whether the optimizers forget their running averages when the networks grow. Default: true.
    /// </summary>
    /// <remarks>
    /// Adam divides by a running average that starts at 0 and corrects for that by its number of steps. New layers would start
    /// at 0 with the step count of the old ones, and their first steps would be up to ten times too large.
    /// </remarks>
    [OptionBehaviourExempt("Runs shorter than the first growth do not reach it. Covered by ProgressiveGANPaperTests.")]
    public bool ResetOptimizersOnGrowth { get; set; } = true;

    /// <summary>
    /// Gets or sets the number that, divided by twice the side of a feature map in units of 4 pixels, gives the map's
    /// channels. Default: 8192.
    /// </summary>
    /// <remarks>
    /// The inherited channel counts cap it: with the defaults the maps have 512 channels up to 32x32 and 256, 128, 64, 32 and 16
    /// from 64x64 to 1024x1024.
    /// </remarks>
    public int ChannelBudget { get; set; } = 8192;

    /// <summary>Gets or sets the slope of the leaky rectifiers for negative values. Default: 0.2.</summary>
    public double LeakySlope { get; set; } = 0.2;

    /// <summary>Gets or sets whether the generator normalizes the features of every pixel. Default: true.</summary>
    public bool UsePixelNormalization { get; set; } = true;

    /// <summary>Gets or sets whether the noise is scaled to a fixed length first. Default: true.</summary>
    public bool NormalizeLatent { get; set; } = true;

    /// <summary>
    /// Gets or sets whether weights are scaled in every pass instead of at the start, which gives all layers the same
    /// effective learning rate. Default: true.
    /// </summary>
    public bool UseEqualizedLearningRate { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the discriminator sees how much the images of a batch vary. Default: true.
    /// </summary>
    public bool UseMinibatchStdDev { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of images that variation is measured over; 0 takes the whole batch, as in the paper. Default: 0.
    /// </summary>
    /// <remarks>A batch that the number does not divide is measured as a whole.</remarks>
    public int MinibatchStdDevGroupSize { get; set; }

    /// <summary>Gets or sets the weight of the gradient penalty (Gulrajani et al. 2017). Default: 10.</summary>
    public double GradientPenaltyWeight { get; set; } = 10.0;

    /// <summary>Gets or sets the weight of the mean squared score of real images. Default: 0.001.</summary>
    public double DriftPenalty { get; set; } = 0.001;

    /// <summary>Gets or sets the decay rate of Adam's first moment. Default: 0.</summary>
    public double Beta1 { get; set; }

    /// <summary>Gets or sets the decay rate of Adam's second moment. Default: 0.99.</summary>
    public double Beta2 { get; set; } = 0.99;

    /// <summary>
    /// Gets or sets how much of the averaged generator stays at every step. 0 generates with the latest weights. Default: 0.999.
    /// </summary>
    public double AverageDecay { get; set; } = 0.999;

    /// <summary>Throws when a setting is out of its range.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    public void Validate()
    {
        ValidateCore();
        Require(CriticIterations, nameof(CriticIterations));
        Require(ChannelBudget, nameof(ChannelBudget));
        Check(MaxResolutionLevel is >= 0 and <= 10, nameof(MaxResolutionLevel), "must be from 0 to 10");
        Check(StartResolutionLevel >= 0 && StartResolutionLevel <= MaxResolutionLevel, nameof(StartResolutionLevel), "must be from 0 to MaxResolutionLevel");
        Check(FadeImages >= 0, nameof(FadeImages), "must be 0 or more");
        Check(StabilizationImages >= 0, nameof(StabilizationImages), "must be 0 or more");
        Check(LeakySlope >= 0.0 && !double.IsInfinity(LeakySlope), nameof(LeakySlope), "must be finite and nonnegative");
        Check(MinibatchStdDevGroupSize >= 0, nameof(MinibatchStdDevGroupSize), "must be 0 or more");
        Check(GradientPenaltyWeight >= 0.0 && !double.IsInfinity(GradientPenaltyWeight), nameof(GradientPenaltyWeight), "must be finite and nonnegative");
        Check(DriftPenalty >= 0.0 && !double.IsInfinity(DriftPenalty), nameof(DriftPenalty), "must be finite and nonnegative");
        Check(Beta1 is >= 0.0 and < 1.0, nameof(Beta1), "must be at least 0 and below 1");
        Check(Beta2 is >= 0.0 and < 1.0, nameof(Beta2), "must be at least 0 and below 1");
        Check(AverageDecay is >= 0.0 and < 1.0, nameof(AverageDecay), "must be at least 0 and below 1");
        Check(!double.IsNaN(MaxGradNorm) && !double.IsInfinity(MaxGradNorm), nameof(MaxGradNorm), "must be finite");
    }

    private static void Check(bool valid, string name, string range)
    {
        if (!valid) throw new ArgumentException($"{name} {range}.", name);
    }
}
