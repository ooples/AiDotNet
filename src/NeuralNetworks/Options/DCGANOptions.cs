using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the DCGAN (Deep Convolutional GAN) model.
/// </summary>
/// <remarks>
/// The defaults are those of the authors' face model (Newmu/dcgan_code, faces/train_uncond_dcgan.py) for 64x64 images.
/// </remarks>
[PaperDefault(nameof(LatentSize), 100, Source = "Radford et al. 2016, Fig. 1 caption: a 100 dimensional uniform distribution Z")]
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Radford et al. 2016 (DCGAN): authors' recipe does not apply global gradient norm clipping")]
public class DCGANOptions : GanOptions
{
    /// <summary>Initializes the options with the authors' settings.</summary>
    public DCGANOptions()
    {
        LatentSize = 100;
        GeneratorChannels = 128;
        DiscriminatorChannels = 128;
        CriticIterations = 1;
        MaxGradNorm = 0.0;
    }

    /// <summary>Gets or sets the height of the images. Default: 64.</summary>
    /// <remarks>
    /// The networks halve and double the images until the shorter side has 4 to 7 pixels, so 28, 32, 64 and 128 all work.
    /// </remarks>
    public int ImageHeight { get; set; } = 64;

    /// <summary>Gets or sets the width of the images. Default: 64.</summary>
    public int ImageWidth { get; set; } = 64;

    /// <summary>Gets or sets the side of every convolution kernel. Default: 5.</summary>
    /// <remarks>Many later implementations, PyTorch's example among them, use 4.</remarks>
    public int KernelSize { get; set; } = 5;

    /// <summary>Gets or sets the slope of the discriminator's leaky rectifiers for negative values. Default: 0.2.</summary>
    public double LeakySlope { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets the standard deviation of the starting weights, around 0 for kernels and around 1 for the scales of the
    /// batch normalizations. Default: 0.02.
    /// </summary>
    public double InitializationDeviation { get; set; } = 0.02;

    /// <summary>Gets or sets the decay rate of Adam's first moment. Default: 0.5.</summary>
    public double Beta1 { get; set; } = 0.5;

    /// <summary>Gets or sets the decay rate of Adam's second moment. Default: 0.999.</summary>
    public double Beta2 { get; set; } = 0.999;

    /// <summary>Gets or sets the L2 penalty added to every gradient. Default: 0.00001.</summary>
    public double WeightDecay { get; set; } = 1e-5;

    /// <summary>Gets or sets the distribution of the noise. Default: uniform.</summary>
    [OptionBehaviourExempt("Only noise the model draws itself follows it, through GenerateRandomNoiseTensor; Predict and the first training step use the noise they are given. Covered by DCGANPaperTests.")]
    public GanLatentDistribution LatentDistribution { get; set; } = GanLatentDistribution.Uniform;

    /// <summary>
    /// Gets or sets whether images are generated with the statistics gathered in training. Default: true.
    /// </summary>
    /// <remarks>
    /// The authors' script normalizes each batch it generates by that batch's own statistics; set this to false to do the
    /// same. An image then depends on the others in its batch, so generate many at a time.
    /// </remarks>
    public bool EvaluationMode { get; set; } = true;

    /// <summary>Throws when a setting is out of its range.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    public void Validate()
    {
        ValidateCore();
        Require(ImageHeight, nameof(ImageHeight));
        Require(ImageWidth, nameof(ImageWidth));
        Require(CriticIterations, nameof(CriticIterations));
        Check(LatentDistribution is GanLatentDistribution.Uniform or GanLatentDistribution.Normal,
            nameof(LatentDistribution), "must be uniform or normal");
        Require(InitializationDeviation, nameof(InitializationDeviation));
        Check(KernelSize is >= 3 and <= 15, nameof(KernelSize), "must be from 3 to 15");
        Check(LeakySlope >= 0.0 && !double.IsInfinity(LeakySlope), nameof(LeakySlope), "must be finite and nonnegative");
        Check(Beta1 is >= 0.0 and < 1.0, nameof(Beta1), "must be at least 0 and below 1");
        Check(Beta2 is >= 0.0 and < 1.0, nameof(Beta2), "must be at least 0 and below 1");
        Check(WeightDecay >= 0.0 && !double.IsInfinity(WeightDecay), nameof(WeightDecay), "must be finite and nonnegative");
        Check(!double.IsNaN(MaxGradNorm) && !double.IsInfinity(MaxGradNorm), nameof(MaxGradNorm), "must be finite");
    }

    private static void Check(bool valid, string name, string range)
    {
        if (!valid) throw new ArgumentException($"{name} {range}.", name);
    }
}
