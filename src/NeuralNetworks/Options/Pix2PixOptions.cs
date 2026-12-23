using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Settings of <see cref="Pix2Pix{T}"/>. The defaults are the published ones: a U-Net generator with dropout, a 70x70
/// PatchGAN on the source and the judged image, batch normalization and an L1 weight of 100.
/// </summary>
[PaperDefault(nameof(L1Lambda), 100.0, Source = "Isola et al. 2017, Sec. 6.1: lambda = 100")]
[PaperDefault(nameof(DropoutRate), 0.5, Source = "Isola et al. 2017, Sec. 6.1.1: a dropout rate of 50%")]
[PaperDefault(nameof(InitialLearningRate), 0.0002, Source = "Isola et al. 2017, Sec. 3.3: a learning rate of 0.0002")]
[PaperDefault(nameof(Beta1), 0.5, Source = "Isola et al. 2017, Sec. 3.3: beta1 = 0.5")]
[PaperDefault(nameof(Beta2), 0.999, Source = "Isola et al. 2017, Sec. 3.3: beta2 = 0.999")]
public class Pix2PixOptions : ImageTranslationGanOptions
{
    /// <summary>Initializes the published settings.</summary>
    public Pix2PixOptions()
    {
        Generator = ImageTranslationGeneratorType.UNet;
        Normalization = ImageTranslationNormalization.Batch;
        AdversarialLoss = AdversarialLossType.Vanilla;
        DropoutRate = 0.5;
    }

    /// <summary>Copies the settings of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public Pix2PixOptions(Pix2PixOptions other) : base(other) => L1Lambda = other.L1Lambda;

    /// <summary>Gets or sets the weight of the L1 distance between the translated and the target image. Default: 100.</summary>
    /// <remarks><para><b>For Beginners:</b> Higher values keep the result closer to the target image, lower values let the
    /// generator care more about looking real.</para></remarks>
    public double L1Lambda { get; set; } = 100.0;

    /// <summary>Throws when a setting is out of its range.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    public void Validate()
    {
        ValidateImageTranslation();
        RequireThat(L1Lambda >= 0.0, nameof(L1Lambda), "must be 0 or more");
    }
}
