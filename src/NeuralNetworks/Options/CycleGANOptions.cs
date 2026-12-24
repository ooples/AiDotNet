using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Settings of <see cref="CycleGAN{T}"/>. The defaults are the published ones: generators with nine residual blocks,
/// 70x70 PatchGANs, instance normalization, the least-squares loss and a pool of 50 generated images.
/// </summary>
[PaperDefault(nameof(CycleWeightA), 10.0, Source = "Zhu et al., Eq. 2 and official cycle_gan_model.py, lambda_A")]
[PaperDefault(nameof(CycleWeightB), 10.0, Source = "Zhu et al., Eq. 2 and official cycle_gan_model.py, lambda_B")]
[PaperDefault(nameof(IdentityWeight), 0.5, Source = "Zhu et al., section 5.2 and official cycle_gan_model.py, lambda_identity")]
public class CycleGANOptions : ImageTranslationGanOptions
{
    /// <summary>Initializes the published settings.</summary>
    public CycleGANOptions()
    {
        Generator = ImageTranslationGeneratorType.ResNet;
        Normalization = ImageTranslationNormalization.Instance;
        AdversarialLoss = AdversarialLossType.LeastSquares;
    }

    /// <summary>Copies the settings of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public CycleGANOptions(CycleGANOptions other) : base(other)
    {
        CycleWeightA = other.CycleWeightA;
        CycleWeightB = other.CycleWeightB;
        IdentityWeight = other.IdentityWeight;
        PoolSize = other.PoolSize;
    }

    /// <summary>Gets or sets the weight of the cycle A to B and back to A. Default: 10.</summary>
    /// <remarks><para><b>For Beginners:</b> A horse turned into a zebra and back should be the horse you started with. This
    /// is how strongly that is enforced.</para></remarks>
    public double CycleWeightA { get; set; } = 10.0;

    /// <summary>Gets or sets the weight of the cycle B to A and back to B. Default: 10.</summary>
    public double CycleWeightB { get; set; } = 10.0;

    /// <summary>
    /// Gets or sets the weight of the identity loss as a fraction of the cycle weights; 0 switches it off. Default: 0.5.
    /// </summary>
    /// <remarks>
    /// The identity loss asks a generator to leave an image alone that already belongs to its target domain, which keeps
    /// the colours. It needs source and target images with the same number of channels.
    /// </remarks>
    public double IdentityWeight { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets how many earlier generated images the discriminators may be shown again; 0 always shows the newest.
    /// Default: 50.
    /// </summary>
    public int PoolSize { get; set; } = 50;

    /// <summary>Throws when a setting is out of its range.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    public void Validate()
    {
        ValidateImageTranslation();
        RequireThat(CycleWeightA >= 0.0, nameof(CycleWeightA), "must be 0 or more");
        RequireThat(CycleWeightB >= 0.0, nameof(CycleWeightB), "must be 0 or more");
        RequireThat(IdentityWeight >= 0.0, nameof(IdentityWeight), "must be 0 or more");
        RequireThat(PoolSize >= 0, nameof(PoolSize), "must be 0 or more");
    }
}
