using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Settings that pix2pix and CycleGAN share: the images, the two kinds of network and how they are trained.
/// </summary>
/// <remarks>
/// <para>
/// The defaults are those of the authors' implementation (junyanz/pytorch-CycleGAN-and-pix2pix); each model's own
/// options class sets the ones that differ between the two.
/// </para>
/// <para><b>For Beginners:</b> An image-translation GAN has a generator, which repaints an image, and a discriminator,
/// which judges whether a painted image looks real. You can train with the defaults and only set the image size.</para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Isola et al. 2017 (Pix2Pix) / Zhu et al. 2017 (CycleGAN): no global gradient norm clipping")]
public abstract class ImageTranslationGanOptions : ModelHyperparameterOptions
{
    /// <summary>Initializes the settings both models have in common.</summary>
    protected ImageTranslationGanOptions()
    {
        // The reference implementation does not clip gradients.
        MaxGradNorm = 0.0;
    }

    /// <summary>Copies the settings of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    protected ImageTranslationGanOptions(ImageTranslationGanOptions other) : base(other)
    {
        InputChannels = other.InputChannels;
        OutputChannels = other.OutputChannels;
        ImageHeight = other.ImageHeight;
        ImageWidth = other.ImageWidth;
        Generator = other.Generator;
        GeneratorChannels = other.GeneratorChannels;
        ResidualBlocks = other.ResidualBlocks;
        ResidualPadding = other.ResidualPadding;
        UNetDepth = other.UNetDepth;
        DropoutRate = other.DropoutRate;
        Discriminator = other.Discriminator;
        DiscriminatorChannels = other.DiscriminatorChannels;
        DiscriminatorLayers = other.DiscriminatorLayers;
        Normalization = other.Normalization;
        Initialization = other.Initialization;
        InitializationGain = other.InitializationGain;
        AdversarialLoss = other.AdversarialLoss;
        InitialLearningRate = other.InitialLearningRate;
        Beta1 = other.Beta1;
        Beta2 = other.Beta2;
        ConstantRateEpochs = other.ConstantRateEpochs;
        DecayEpochs = other.DecayEpochs;
        EvaluationMode = other.EvaluationMode;
    }

    /// <summary>Gets or sets the channels of the source images. Default: 3.</summary>
    public int InputChannels { get; set; } = 3;

    /// <summary>Gets or sets the channels of the translated images. Default: 3.</summary>
    public int OutputChannels { get; set; } = 3;

    /// <summary>Gets or sets the image height in pixels. For ResNet, use a multiple of four. Default: 256.</summary>
    public int ImageHeight { get; set; } = 256;

    /// <summary>Gets or sets the image width in pixels. For ResNet, use a multiple of four. Default: 256.</summary>
    public int ImageWidth { get; set; } = 256;

    /// <summary>Gets or sets the kind of generator.</summary>
    public ImageTranslationGeneratorType Generator { get; set; }

    /// <summary>Gets or sets the channels of the generator's widest-resolution layer. Default: 64.</summary>
    public int GeneratorChannels { get; set; } = 64;

    /// <summary>Gets or sets the residual blocks of a <see cref="ImageTranslationGeneratorType.ResNet"/> generator. Default: 9.</summary>
    /// <remarks>The CycleGAN paper uses 9 for images of 256x256 pixels and more, and 6 for 128x128.</remarks>
    public int ResidualBlocks { get; set; } = 9;

    /// <summary>Gets or sets how the residual blocks fill the border of their input. Default: Reflect.</summary>
    public ImageTranslationPadding ResidualPadding { get; set; } = ImageTranslationPadding.Reflect;

    /// <summary>Gets or sets how often a <see cref="ImageTranslationGeneratorType.UNet"/> generator halves the image. Default: 8.</summary>
    /// <remarks>
    /// The image sides must be divisible by two to this power: 8 for 256x256 images, 7 for 128x128. At least 5.
    /// </remarks>
    public int UNetDepth { get; set; } = 8;

    /// <summary>Gets or sets the dropout rate in the generator; 0 switches dropout off.</summary>
    /// <remarks><para><b>For Beginners:</b> Dropout is what makes pix2pix paint a slightly different picture each time.</para></remarks>
    public double DropoutRate { get; set; }

    /// <summary>Gets or sets the kind of discriminator. Default: Patch.</summary>
    public ImageTranslationDiscriminatorType Discriminator { get; set; } = ImageTranslationDiscriminatorType.Patch;

    /// <summary>Gets or sets the channels of the discriminator's first layer. Default: 64.</summary>
    public int DiscriminatorChannels { get; set; } = 64;

    /// <summary>
    /// Gets or sets how often a <see cref="ImageTranslationDiscriminatorType.Patch"/> discriminator halves the image.
    /// Default: 3, which judges patches of 70x70 pixels.
    /// </summary>
    public int DiscriminatorLayers { get; set; } = 3;

    /// <summary>Gets or sets the normalization of all networks.</summary>
    public ImageTranslationNormalization Normalization { get; set; }

    /// <summary>Gets or sets the distribution the convolution weights start from. Default: Normal.</summary>
    public ImageTranslationInitialization Initialization { get; set; } = ImageTranslationInitialization.Normal;

    /// <summary>
    /// Gets or sets the scale of the starting weights: the standard deviation for
    /// <see cref="ImageTranslationInitialization.Normal"/>, a factor for Xavier and Orthogonal. Default: 0.02.
    /// </summary>
    /// <remarks>It is also the standard deviation, around 1, of a batch normalization's starting scale.</remarks>
    public double InitializationGain { get; set; } = 0.02;

    /// <summary>Gets or sets the loss the networks compete on.</summary>
    public AdversarialLossType AdversarialLoss { get; set; }

    /// <summary>Gets or sets the learning rate of the default Adam optimizers. Default: 0.0002.</summary>
    public double InitialLearningRate { get; set; } = 0.0002;

    /// <summary>Gets or sets Adam's decay for the mean of the gradients. Default: 0.5.</summary>
    public double Beta1 { get; set; } = 0.5;

    /// <summary>Gets or sets Adam's decay for the mean of the squared gradients. Default: 0.999.</summary>
    public double Beta2 { get; set; } = 0.999;

    /// <summary>Gets or sets the epochs trained at <see cref="InitialLearningRate"/> before it decays. Default: 100.</summary>
    public int ConstantRateEpochs { get; set; } = 100;

    /// <summary>
    /// Gets or sets the epochs over which the learning rate then falls linearly to zero; 0 keeps it constant.
    /// Default: 100.
    /// </summary>
    public int DecayEpochs { get; set; } = 100;

    /// <summary>
    /// Gets or sets whether predictions run the generator in evaluation mode. Default: false, as published.
    /// </summary>
    /// <remarks>
    /// <para>
    /// By default a prediction keeps dropout on and normalizes with the statistics of the images it is given (Isola et
    /// al. 2017, section 3.4), so with dropout two predictions of one image differ. In evaluation mode dropout is off and
    /// batch normalization uses the statistics gathered in training: predictions are repeatable, and an image's
    /// translation does not depend on the others in its batch.
    /// </para>
    /// </remarks>
    public bool EvaluationMode { get; set; }

    /// <summary>Throws when a setting is out of its range.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    protected void ValidateImageTranslation()
    {
        RequireThat(Enum.IsDefined(typeof(ImageTranslationGeneratorType), Generator), nameof(Generator), "must be a defined ImageTranslationGeneratorType value");
        RequireThat(Enum.IsDefined(typeof(ImageTranslationPadding), ResidualPadding), nameof(ResidualPadding), "must be a defined ImageTranslationPadding value");
        RequireThat(Enum.IsDefined(typeof(ImageTranslationDiscriminatorType), Discriminator), nameof(Discriminator), "must be a defined ImageTranslationDiscriminatorType value");
        RequireThat(Enum.IsDefined(typeof(ImageTranslationNormalization), Normalization), nameof(Normalization), "must be a defined ImageTranslationNormalization value");
        RequireThat(Enum.IsDefined(typeof(ImageTranslationInitialization), Initialization), nameof(Initialization), "must be a defined ImageTranslationInitialization value");
        RequireThat(Enum.IsDefined(typeof(AdversarialLossType), AdversarialLoss), nameof(AdversarialLoss), "must be a defined AdversarialLossType value");
        Require(InputChannels, nameof(InputChannels));
        Require(OutputChannels, nameof(OutputChannels));
        Require(ImageHeight, nameof(ImageHeight));
        Require(ImageWidth, nameof(ImageWidth));
        if (Generator == ImageTranslationGeneratorType.ResNet)
        {
            // Two stride-two convolutions round up before the two upsampling stages double the size.
            RequireThat(ImageHeight % 4 == 0, nameof(ImageHeight), "must be divisible by four for the ResNet generator");
            RequireThat(ImageWidth % 4 == 0, nameof(ImageWidth), "must be divisible by four for the ResNet generator");
        }
        Require(GeneratorChannels, nameof(GeneratorChannels));
        Require(DiscriminatorChannels, nameof(DiscriminatorChannels));
        Require(InitialLearningRate, nameof(InitialLearningRate));
        Require(ConstantRateEpochs, nameof(ConstantRateEpochs));
        RequireThat(ResidualBlocks >= 0, nameof(ResidualBlocks), "must be 0 or more");
        RequireThat(UNetDepth is >= 5 and <= 16, nameof(UNetDepth), "must be from 5 to 16");
        RequireThat(DiscriminatorLayers is >= 1 and <= 16, nameof(DiscriminatorLayers), "must be from 1 to 16");
        RequireThat(DropoutRate is >= 0.0 and < 1.0, nameof(DropoutRate), "must be at least 0 and below 1");
        RequireThat(InitializationGain > 0.0 && !double.IsInfinity(InitializationGain), nameof(InitializationGain), "must be positive and finite");
        RequireThat(Beta1 is >= 0.0 and < 1.0, nameof(Beta1), "must be at least 0 and below 1");
        RequireThat(Beta2 is >= 0.0 and < 1.0, nameof(Beta2), "must be at least 0 and below 1");
        RequireThat(DecayEpochs >= 0, nameof(DecayEpochs), "must be 0 or more");
        RequireThat(!double.IsNaN(MaxGradNorm) && !double.IsInfinity(MaxGradNorm), nameof(MaxGradNorm), "must be finite");
    }

    /// <summary>Throws for the setting <paramref name="name"/> unless <paramref name="valid"/>.</summary>
    /// <param name="valid">Whether the setting is in its range.</param>
    /// <param name="name">The setting's name.</param>
    /// <param name="range">What it must be.</param>
    /// <exception cref="ArgumentException">Thrown when <paramref name="valid"/> is false.</exception>
    private protected static void RequireThat(bool valid, string name, string range)
    {
        if (!valid) throw new ArgumentException($"{name} {range}.", OptionsParameterName);
    }
}
