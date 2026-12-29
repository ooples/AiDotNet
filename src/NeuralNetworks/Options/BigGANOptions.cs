using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for BigGAN (Brock et al. 2019).
/// </summary>
/// <remarks>
/// The defaults are those of the authors' 128x128 ImageNet run (BigGAN-PyTorch, scripts/launch_BigGAN_bs256x8.sh), which
/// uses batches of 2048 images.
/// <para><b>For Beginners:</b> The defaults describe a very large model. For small images and one graphics card, lower the
/// sizes, for example 32x32 images, 10 classes and 64 channels.</para>
/// </remarks>
[PaperDefault(nameof(LatentSize), 120, Source = "Brock et al. 2019, Table 4 (128x128): z in R^120")]
[PaperDefault(nameof(ClassEmbeddingDim), 128, Source = "Brock et al. 2019, Table 4: Embed(y) in R^128")]
[PaperDefault(nameof(GeneratorChannels), 96, Source = "Brock et al. 2019, Table 1: Ch. 96")]
[AiDotNet.Attributes.PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Brock et al. 2019 (BigGAN): authors' recipe does not apply global gradient norm clipping")]
public class BigGANOptions : GanOptions
{
    /// <summary>Initializes the options with the authors' settings.</summary>
    public BigGANOptions()
    {
        LatentSize = 120;
        GeneratorChannels = 96;
        DiscriminatorChannels = 96;
        CriticIterations = 1;
        InitialLearningRate = 0.0001;
        MaxGradNorm = 0.0;
    }

    /// <summary>Gets or sets the number of image classes. Default: 1000, as in ImageNet.</summary>
    public int NumClasses { get; set; } = 1000;

    /// <summary>Gets or sets the length of the class embedding all blocks share. Default: 128.</summary>
    public int ClassEmbeddingDim { get; set; } = 128;

    /// <summary>Gets or sets the height of the images. Default: 128.</summary>
    /// <remarks>The networks halve the images until the shorter side has 4 to 7 pixels; both sides must allow that.</remarks>
    public int ImageHeight { get; set; } = 128;

    /// <summary>Gets or sets the width of the images. Default: 128.</summary>
    public int ImageWidth { get; set; } = 128;

    /// <summary>Gets or sets the discriminator's learning rate. Default: 0.0004.</summary>
    /// <remarks>The inherited <see cref="GanOptions.InitialLearningRate"/>, 0.0001 here, is the generator's.</remarks>
    public double DiscriminatorLearningRate { get; set; } = 0.0004;

    /// <summary>Gets or sets the decay rate of Adam's first moment. Default: 0.</summary>
    public double Beta1 { get; set; }

    /// <summary>Gets or sets the decay rate of Adam's second moment. Default: 0.999.</summary>
    public double Beta2 { get; set; } = 0.999;

    /// <summary>Gets or sets the constant that keeps Adam's division stable. Default: 0.000001.</summary>
    public double AdamEpsilon { get; set; } = 1e-6;

    /// <summary>Gets or sets whether weights are divided by their largest singular value. Default: true.</summary>
    public bool UseSpectralNormalization { get; set; } = true;

    /// <summary>Gets or sets how many power iterations update the singular vector per training pass. The default is 1.</summary>
    /// <remarks>Evaluation estimates the singular value once from the stored vector and leaves it unchanged.</remarks>
    public int PowerIterations { get; set; } = 1;

    /// <summary>Gets or sets the shortest length the power iteration divides by. Default: 0.000001.</summary>
    [OptionBehaviourExempt("Only a weight of almost zero reaches this floor; a healthy network never does.")]
    public double SpectralEpsilon { get; set; } = 1e-6;

    /// <summary>Gets or sets the constant added to the variance in conditioned batch normalization. Default: 0.00001.</summary>
    /// <remarks>The generator's final unconditional normalization always uses 0.00001.</remarks>
    public double NormalizationEpsilon { get; set; } = 1e-5;

    /// <summary>Gets or sets whether the networks contain self-attention blocks. Default: true.</summary>
    public bool UseSelfAttention { get; set; } = true;

    /// <summary>
    /// Gets or sets the sizes of the feature maps (their shorter side) that a self-attention block follows. Default: 64.
    /// </summary>
    /// <remarks>
    /// Sizes outside the architecture's attention table are ignored. As in BigGAN-PyTorch, the 32x32 discriminator
    /// uses the size 16 for all four blocks and therefore has no attention at the default setting.
    /// </remarks>
    public int[] AttentionResolutions { get; set; } = [64];

    /// <summary>
    /// Gets or sets whether every block of the generator gets a piece of the noise of its own. Default: true.
    /// </summary>
    /// <remarks>
    /// The noise is then split evenly over the projection and the blocks, so <see cref="GanOptions.LatentSize"/> must be a
    /// multiple of their number: 6 for 128x128 images, 4 for 32x32.
    /// </remarks>
    public bool UseHierarchicalLatent { get; set; } = true;

    /// <summary>Gets or sets whether the discriminator's blocks widen in their first convolution. Default: true.</summary>
    public bool UseWideDiscriminator { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the discriminator reads generated and real images in two passes instead of one. Default: false.
    /// </summary>
    /// <remarks>Two passes need less memory at once and refine the singular values twice per step.</remarks>
    public bool SplitDiscriminatorBatch { get; set; }

    /// <summary>Gets or sets the starting weights. Default: orthogonal.</summary>
    /// <remarks>The normal choice draws with a standard deviation of 0.02.</remarks>
    public ImageTranslationInitialization Initialization { get; set; } = ImageTranslationInitialization.Orthogonal;

    /// <summary>
    /// Gets or sets the weight of the generator's orthogonal regularization. Default: 0.
    /// </summary>
    /// <remarks>
    /// The paper recommends 0.0001, which lets more models stand strong truncation (section 3.1).
    /// </remarks>
    public double GeneratorOrthogonalPenalty { get; set; }

    /// <summary>Gets or sets the weight of the discriminator's orthogonal regularization. Default: 0.</summary>
    public double DiscriminatorOrthogonalPenalty { get; set; }

    /// <summary>
    /// Gets or sets how much of the averaged generator stays at every step. 0 generates with the latest weights. Default: 0.9999.
    /// </summary>
    public double AverageDecay { get; set; } = 0.9999;

    /// <summary>Gets or sets the training step from which weights are averaged. Default: 20000.</summary>
    /// <remarks>Until then the averaged generator equals the latest one.</remarks>
    [OptionBehaviourExempt("Training runs shorter than the first averaged step do not reach it. Covered by BigGANPaperTests.")]
    public int AverageStart { get; set; } = 20000;

    /// <summary>
    /// Gets or sets whether images are generated with the statistics gathered in training instead of those of the batch.
    /// Default: true.
    /// </summary>
    public bool EvaluationMode { get; set; } = true;

    /// <summary>
    /// Gets or sets whether noise the model draws for generating is truncated at <see cref="TruncationThreshold"/>. Default: false.
    /// </summary>
    [OptionBehaviourExempt("Only noise the model draws itself follows it, through GenerateRandomNoiseTensor. Covered by BigGANPaperTests.")]
    public bool UseTruncation { get; set; }

    /// <summary>Gets or sets the largest noise value under truncation. Default: 0.5.</summary>
    [OptionBehaviourExempt("Only noise the model draws itself follows it, through GenerateRandomNoiseTensor. Covered by BigGANPaperTests.")]
    public double TruncationThreshold { get; set; } = 0.5;

    /// <summary>Throws when a setting is out of its range.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    public void Validate()
    {
        ValidateCore();
        Require(NumClasses, nameof(NumClasses));
        Require(ClassEmbeddingDim, nameof(ClassEmbeddingDim));
        Require(ImageHeight, nameof(ImageHeight));
        Require(ImageWidth, nameof(ImageWidth));
        Require(CriticIterations, nameof(CriticIterations));
        Require(DiscriminatorLearningRate, nameof(DiscriminatorLearningRate));
        Require(AdamEpsilon, nameof(AdamEpsilon));
        Require(PowerIterations, nameof(PowerIterations));
        Require(SpectralEpsilon, nameof(SpectralEpsilon));
        Require(NormalizationEpsilon, nameof(NormalizationEpsilon));
        Require(TruncationThreshold, nameof(TruncationThreshold));
        Check(Beta1 is >= 0.0 and < 1.0, nameof(Beta1), "must be at least 0 and below 1");
        Check(Beta2 is >= 0.0 and < 1.0, nameof(Beta2), "must be at least 0 and below 1");
        Check(AverageDecay is >= 0.0 and < 1.0, nameof(AverageDecay), "must be at least 0 and below 1");
        Check(AverageStart >= 0, nameof(AverageStart), "must be 0 or more");
        Check(GeneratorOrthogonalPenalty >= 0.0 && !double.IsInfinity(GeneratorOrthogonalPenalty), nameof(GeneratorOrthogonalPenalty), "must be finite and nonnegative");
        Check(DiscriminatorOrthogonalPenalty >= 0.0 && !double.IsInfinity(DiscriminatorOrthogonalPenalty), nameof(DiscriminatorOrthogonalPenalty), "must be finite and nonnegative");
        Check(Enum.IsDefined(typeof(ImageTranslationInitialization), Initialization), nameof(Initialization), "must be a defined ImageTranslationInitialization value");
        Check(!double.IsNaN(MaxGradNorm) && !double.IsInfinity(MaxGradNorm), nameof(MaxGradNorm), "must be finite");
        Check(AttentionResolutions is not null && AttentionResolutions.All(size => size > 0), nameof(AttentionResolutions), "must hold positive sizes");
    }

    private static void Check(bool valid, string name, string range)
    {
        if (!valid) throw new ArgumentException($"{name} {range}.", name);
    }
}
