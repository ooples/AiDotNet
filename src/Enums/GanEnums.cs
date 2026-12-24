namespace AiDotNet.Enums;

/// <summary>The network that turns the source image into the translated image.</summary>
public enum ImageTranslationGeneratorType
{
    /// <summary>
    /// Two downsampling convolutions, a run of residual blocks and two upsampling convolutions (Johnson et al. 2016):
    /// CycleGAN's generator.
    /// </summary>
    ResNet,

    /// <summary>
    /// Downsampling to a bottleneck and back up, where each upsampling step also sees the features of the same size from
    /// the way down: pix2pix's generator.
    /// </summary>
    UNet,
}

/// <summary>The network that judges whether an image is real.</summary>
public enum ImageTranslationDiscriminatorType
{
    /// <summary>PatchGAN: one score for each overlapping patch of the image (70x70 pixels with three layers).</summary>
    Patch,

    /// <summary>PixelGAN: one score for each pixel, from 1x1 convolutions.</summary>
    Pixel,
}

/// <summary>The normalization between the convolutions of an image-translation network.</summary>
public enum ImageTranslationNormalization
{
    /// <summary>Batch normalization: each channel is normalized over the images of a batch. Pix2pix's default.</summary>
    Batch,

    /// <summary>Instance normalization without trained scale and shift: each image on its own. CycleGAN's default.</summary>
    Instance,

    /// <summary>No normalization.</summary>
    None,
}

/// <summary>How the border of an image is filled before a convolution of a residual block.</summary>
public enum ImageTranslationPadding
{
    /// <summary>Mirrors the image at its border.</summary>
    Reflect,

    /// <summary>Repeats the border pixel.</summary>
    Replicate,

    /// <summary>Fills with zeros.</summary>
    Zero,
}

/// <summary>The distribution the convolution weights of an image-translation network start from.</summary>
public enum ImageTranslationInitialization
{
    /// <summary>A normal distribution with the configured gain as its standard deviation.</summary>
    Normal,

    /// <summary>Glorot's normal distribution, scaled by the configured gain.</summary>
    Xavier,

    /// <summary>He's normal distribution over the fan-in. The gain does not apply.</summary>
    Kaiming,

    /// <summary>A random orthogonal matrix, scaled by the configured gain.</summary>
    Orthogonal,
}

/// <summary>What the discriminator and the generator of an image-translation GAN are trained against each other with.</summary>
public enum AdversarialLossType
{
    /// <summary>Binary cross-entropy on the scores. Pix2pix's default.</summary>
    Vanilla,

    /// <summary>The squared distance of the scores from 1 (real) and 0 (generated). CycleGAN's default.</summary>
    LeastSquares,

    /// <summary>
    /// The mean score itself, as in a Wasserstein GAN. The scores have no bound here: the reference implementation of
    /// pix2pix and CycleGAN adds no gradient penalty to it either.
    /// </summary>
    Wasserstein,
}

/// <summary>The distribution a GAN draws its noise from.</summary>
public enum GanLatentDistribution
{
    /// <summary>Every value between -1 and 1 is equally likely, as in the DCGAN paper.</summary>
    Uniform = 0,

    /// <summary>The standard normal distribution, as in most later GANs.</summary>
    Normal = 1,
}
