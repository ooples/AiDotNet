using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the BigGAN neural network.
/// </summary>
public class BigGANOptions : GanOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="BigGANOptions"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You do not need to set any of these. They are the values this
    /// model has always used, moved here from its constructor so they can be seen and
    /// changed in one place.
    /// </para>
    /// <para>
    /// Carried over unchanged. Whether each matches the published paper is verified, and
    /// corrected where it does not, in a later phase of issue #2090.
    /// </para>
    /// </remarks>
    public BigGANOptions()
    {
        GeneratorChannels = 96;
        DiscriminatorChannels = 96;
        LatentSize = 120;
        NumClasses = 1000;
        ClassEmbeddingDim = 128;
        ImageChannels = 3;
        ImageHeight = 128;
        ImageWidth = 128;
        InitialLearningRate = 0.0001;
    }


    /// <summary>
    /// Gets or sets the num classes.
    /// </summary>
    public int NumClasses { get; set; }

    /// <summary>
    /// Gets or sets the class embedding dim.
    /// </summary>
    public int ClassEmbeddingDim { get; set; }

    /// <summary>
    /// Gets or sets the image height.
    /// </summary>
    public int ImageHeight { get; set; }

    /// <summary>
    /// Gets or sets the image width.
    /// </summary>
    public int ImageWidth { get; set; }


    /// <summary>
    /// Gets or sets whether the generator's and discriminator's convolution, transposed-convolution and linear weights
    /// are spectrally normalized (Miyato et al. 2018), with one power iteration per training step as in
    /// <c>torch.nn.utils.spectral_norm</c>. Default true, as in the paper.
    /// </summary>
    public bool UseSpectralNormalization { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the generator and discriminator each carry a self-attention block (Zhang et al. 2019).
    /// Default true, as in the paper.
    /// </summary>
    public bool UseSelfAttention { get; set; } = true;


    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate()
    {
        ValidateCore();
    }
}
