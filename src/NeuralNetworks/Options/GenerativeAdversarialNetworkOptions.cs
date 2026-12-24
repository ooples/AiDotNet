using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the GenerativeAdversarialNetwork.
/// </summary>
[PaperDefault(nameof(DiscriminatorSteps), 1, Source = "Goodfellow et al. 2014, Algorithm 1: we used k = 1, the least expensive option, in our experiments")]
public class GenerativeAdversarialNetworkOptions : NeuralNetworkOptions
{
    /// <summary>Initializes the options with the published training settings.</summary>
    public GenerativeAdversarialNetworkOptions()
    {
    }

    /// <summary>Copies the settings of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public GenerativeAdversarialNetworkOptions(GenerativeAdversarialNetworkOptions other) : base(other)
    {
        MaxGradNorm = other.MaxGradNorm;
        DiscriminatorSteps = other.DiscriminatorSteps;
    }

    /// <summary>
    /// Gets or sets the global norm above which either network's gradients are scaled down.
    /// A finite value of zero or less disables clipping. The default is zero.
    /// </summary>
    /// <remarks>
    /// The published GANs train without clipping.
    /// <para><b>For Beginners:</b> Clipping limits how far one training step can move the network. Try 1 when training
    /// blows up.</para>
    /// </remarks>
    public double MaxGradNorm { get; set; }

    /// <summary>
    /// Gets or sets how many steps the discriminator takes for each generator step. Default: 1.
    /// </summary>
    /// <remarks>
    /// This is k in algorithm 1 of Goodfellow et al. (2014), who use 1. Every step after the first judges images from new
    /// noise.
    /// <para><b>For Beginners:</b> Raise it when the discriminator learns too slowly to give the generator useful
    /// feedback.</para>
    /// </remarks>
    public int DiscriminatorSteps { get; set; } = 1;

    /// <summary>Throws when a setting is out of its range.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of its range.</exception>
    public void Validate()
    {
        if (double.IsNaN(MaxGradNorm) || double.IsInfinity(MaxGradNorm))
            throw new ArgumentException($"MaxGradNorm must be finite. Received {MaxGradNorm}.", nameof(MaxGradNorm));
        if (DiscriminatorSteps < 1)
            throw new ArgumentException($"DiscriminatorSteps must be 1 or more; got {DiscriminatorSteps}.", nameof(DiscriminatorSteps));
    }
}
