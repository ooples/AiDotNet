namespace AiDotNet.Diffusion.VAE;

/// <summary>The latent normalizations of published autoencoders, from their <c>vae/config.json</c> unless noted.</summary>
internal static class PublishedLatentNormalizations
{
    /// <summary>
    /// Stable Diffusion 3 and 3.5 (stabilityai/stable-diffusion-3-medium-diffusers and -3.5-large are gated; read from
    /// ungated copies).
    /// </summary>
    internal static LatentNormalizationOptions StableDiffusion3 => new() { ScaleFactor = 1.5305, ShiftFactor = 0.0609 };

    /// <summary>
    /// FLUX.1's autoencoder (black-forest-labs/flux util.py), which HiDream-I1, Lumina-Image 2.0, OmniGen2 and Step1X-Edit
    /// use too.
    /// </summary>
    internal static LatentNormalizationOptions Flux1 => new() { ScaleFactor = 0.3611, ShiftFactor = 0.1159 };

    /// <summary>CogView4 (zai-org/CogView4-6B), which uses its latents as they are.</summary>
    internal static LatentNormalizationOptions CogView4 => new() { ScaleFactor = 1.0 };

    /// <summary>Playground v2.5 (playgroundai/playground-v2.5-1024px-aesthetic).</summary>
    internal static LatentNormalizationOptions PlaygroundV25 => new()
    {
        ScaleFactor = 0.5,
        ChannelMeans = new[] { -1.6574, 1.886, -1.383, 2.5155 },
        ChannelStandardDeviations = new[] { 8.4927, 5.9022, 6.5498, 5.2299 }
    };
}
