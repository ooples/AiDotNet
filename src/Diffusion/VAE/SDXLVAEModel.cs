using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.VAE;

/// <summary>
/// SDXL's VAE: latent diffusion's KL autoencoder (diffusers <c>AutoencoderKL</c>) in SDXL's configuration, with SDXL's
/// latent scale of 0.13025.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SDXL (Podell et al. 2023, section 2.4) keeps the Stable Diffusion autoencoder's architecture and retrains it with a
/// larger batch size and an exponential moving average of the weights. Its released VAE
/// (<c>stabilityai/stable-diffusion-xl-base-1.0/vae</c>, <c>stabilityai/sdxl-vae</c>) is therefore a diffusers
/// <c>AutoencoderKL</c> with <c>block_out_channels</c> (128, 256, 512, 512), two residual blocks per stage, 32 GroupNorm
/// groups, a self-attention middle block, <c>quant_conv</c> / <c>post_quant_conv</c>, nearest-neighbour upsampling and
/// <c>scaling_factor</c> 0.13025. This class is exactly that network (it is an <see cref="AutoencoderKL{T}"/>), so SDXL's
/// weights load through <see cref="AutoencoderKL{T}.LoadDiffusersWeights(System.Func{string, int[], double[]})"/>.
/// </para>
/// <para>
/// <b>For Beginners:</b> SDXL generates 1024x1024 images. Its VAE compresses an image 8x along each side into a
/// 4-channel latent, and back. The architecture is the same as Stable Diffusion 1.5's; the weights and the latent scale
/// differ.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var vae = new SDXLVAEModel&lt;float&gt;();
/// var image = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 1024, 1024 });
/// var latent = vae.EncodeForDiffusion(image);   // [1, 4, 128, 128], scaled by 0.13025
/// </code>
/// </example>
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.Compression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis", "https://arxiv.org/abs/2307.01952", Year = 2023, Authors = "Podell et al.")]
public partial class SDXLVAEModel<T> : AutoencoderKL<T>
{
    /// <summary>
    /// Initializes SDXL's VAE; the defaults are the released configuration (diffusers <c>AutoencoderKL</c> of
    /// <c>stabilityai/stable-diffusion-xl-base-1.0</c>).
    /// </summary>
    /// <param name="inputChannels">Image channels (3).</param>
    /// <param name="latentChannels">Latent channels (4).</param>
    /// <param name="baseChannels">Width of the first stage (128).</param>
    /// <param name="channelMultipliers">Each stage's width as a multiple of <paramref name="baseChannels"/>
    /// (1, 2, 4, 4); each stage but the last halves both axes.</param>
    /// <param name="numResBlocks">Residual blocks per encoder stage (2, <c>layers_per_block</c>).</param>
    /// <param name="numGroups">GroupNorm groups (<c>norm_num_groups</c>). Null selects the largest count up to 32 that
    /// divides every stage width: 32 for the released configuration. An explicit count that does not divide every
    /// stage width is rejected.</param>
    /// <param name="lossFunction">Reconstruction loss for training (mean squared error by default).</param>
    /// <param name="seed">Seed for the weight initialization and the posterior sampling.</param>
    public SDXLVAEModel(
        int inputChannels = 3,
        int latentChannels = 4,
        int baseChannels = 128,
        int[]? channelMultipliers = null,
        int numResBlocks = 2,
        int? numGroups = null,
        ILossFunction<T>? lossFunction = null,
        int? seed = null)
        : base(inputChannels, latentChannels, baseChannels, channelMultipliers, numResBlocks,
            numGroups ?? DefaultNumGroups(baseChannels, channelMultipliers), SdxlLatentScale, lossFunction, seed)
    {
    }

    /// <summary>
    /// Initializes SDXL's VAE with two residual blocks per stage and the largest GroupNorm group count up to 32 that
    /// divides every stage width (the released configuration's 32 for its widths).
    /// </summary>
    /// <param name="inputChannels">Image channels (3 in the released configuration).</param>
    /// <param name="latentChannels">Latent channels (4 in the released configuration).</param>
    /// <param name="baseChannels">Width of the first stage (128 in the released configuration).</param>
    /// <param name="channelMultipliers">Each stage's width as a multiple of <paramref name="baseChannels"/>; null is
    /// (1, 2, 4, 4).</param>
    /// <param name="lossFunction">Reconstruction loss for training; null is mean squared error.</param>
    /// <param name="seed">Seed for the weight initialization and the posterior sampling.</param>
    public SDXLVAEModel(
        int inputChannels,
        int latentChannels,
        int baseChannels,
        int[]? channelMultipliers,
        ILossFunction<T>? lossFunction,
        int? seed)
        : this(inputChannels, latentChannels, baseChannels, channelMultipliers, numResBlocks: 2, numGroups: null,
            lossFunction: lossFunction, seed: seed)
    {
    }

    // The largest GroupNorm group count up to 32 that divides every stage width. Invalid widths are left to the base
    // constructor's validation, so they report their own error rather than a group-count one.
    private static int DefaultNumGroups(int baseChannels, int[]? channelMultipliers)
    {
        const int MaxGroups = 32;
        var mults = channelMultipliers ?? new[] { 1, 2, 4, 4 };
        int common = 0;
        foreach (int mult in mults)
        {
            if (baseChannels <= 0 || mult <= 0) return MaxGroups;
            common = Gcd(common, baseChannels * mult);
        }
        if (common <= 0) return MaxGroups;
        for (int groups = Math.Min(MaxGroups, common); groups > 1; groups--)
        {
            if (common % groups == 0) return groups;
        }
        return 1;
    }

    private static int Gcd(int a, int b)
    {
        while (b != 0)
        {
            int t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    /// <inheritdoc />
    protected override string ArchitectureRevisionNote =>
        "Revision 2 is SDXL's released VAE, diffusers AutoencoderKL; revision 1 was a different network (no middle block or attention, separate mean and log-variance convolutions, transposed-convolution upsampling, tanh output) that SDXL weights could not load into.";
}
