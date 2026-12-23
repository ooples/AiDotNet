namespace AiDotNet.Models.Options;

/// <summary>
/// How a latent diffusion model fills in part of an image (<c>Inpaint</c>).
/// </summary>
/// <remarks>
/// <para>
/// The defaults are those of diffusers' inpainting pipelines. A mask of another size than the image is resized to it by
/// nearest neighbour when it has the image's proportions, and refused otherwise.
/// </para>
/// <para><b>For Beginners:</b> A mask is a second image that is white (1) where the model should paint and black (0) where
/// the original stays. A diffusion model works on a compressed image, so even the parts it keeps come back slightly
/// different. Turn on <see cref="PreserveUnmaskedPixels"/> to get those pixels back exactly.</para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt;();
/// options.Inpainting.MaskCropPadding = 32;
/// options.Inpainting.MaskBlurRadius = 4;
/// </code>
/// </example>
public class DiffusionInpaintingOptions
{
    /// <summary>Initializes a new instance with diffusers' defaults.</summary>
    public DiffusionInpaintingOptions()
    {
    }

    /// <summary>Initializes a new instance by copying another.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public DiffusionInpaintingOptions(DiffusionInpaintingOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        PreserveUnmaskedPixels = other.PreserveUnmaskedPixels;
        PasteBlurRadius = other.PasteBlurRadius;
        MaskBlurRadius = other.MaskBlurRadius;
        MaskThreshold = other.MaskThreshold;
        MaskCropPadding = other.MaskCropPadding;
        MaskCropGenerationHeight = other.MaskCropGenerationHeight;
        MaskCropGenerationWidth = other.MaskCropGenerationWidth;
        SampleMaskedImage = other.SampleMaskedImage;
        RandomTrainingMasks = other.RandomTrainingMasks;
        FullTrainingMaskProbability = other.FullTrainingMaskProbability;
    }

    /// <summary>
    /// Gets or sets whether the original's pixels are put back outside the mask after decoding:
    /// <c>original * (1 - mask) + generated * mask</c> (diffusers' <c>apply_overlay</c>).
    /// </summary>
    /// <value>False. diffusers' pipelines put them back only together with <see cref="MaskCropPadding"/>, which always does.</value>
    public bool PreserveUnmaskedPixels { get; set; }

    /// <summary>
    /// Gets or sets the radius in pixels of the Gaussian blur that lets the generated image fade out around the mask when the
    /// original is put back. Inside the mask everything stays generated. The model itself still sees the hard edge.
    /// </summary>
    /// <value>0, no fading. BrushNet's published example uses a blur of 21 x 21 pixels, a radius of about 3.5.</value>
    public double PasteBlurRadius { get; set; }

    /// <summary>
    /// Gets or sets the radius in pixels of the Gaussian blur that softens the mask's edge (diffusers'
    /// <c>mask_processor.blur</c>, which is Pillow's <c>GaussianBlur</c>).
    /// </summary>
    /// <value>0, a hard edge. In the soft band just outside the mask, pixels put back are mixed with generated ones.</value>
    public double MaskBlurRadius { get; set; }

    /// <summary>
    /// Gets or sets the mask value from which a pixel is painted while the model denoises (diffusers' <c>do_binarize</c>).
    /// </summary>
    /// <value>0.5. Null uses the mask's values as weights. Pixels are always put back with the mask's own values.</value>
    public double? MaskThreshold { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the margin in pixels around the masked area when only that area is generated (diffusers'
    /// <c>padding_mask_crop</c>): it is cut out, enlarged, inpainted, reduced and pasted back.
    /// </summary>
    /// <value>Null, which generates the whole image.</value>
    /// <remarks>
    /// <para>The area is first widened to the proportions it is generated at. The original always stays outside the mask, so
    /// <see cref="PreserveUnmaskedPixels"/> changes nothing.</para>
    /// <para><b>For Beginners:</b> Use this for a small mask in a large picture. The model then spends its whole
    /// resolution on the part you want changed.</para>
    /// </remarks>
    public int? MaskCropPadding { get; set; }

    /// <summary>
    /// Gets or sets the height in pixels at which the area of <see cref="MaskCropPadding"/> is generated.
    /// </summary>
    /// <value>Null, the image's own height. Set together with <see cref="MaskCropGenerationWidth"/>.</value>
    /// <remarks>A multiple of the VAE's downsampling times the network's patch size: 8 for Stable Diffusion 1.5, 16 for
    /// Stable Diffusion 3 and FLUX.1.</remarks>
    public int? MaskCropGenerationHeight { get; set; }

    /// <summary>
    /// Gets or sets the width in pixels at which the area of <see cref="MaskCropPadding"/> is generated.
    /// </summary>
    /// <value>Null, the image's own width. Set together with <see cref="MaskCropGenerationHeight"/>.</value>
    /// <remarks>The multiple of <see cref="MaskCropGenerationHeight"/> applies.</remarks>
    public int? MaskCropGenerationWidth { get; set; }

    /// <summary>
    /// Gets or sets whether the latent of the image without its masked area, which an inpainting network reads, is drawn at
    /// random from the distribution the VAE gives (diffusers' <c>latent_dist.sample()</c>).
    /// </summary>
    /// <value>True, as in the published pipelines and training. False uses the distribution's mean. The seed of a generation
    /// also fixes this draw.</value>
    public bool SampleMaskedImage { get; set; } = true;

    /// <summary>
    /// Gets or sets whether an inpainting model that is trained on images without masks draws a random mask for each of them.
    /// </summary>
    /// <value>
    /// True, as Stable Diffusion Inpainting and SDXL Inpainting were trained. False covers every image completely. Latent
    /// training samples without masks are always covered completely, since their masked images can't be made from them.
    /// </value>
    public bool RandomTrainingMasks { get; set; } = true;

    /// <summary>Gets or sets the share of the random training masks that cover the whole image.</summary>
    /// <value>0.25, from the model cards of stable-diffusion-inpainting and stable-diffusion-xl-1.0-inpainting-0.1.</value>
    public double FullTrainingMaskProbability { get; set; } = 0.25;

    /// <summary>Checks the settings. <c>Inpaint</c> calls it before it starts.</summary>
    /// <exception cref="ArgumentOutOfRangeException">
    /// A blur radius is negative or not finite, the threshold is outside (0, 1], the margin is negative or a size is not positive.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// Only one of the two sizes is set, or they are set without <see cref="MaskCropPadding"/>.
    /// </exception>
    public void Validate()
    {
        if (double.IsNaN(MaskBlurRadius) || double.IsInfinity(MaskBlurRadius) || MaskBlurRadius < 0.0)
            throw new ArgumentOutOfRangeException(nameof(MaskBlurRadius), MaskBlurRadius, "The blur radius must be finite and not negative.");
        if (double.IsNaN(PasteBlurRadius) || double.IsInfinity(PasteBlurRadius) || PasteBlurRadius < 0.0)
            throw new ArgumentOutOfRangeException(nameof(PasteBlurRadius), PasteBlurRadius, "The blur radius must be finite and not negative.");
        if (MaskThreshold is double threshold && !(threshold > 0.0 && threshold <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(MaskThreshold), threshold, "The mask threshold must be in (0, 1].");
        if (!(FullTrainingMaskProbability >= 0.0 && FullTrainingMaskProbability <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(FullTrainingMaskProbability), FullTrainingMaskProbability, "The probability must be in [0, 1].");
        if (MaskCropPadding < 0)
            throw new ArgumentOutOfRangeException(nameof(MaskCropPadding), MaskCropPadding, "The margin must not be negative.");
        if (MaskCropGenerationHeight <= 0)
            throw new ArgumentOutOfRangeException(nameof(MaskCropGenerationHeight), MaskCropGenerationHeight, "The height must be positive.");
        if (MaskCropGenerationWidth <= 0)
            throw new ArgumentOutOfRangeException(nameof(MaskCropGenerationWidth), MaskCropGenerationWidth, "The width must be positive.");
        if (MaskCropGenerationHeight.HasValue != MaskCropGenerationWidth.HasValue)
            throw new InvalidOperationException(
                $"Set both {nameof(MaskCropGenerationHeight)} and {nameof(MaskCropGenerationWidth)}, or neither.");
        if (MaskCropGenerationHeight.HasValue && !MaskCropPadding.HasValue)
            throw new InvalidOperationException(
                $"{nameof(MaskCropGenerationHeight)} and {nameof(MaskCropGenerationWidth)} only apply to the area around the mask. "
                + $"Set {nameof(MaskCropPadding)} as well.");
    }
}
