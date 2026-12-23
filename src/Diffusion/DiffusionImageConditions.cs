namespace AiDotNet.Diffusion;

/// <summary>The images a diffusion model reads beside the prompt.</summary>
/// <remarks>
/// <para>
/// Set the ones the model reads: an inpainting model a source image and a mask, an instruction-based editing model a source
/// image, a virtual try-on model the person as the source image, the garment as the reference image and, if it uses one, the
/// pose. A model refuses an image it does not read.
/// </para>
/// <para><b>For Beginners:</b> These are the pictures you give the model to work with. To fill in part of a photo, give the
/// photo as <see cref="SourceImage"/> and mark the part in <see cref="Mask"/>.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// var images = new DiffusionImageConditions&lt;float&gt; { SourceImage = photo, Mask = mask };
/// var result = model.GenerateFromImages(images, "a red sofa");
/// </code>
/// </example>
public class DiffusionImageConditions<T>
{
    /// <summary>Gets or sets the image to edit or inpaint, or the person of a try-on, <c>[batch, channels, height, width]</c>.</summary>
    /// <value>Null, none.</value>
    public Tensor<T>? SourceImage { get; set; }

    /// <summary>
    /// Gets or sets the mask, <c>[batch or 1, 1, height, width]</c>: 1 where the image is generated, 0 where it is kept.
    /// </summary>
    /// <value>Null, none.</value>
    public Tensor<T>? Mask { get; set; }

    /// <summary>Gets or sets the image to take an object from, such as a garment, <c>[batch, channels, height, width]</c>.</summary>
    /// <value>Null, none.</value>
    public Tensor<T>? ReferenceImage { get; set; }

    /// <summary>Gets or sets the picture of the person's pose, <c>[batch, channels, height, width]</c>.</summary>
    /// <value>Null, none.</value>
    public Tensor<T>? PoseImage { get; set; }
}
