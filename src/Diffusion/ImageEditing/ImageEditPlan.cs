namespace AiDotNet.Diffusion.ImageEditing;

/// <summary>What an edit changes: the area to repaint and what the finished image shows.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ImageEditPlan<T>
{
    /// <summary>Initializes a plan.</summary>
    /// <param name="mask">The mask, <c>[1, 1, height, width]</c>: 1 where the image is repainted, 0 where it stays.</param>
    /// <param name="caption">A description of the finished image.</param>
    /// <exception cref="ArgumentNullException">An argument is null.</exception>
    public ImageEditPlan(Tensor<T> mask, string caption)
    {
        Mask = mask ?? throw new ArgumentNullException(nameof(mask));
        Caption = caption ?? throw new ArgumentNullException(nameof(caption));
    }

    /// <summary>The mask: 1 where the image is repainted, 0 where it stays.</summary>
    public Tensor<T> Mask { get; }

    /// <summary>A description of the finished image, which the model paints from.</summary>
    public string Caption { get; }
}
