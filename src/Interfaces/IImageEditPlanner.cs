using AiDotNet.Diffusion.ImageEditing;

namespace AiDotNet.Interfaces;

/// <summary>Decides from an instruction which part of an image to repaint and what the finished image shows.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> An inpainting model needs a mask and a description of the result. This turns "remove the car on the left"
/// into both. BrushEdit's official application asks a vision-language model and draws the mask with GroundingDINO and SAM.</para>
/// </remarks>
public interface IImageEditPlanner<T>
{
    /// <summary>Plans one edit.</summary>
    /// <param name="image">The image to edit, as it was given to the model: <c>[1, channels, height, width]</c>, values from -1 to 1.</param>
    /// <param name="instruction">What to change.</param>
    /// <returns>The area to repaint and a description of the finished image.</returns>
    ImageEditPlan<T> Plan(Tensor<T> image, string instruction);
}
