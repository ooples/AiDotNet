using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.ImageEditing;

/// <summary>Options of <see cref="BrushEditModel{T}"/>: those of BrushNet, and who turns an instruction into a mask.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class BrushEditOptions<T> : BrushNetOptions<T>
{
    /// <summary>Initializes the options with the published defaults.</summary>
    public BrushEditOptions()
    {
    }

    /// <summary>Copies every option of <paramref name="other"/>, and the BrushEdit options when it has them.</summary>
    /// <param name="other">The options to copy. The copy uses the same planner.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public BrushEditOptions(DiffusionModelOptions<T> other)
        : base(other)
    {
        if (other is BrushEditOptions<T> options) Planner = options.Planner;
    }

    /// <summary>
    /// Turns an image and an instruction into a mask and a description of the finished image. Default: null, so an edit needs a mask.
    /// It is not saved with the model; set it again after loading.
    /// </summary>
    [Newtonsoft.Json.JsonIgnore]
    public IImageEditPlanner<T>? Planner { get; set; }
}
