namespace AiDotNet.Enums;

/// <summary>Whether the inputs of <c>Predict</c> are prepared the way the training loader prepared its rows.</summary>
public enum NewInputTransformation
{
    /// <summary>
    /// A transform you gave the loader is always applied. Pixel values are divided by 255 only when they are not scaled
    /// yet; see <see cref="AiDotNet.Models.Options.PixelValueLimits"/> for how that is decided.
    /// </summary>
    Automatic = 0,

    /// <summary>Always applied. Pixel values are divided by 255 whatever they are.</summary>
    On = 1,

    /// <summary>Never applied. The inputs already look like the rows the model was trained on.</summary>
    Off = 2,
}
