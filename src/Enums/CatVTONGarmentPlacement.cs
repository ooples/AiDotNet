namespace AiDotNet.Enums;

/// <summary>Where CatVTON puts the garment next to the person in the picture its denoiser works on.</summary>
/// <remarks>
/// The paper joins them side by side (Eq. 2). It also tried one above the other, for training and for generation, and found
/// normal results both ways (appendix A.2.4).
/// </remarks>
public enum CatVTONGarmentPlacement
{
    /// <summary>To the right of the person: the picture is twice as wide.</summary>
    Beside = 0,

    /// <summary>Below the person: the picture is twice as high.</summary>
    Below = 1
}
