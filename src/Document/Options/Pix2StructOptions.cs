using AiDotNet.Attributes;

namespace AiDotNet.Document.Options;

/// <summary>
/// Sizes and training settings of <see cref="PixelToSequence.Pix2Struct{T}"/>. The defaults are Pix2Struct-Large.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Pix2Struct-Base has <c>HiddenDim = 768</c>, <c>FeedForwardDim = 2048</c>, <c>NumHeads = 12</c> and
/// 12 encoder and 12 decoder layers.</para>
/// </remarks>
[PaperDefault(nameof(HiddenDim), 1536, Source = "Lee et al. 2023, Sec. 3.2: the Large model has a hidden size of 1536")]
[PaperDefault(nameof(NumEncoderLayers), 18, Source = "Lee et al. 2023, Sec. 3.2: the Large model has 18 layers")]
[PaperDefault(nameof(NumDecoderLayers), 18, Source = "Lee et al. 2023, Sec. 3.2: the Large model has 18 layers")]
public class Pix2StructOptions : Pix2StructFamilyOptions
{
    /// <summary>Creates the options of Pix2Struct-Large.</summary>
    public Pix2StructOptions()
    {
        MaxPatches = 4096;
        HiddenDim = 1536;
        FeedForwardDim = 3968;
        NumHeads = 24;
        NumEncoderLayers = 18;
        NumDecoderLayers = 18;
    }
}
