using AiDotNet.Attributes;

namespace AiDotNet.VisionLanguage.Document;

/// <summary>Settings for UReader's shape-adaptive document reader.</summary>
/// <remarks>
/// Each region uses a 224 by 224 image and contributes 65 tokens to the 2048-token context.
/// MaxPages counts the supplied images before cropping. Configure the
/// tokenizer paired with the language model to generate answers in text.
/// </remarks>
public class UReaderOptions : MPLUGDocOwlOptions
{
    /// <summary>Copies the model configuration and snapshots the normalization arrays.</summary>
    public UReaderOptions(UReaderOptions other) : base(other)
    {
        EnableShapeAdaptiveCropping = other.EnableShapeAdaptiveCropping;
    }

    internal UReaderOptions(MPLUGDocOwlOptions checkpoint) : base(checkpoint) { }

    /// <summary>Uses the UReader v1 release dimensions.</summary>
    public UReaderOptions()
    {
        ImageSize = 224;
        MaxSequenceLength = 2048;
        LearningRate = 1e-4;
        DropoutRate = 0;
    }

    /// <summary>
    /// When enabled, prepend a page overview and use the best-fitting released crop grid.
    /// Disable for a single image with the origin position, as in DocNoCutProcessor.
    /// </summary>
    [PaperDefault(true, Source = "X-PLUG/mPLUG-DocOwl f91a7685, UReader/configs/sft/release.yaml: DocNewMultiScaleSFTProcessor")]
    public bool EnableShapeAdaptiveCropping { get; set; } = true;
}
