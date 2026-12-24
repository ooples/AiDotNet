namespace AiDotNet.Document.Options;

/// <summary>
/// Sizes and training settings of <see cref="PixelToSequence.MATCHA{T}"/>. The defaults are the published MatCha checkpoints, which
/// continue Pix2Struct-Base and read 2048 patches.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> DePlot, which turns charts into tables, has the same sizes: set
/// <see cref="Pix2StructFamilyOptions.PretrainedModelPath"/> to its checkpoint to use it.</para>
/// </remarks>
public class MATCHAOptions : Pix2StructFamilyOptions
{
    /// <summary>Creates the options of MatCha.</summary>
    public MATCHAOptions()
    {
        MaxPatches = 2048;
        HiddenDim = 768;
        FeedForwardDim = 2048;
        NumHeads = 12;
        NumEncoderLayers = 12;
        NumDecoderLayers = 12;
    }

    /// <summary>What the model is asked, above the chart, when it writes a chart's data table (default: DePlot's prompt). Empty asks
    /// nothing, as in MatCha's own pretraining.</summary>
    public string TablePrompt { get; set; } = "Generate underlying data table of the figure below:";
}
