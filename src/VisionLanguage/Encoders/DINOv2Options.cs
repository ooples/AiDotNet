using AiDotNet.Attributes;

namespace AiDotNet.VisionLanguage.Encoders;

/// <summary>
/// Configuration options for the DINOv2 self-supervised vision encoder.
/// </summary>
/// <remarks>
/// <para>DINOv2 (Oquab et al., 2024) trains ViT with self-supervised objectives (iBOT + DINO head)
/// on 142M curated images (LVD-142M). It produces universal visual features without labels,
/// achieving linear-probe results competitive with fine-tuned CLIP on many benchmarks.</para>
/// <para>The defaults are ViT-B/14. The other published models differ in:</para>
/// <list type="bullet">
/// <item><description>ViT-S/14: <c>EmbeddingDim</c> 384, <c>NumHeads</c> 6.</description></item>
/// <item><description>ViT-L/14: <c>EmbeddingDim</c> 1024, <c>NumLayers</c> 24, <c>NumHeads</c> 16.</description></item>
/// <item><description>ViT-g/14: <c>EmbeddingDim</c> 1536, <c>NumLayers</c> 40, <c>NumHeads</c> 24, <see cref="UseSwiGLU"/>, and
/// <see cref="DropPathRate"/> 0.4 for training from scratch.</description></item>
/// <item><description>Each with registers: <see cref="UseRegisterTokens"/>.</description></item>
/// </list>
/// </remarks>
[PaperDefault(nameof(EmbeddingDim), 768, Source = "Table 17: ViT-B/14")]
[PaperDefault(nameof(NumHeads), 12, Source = "Table 17: ViT-B/14; the table swaps the heads and blocks columns for this row, the official code has 12 of each")]
[PaperDefault(nameof(PatchSize), 14, Source = "Table 17: ViT-B/14")]
public class DINOv2Options : VisionEncoderOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public DINOv2Options(DINOv2Options other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        ImageSize = other.ImageSize;
        EmbeddingDim = other.EmbeddingDim;
        PatchSize = other.PatchSize;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        FfnMultiplier = other.FfnMultiplier;
        DropoutRate = other.DropoutRate;
        ImageMean = other.ImageMean;
        ImageStd = other.ImageStd;
        ModelPath = other.ModelPath;
        OnnxOptions = other.OnnxOptions;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        NumRegisterTokens = other.NumRegisterTokens;
        UseRegisterTokens = other.UseRegisterTokens;
        UseSwiGLU = other.UseSwiGLU;
        LayerScaleInit = other.LayerScaleInit;
        DropPathRate = other.DropPathRate;
    }

    /// <summary>
    /// Gets or sets the number of register tokens when <see cref="UseRegisterTokens"/> is set.
    /// </summary>
    public int NumRegisterTokens { get; set; } = 4;

    /// <summary>
    /// Gets or sets whether the network has register tokens (the "with registers" checkpoints). Default: false, as in the paper.
    /// </summary>
    public bool UseRegisterTokens { get; set; }

    /// <summary>
    /// Gets or sets whether the feed-forward block is gated (SwiGLU), as in ViT-g/14.
    /// </summary>
    public bool UseSwiGLU { get; set; }

    /// <summary>
    /// Gets or sets the starting value of the learned scale on each residual branch.
    /// </summary>
    [PaperDefault(1e-5, Source = "Table 16, caption: an initial LayerScale value of 1e-5")]
    public double LayerScaleInit { get; set; } = 1e-5;

    /// <summary>
    /// Gets or sets how often training skips a residual branch for a sample, the same in every block.
    /// </summary>
    [PaperDefault(0.0, Source = "Table 16: drop rate 0 for ViT-B/14 (0.4 for the models trained from scratch)")]
    public double DropPathRate { get; set; }

    /// <summary>Initializes a new instance with default values.</summary>
    public DINOv2Options()
    {
        ImageSize = 518;
        EmbeddingDim = 768;
        PatchSize = 14;
        NumLayers = 12;
        NumHeads = 12;
        ImageMean = [0.485, 0.456, 0.406];
        ImageStd = [0.229, 0.224, 0.225];
    }
}
