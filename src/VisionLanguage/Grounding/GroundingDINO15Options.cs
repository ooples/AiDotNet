using AiDotNet.NeuralNetworks;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>The two models of the Grounding DINO 1.5 paper.</summary>
public enum GroundingDINO15Variant
{
    /// <summary>
    /// Grounding DINO 1.5 Edge: an EfficientViT-L1 backbone and an enhancer that fuses the text with the coarsest image
    /// level only.
    /// </summary>
    Edge,

    /// <summary>
    /// Grounding DINO 1.5 Pro: Grounding DINO with a pre-trained EVA-02 ViT-L backbone. This library has no EVA-02 backbone,
    /// so building it throws a <see cref="NotSupportedException"/>.
    /// </summary>
    Pro,
}

/// <summary>
/// Configuration options for Grounding DINO 1.5 (Ren et al. 2024). The defaults are the Edge model's.
/// </summary>
/// <remarks>
/// <para>
/// The paper names the backbone (EfficientViT-L1), the 640-pixel input and the parts of the efficient enhancer. It gives no
/// layer counts, widths or query count; those defaults are Grounding DINO's, on which the paper builds.
/// </para>
/// <para><b>For Beginners:</b> These options configure the GroundingDINO15 model. The defaults build the full-size Edge
/// model; smaller numbers build a smaller one.</para>
/// </remarks>
public class GroundingDINO15Options : GroundingDetectorOptions, IGroundingDetectorOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public GroundingDINO15Options(GroundingDINO15Options other)
        : base(other)
    {
        Variant = other.Variant;
        TextThreshold = other.TextThreshold;
        BackboneDepths = (int[])other.BackboneDepths.Clone();
        BackboneHeadDim = other.BackboneHeadDim;
    }

    /// <summary>Initializes a new instance with default values.</summary>
    public GroundingDINO15Options()
    {
        VisionDim = 32;
        VocabSize = 30522;
        ImageSize = 640;
        TextHiddenSize = 768;
        TextLayers = 12;
        TextHeads = 12;
        TextIntermediateSize = 3072;
    }

    /// <summary>Gets or sets which model of the paper to build.</summary>
    public GroundingDINO15Variant Variant { get; set; } = GroundingDINO15Variant.Edge;

    /// <summary>Gets or sets the token probability above which a token joins a detection's phrase (0.25, Grounding DINO's).</summary>
    public double TextThreshold { get; set; } = 0.25;

    /// <summary>Gets or sets the residual blocks of the EfficientViT stem and the blocks of each stage after its downsampling one (L1: 1, 1, 1, 6, 6).</summary>
    public int[] BackboneDepths { get; set; } = [1, 1, 1, 6, 6];

    /// <summary>Gets or sets the channels per head of the backbone's linear attention (32).</summary>
    public int BackboneHeadDim { get; set; } = 32;

    /// <summary>The network these options describe.</summary>
    GroundingDinoConfiguration IGroundingDetectorOptions.NetworkConfiguration => Variant == GroundingDINO15Variant.Edge
        ? new GroundingDinoConfiguration
        {
            EfficientVit = new EfficientVitConfiguration
            {
                Widths = Enumerable.Range(0, BackboneDepths.Length).Select(i => VisionDim << i).ToArray(),
                Depths = (int[])BackboneDepths.Clone(), HeadDim = BackboneHeadDim,
            },
            EfficientEnhancer = true,
            Text = new BertConfiguration
            {
                VocabSize = VocabSize, Hidden = TextHiddenSize, Layers = TextLayers, Heads = TextHeads, Intermediate = TextIntermediateSize,
            },
            Dim = DecoderDim, EncoderLayers = NumVisionLayers, DecoderLayers = NumDecoderLayers, EncoderHeads = NumHeads,
            DecoderHeads = NumHeads, EncoderFfn = FeedForwardDim, DecoderFfn = FeedForwardDim, Levels = 3,
            DecoderPoints = NumSamplingPoints, Queries = NumQueryPositions, MaxTextLength = MaxSequenceLength,
            Dropout = DropoutRate, FusionDropPath = FusionDropPathRate,
        }
        : throw new NotSupportedException(
            "Grounding DINO 1.5 Pro is not available: this library has no EVA-02 ViT-L image backbone. Use GroundingDINO15Variant.Edge or GroundingDINO<T>.");
}
