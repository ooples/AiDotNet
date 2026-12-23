using AiDotNet.NeuralNetworks;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// Configuration options for Grounding DINO (Liu et al. 2023): open-set detection combining DINO with grounded
/// pre-training.
/// </summary>
/// <remarks>
/// <para>The defaults are Grounding DINO-T as released (the official GroundingDINO_SwinT_OGC configuration): a Swin-T image
/// backbone, a BERT-base-uncased text backbone, a 256-wide feature enhancer and decoder of six layers each with eight
/// heads, four feature levels, four sampling points, 900 queries and a 256-token text head. The shared detector
/// options map as follows: <see cref="GroundingDetectorOptions.VisionDim"/> is the Swin embedding width,
/// <see cref="GroundingDetectorOptions.DecoderDim"/> the model width, <see cref="GroundingDetectorOptions.NumVisionLayers"/> the
/// feature-enhancer layers, <see cref="GroundingDetectorOptions.NumHeads"/> the encoder and decoder heads,
/// <see cref="GroundingDetectorOptions.MaxSequenceLength"/> the scored text tokens, <see cref="GroundingDetectorOptions.VocabSize"/>
/// the BERT vocabulary and <see cref="GroundingDetectorOptions.ConfidenceThreshold"/> the box threshold.</para>
/// <para><b>For Beginners:</b> These options configure the GroundingDINO model. Default values follow the released
/// model.</para>
/// </remarks>
[AiDotNet.Attributes.NotScaled(nameof(VocabSize), "the text encoder embeds BERT-base-uncased token ids (30522)")]
public class GroundingDINOOptions : GroundingDetectorOptions, IGroundingDetectorOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public GroundingDINOOptions(GroundingDINOOptions other)
        : base(other)
    {
        TextThreshold = other.TextThreshold;
        SwinDepths = (int[])other.SwinDepths.Clone();
        SwinHeads = (int[])other.SwinHeads.Clone();
        SwinWindowSize = other.SwinWindowSize;
        SwinDropPathRate = other.SwinDropPathRate;
        NumFeatureLevels = other.NumFeatureLevels;
    }

    /// <summary>Initializes a new instance with default values.</summary>
    public GroundingDINOOptions()
    {
        VisionDim = 96;
        VocabSize = 30522;
        ImageSize = 800;
        TextHiddenSize = 768;
        TextLayers = 12;
        TextHeads = 12;
        TextIntermediateSize = 3072;
    }

    /// <summary>Gets or sets the token probability above which a token joins a detection's phrase (0.25, the official
    /// demo's text threshold).</summary>
    public double TextThreshold { get; set; } = 0.25;

    /// <summary>Gets or sets the Swin blocks per stage (Swin-T: 2, 2, 6, 2).</summary>
    public int[] SwinDepths { get; set; } = [2, 2, 6, 2];

    /// <summary>Gets or sets the Swin attention heads per stage (Swin-T: 3, 6, 12, 24).</summary>
    public int[] SwinHeads { get; set; } = [3, 6, 12, 24];

    /// <summary>Gets or sets the Swin attention window (7).</summary>
    public int SwinWindowSize { get; set; } = 7;

    /// <summary>Gets or sets the Swin stochastic depth rate (0.2, the official backbone's).</summary>
    public double SwinDropPathRate { get; set; } = 0.2;

    /// <summary>Gets or sets the feature levels: the backbone's three plus one stride-2 convolution of the last (4).</summary>
    public int NumFeatureLevels { get; set; } = 4;

    /// <summary>The network these options describe.</summary>
    GroundingDinoConfiguration IGroundingDetectorOptions.NetworkConfiguration => new()
    {
        Backbone = new SwinConfiguration
        {
            EmbedDim = VisionDim, Depths = (int[])SwinDepths.Clone(), Heads = (int[])SwinHeads.Clone(),
            WindowSize = SwinWindowSize, DropPathRate = SwinDropPathRate,
        },
        Text = new BertConfiguration
        {
            VocabSize = VocabSize, Hidden = TextHiddenSize, Layers = TextLayers, Heads = TextHeads,
            Intermediate = TextIntermediateSize,
        },
        Dim = DecoderDim, EncoderLayers = NumVisionLayers, DecoderLayers = NumDecoderLayers, EncoderHeads = NumHeads,
        DecoderHeads = NumHeads, EncoderFfn = FeedForwardDim, DecoderFfn = FeedForwardDim, Levels = NumFeatureLevels,
        EncoderPoints = NumSamplingPoints, DecoderPoints = NumSamplingPoints, Queries = NumQueryPositions,
        MaxTextLength = MaxSequenceLength, Dropout = DropoutRate, FusionDropPath = FusionDropPathRate,
    };
}
