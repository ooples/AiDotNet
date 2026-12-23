namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>What Grounding DINO, Grounding DINO 1.5 and DINO-X share: the network's sizes, detection and training.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> Use <see cref="GroundingDINOOptions"/>, <see cref="GroundingDINO15Options"/> or
/// <see cref="DINOXOptions"/>. Their defaults build the full-size model; smaller numbers build a smaller one.</para>
/// </remarks>
[AiDotNet.Attributes.DimensionDivisibility(nameof(TextHiddenSize), nameof(TextHeads))]
public abstract class GroundingDetectorOptions : AiDotNet.Models.Options.ModelOptions
{
    private protected GroundingDetectorOptions()
    {
        // Set here rather than in initializers, because the models change some of them.
        DecoderDim = 256;
        NumVisionLayers = 6;
        NumDecoderLayers = 6;
        NumHeads = 8;
        MaxSequenceLength = 256;
        ImageMean = [0.485, 0.456, 0.406];
        ImageStd = [0.229, 0.224, 0.225];
        LearningRate = 1e-4;
        WeightDecay = 1e-4;
        MaxDetections = 900;
        ConfidenceThreshold = 0.35;
        NumQueryPositions = 900;
        FeedForwardDim = 2048;
        NumSamplingPoints = 4;
        FusionDropPathRate = 0.1;
    }

    private protected GroundingDetectorOptions(GroundingDetectorOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        ImageSize = other.ImageSize;
        VisionDim = other.VisionDim;
        DecoderDim = other.DecoderDim;
        NumVisionLayers = other.NumVisionLayers;
        NumDecoderLayers = other.NumDecoderLayers;
        NumHeads = other.NumHeads;
        VocabSize = other.VocabSize;
        MaxSequenceLength = other.MaxSequenceLength;
        DropoutRate = other.DropoutRate;
        ImageMean = (double[])other.ImageMean.Clone();
        ImageStd = (double[])other.ImageStd.Clone();
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        MaxDetections = other.MaxDetections;
        ConfidenceThreshold = other.ConfidenceThreshold;
        NmsThreshold = other.NmsThreshold;
        NumQueryPositions = other.NumQueryPositions;
        TextHiddenSize = other.TextHiddenSize;
        TextLayers = other.TextLayers;
        TextHeads = other.TextHeads;
        TextIntermediateSize = other.TextIntermediateSize;
        FeedForwardDim = other.FeedForwardDim;
        NumSamplingPoints = other.NumSamplingPoints;
        FusionDropPathRate = other.FusionDropPathRate;
    }

    /// <summary>Gets or sets the side of the square image the model is built and warmed up for, in pixels.</summary>
    public int ImageSize { get; set; }

    /// <summary>Gets or sets the image backbone's first width.</summary>
    public int VisionDim { get; set; }

    /// <summary>Gets or sets the width of the feature enhancer and the decoder (256).</summary>
    public int DecoderDim { get; set; }

    /// <summary>Gets or sets the feature-enhancer layers (6).</summary>
    public int NumVisionLayers { get; set; }

    /// <summary>Gets or sets the decoder layers (6).</summary>
    public int NumDecoderLayers { get; set; }

    /// <summary>Gets or sets the attention heads of the enhancer and the decoder (8).</summary>
    public int NumHeads { get; set; }

    /// <summary>Gets or sets the text encoder's vocabulary size.</summary>
    public int VocabSize { get; set; }

    /// <summary>Gets or sets how many prompt tokens a query is scored against (256).</summary>
    public int MaxSequenceLength { get; set; }

    /// <summary>Gets or sets the dropout rate of the enhancer and the decoder (0).</summary>
    public double DropoutRate { get; set; }

    /// <summary>Gets or sets the mean of each color channel that the backbone's input is normalized with (ImageNet's).</summary>
    public double[] ImageMean { get; set; }

    /// <summary>Gets or sets the deviation of each color channel that the backbone's input is normalized with (ImageNet's).</summary>
    public double[] ImageStd { get; set; }

    /// <summary>Gets or sets the learning rate of the model's own optimizer (1e-4).</summary>
    public double LearningRate { get; set; }

    /// <summary>Gets or sets the weight decay of the model's own optimizer (1e-4).</summary>
    public double WeightDecay { get; set; }

    /// <summary>Gets or sets the most detections returned for an image (900).</summary>
    public int MaxDetections { get; set; }

    /// <summary>Gets or sets the probability a detection must exceed (0.35).</summary>
    public double ConfidenceThreshold { get; set; }

    /// <summary>
    /// Gets or sets the overlap (IoU) above which the weaker of two boxes is dropped, whatever they show. Default: null, no
    /// box is dropped; the models are trained to answer each object once.
    /// </summary>
    public double? NmsThreshold { get; set; }

    /// <summary>Gets or sets the number of object queries the decoder refines (900).</summary>
    public int NumQueryPositions { get; set; }

    /// <summary>Gets or sets the text encoder's width.</summary>
    public int TextHiddenSize { get; set; }

    /// <summary>Gets or sets the text encoder's layers.</summary>
    public int TextLayers { get; set; }

    /// <summary>Gets or sets the text encoder's attention heads.</summary>
    public int TextHeads { get; set; }

    /// <summary>Gets or sets the text encoder's feed-forward width.</summary>
    public int TextIntermediateSize { get; set; }

    /// <summary>Gets or sets the feed-forward width of the enhancer and decoder layers (2048).</summary>
    public int FeedForwardDim { get; set; }

    /// <summary>Gets or sets the deformable-attention sampling points per head and level (4).</summary>
    public int NumSamplingPoints { get; set; }

    /// <summary>Gets or sets the stochastic depth rate of the vision-text fusion layers (0.1).</summary>
    public double FusionDropPathRate { get; set; }
}
