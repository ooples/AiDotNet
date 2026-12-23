using AiDotNet.Attributes;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>The two models of the DINO-X paper.</summary>
public enum DINOXVariant
{
    /// <summary>DINO-X Edge: an EfficientViT-L2 backbone and Grounding DINO 1.5 Edge's enhancer.</summary>
    Edge,

    /// <summary>DINO-X Pro: "a pre-trained ViT", whose size and weights the paper does not name, so building it throws a
    /// <see cref="NotSupportedException"/>.</summary>
    Pro,
}

/// <summary>What a training step of DINO-X teaches (Ren et al. 2024, section 3, "Model Training").</summary>
public enum DINOXTrainingStage
{
    /// <summary>The first stage: detection by words and by visual prompts, and masks for samples that carry them. Everything
    /// trains but the keypoint heads and the custom prompts.</summary>
    Grounding,

    /// <summary>Second stage: the person keypoint head (17 points, COCO's order) on the frozen model.</summary>
    PersonKeypoints,

    /// <summary>Second stage: the hand keypoint head (21 points) on the frozen model.</summary>
    HandKeypoints,

    /// <summary>Second stage: the embeddings of <see cref="DINOXOptions.CustomPrompts"/> on the frozen model (prompt tuning).</summary>
    PromptTuning,
}

/// <summary>
/// Configuration options for DINO-X (Ren et al. 2024). The defaults are the Edge model's.
/// </summary>
/// <remarks>
/// <para>
/// The paper names the backbone (EfficientViT-L2), the 640-pixel input, CLIP as text encoder and the two keypoint counts. The
/// visual prompt encoder's sizes and the learning rates are T-Rex2's (Jiang et al. 2024), which it adopts; the detector's are
/// Grounding DINO's; the mask loss's are Mask2Former's; the keypoint head's are ED-Pose's (Yang et al. 2023).
/// </para>
/// <para><b>For Beginners:</b> These options configure the DINOX model. The defaults build the full-size Edge model; smaller
/// numbers build a smaller one. Set <see cref="Tokenizer"/> before describing objects in words.</para>
/// </remarks>
[DimensionDivisibility(nameof(TextHiddenSize), nameof(TextHeads))]
public class DINOXOptions : GroundingVLMOptions
{
    private const string TRex2 = "T-Rex2 (Jiang et al. 2024), section 4.2, whose visual prompt encoder DINO-X adopts";

    /// <summary>The name of the prompt that stands for any object (the paper's universal object prompt).</summary>
    public const string AnyObject = "<object>";

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public DINOXOptions(DINOXOptions other)
        : base(other)
    {
        ImageMean = (double[])other.ImageMean.Clone();
        ImageStd = (double[])other.ImageStd.Clone();
        Variant = other.Variant;
        TrainingStage = other.TrainingStage;
        Tokenizer = other.Tokenizer;
        NumQueryPositions = other.NumQueryPositions;
        BackboneDepths = (int[])other.BackboneDepths.Clone();
        BackboneHeadDim = other.BackboneHeadDim;
        TextHiddenSize = other.TextHiddenSize;
        TextLayers = other.TextLayers;
        TextHeads = other.TextHeads;
        TextIntermediateSize = other.TextIntermediateSize;
        TextProjectionSize = other.TextProjectionSize;
        MaxPhraseLength = other.MaxPhraseLength;
        FeedForwardDim = other.FeedForwardDim;
        NumSamplingPoints = other.NumSamplingPoints;
        FusionDropPathRate = other.FusionDropPathRate;
        VisualPromptLayers = other.VisualPromptLayers;
        VisualPromptFeedForwardDim = other.VisualPromptFeedForwardDim;
        NumKeypointLayers = other.NumKeypointLayers;
        CustomPrompts = (string[])other.CustomPrompts.Clone();
        AlternateVisualPrompts = other.AlternateVisualPrompts;
        PointPromptRate = other.PointPromptRate;
        PretrainedLearningRate = other.PretrainedLearningRate;
        AlignmentLossWeight = other.AlignmentLossWeight;
        MaskLossWeight = other.MaskLossWeight;
        DiceLossWeight = other.DiceLossWeight;
        MaskLossPoints = other.MaskLossPoints;
        KeypointLossWeight = other.KeypointLossWeight;
        KeypointSimilarityLossWeight = other.KeypointSimilarityLossWeight;
        VisibilityLossWeight = other.VisibilityLossWeight;
    }

    /// <summary>Initializes a new instance with default values.</summary>
    public DINOXOptions()
    {
        VisionDim = 32;
        DecoderDim = 256;
        NumVisionLayers = 6;
        NumDecoderLayers = 6;
        NumHeads = 8;
        VocabSize = 49408;
        MaxSequenceLength = 256;
        DropoutRate = 0.0;
        ImageSize = 640;
        ImageMean = [0.485, 0.456, 0.406];
        ImageStd = [0.229, 0.224, 0.225];
        MaxDetections = 900;
        ConfidenceThreshold = 0.35;
        LearningRate = 1e-4;
        WeightDecay = 1e-4;
    }

    /// <summary>Gets or sets which model of the paper to build.</summary>
    public DINOXVariant Variant { get; set; } = DINOXVariant.Edge;

    /// <summary>Gets or sets what training teaches.</summary>
    public DINOXTrainingStage TrainingStage { get; set; } = DINOXTrainingStage.Grounding;

    /// <summary>
    /// Gets or sets the tokenizer of the text encoder, for example CLIP's:
    /// <c>ClipTokenizerFactory.FromPretrained(vocabPath, mergesPath)</c>. Only words need it; visual and custom prompts do not.
    /// </summary>
    public ITokenizer? Tokenizer { get; set; }

    /// <summary>Gets or sets the number of object queries the decoder refines (900, as in Grounding DINO).</summary>
    public int NumQueryPositions { get; set; } = 900;

    /// <summary>Gets or sets the residual blocks of the EfficientViT stem and the blocks of each stage after its downsampling one (L2: 1, 2, 2, 8, 8).</summary>
    public int[] BackboneDepths { get; set; } = [1, 2, 2, 8, 8];

    /// <summary>Gets or sets the channels per head of the backbone's linear attention (32).</summary>
    public int BackboneHeadDim { get; set; } = 32;

    /// <summary>Gets or sets the text encoder's width (512, CLIP-B's).</summary>
    [PaperDefault(512, Source = TRex2 + ": CLIP-B is the text encoder")]
    public int TextHiddenSize { get; set; } = 512;

    /// <summary>Gets or sets the text encoder's layers (12).</summary>
    public int TextLayers { get; set; } = 12;

    /// <summary>Gets or sets the text encoder's attention heads (8).</summary>
    public int TextHeads { get; set; } = 8;

    /// <summary>Gets or sets the text encoder's feed-forward width (2048).</summary>
    public int TextIntermediateSize { get; set; } = 2048;

    /// <summary>Gets or sets the width of CLIP's text embedding (512).</summary>
    public int TextProjectionSize { get; set; } = 512;

    /// <summary>Gets or sets the longest phrase in tokens, with its start and end (77, CLIP's); a longer one is cut.</summary>
    public int MaxPhraseLength { get; set; } = 77;

    /// <summary>Gets or sets the feed-forward width of the enhancer, decoder and keypoint layers (2048, Grounding DINO's).</summary>
    public int FeedForwardDim { get; set; } = 2048;

    /// <summary>Gets or sets the deformable-attention sampling points per head and level (4, Grounding DINO's).</summary>
    public int NumSamplingPoints { get; set; } = 4;

    /// <summary>Gets or sets the stochastic depth rate of the vision-prompt fusion layers (0.1, Grounding DINO's).</summary>
    public double FusionDropPathRate { get; set; } = 0.1;

    /// <summary>Gets or sets the visual prompt encoder's deformable cross-attention layers (3).</summary>
    [PaperDefault(3, Source = TRex2 + ": three layers of deformable cross-attention")]
    public int VisualPromptLayers { get; set; } = 3;

    /// <summary>Gets or sets the visual prompt encoder's feed-forward width (1024).</summary>
    [PaperDefault(1024, Source = TRex2 + ": the hidden dimension of the feed-forward layer is 1024")]
    public int VisualPromptFeedForwardDim { get; set; } = 1024;

    /// <summary>Gets or sets the decoder layers of each keypoint head (4, ED-Pose's; DINO-X says "multiple").</summary>
    public int NumKeypointLayers { get; set; } = 4;

    /// <summary>
    /// Gets or sets the names of the learned prompts. Each has an embedding of its own that
    /// <see cref="DINOXTrainingStage.PromptTuning"/> trains, and stands for it wherever a phrase is asked for. The default is
    /// the prompt for any object.
    /// </summary>
    public string[] CustomPrompts { get; set; } = [AnyObject];

    /// <summary>Gets or sets whether every second training step asks with boxes or points of the sample's own objects instead
    /// of words, as T-Rex2 trains.</summary>
    public bool AlternateVisualPrompts { get; set; } = true;

    /// <summary>Gets or sets how often a visual-prompt step asks with the boxes' centers instead of the boxes (0.5).</summary>
    [PaperDefault(0.5, Source = "T-Rex2 (Jiang et al. 2024), section 3.3: boxes become their center point with a 50% chance")]
    public double PointPromptRate { get; set; } = 0.5;

    /// <summary>Gets or sets the learning rate of the image backbone and the text encoder (1e-5); the rest trains at
    /// <see cref="GenerativeVLMOptions.LearningRate"/>.</summary>
    [PaperDefault(1e-5, Source = TRex2 + ": learning rate 1e-5 for the backbone and text encoder and 1e-4 for all other modules")]
    public double PretrainedLearningRate { get; set; } = 1e-5;

    /// <summary>Gets or sets the weight of the loss that aligns visual prompts with words (1).</summary>
    [PaperDefault(1.0, Source = "T-Rex2 (Jiang et al. 2024), appendix A.1: the contrastive loss has weight 1.0")]
    public double AlignmentLossWeight { get; set; } = 1.0;

    /// <summary>Gets or sets the weight of the masks' cross-entropy (5, Mask2Former's).</summary>
    public double MaskLossWeight { get; set; } = 5.0;

    /// <summary>Gets or sets the weight of the masks' dice loss (5, Mask2Former's).</summary>
    public double DiceLossWeight { get; set; } = 5.0;

    /// <summary>Gets or sets the points per mask the mask losses read (12544, Mask2Former's).</summary>
    public int MaskLossPoints { get; set; } = 112 * 112;

    /// <summary>Gets or sets the weight of the keypoints' L1 loss (10, ED-Pose's official setting).</summary>
    public double KeypointLossWeight { get; set; } = 10.0;

    /// <summary>Gets or sets the weight of the object keypoint similarity loss (4, ED-Pose's official setting).</summary>
    public double KeypointSimilarityLossWeight { get; set; } = 4.0;

    /// <summary>Gets or sets the weight of the visibility loss (1; this library's choice, the paper gives none).</summary>
    public double VisibilityLossWeight { get; set; } = 1.0;

    /// <summary>The network these options describe.</summary>
    internal DinoXConfiguration NetworkConfiguration => Variant == DINOXVariant.Edge
        ? new DinoXConfiguration
        {
            Detector = new GroundingDinoConfiguration
            {
                EfficientVit = new EfficientVitConfiguration
                {
                    Widths = Enumerable.Range(0, BackboneDepths.Length).Select(i => VisionDim << i).ToArray(),
                    Depths = (int[])BackboneDepths.Clone(), HeadDim = BackboneHeadDim, OutStages = [1, 2, 3, 4],
                },
                StrideFour = true, EfficientEnhancer = true, Text = null, Dim = DecoderDim, EncoderLayers = NumVisionLayers,
                DecoderLayers = NumDecoderLayers, EncoderHeads = NumHeads, DecoderHeads = NumHeads, EncoderFfn = FeedForwardDim,
                DecoderFfn = FeedForwardDim, Levels = 3, DecoderPoints = NumSamplingPoints, Queries = NumQueryPositions,
                MaxTextLength = MaxSequenceLength, Dropout = DropoutRate, FusionDropPath = FusionDropPathRate,
            },
            VocabSize = VocabSize, TextLength = MaxPhraseLength, TextHidden = TextHiddenSize, TextIntermediate = TextIntermediateSize,
            TextLayers = TextLayers, TextHeads = TextHeads, ProjectionDim = TextProjectionSize, PromptLayers = VisualPromptLayers,
            PromptFfn = VisualPromptFeedForwardDim, KeypointLayers = NumKeypointLayers, CustomPrompts = CustomPrompts.Length,
        }
        : throw new NotSupportedException(
            "DINO-X Pro is not available: its paper names neither the size of its ViT backbone nor its weights. Use DINOXVariant.Edge.");
}
