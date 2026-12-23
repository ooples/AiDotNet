using AiDotNet.Attributes;
using AiDotNet.Models.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>What OWL-ViT and OWLv2 share: the sizes of CLIP's two encoders, the prompts, and training.</summary>
/// <remarks>
/// <para>Both read CLIP's tokenizer, which is not shipped: set <see cref="Tokenizer"/>.</para>
/// <para><b>For Beginners:</b> Use <see cref="OWLViTOptions"/> or <see cref="OWLv2Options"/>, whose defaults are the published
/// models. You only need to supply the tokenizer.</para>
/// </remarks>
[DimensionDivisibility(nameof(ImageSize), nameof(PatchSize))]
[DimensionDivisibility(nameof(VisionDim), nameof(VisionHeads))]
[DimensionDivisibility(nameof(TextDim), nameof(TextHeads))]
public abstract class OpenVocabularyDetectorOptions : ModelOptions
{
    private protected const string OwlViT = "Minderer et al. 2022, appendix A1.3 and table A3";

    private protected OpenVocabularyDetectorOptions()
    {
    }

    private protected OpenVocabularyDetectorOptions(OpenVocabularyDetectorOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        Tokenizer = other.Tokenizer;
        ImageSize = other.ImageSize;
        PatchSize = other.PatchSize;
        VisionDim = other.VisionDim;
        VisionLayers = other.VisionLayers;
        VisionHeads = other.VisionHeads;
        VisionIntermediateSize = other.VisionIntermediateSize;
        TextDim = other.TextDim;
        TextLayers = other.TextLayers;
        TextHeads = other.TextHeads;
        TextIntermediateSize = other.TextIntermediateSize;
        ProjectionDim = other.ProjectionDim;
        VocabSize = other.VocabSize;
        MaxQueryLength = other.MaxQueryLength;
        ImageMean = (double[])other.ImageMean.Clone();
        ImageStd = (double[])other.ImageStd.Clone();
        ConfidenceThreshold = other.ConfidenceThreshold;
        MaxDetections = other.MaxDetections;
        PromptTemplates = (string[])other.PromptTemplates.Clone();
        TrainingPromptTemplates = (string[])other.TrainingPromptTemplates.Clone();
        MinNegativeQueries = other.MinNegativeQueries;
        InstanceMergeIoU = other.InstanceMergeIoU;
        FocalAlpha = other.FocalAlpha;
        FocalGamma = other.FocalGamma;
        LearningRate = other.LearningRate;
        TextLearningRate = other.TextLearningRate;
        WarmupSteps = other.WarmupSteps;
        VisionLayerDropRate = other.VisionLayerDropRate;
        TextLayerDropRate = other.TextLayerDropRate;
    }

    /// <summary>
    /// Gets or sets CLIP's tokenizer, such as <c>ClipTokenizerFactory.FromPretrained("vocab.json", "merges.txt")</c>. Default:
    /// null; then the model encodes images and finds what an example box shows, but words need it.
    /// </summary>
    public ITokenizer? Tokenizer { get; set; }

    /// <summary>Gets or sets the side of the square image the network reads; other images are padded and resized.</summary>
    public int ImageSize { get; set; }

    /// <summary>Gets or sets the side of an image patch. Each patch predicts one box.</summary>
    public int PatchSize { get; set; }

    /// <summary>Gets or sets the image encoder's width.</summary>
    public int VisionDim { get; set; }

    /// <summary>Gets or sets the image encoder's layers.</summary>
    public int VisionLayers { get; set; }

    /// <summary>Gets or sets the image encoder's attention heads.</summary>
    public int VisionHeads { get; set; }

    /// <summary>Gets or sets the image encoder's feed-forward width.</summary>
    public int VisionIntermediateSize { get; set; }

    /// <summary>Gets or sets the text encoder's width.</summary>
    public int TextDim { get; set; }

    /// <summary>Gets or sets the text encoder's layers (12).</summary>
    public int TextLayers { get; set; } = 12;

    /// <summary>Gets or sets the text encoder's attention heads.</summary>
    public int TextHeads { get; set; }

    /// <summary>Gets or sets the text encoder's feed-forward width.</summary>
    public int TextIntermediateSize { get; set; }

    /// <summary>Gets or sets the width in which words and image patches are compared.</summary>
    public int ProjectionDim { get; set; }

    /// <summary>Gets or sets the tokens the text encoder embeds (49408, CLIP's vocabulary).</summary>
    public int VocabSize { get; set; } = 49408;

    /// <summary>Gets or sets the longest query in tokens, with its start and end (16); a longer one is cut.</summary>
    public int MaxQueryLength { get; set; } = 16;

    /// <summary>Gets or sets the per-channel mean the image is normalized with (CLIP's).</summary>
    public double[] ImageMean { get; set; } = [0.48145466, 0.4578275, 0.40821073];

    /// <summary>Gets or sets the per-channel deviation the image is normalized with (CLIP's).</summary>
    public double[] ImageStd { get; set; } = [0.26862954, 0.26130258, 0.27577711];

    /// <summary>Gets or sets the score a box needs to be reported (0.2, the official example's).</summary>
    public double ConfidenceThreshold { get; set; } = 0.2;

    /// <summary>Gets or sets the most boxes reported for an image, the highest scoring ones (100).</summary>
    public int MaxDetections { get; set; } = 100;

    /// <summary>
    /// Gets or sets the sentences each query is written into, with <c>{}</c> for the query; the scores are averaged over them.
    /// The default is CLIP's seven best. An empty array scores the query's own words.
    /// </summary>
    public string[] PromptTemplates { get; set; } =
    [
        "itap of a {}.", "a bad photo of the {}.", "a origami {}.", "a photo of the large {}.", "a {} in a video game.",
        "art of the {}.", "a photo of the small {}.",
    ];

    /// <summary>Gets or sets the sentences of which a training step picks one at random for each query; empty for the
    /// query's own words.</summary>
    public string[] TrainingPromptTemplates { get; set; } = [];

    /// <summary>Gets or sets the least phrases per training step that the image does not show (50). Missing ones are
    /// drawn from the phrases of earlier samples.</summary>
    [PaperDefault(50, Source = "Minderer et al. 2022, section 4.6: pseudo-negatives are sampled until there are at least 50 negative labels")]
    public int MinNegativeQueries { get; set; } = 50;

    /// <summary>Gets or sets the overlap (intersection over union) from which two training boxes count as one object with
    /// both names (0.9); 1 or more never merges.</summary>
    [PaperDefault(0.9, Source = "Minderer et al. 2022, appendix A1.6: instances that overlap with IoU of at least 0.9 are merged")]
    public double InstanceMergeIoU { get; set; } = 0.9;

    /// <summary>Gets or sets the focal loss's weight of positive labels (0.3).</summary>
    public double FocalAlpha { get; set; } = 0.3;

    /// <summary>Gets or sets the focal loss's focusing exponent (2).</summary>
    public double FocalGamma { get; set; } = 2.0;

    /// <summary>Gets or sets the learning rate of the image encoder and the heads.</summary>
    public double LearningRate { get; set; }

    /// <summary>Gets or sets the learning rate of the text encoder (2e-6).</summary>
    [PaperDefault(2e-6, Source = OwlViT + ": the text encoder trains at 2e-6")]
    public double TextLearningRate { get; set; } = 2e-6;

    /// <summary>Gets or sets the steps over which the learning rate rises to its full value (1000).</summary>
    public int WarmupSteps { get; set; } = 1000;

    /// <summary>Gets or sets how often training skips the image encoder's last layer (0.2); earlier layers are skipped
    /// proportionally less.</summary>
    [PaperDefault(0.2, Source = OwlViT + ": droplayer rate .2/.1 for image and text encoder")]
    public double VisionLayerDropRate { get; set; } = 0.2;

    /// <summary>Gets or sets the same for the text encoder (0.1).</summary>
    [PaperDefault(0.1, Source = OwlViT + ": droplayer rate .2/.1 for image and text encoder")]
    public double TextLayerDropRate { get; set; } = 0.1;

    private protected virtual OwlConfiguration Configure(OwlConfiguration shared) => shared;

    /// <summary>The network these options describe.</summary>
    internal OwlConfiguration NetworkConfiguration => Configure(new OwlConfiguration
    {
        Vision = new NeuralNetworks.ClipVisionConfiguration
        {
            ImageSize = ImageSize, PatchSize = PatchSize, Hidden = VisionDim, Layers = VisionLayers, Heads = VisionHeads,
            Intermediate = VisionIntermediateSize,
        },
        VocabSize = VocabSize, QueryLength = MaxQueryLength, TextHidden = TextDim, TextIntermediate = TextIntermediateSize,
        TextLayers = TextLayers, TextHeads = TextHeads, ProjectionDim = ProjectionDim, VisionLayerDrop = VisionLayerDropRate,
        TextLayerDrop = TextLayerDropRate, ImageMean = (double[])ImageMean.Clone(), ImageStd = (double[])ImageStd.Clone(),
    });
}
