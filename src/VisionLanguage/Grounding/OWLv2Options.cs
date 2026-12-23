using AiDotNet.Attributes;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>Configuration options for OWLv2 (Minderer et al. 2023): OWL-ViT with an objectness score, trained at scale on
/// annotations a detector made.</summary>
/// <remarks>
/// <para>The defaults are the paper's CLIP L/14 model. For B/16 set ImageSize 960, PatchSize 16, VisionDim 768, VisionLayers
/// 12, VisionHeads 12, VisionIntermediateSize 3072, TextDim 512, TextHeads 8, TextIntermediateSize 2048, ProjectionDim 512,
/// InstanceTopK 256 and LearningRate 5e-5.</para>
/// <para><b>For Beginners:</b> For the paper's model you only need to supply CLIP's tokenizer.</para>
/// </remarks>
public class OWLv2Options : OpenVocabularyDetectorOptions
{
    private const string TableA2 = "Minderer et al. 2023, appendix A.7 and table A2, CLIP L/14";
    private const string SelfTraining = "Minderer et al. 2023, section 4.4, the main results: ";

    /// <summary>Initializes a new instance with the paper's CLIP L/14 configuration.</summary>
    public OWLv2Options()
    {
        ImageSize = 1008;
        PatchSize = 14;
        VisionDim = 1024;
        VisionLayers = 24;
        VisionHeads = 16;
        VisionIntermediateSize = 4096;
        TextDim = 768;
        TextHeads = 12;
        TextIntermediateSize = 3072;
        ProjectionDim = 768;
        LearningRate = 2e-5;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public OWLv2Options(OWLv2Options other)
        : base(other)
    {
        TokenDropRate = other.TokenDropRate;
        InstanceTopK = other.InstanceTopK;
        LearningRateTimescale = other.LearningRateTimescale;
        PseudoLabelThreshold = other.PseudoLabelThreshold;
        PseudoLabelImageThreshold = other.PseudoLabelImageThreshold;
        MaxPseudoQueries = other.MaxPseudoQueries;
        MaxPseudoQueryWords = other.MaxPseudoQueryWords;
    }

    /// <summary>Gets or sets the share of image patches a training step leaves out, those with the least contrast (0.5).</summary>
    [PaperDefault(0.5, Source = TableA2 + ": token dropping rate during training 0.5")]
    public double TokenDropRate { get; set; } = 0.5;

    /// <summary>Gets or sets how many patches, by objectness, a training step predicts boxes for (512); 0 for all.</summary>
    [PaperDefault(512, Source = TableA2 + ": instance top k 512")]
    public int InstanceTopK { get; set; } = 512;

    /// <summary>Gets or sets the steps that set how fast the learning rate falls after the warmup, with the inverse square
    /// root of the step (10,000).</summary>
    [PaperDefault(10000, Source = TableA2 + ": inverse square-root schedule with timescale 10,000 steps")]
    public int LearningRateTimescale { get; set; } = 10000;

    /// <summary>Gets or sets the score from which <see cref="OWLv2{T}.PseudoLabel"/> keeps an annotator's box (0.1).</summary>
    [PaperDefault(0.1, Source = SelfTraining + "all annotations above 0.1 are included")]
    public double PseudoLabelThreshold { get; set; } = 0.1;

    /// <summary>Gets or sets the score one box of an image must reach for <see cref="OWLv2{T}.PseudoLabel"/> to use the
    /// image (0.3).</summary>
    [PaperDefault(0.3, Source = SelfTraining + "only images with at least one annotation above 0.3 are kept")]
    public double PseudoLabelImageThreshold { get; set; } = 0.3;

    /// <summary>Gets or sets the most queries <see cref="OWLv2{T}.PseudoLabel"/> takes from a caption (300).</summary>
    [PaperDefault(300, Source = "Minderer et al. 2023, appendix A.2: max_num_queries = 300")]
    public int MaxPseudoQueries { get; set; } = 300;

    /// <summary>Gets or sets the most words of such a query (10).</summary>
    [PaperDefault(10, Source = "Minderer et al. 2023, appendix A.2: max_ngram_len = 10")]
    public int MaxPseudoQueryWords { get; set; } = 10;

    private protected override OwlConfiguration Configure(OwlConfiguration shared)
        => shared with { Objectness = true, TokenDropRate = TokenDropRate, InstanceTopK = InstanceTopK };
}
