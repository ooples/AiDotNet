using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for wav2vec 2.0's self-supervised pre-training (Baevski et al. 2020, Sec. 3.2 and 4.2).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Parts of each recording are hidden, and the model learns to tell which sound was there out
/// of a set of wrong ones. The defaults are the paper's values for the BASE model.</para>
/// </remarks>
public class Wav2Vec2PretrainingOptions
{
    /// <summary>Gets or sets the number of codebooks, G (2).</summary>
    [PaperDefault(2, Source = "Baevski et al. 2020, Sec. 4.2: G = 2.")]
    public int NumQuantizationGroups { get; set; } = 2;

    /// <summary>Gets or sets the entries in each codebook, V (320).</summary>
    [PaperDefault(320, Source = "Baevski et al. 2020, Sec. 4.2: V = 320.")]
    public int QuantizationCodebookSize { get; set; } = 320;

    /// <summary>Gets or sets the width of a quantized vector over all codebooks (256).</summary>
    [PaperDefault(256, Source = "Baevski et al. 2020, Sec. 4.2: BASE codebook entries are d/G = 128 wide.")]
    public int CodevectorDim { get; set; } = 256;

    /// <summary>Gets or sets the width both sides are projected to before they are compared (256).</summary>
    [PaperDefault(256, Source = "Baevski et al. 2020, Sec. 4.2: the BASE model.")]
    public int ProjectedCodevectorDim { get; set; } = 256;

    /// <summary>Gets or sets the distractors each masked step is compared with, K (100).</summary>
    [PaperDefault(100, Source = "Baevski et al. 2020, Sec. 4.2: K = 100.")]
    public int NumNegatives { get; set; } = 100;

    /// <summary>Gets or sets the temperature of the contrastive loss (0.1).</summary>
    [PaperDefault(0.1, Source = "Baevski et al. 2020, Sec. 4.2: the temperature is 0.1.")]
    public double ContrastiveTemperature { get; set; } = 0.1;

    /// <summary>Gets or sets the weight of the codebook diversity loss (0.1).</summary>
    [PaperDefault(0.1, Source = "Baevski et al. 2020, Sec. 4.2: the diversity weight is 0.1.")]
    public double DiversityWeight { get; set; } = 0.1;

    /// <summary>Gets or sets the weight of the penalty on the feature encoder's output (fairseq's value) (10).</summary>
    public double FeaturePenaltyWeight { get; set; } = 10.0;

    /// <summary>Gets or sets the factor on the feature encoder's gradients (0.1).</summary>
    [PaperDefault(0.1, Source = "Baevski et al. 2020, Sec. 4.2: gradients for the feature encoder are scaled down by a factor of 10.")]
    public double FeatureGradientScale { get; set; } = 0.1;

    /// <summary>Gets or sets the chance that a frame starts a masked span (0.065).</summary>
    [PaperDefault(0.065, Source = "Baevski et al. 2020, Sec. 4.2: p = 0.065.")]
    public double MaskProbability { get; set; } = 0.065;

    /// <summary>Gets or sets the frames in a masked span (10).</summary>
    [PaperDefault(10, Source = "Baevski et al. 2020, Sec. 4.2: M = 10.")]
    public int MaskLength { get; set; } = 10;

    /// <summary>Gets or sets the peak learning rate (5e-4).</summary>
    [PaperDefault(5e-4, Source = "Baevski et al. 2020, Sec. 4.2: the BASE model (3e-4 for LARGE).")]
    public double LearningRate { get; set; } = 5e-4;

    /// <summary>Gets or sets the dropout rate (0.1).</summary>
    [PaperDefault(0.1, Source = "Baevski et al. 2020, Sec. 4.2: dropout 0.1 in the Transformer and at the output of the feature encoder.")]
    public double Dropout { get; set; } = 0.1;

    /// <summary>Gets or sets the chance that an encoder layer is skipped in a step (0.05).</summary>
    [PaperDefault(0.05, Source = "Baevski et al. 2020, Sec. 4.2: BASE layers are dropped at a rate of 0.05.")]
    public double LayerDrop { get; set; } = 0.05;

    internal void Validate()
    {
        foreach (var (name, value) in new[] { (nameof(NumQuantizationGroups), NumQuantizationGroups), (nameof(QuantizationCodebookSize), QuantizationCodebookSize),
            (nameof(CodevectorDim), CodevectorDim), (nameof(ProjectedCodevectorDim), ProjectedCodevectorDim), (nameof(NumNegatives), NumNegatives), (nameof(MaskLength), MaskLength) })
            if (value < 1) throw new ArgumentException($"{name} must be at least 1.");
        if (CodevectorDim % NumQuantizationGroups != 0) throw new ArgumentException("CodevectorDim must be divisible by NumQuantizationGroups.");
        if (!(ContrastiveTemperature > 0)) throw new ArgumentException("ContrastiveTemperature must be positive.");
        foreach (var (name, rate) in new[] { (nameof(Dropout), Dropout), (nameof(LayerDrop), LayerDrop) })
            if (!(rate >= 0 && rate < 1)) throw new ArgumentException($"{name} must be in [0, 1).");
        if (!(MaskProbability >= 0 && MaskProbability <= 1)) throw new ArgumentException("MaskProbability must be in [0, 1].");
    }

    internal AiDotNet.Audio.Foundations.Wav2Vec2PretrainingConfiguration ToConfiguration() => new()
    {
        Groups = NumQuantizationGroups,
        EntriesPerGroup = QuantizationCodebookSize,
        CodevectorDim = CodevectorDim,
        ProjectedDim = ProjectedCodevectorDim,
        Negatives = NumNegatives,
        LogitTemperature = ContrastiveTemperature,
        DiversityWeight = DiversityWeight,
        FeaturePenaltyWeight = FeaturePenaltyWeight,
        MaskProbability = MaskProbability,
        FeatureGradientScale = FeatureGradientScale,
    };
}
