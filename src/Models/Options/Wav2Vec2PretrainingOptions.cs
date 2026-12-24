using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for wav2vec 2.0's self-supervised pre-training (Baevski et al. 2020, Sec. 3.2 and 4.2).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Parts of each recording are hidden, and the model learns to tell which sound was there out
/// of a set of wrong ones. The defaults are the paper's values for the BASE model.</para>
/// <para><b>Reference:</b> Baevski et al. (2020), <i>wav2vec 2.0: A Framework for Self-Supervised Learning
/// of Speech Representations</i>, Sections 3.2 and 4.2.</para>
/// </remarks>
public class Wav2Vec2PretrainingOptions : ModelOptions
{
    /// <summary>Initializes the BASE model's pretraining settings.</summary>
    public Wav2Vec2PretrainingOptions() { }

    /// <summary>Copies the pretraining settings, including the inherited random seed.</summary>
    public Wav2Vec2PretrainingOptions(Wav2Vec2PretrainingOptions other) : base(other)
    {
        NumQuantizationGroups = other.NumQuantizationGroups;
        QuantizationCodebookSize = other.QuantizationCodebookSize;
        CodevectorDim = other.CodevectorDim;
        ProjectedCodevectorDim = other.ProjectedCodevectorDim;
        NumNegatives = other.NumNegatives;
        ContrastiveTemperature = other.ContrastiveTemperature;
        DiversityWeight = other.DiversityWeight;
        FeaturePenaltyWeight = other.FeaturePenaltyWeight;
        FeatureGradientScale = other.FeatureGradientScale;
        MaskProbability = other.MaskProbability;
        MaskLength = other.MaskLength;
        LearningRate = other.LearningRate;
        Dropout = other.Dropout;
        LayerDrop = other.LayerDrop;
    }

    /// <summary>Gets or sets the number of codebooks, G (2).</summary>
    /// <value>Defaults to 2.</value>
    /// <remarks><para><b>For Beginners:</b> The encoder combines one entry from each codebook to represent a sound.</para></remarks>
    [PaperDefault(2, Source = "Baevski et al. 2020, Sec. 4.2: G = 2.")]
    public int NumQuantizationGroups { get; set; } = 2;

    /// <summary>Gets or sets the entries in each codebook, V (320).</summary>
    /// <value>Defaults to 320.</value>
    /// <remarks><para><b>For Beginners:</b> More entries let each codebook describe a wider variety of sounds.</para></remarks>
    [PaperDefault(320, Source = "Baevski et al. 2020, Sec. 4.2: V = 320.")]
    public int QuantizationCodebookSize { get; set; } = 320;

    /// <summary>Gets or sets the width of a quantized vector over all codebooks (256).</summary>
    /// <value>Defaults to 256.</value>
    /// <remarks><para><b>For Beginners:</b> The codebooks split this width evenly, so it must be divisible by the number of codebooks.</para></remarks>
    [PaperDefault(256, Source = "Baevski et al. 2020, Sec. 4.2: BASE codebook entries are d/G = 128 wide.")]
    public int CodevectorDim { get; set; } = 256;

    /// <summary>Gets or sets the width both sides are projected to before they are compared (256).</summary>
    /// <value>Defaults to 256.</value>
    /// <remarks><para><b>For Beginners:</b> Both the predicted and target sounds need the same number of features for comparison.</para></remarks>
    [PaperDefault(256, Source = "Baevski et al. 2020, Sec. 4.2: the BASE model.")]
    public int ProjectedCodevectorDim { get; set; } = 256;

    /// <summary>Gets or sets the distractors each masked step is compared with, K (100).</summary>
    /// <value>Defaults to 100.</value>
    /// <remarks><para><b>For Beginners:</b> More distractors give the model more wrong answers to rule out for each hidden sound.</para></remarks>
    [PaperDefault(100, Source = "Baevski et al. 2020, Sec. 4.2: K = 100.")]
    public int NumNegatives { get; set; } = 100;

    /// <summary>Gets or sets the temperature of the contrastive loss (0.1).</summary>
    /// <value>Defaults to 0.1.</value>
    /// <remarks><para><b>For Beginners:</b> Smaller values make the most similar sounds stand out more in the comparison.</para></remarks>
    [PaperDefault(0.1, Source = "Baevski et al. 2020, Sec. 4.2: the temperature is 0.1.")]
    public double ContrastiveTemperature { get; set; } = 0.1;

    /// <summary>Gets or sets the weight of the codebook diversity loss (0.1).</summary>
    /// <value>Defaults to 0.1.</value>
    /// <remarks><para><b>For Beginners:</b> A higher weight encourages the model to use more entries in each codebook.</para></remarks>
    [PaperDefault(0.1, Source = "Baevski et al. 2020, Sec. 4.2: the diversity weight is 0.1.")]
    public double DiversityWeight { get; set; } = 0.1;

    /// <summary>Gets or sets the weight of the penalty on the feature encoder's output (fairseq's value) (10).</summary>
    /// <value>Defaults to 10.0.</value>
    /// <remarks><para><b>For Beginners:</b> This penalty discourages very large features. Set it to zero to disable it.</para></remarks>
    public double FeaturePenaltyWeight { get; set; } = 10.0;

    /// <summary>Gets or sets the factor on the feature encoder's gradients (0.1).</summary>
    /// <value>Defaults to 0.1.</value>
    /// <remarks><para><b>For Beginners:</b> A value of 0.1 sends one tenth of the gradient back to the feature encoder.</para></remarks>
    [PaperDefault(0.1, Source = "Baevski et al. 2020, Sec. 4.2: gradients for the feature encoder are scaled down by a factor of 10.")]
    public double FeatureGradientScale { get; set; } = 0.1;

    /// <summary>Gets or sets the chance that a frame starts a masked span (0.065).</summary>
    /// <value>Defaults to 0.065.</value>
    /// <remarks><para><b>For Beginners:</b> A higher probability hides more sounds for the model to predict.</para></remarks>
    [PaperDefault(0.065, Source = "Baevski et al. 2020, Sec. 4.2: p = 0.065.")]
    public double MaskProbability { get; set; } = 0.065;

    /// <summary>Gets or sets the frames in a masked span (10).</summary>
    /// <value>Defaults to 10.</value>
    /// <remarks><para><b>For Beginners:</b> Longer spans force the model to infer a sound from more distant context.</para></remarks>
    [PaperDefault(10, Source = "Baevski et al. 2020, Sec. 4.2: M = 10.")]
    public int MaskLength { get; set; } = 10;

    /// <summary>Gets or sets the peak learning rate (5e-4).</summary>
    /// <value>Defaults to 5e-4.</value>
    /// <remarks><para><b>For Beginners:</b> This sets the largest step size the optimizer uses while learning from recordings.</para></remarks>
    [PaperDefault(5e-4, Source = "Baevski et al. 2020, Sec. 4.2: the BASE model (3e-4 for LARGE).")]
    public double LearningRate { get; set; } = 5e-4;

    /// <summary>Gets or sets the dropout rate (0.1).</summary>
    /// <value>Defaults to 0.1.</value>
    /// <remarks><para><b>For Beginners:</b> Training temporarily switches off a fraction of features so the model relies on more than one clue.</para></remarks>
    [PaperDefault(0.1, Source = "Baevski et al. 2020, Sec. 4.2: dropout 0.1 in the Transformer and at the output of the feature encoder.")]
    public double Dropout { get; set; } = 0.1;

    /// <summary>Gets or sets the chance that an encoder layer is skipped in a step (0.05).</summary>
    /// <value>Defaults to 0.05.</value>
    /// <remarks><para><b>For Beginners:</b> Skipping entire layers during training helps the other layers learn to work independently.</para></remarks>
    [PaperDefault(0.05, Source = "Baevski et al. 2020, Sec. 4.2: BASE layers are dropped at a rate of 0.05.")]
    public double LayerDrop { get; set; } = 0.05;

    internal void Validate()
    {
        foreach (var (name, value) in new[] { (nameof(NumQuantizationGroups), NumQuantizationGroups), (nameof(QuantizationCodebookSize), QuantizationCodebookSize),
            (nameof(CodevectorDim), CodevectorDim), (nameof(ProjectedCodevectorDim), ProjectedCodevectorDim), (nameof(NumNegatives), NumNegatives), (nameof(MaskLength), MaskLength) })
            if (value < 1) throw new ArgumentException($"{name} must be at least 1.");
        if (CodevectorDim % NumQuantizationGroups != 0) throw new ArgumentException("CodevectorDim must be divisible by NumQuantizationGroups.");
        foreach (var (name, value) in new[] { (nameof(ContrastiveTemperature), ContrastiveTemperature), (nameof(LearningRate), LearningRate) })
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentException($"{name} must be positive and finite.");
        foreach (var (name, value) in new[] { (nameof(DiversityWeight), DiversityWeight), (nameof(FeaturePenaltyWeight), FeaturePenaltyWeight),
            (nameof(FeatureGradientScale), FeatureGradientScale) })
            if (!(value >= 0) || double.IsInfinity(value)) throw new ArgumentException($"{name} must be nonnegative and finite.");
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
