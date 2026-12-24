namespace AiDotNet.Models.Options;

/// <summary>
/// Hyperparameters of DINO (Zhang et al., "DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End
/// Object Detection", ICLR 2023). The defaults are the paper's DINO-4scale configuration.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="ObjectDetectionOptions{T}.Size"/> selects the paper's backbone: Nano, Small and Medium use
/// ResNet-50 at four scales, Large uses Swin-L at four scales, and XLarge uses Swin-L at five scales. The
/// transformer is the same for every size, as in the paper. <see cref="ObjectDetectionOptions{T}.Backbone"/> names
/// another ResNet, or Swin-T, S or B. The authors' ResNet-50 at five scales is Medium with
/// <see cref="BackboneFeatureLevels"/> 4.
/// </para>
/// <para>
/// A null setting takes the value of the authors' configuration files (IDEA-Research/DINO, config/DINO). Their published
/// weights number the classes by COCO category id and need <see cref="ObjectDetectionOptions{T}.NumClasses"/> 91. Their
/// optional suppression after detection ignores the class: set <see cref="ObjectDetectionOptions{T}.NmsThreshold"/> and
/// <see cref="ObjectDetectionOptions{T}.AgnosticNms"/>.
/// </para>
/// <para><b>For Beginners:</b> The defaults reproduce the published model; change them only to experiment.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class DINOOptions<T> : ObjectDetectionOptions<T>
{
    /// <summary>Creates the options with the paper's DINO-4scale values.</summary>
    public DINOOptions()
    {
        HiddenDimension = 256;
        NumHeads = 8;
        NumEncoderLayers = 6;
        NumDecoderLayers = 6;
        FeedForwardDimension = 2048;
        NumQueries = 900;
        NumSamplingPoints = 4;
        DenoisingQueries = 100;
        LabelNoiseRatio = 0.5;
        BoxNoiseScale = 0.4;
        PositionalTemperature = 20;
        Architecture = DetectionArchitecture.DINO;
    }

    /// <summary>Copies every setting of <paramref name="other"/>. The copy has arrays and option groups of its own.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public DINOOptions(DINOOptions<T> other) : base(other)
    {
        HiddenDimension = other.HiddenDimension;
        NumHeads = other.NumHeads;
        NumEncoderLayers = other.NumEncoderLayers;
        NumDecoderLayers = other.NumDecoderLayers;
        FeedForwardDimension = other.FeedForwardDimension;
        NumQueries = other.NumQueries;
        NumSamplingPoints = other.NumSamplingPoints;
        DenoisingQueries = other.DenoisingQueries;
        LabelNoiseRatio = other.LabelNoiseRatio;
        BoxNoiseScale = other.BoxNoiseScale;
        PositionalTemperature = other.PositionalTemperature;
        EncoderSamplingPoints = other.EncoderSamplingPoints;
        BackboneFeatureLevels = other.BackboneFeatureLevels;
        FeatureLevels = other.FeatureLevels;
        Dropout = other.Dropout;
        BackboneStochasticDepth = other.BackboneStochasticDepth;
        BackboneWindowSize = other.BackboneWindowSize;
        SharedDecoderHeads = other.SharedDecoderHeads;
        AuxiliaryLosses = other.AuxiliaryLosses;
        EncoderLossWeight = other.EncoderLossWeight;
        FreezeBackboneNormalization = other.FreezeBackboneNormalization;
        LearningRate = other.LearningRate;
        BackboneLearningRate = other.BackboneLearningRate;
        WeightDecay = other.WeightDecay;
        MaxGradientNorm = other.MaxGradientNorm;
    }

    /// <summary>Transformer width (d_model). Paper: 256.</summary>
    public int HiddenDimension { get; set; }

    /// <summary>Attention heads in every attention block. Paper: 8.</summary>
    public int NumHeads { get; set; }

    /// <summary>Deformable encoder layers. Paper: 6.</summary>
    public int NumEncoderLayers { get; set; }

    /// <summary>Decoder layers. Paper: 6.</summary>
    public int NumDecoderLayers { get; set; }

    /// <summary>Feed-forward width in the encoder and decoder layers. Paper: 2048.</summary>
    public int FeedForwardDimension { get; set; }

    /// <summary>
    /// Object queries selected from the encoder (mixed query selection). Paper: 900. An image with fewer
    /// encoder tokens than this selects every token.
    /// </summary>
    public int NumQueries { get; set; }

    /// <summary>Sampling points per head and level in the decoder's deformable attention. Paper: 4.</summary>
    public int NumSamplingPoints { get; set; }

    /// <summary>
    /// Contrastive-denoising query budget (dn_number). It is split into groups of one positive and one
    /// negative copy of every target. Paper: 100.
    /// </summary>
    /// <remarks>
    /// As in the reference <c>prepare_for_cdn</c>, the budget counts each polarity: it is doubled before the groups are
    /// derived, so with up to <c>T</c> targets per image the plan holds <c>2 * budget / (2T)</c> groups, about
    /// <c>2 * budget</c> denoising slots in all (the default with one target: 100 groups, 200 slots).
    /// </remarks>
    public int DenoisingQueries { get; set; }

    /// <summary>Label noise ratio. Half of it is the probability of flipping a label. Paper: 0.5.</summary>
    public double LabelNoiseRatio { get; set; }

    /// <summary>
    /// Box noise scale (lambda), relative to half the width and height of the box. The authors' configurations: 0.4; the paper
    /// reports 1.0.
    /// </summary>
    public double BoxNoiseScale { get; set; }

    /// <summary>Temperature of the 2-D sine positional encoding. DINO uses 20.</summary>
    public double PositionalTemperature { get; set; }

    /// <summary>Sampling points per head and level in the encoder. Null: <see cref="NumSamplingPoints"/>, 4 in every published variant.</summary>
    public int? EncoderSamplingPoints { get; set; }

    /// <summary>
    /// Feature maps taken from the backbone, from the coarsest up. Null: 3, or 4 for XLarge. The fourth has a stride of 4, which
    /// helps with small objects and costs the most time and memory.
    /// </summary>
    public int? BackboneFeatureLevels { get; set; }

    /// <summary>
    /// Feature maps the transformer sees. Null: one more than <see cref="BackboneFeatureLevels"/>, so
    /// 4, or 5 for XLarge. Each one beyond the backbone's
    /// halves the coarsest map with a strided convolution.
    /// </summary>
    public int? FeatureLevels { get; set; }

    /// <summary>Dropout in the transformer. Null: 0 for every variant.</summary>
    public double? Dropout { get; set; }

    /// <summary>
    /// The largest probability of skipping a Swin block for one image in training; it rises evenly from 0 at the first block.
    /// Null: 0.2 for every Swin backbone. ResNets have none, and setting it with one is an error.
    /// </summary>
    public double? BackboneStochasticDepth { get; set; }

    /// <summary>Side length, in patches, of the windows of a Swin backbone. Null: 7 for Swin-T and Swin-S, 12 for Swin-B and Swin-L.</summary>
    public int? BackboneWindowSize { get; set; }

    /// <summary>Whether all decoder layers predict with the same class and box layers. Null: true.</summary>
    public bool? SharedDecoderHeads { get; set; }

    /// <summary>
    /// Whether every decoder layer takes part in the loss. Null: true. False trains on the last layer, its denoising queries and
    /// the encoder's selection.
    /// </summary>
    public bool? AuxiliaryLosses { get; set; }

    /// <summary>Weight of the loss of the encoder's selected queries. Null: 1.</summary>
    public double? EncoderLossWeight { get; set; }

    /// <summary>
    /// Whether the batch norms of a ResNet backbone keep their scale, shift and statistics while training. Null: true once
    /// published weights are loaded, as the authors train every ResNet variant, and false from random weights. A value set here
    /// holds in both cases.
    /// </summary>
    public bool? FreezeBackboneNormalization { get; set; }

    /// <summary>Learning rate of everything after the backbone. Null: 1e-4 for every variant.</summary>
    public double? LearningRate { get; set; }

    /// <summary>Learning rate of the backbone. Null: 1e-5 for every variant. 0 freezes it.</summary>
    public double? BackboneLearningRate { get; set; }

    /// <summary>AdamW's weight decay, on every weight as published. Null: 1e-4.</summary>
    public double? WeightDecay { get; set; }

    /// <summary>The largest norm of a step's gradient over all parameters. Null: 0.1. 0 turns the limit off.</summary>
    public double? MaxGradientNorm { get; set; }

    /// <summary>Checks DINO's settings, with the published value in place of each that is null.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is outside its range.</exception>
    /// <exception cref="ArgumentException">Two settings do not fit together.</exception>
    /// <exception cref="NotSupportedException">An inherited setting belongs to other detectors.</exception>
    public void Validate()
    {
        if (Architecture != DetectionArchitecture.DINO)
            throw new ArgumentException($"Architecture must be {DetectionArchitecture.DINO}, not {Architecture}.", nameof(Architecture));
        ValidateForSetPrediction("DINO", pads: false);
        foreach (var (name, value, minimum) in new (string, int?, int)[]
        {
            (nameof(HiddenDimension), HiddenDimension, 1), (nameof(NumHeads), NumHeads, 1), (nameof(NumEncoderLayers), NumEncoderLayers, 0),
            (nameof(NumDecoderLayers), NumDecoderLayers, 1), (nameof(FeedForwardDimension), FeedForwardDimension, 1),
            (nameof(NumQueries), NumQueries, 1), (nameof(NumSamplingPoints), NumSamplingPoints, 1), (nameof(DenoisingQueries), DenoisingQueries, 0),
            (nameof(EncoderSamplingPoints), EncoderSamplingPoints, 1), (nameof(BackboneFeatureLevels), BackboneFeatureLevels, 1),
            (nameof(FeatureLevels), FeatureLevels, 2), (nameof(BackboneWindowSize), BackboneWindowSize, 1),
        })
            if (value < minimum) throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least {minimum}.");
        if (BackboneFeatureLevels > 4)
            throw new ArgumentOutOfRangeException(nameof(BackboneFeatureLevels), BackboneFeatureLevels, "BackboneFeatureLevels must be from 1 to 4.");

        foreach (var (name, value) in new (string, double?)[]
        {
            (nameof(BoxNoiseScale), BoxNoiseScale), (nameof(EncoderLossWeight), EncoderLossWeight), (nameof(LearningRate), LearningRate),
            (nameof(BackboneLearningRate), BackboneLearningRate), (nameof(WeightDecay), WeightDecay), (nameof(MaxGradientNorm), MaxGradientNorm),
        })
            if (value is { } number && !(number >= 0 && number <= double.MaxValue))
                throw new ArgumentOutOfRangeException(name, number, $"{name} must be finite and at least 0.");
        if (LearningRate == 0) throw new ArgumentOutOfRangeException(nameof(LearningRate), LearningRate, "LearningRate must be finite and above 0.");

        if (!(LabelNoiseRatio >= 0 && LabelNoiseRatio <= 1))
            throw new ArgumentOutOfRangeException(nameof(LabelNoiseRatio), LabelNoiseRatio, "LabelNoiseRatio must be from 0 to 1.");
        if (!(PositionalTemperature > 0 && PositionalTemperature <= double.MaxValue))
            throw new ArgumentOutOfRangeException(nameof(PositionalTemperature), PositionalTemperature, "PositionalTemperature must be finite and above 0.");
        foreach (var (name, value) in new (string, double?)[] { (nameof(Dropout), Dropout), (nameof(BackboneStochasticDepth), BackboneStochasticDepth) })
            if (value is { } rate && !(rate >= 0 && rate < 1))
                throw new ArgumentOutOfRangeException(name, rate, $"{name} must be at least 0 and below 1.");
        // The sine encodings use sin/cos pairs for two axes, the input projections 32 normalization groups.
        if (HiddenDimension % 32 != 0 || HiddenDimension % NumHeads != 0)
            throw new ArgumentException($"HiddenDimension ({HiddenDimension}) must be divisible by 32 and by NumHeads ({NumHeads}).", nameof(HiddenDimension));
    }
}
