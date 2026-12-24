namespace AiDotNet.Models.Options;

/// <summary>
/// Hyperparameters of RT-DETR (Zhao et al., "DETRs Beat YOLOs on Real-time Object Detection", CVPR 2024).
/// The defaults are the paper's decoder and denoising values, which are the same for every size.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="ObjectDetectionOptions{T}.Size"/> selects the paper's backbone and the hybrid encoder that goes
/// with it:
/// <list type="bullet">
/// <item>Nano = R18 and Small = R34, with CSP expansion 0.5 and 3 or 4 decoder layers.</item>
/// <item>Medium = R50, with 6 decoder layers.</item>
/// <item>Large = R101, whose encoder is 384 wide with a 2048 feed-forward.</item>
/// </list>
/// The authors publish no larger ResNet model, so XLarge throws. Their R50-m model is Medium with
/// <see cref="EncoderExpansion"/> 0.5 and <see cref="EvaluationDecoderLayer"/> 2.
/// </para>
/// <para>A null setting takes the value of the chosen size in the authors' configuration files.</para>
/// <para><b>For Beginners:</b> The defaults reproduce the published model; change them only to experiment.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class RTDETROptions<T> : ObjectDetectionOptions<T>
{
    /// <summary>Creates the options with the paper's values.</summary>
    public RTDETROptions()
    {
        DecoderHiddenDimension = 256;
        NumHeads = 8;
        DecoderFeedForwardDimension = 1024;
        NumQueries = 300;
        NumSamplingPoints = 4;
        DenoisingQueries = 100;
        LabelNoiseRatio = 0.5;
        BoxNoiseScale = 1.0;
        PositionalTemperature = 10000;
        Architecture = DetectionArchitecture.RTDETR;
    }

    /// <summary>Copies every setting of <paramref name="other"/>. The copy has arrays and option groups of its own.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public RTDETROptions(RTDETROptions<T> other) : base(other)
    {
        DecoderHiddenDimension = other.DecoderHiddenDimension;
        NumHeads = other.NumHeads;
        DecoderFeedForwardDimension = other.DecoderFeedForwardDimension;
        NumQueries = other.NumQueries;
        NumSamplingPoints = other.NumSamplingPoints;
        DenoisingQueries = other.DenoisingQueries;
        LabelNoiseRatio = other.LabelNoiseRatio;
        BoxNoiseScale = other.BoxNoiseScale;
        PositionalTemperature = other.PositionalTemperature;
        EncoderHiddenDimension = other.EncoderHiddenDimension;
        EncoderFeedForwardDimension = other.EncoderFeedForwardDimension;
        EncoderLayers = other.EncoderLayers;
        EncoderExpansion = other.EncoderExpansion;
        EncoderDepthMultiplier = other.EncoderDepthMultiplier;
        EncoderDropout = other.EncoderDropout;
        DecoderLayers = other.DecoderLayers;
        EvaluationDecoderLayer = other.EvaluationDecoderLayer;
        DecoderDropout = other.DecoderDropout;
        FeatureLevels = other.FeatureLevels;
        LearnedInitialQueries = other.LearnedInitialQueries;
        TrainingSizes = (int[]?)other.TrainingSizes?.Clone();
        AuxiliaryLosses = other.AuxiliaryLosses;
        FreezeBackboneNormalization = other.FreezeBackboneNormalization;
        LearningRate = other.LearningRate;
        BackboneLearningRate = other.BackboneLearningRate;
        WeightDecay = other.WeightDecay;
        MaxGradientNorm = other.MaxGradientNorm;
    }

    /// <summary>Decoder width (hidden_dim). Paper: 256.</summary>
    public int DecoderHiddenDimension { get; set; }

    /// <summary>Attention heads in AIFI and the decoder. Paper: 8.</summary>
    public int NumHeads { get; set; }

    /// <summary>Decoder feed-forward width. Paper: 1024.</summary>
    public int DecoderFeedForwardDimension { get; set; }

    /// <summary>
    /// Queries chosen by IoU-aware query selection. Paper: 300. An image with fewer encoder tokens than this
    /// selects every token.
    /// </summary>
    public int NumQueries { get; set; }

    /// <summary>Sampling points per head and level in the decoder's deformable attention. Paper: 4.</summary>
    public int NumSamplingPoints { get; set; }

    /// <summary>Denoising query budget (num_denoising), split into positive/negative groups. Paper: 100.</summary>
    /// <remarks>
    /// The budget counts each polarity, as in the reference: with up to <c>T</c> targets per image the plan holds
    /// <c>budget / T</c> groups of one positive and one negative copy, about <c>2 * budget</c> denoising slots in all.
    /// </remarks>
    public int DenoisingQueries { get; set; }

    /// <summary>Label noise ratio. Half of it is the probability of flipping a label. Paper: 0.5.</summary>
    public double LabelNoiseRatio { get; set; }

    /// <summary>Box noise scale. Paper: 1.0.</summary>
    public double BoxNoiseScale { get; set; }

    /// <summary>Temperature of AIFI's 2-D sin-cos positional encoding. Paper: 10000.</summary>
    public double PositionalTemperature { get; set; }

    /// <summary>Width of the hybrid encoder. Null: 256, or 384 for Large.</summary>
    public int? EncoderHiddenDimension { get; set; }

    /// <summary>Feed-forward width of the encoder's transformer layer. Null: 1024, or 2048 for Large.</summary>
    public int? EncoderFeedForwardDimension { get; set; }

    /// <summary>Transformer layers on the coarsest feature map. Null: 1. 0 leaves only the convolutions.</summary>
    public int? EncoderLayers { get; set; }

    /// <summary>Width of the encoder's fusion blocks relative to <see cref="EncoderHiddenDimension"/>. Null: 0.5 for Nano and Small, 1 otherwise.</summary>
    public double? EncoderExpansion { get; set; }

    /// <summary>Multiplies the 3 convolution blocks inside each fusion block. Null: 1.</summary>
    public double? EncoderDepthMultiplier { get; set; }

    /// <summary>Dropout in the encoder's transformer layer. Null: 0.</summary>
    public double? EncoderDropout { get; set; }

    /// <summary>Decoder layers. Null: 3 for Nano, 4 for Small, 6 otherwise.</summary>
    public int? DecoderLayers { get; set; }

    /// <summary>
    /// The decoder layer whose output is the prediction, counted from 0. Null: the last. All layers train; an earlier one makes
    /// detection faster and less accurate, without training again.
    /// </summary>
    public int? EvaluationDecoderLayer { get; set; }

    /// <summary>Dropout in the decoder. Null: 0.</summary>
    public double? DecoderDropout { get; set; }

    /// <summary>
    /// Feature maps the decoder samples. Null: 3, the backbone's. Each further one halves the coarsest map with a strided
    /// convolution, which helps with very large objects.
    /// </summary>
    public int? FeatureLevels { get; set; }

    /// <summary>
    /// Whether the decoder's queries start from learned vectors instead of the features at the selected positions. Null: false.
    /// </summary>
    public bool? LearnedInitialQueries { get; set; }

    /// <summary>
    /// Side lengths in pixels, one of which each <c>TrainDetections</c> step draws and resizes its images to. Null: the authors'
    /// 480, 512, 544, 576, 608, 640 (three times), 672, 704, 736, 768 and 800. Empty keeps the size of the images.
    /// </summary>
    /// <remarks>
    /// <para>Every side must be a multiple of 32. A side listed more than once is drawn more often.</para>
    /// <para><b>For Beginners:</b> seeing the same objects at several sizes makes the detector less sensitive to how large they
    /// appear. The authors' sides suit full photographs; for small images, set your own or an empty list to train faster.</para>
    /// </remarks>
    public int[]? TrainingSizes { get; set; }

    /// <summary>
    /// Whether every decoder layer, the encoder's selection and the denoising queries take part in the loss. Null: true. False
    /// trains on the last layer's output alone.
    /// </summary>
    public bool? AuxiliaryLosses { get; set; }

    /// <summary>
    /// Whether the backbone's batch norms keep their scale, shift and statistics while training. Null: true for ResNet-50 and
    /// deeper once published weights are loaded, false otherwise.
    /// </summary>
    public bool? FreezeBackboneNormalization { get; set; }

    /// <summary>Learning rate of everything after the backbone. Null: 1e-4.</summary>
    public double? LearningRate { get; set; }

    /// <summary>Learning rate of the backbone. Null: 1e-5, or 1e-6 for Large. 0 freezes it.</summary>
    public double? BackboneLearningRate { get; set; }

    /// <summary>
    /// AdamW's weight decay. Null: 1e-4. As published, biases and most norm weights are not decayed, except for Large.
    /// </summary>
    public double? WeightDecay { get; set; }

    /// <summary>The largest norm of a step's gradient over all parameters. Null: 0.1. 0 turns the limit off.</summary>
    public double? MaxGradientNorm { get; set; }

    /// <summary>Checks RT-DETR's settings, with the published value in place of each that is null.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is outside its range.</exception>
    /// <exception cref="ArgumentException">Two settings do not fit together.</exception>
    /// <exception cref="NotSupportedException">An inherited setting belongs to other detectors.</exception>
    public void Validate()
    {
        if (Architecture != DetectionArchitecture.RTDETR)
            throw new ArgumentException($"Architecture must be {DetectionArchitecture.RTDETR}, not {Architecture}.", nameof(Architecture));
        ValidateForSetPrediction("RT-DETR", pads: ResizeMode == ImageResizeMode.ShortestEdge);
        foreach (var (name, value, minimum) in new (string, int?, int)[]
        {
            (nameof(DecoderHiddenDimension), DecoderHiddenDimension, 1), (nameof(NumHeads), NumHeads, 1),
            (nameof(DecoderFeedForwardDimension), DecoderFeedForwardDimension, 1), (nameof(NumQueries), NumQueries, 1),
            (nameof(NumSamplingPoints), NumSamplingPoints, 1), (nameof(DenoisingQueries), DenoisingQueries, 0),
            (nameof(EncoderHiddenDimension), EncoderHiddenDimension, 1), (nameof(EncoderFeedForwardDimension), EncoderFeedForwardDimension, 1),
            (nameof(EncoderLayers), EncoderLayers, 0), (nameof(DecoderLayers), DecoderLayers, 1),
            (nameof(EvaluationDecoderLayer), EvaluationDecoderLayer, 0), (nameof(FeatureLevels), FeatureLevels, 3),
        })
            if (value < minimum) throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least {minimum}.");

        foreach (var (name, value) in new (string, double?)[]
        {
            (nameof(BoxNoiseScale), BoxNoiseScale), (nameof(LearningRate), LearningRate), (nameof(BackboneLearningRate), BackboneLearningRate),
            (nameof(WeightDecay), WeightDecay), (nameof(MaxGradientNorm), MaxGradientNorm), (nameof(EncoderDepthMultiplier), EncoderDepthMultiplier),
        })
            if (value is { } number && !(number >= 0 && number <= double.MaxValue))
                throw new ArgumentOutOfRangeException(name, number, $"{name} must be finite and not negative.");

        if (!(LabelNoiseRatio >= 0 && LabelNoiseRatio <= 1))
            throw new ArgumentOutOfRangeException(nameof(LabelNoiseRatio), LabelNoiseRatio, "LabelNoiseRatio must be between 0 and 1.");
        if (!(PositionalTemperature > 0 && PositionalTemperature <= double.MaxValue))
            throw new ArgumentOutOfRangeException(nameof(PositionalTemperature), PositionalTemperature, "PositionalTemperature must be positive and finite.");
        if (EncoderExpansion is { } expansion && !(expansion > 0 && expansion <= double.MaxValue))
            throw new ArgumentOutOfRangeException(nameof(EncoderExpansion), expansion, "EncoderExpansion must be positive and finite.");
        if (LearningRate == 0) throw new ArgumentOutOfRangeException(nameof(LearningRate), LearningRate, "LearningRate must be positive.");
        foreach (var (name, value) in new (string, double?)[] { (nameof(EncoderDropout), EncoderDropout), (nameof(DecoderDropout), DecoderDropout) })
            if (value is { } dropout && !(dropout >= 0 && dropout < 1))
                throw new ArgumentOutOfRangeException(name, dropout, $"{name} must be at least 0 and below 1.");
        if (TrainingSizes is { } sides && sides.Any(side => side < 32 || side % 32 != 0))
            throw new ArgumentException("Every side in TrainingSizes must be a positive multiple of 32.", nameof(TrainingSizes));
        if (DecoderHiddenDimension % NumHeads != 0)
            throw new ArgumentException($"DecoderHiddenDimension ({DecoderHiddenDimension}) must be divisible by NumHeads ({NumHeads}).", nameof(DecoderHiddenDimension));
        if (EncoderHiddenDimension is { } width && (width % NumHeads != 0 || width % 4 != 0))
            throw new ArgumentException($"EncoderHiddenDimension ({width}) must be divisible by 4 and by NumHeads ({NumHeads}).", nameof(EncoderHiddenDimension));
    }
}
