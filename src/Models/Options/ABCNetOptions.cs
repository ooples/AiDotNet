using AiDotNet.ComputerVision.Detection.TextDetection;

namespace AiDotNet.Models.Options;

/// <summary>
/// Hyperparameters of ABCNet (Liu et al., "ABCNet: Real-time Scene Text Spotting with Adaptive Bezier-Curve Network", CVPR 2020).
/// </summary>
/// <remarks>
/// <para>
/// A null setting takes the paper's value. Where the paper gives none, because it only refers to an anchor-free detector like FCOS,
/// the setting takes that of torchvision's FCOS (BSD licence) and says so. A plain <see cref="TextDetectionOptions{T}"/> gives the
/// same model as this class with every setting null.
/// </para>
/// <para>
/// <see cref="TextDetectionOptions{T}.Backbone"/> null is ResNet-50. <see cref="TextDetectionOptions{T}.ConfidenceThreshold"/> null is
/// 0.2, FCOS's value; the confidence is the geometric mean of a location's text score and its centre-ness.
/// <see cref="TextDetectionOptions{T}.InputSize"/> null keeps the image's proportions within <see cref="ShortestSide"/> and
/// <see cref="LongestSide"/>; a size set there wins over those two, must consist of multiples of 32 and stretches the image to it.
/// </para>
/// <para>
/// The paper trains on randomly scaled and cropped images. That belongs to the preparation of the training images and is not done
/// here.
/// </para>
/// <para><b>For Beginners:</b> ABCNet finds text, bent text too, and reads it in the same pass. The defaults are those of the paper;
/// <see cref="Characters"/> is the setting to change for another alphabet.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class ABCNetOptions<T> : TextDetectionOptions<T>
{
    /// <summary>
    /// The characters the model can read, each once. Null: the 95 printable ones of ASCII, from the space to the tilde. Two classes
    /// come on top of them: one for every other character, read as U+FFFD, and the blank.
    /// </summary>
    public string? Characters { get; set; }

    /// <summary>Channels of the feature pyramid, the heads and the recognizer's convolutions, a multiple of 32. Null: 256.</summary>
    public int? FeatureChannels { get; set; }

    /// <summary>Width of each of the recognizer's two LSTMs, one per reading direction. Null: 256, together the paper's 512.</summary>
    public int? RecognitionHiddenSize { get; set; }

    /// <summary>Height of the features sampled between a text's two curves. Null: 8.</summary>
    public int? BezierSampleHeight { get; set; }

    /// <summary>
    /// Width of the features sampled between a text's two curves, and so the most characters a text can have; two equal neighbours
    /// need one column more. Null: 32.
    /// </summary>
    public int? BezierSampleWidth { get; set; }

    /// <summary>Points per curve in the polygon of a found text. Null: 10. The curves themselves are in <see cref="TextRegion{T}.ControlPoints"/>.</summary>
    public int? PointsPerCurve { get; set; }

    /// <summary>
    /// Mean subtracted from each channel (red, green, blue) of an image with values 0..255. Null: 123.675, 116.28, 103.53, as in
    /// torchvision.
    /// </summary>
    public double[]? Mean { get; set; }

    /// <summary>Value each channel is divided by after the mean is subtracted. Null: 58.395, 57.12, 57.375, as in torchvision.</summary>
    public double[]? StandardDeviation { get; set; }

    /// <summary>
    /// Pixels the image's shorter side is resized to, as long as the longer side stays within <see cref="LongestSide"/>. Null: 800.
    /// Without effect when <see cref="TextDetectionOptions{T}.InputSize"/> is set.
    /// </summary>
    public int? ShortestSide { get; set; }

    /// <summary>
    /// The most the longer side may have after the resize. Null: 1333. Without effect when
    /// <see cref="TextDetectionOptions{T}.InputSize"/> is set.
    /// </summary>
    public int? LongestSide { get; set; }

    /// <summary>
    /// Overlap (IoU of the upright boxes) above which the less certain of two texts is dropped, from 0 to 1. Null: 0.6, FCOS's value.
    /// </summary>
    public double? NmsThreshold { get; set; }

    /// <summary>Candidates each feature level gives at most, the most certain ones. Null: 1000, FCOS's value.</summary>
    public int? CandidatesPerLevel { get; set; }

    /// <summary>
    /// How far from a text's centre a location still learns that text, in strides of its level. Null: 1.5, FCOS's value.
    /// </summary>
    public double? CenterSamplingRadius { get; set; }

    /// <summary>Weight of the text locations in the focal loss, from 0 to 1; the others weigh one minus it. Null: 0.25, FCOS's value.</summary>
    public double? FocalAlpha { get; set; }

    /// <summary>How strongly the focal loss turns away from locations the model already gets right. Null: 2, FCOS's value.</summary>
    public double? FocalGamma { get; set; }

    /// <summary>
    /// Weight of the control points' smooth L1 loss, a mean over the 16 coordinates in strides of the location's level. Null: 1; the
    /// paper gives neither the loss nor its weight.
    /// </summary>
    public double? BezierLossWeight { get; set; }

    /// <summary>
    /// The error, in strides, at which the control points' loss turns from quadratic to linear; 0 for a plain L1 loss. Null: 1.
    /// </summary>
    public double? BezierLossBeta { get; set; }

    /// <summary>Weight of the recognizer's CTC loss. 0 trains the detector alone. Null: 1; the paper gives none.</summary>
    public double? RecognitionLossWeight { get; set; }

    /// <summary>Learning rate of the SGD training. Null: 0.01.</summary>
    public double? LearningRate { get; set; }

    /// <summary>
    /// The training steps after which the learning rate is multiplied by <see cref="LearningRateDecayFactor"/>, in increasing order.
    /// Empty for a constant learning rate. Null: 70000 and 120000.
    /// </summary>
    public int[]? LearningRateMilestones { get; set; }

    /// <summary>What the learning rate is multiplied by at each milestone, above 0 and at most 1. Null: 0.1.</summary>
    public double? LearningRateDecayFactor { get; set; }

    /// <summary>Momentum of the SGD training, at least 0 and below 1. Null: 0.9, as FCOS is trained; the paper gives none.</summary>
    public double? Momentum { get; set; }

    /// <summary>Weight decay of the SGD training. Null: 0.0001, as FCOS is trained; the paper gives none.</summary>
    public double? WeightDecay { get; set; }

    /// <summary>Checks that every setting is in its range and that no two contradict each other.</summary>
    /// <exception cref="ArgumentException">A setting is out of range, or two do not fit together.</exception>
    public void Validate()
    {
        foreach (var (name, value, positive) in new (string, double?, bool)[]
                 {
                     (nameof(CenterSamplingRadius), CenterSamplingRadius, true), (nameof(FocalGamma), FocalGamma, false),
                     (nameof(BezierLossWeight), BezierLossWeight, false), (nameof(BezierLossBeta), BezierLossBeta, false),
                     (nameof(RecognitionLossWeight), RecognitionLossWeight, false), (nameof(LearningRate), LearningRate, true),
                     (nameof(WeightDecay), WeightDecay, false),
                 })
            if (value is { } number && !(number >= 0 && number <= double.MaxValue && (number > 0 || !positive)))
                throw new ArgumentOutOfRangeException(name, number, $"{name} must be finite and {(positive ? "above 0" : "at least 0")}.");
        foreach (var (name, value) in new (string, double?)[]
                 {
                     (nameof(ConfidenceThreshold), ConfidenceThreshold), (nameof(NmsThreshold), NmsThreshold), (nameof(FocalAlpha), FocalAlpha),
                 })
            if (value is { } fraction && !(fraction >= 0 && fraction <= 1))
                throw new ArgumentOutOfRangeException(name, fraction, $"{name} must be from 0 to 1.");
        if (Momentum is { } momentum && !(momentum >= 0 && momentum < 1))
            throw new ArgumentOutOfRangeException(nameof(Momentum), momentum, "Momentum must be at least 0 and below 1.");
        if (LearningRateDecayFactor is { } factor && !(factor > 0 && factor <= 1))
            throw new ArgumentOutOfRangeException(nameof(LearningRateDecayFactor), factor, "LearningRateDecayFactor must be above 0 and at most 1.");
        foreach (var (name, value, least) in new (string, int?, int)[]
                 {
                     (nameof(RecognitionHiddenSize), RecognitionHiddenSize, 1), (nameof(BezierSampleHeight), BezierSampleHeight, 1),
                     (nameof(BezierSampleWidth), BezierSampleWidth, 1), (nameof(PointsPerCurve), PointsPerCurve, 2),
                     (nameof(ShortestSide), ShortestSide, 1), (nameof(LongestSide), LongestSide, 1),
                     (nameof(CandidatesPerLevel), CandidatesPerLevel, 1),
                 })
            if (value < least) throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least {least}.");
        if (FeatureChannels is { } channels && (channels < 32 || channels % 32 != 0))
            throw new ArgumentOutOfRangeException(nameof(FeatureChannels), channels, "FeatureChannels must be a positive multiple of 32.");
        if ((ShortestSide ?? 800) > (LongestSide ?? 1333))
            throw new ArgumentException($"ShortestSide ({ShortestSide ?? 800}) exceeds LongestSide ({LongestSide ?? 1333}).", nameof(ShortestSide));
        if (LearningRateMilestones is { } milestones
            && (milestones.Any(step => step < 1) || milestones.Skip(1).Where((step, i) => step <= milestones[i]).Any()))
            throw new ArgumentException("LearningRateMilestones must be at least 1 and strictly increasing.", nameof(LearningRateMilestones));
        if (Characters is { } characters && (characters.Length == 0 || characters.Distinct().Count() != characters.Length))
            throw new ArgumentException("Characters must hold at least one character and none twice.", nameof(Characters));
        foreach (var (name, values, positive) in new (string, double[]?, bool)[] { (nameof(Mean), Mean, false), (nameof(StandardDeviation), StandardDeviation, true) })
        {
            if (values is null) continue;
            if (values.Length != 3) throw new ArgumentException($"{name} needs three values, one per channel; got {values.Length}.", name);
            if (values.Any(v => double.IsNaN(v) || double.IsInfinity(v) || (positive && v <= 0)))
                throw new ArgumentOutOfRangeException(name, $"{name} must hold finite numbers{(positive ? " above 0" : "")}.");
        }
    }
}
