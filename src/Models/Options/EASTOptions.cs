using AiDotNet.ComputerVision.Detection.TextDetection;

namespace AiDotNet.Models.Options;

/// <summary>The loss EAST trains its score map with.</summary>
public enum EASTScoreLoss
{
    /// <summary>The paper's class-balanced cross-entropy (equations 4 and 5).</summary>
    BalancedCrossEntropy,

    /// <summary>One minus the Dice coefficient of the whole batch, which the published VGG16-BN weights were trained with.</summary>
    Dice
}

/// <summary>
/// Hyperparameters of EAST (Zhou et al., "EAST: An Efficient and Accurate Scene Text Detector", CVPR 2017).
/// </summary>
/// <remarks>
/// <para>
/// A null setting takes the paper's value. The authors published neither code nor weights, so where the paper is silent it takes
/// the value the VGG16-BN weights of SakuraRiven/EAST (MIT licence) need. A plain <see cref="TextDetectionOptions{T}"/> gives the
/// same model as this class with every setting null.
/// </para>
/// <para>
/// <see cref="TextDetectionOptions{T}.Backbone"/> null is the paper's VGG16; a ResNet can be chosen instead.
/// <see cref="TextDetectionOptions{T}.ConfidenceThreshold"/> applies to the pixels of the score map and is 0.9 when null.
/// <see cref="TextDetectionOptions{T}.InputSize"/> null keeps the image's size, with each side rounded down to a multiple of 32;
/// a size set there must consist of multiples of 32.
/// </para>
/// <para><b>For Beginners:</b> The defaults find words in photographs; change them only to experiment or to train.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class EASTOptions<T> : TextDetectionOptions<T>
{
    /// <summary>
    /// Whether each pixel predicts a rotated rectangle (four distances and an angle, the paper's RBOX) instead of a free
    /// quadrilateral (the offsets of its four corners, QUAD). Null: true.
    /// </summary>
    public bool? UseRotatedBoxes { get; set; }

    /// <summary>
    /// Whether the VGG16 backbone normalizes its features (VGG16-BN). Null: true, as the published weights need. The paper does
    /// not say. A ResNet always does, and setting this with one is an error.
    /// </summary>
    public bool? BackboneBatchNormalization { get; set; }

    /// <summary>
    /// The largest distance, in pixels, from a pixel to an edge of its rotated rectangle. Null: 512, the paper's training size. It
    /// limits a rectangle's width and height to twice this value.
    /// </summary>
    public double? MaximumDistance { get; set; }

    /// <summary>Mean subtracted from each channel of an image scaled to 0..1. Null: 0.5 for each.</summary>
    public double[]? Mean { get; set; }

    /// <summary>Value each channel is divided by after the mean is subtracted. Null: 0.5 for each.</summary>
    public double[]? StandardDeviation { get; set; }

    /// <summary>
    /// Overlap (IoU) above which locality-aware suppression merges neighbouring quadrilaterals and drops the weaker of two
    /// others. Null: 0.2.
    /// </summary>
    public double? NmsThreshold { get; set; }

    /// <summary>
    /// How far the text regions are shrunk for the score map, as a fraction of each corner's shorter edge. Null: 0.3. Below 0.5.
    /// </summary>
    public double? ShrinkRatio { get; set; }

    /// <summary>The loss of the score map. Null: the paper's balanced cross-entropy.</summary>
    public EASTScoreLoss? ScoreLoss { get; set; }

    /// <summary>Weight of the geometry loss against the score loss. Null: 1.</summary>
    public double? GeometryLossWeight { get; set; }

    /// <summary>Weight of the angle's loss within the geometry loss of rotated rectangles. Null: 10.</summary>
    public double? AngleLossWeight { get; set; }

    /// <summary>Adam's learning rate at the start. Null: 1e-3.</summary>
    public double? LearningRate { get; set; }

    /// <summary>Training steps after which the learning rate is multiplied by <see cref="LearningRateDecayFactor"/>. Null: 27300.</summary>
    public int? LearningRateDecaySteps { get; set; }

    /// <summary>What the learning rate is multiplied by at each decay. Null: 0.1.</summary>
    public double? LearningRateDecayFactor { get; set; }

    /// <summary>The learning rate at which the decay stops. Null: 1e-5, or <see cref="LearningRate"/> if that is lower.</summary>
    public double? MinimumLearningRate { get; set; }

    /// <summary>Checks the settings that are not null.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is outside its range.</exception>
    /// <exception cref="ArgumentException">A list has the wrong length, or two settings do not fit together.</exception>
    public void Validate()
    {
        foreach (var (name, value, positive) in new (string, double?, bool)[]
        {
            (nameof(MaximumDistance), MaximumDistance, true), (nameof(GeometryLossWeight), GeometryLossWeight, false),
            (nameof(AngleLossWeight), AngleLossWeight, false), (nameof(LearningRate), LearningRate, true),
            (nameof(MinimumLearningRate), MinimumLearningRate, false),
        })
            if (value is { } number && !(number >= 0 && number <= double.MaxValue && (number > 0 || !positive)))
                throw new ArgumentOutOfRangeException(name, number, $"{name} must be finite and {(positive ? "above 0" : "at least 0")}.");
        foreach (var (name, value) in new (string, double?)[]
                 {
                     (nameof(NmsThreshold), NmsThreshold), (nameof(LearningRateDecayFactor), LearningRateDecayFactor),
                     (nameof(ConfidenceThreshold), ConfidenceThreshold),
                 })
            if (value is { } fraction && !(fraction >= 0 && fraction <= 1))
                throw new ArgumentOutOfRangeException(name, fraction, $"{name} must be from 0 to 1.");
        if (ShrinkRatio is { } ratio && !(ratio >= 0 && ratio < 0.5))
            throw new ArgumentOutOfRangeException(nameof(ShrinkRatio), ratio, "ShrinkRatio must be at least 0 and below 0.5.");
        if (LearningRateDecaySteps < 1)
            throw new ArgumentOutOfRangeException(nameof(LearningRateDecaySteps), LearningRateDecaySteps, "LearningRateDecaySteps must be at least 1.");
        if (ScoreLoss is { } loss && loss is not (EASTScoreLoss.BalancedCrossEntropy or EASTScoreLoss.Dice))
            throw new ArgumentOutOfRangeException(nameof(ScoreLoss), loss, "Unknown score loss.");
        foreach (var (name, values, positive) in new (string, double[]?, bool)[] { (nameof(Mean), Mean, false), (nameof(StandardDeviation), StandardDeviation, true) })
        {
            if (values is null) continue;
            if (values.Length != 3) throw new ArgumentException($"{name} needs three values, one per channel; got {values.Length}.", name);
            if (values.Any(v => double.IsNaN(v) || double.IsInfinity(v) || (positive && v <= 0)))
                throw new ArgumentOutOfRangeException(name, $"{name} must hold finite numbers{(positive ? " above 0" : "")}.");
        }
        if (MinimumLearningRate > (LearningRate ?? 1e-3))
            throw new ArgumentException($"MinimumLearningRate ({MinimumLearningRate}) exceeds LearningRate ({LearningRate ?? 1e-3}).", nameof(MinimumLearningRate));
    }
}
