using AiDotNet.ComputerVision.Detection.TextDetection;

namespace AiDotNet.Models.Options;

/// <summary>
/// Hyperparameters of DBNet (Liao et al., "Real-time Scene Text Detection with Differentiable Binarization", AAAI 2020).
/// </summary>
/// <remarks>
/// <para>
/// A null setting takes the value of MMOCR's DBNet (Apache-2.0), whose published weights the model loads. Where that differs from
/// the paper, the setting says so. A plain <see cref="TextDetectionOptions{T}"/> gives the same model as this class with every
/// setting null.
/// </para>
/// <para>
/// <see cref="TextDetectionOptions{T}.Backbone"/> null is ResNet-50; ResNet-18, the paper's fast variant, and the other ResNets
/// can be chosen. <see cref="TextDetectionOptions{T}.ConfidenceThreshold"/> applies to a region's mean probability and is 0.3 when
/// null. <see cref="TextDetectionOptions{T}.InputSize"/> null keeps the image's proportions within <see cref="ShortestSide"/> and
/// <see cref="LongestSide"/>; a size set there wins over those two,
/// must consist of multiples of 32 and stretches the image to it.
/// </para>
/// <para><b>For Beginners:</b> The defaults find words in photographs; change them only to experiment or to train.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class DBNetOptions<T> : TextDetectionOptions<T>
{
    /// <summary>Channels of the feature pyramid, a multiple of 4: each of its four levels adds a quarter to the merged map. Null: 256.</summary>
    public int? PyramidChannels { get; set; }

    /// <summary>The factor k of the differentiable binarization <c>1 / (1 + exp(-k (P - T)))</c>. Null: 50.</summary>
    public double? BinarizationFactor { get; set; }

    /// <summary>Mean subtracted from each channel (red, green, blue) of an image with values 0..255. Null: 123.675, 116.28, 103.53.</summary>
    public double[]? Mean { get; set; }

    /// <summary>Value each channel is divided by after the mean is subtracted. Null: 58.395, 57.12, 57.375.</summary>
    public double[]? StandardDeviation { get; set; }

    /// <summary>Length an image's shorter side is resized to, unless <see cref="LongestSide"/> allows less. Null: 736. Without effect
    /// when <see cref="TextDetectionOptions{T}.InputSize"/> is set.</summary>
    public int? ShortestSide { get; set; }

    /// <summary>The most an image's longer side may have after the resize. Null: 1333. Without effect when
    /// <see cref="TextDetectionOptions{T}.InputSize"/> is set.</summary>
    public int? LongestSide { get; set; }

    /// <summary>Probability above which a pixel belongs to a text region. Null: 0.3.</summary>
    public double? MapThreshold { get; set; }

    /// <summary>How far a region found is grown back to the whole text: this times its area divided by its perimeter; above 0. Null: 1.5.</summary>
    public double? UnclipRatio { get; set; }

    /// <summary>
    /// How far a region's border may be moved to simplify it, as a fraction of the border's length. Null: 0.01.
    /// </summary>
    public double? SimplificationTolerance { get; set; }

    /// <summary>
    /// Whether a region is reported as the polygon around it, for bent text, instead of the smallest rectangle around that. Null:
    /// false.
    /// </summary>
    public bool? ReturnPolygons { get; set; }

    /// <summary>
    /// The least shorter side, in pixels of the resized image, a reported rectangle has. Polygons are not filtered. Null: 5.
    /// </summary>
    public double? MinimumTextWidth { get; set; }

    /// <summary>The ratio r of the shrinking distance <c>area * (1 - r^2) / perimeter</c> of the training targets, above 0 and below 1. Null: 0.4.</summary>
    public double? ShrinkRatio { get; set; }

    /// <summary>The threshold map's target far from every border. Null: 0.3.</summary>
    public double? MinimumThreshold { get; set; }

    /// <summary>The threshold map's target on a text's border. Null: 0.7.</summary>
    public double? MaximumThreshold { get; set; }

    /// <summary>
    /// The least shorter side, in pixels of the resized image, a text needs to be trained on; the area of a smaller one is ignored.
    /// Null: 8.
    /// </summary>
    public double? MinimumTextSize { get; set; }

    /// <summary>How many of the hardest background pixels the probability loss counts per text pixel, above 0. Null: 3.</summary>
    public double? NegativeRatio { get; set; }

    /// <summary>Weight of the probability map's cross-entropy. Null: 5, as in MMOCR; the paper uses 1.</summary>
    public double? ProbabilityLossWeight { get; set; }

    /// <summary>Weight of the threshold map's L1 loss, the paper's beta. Null: 10.</summary>
    public double? ThresholdLossWeight { get; set; }

    /// <summary>Weight of the binary map's Dice loss, the paper's alpha. Null: 1.</summary>
    public double? BinaryLossWeight { get; set; }

    /// <summary>The learning rate of stochastic gradient descent at the start. Null: 0.007.</summary>
    public double? LearningRate { get; set; }

    /// <summary>The momentum, from 0 to below 1. Null: 0.9.</summary>
    public double? Momentum { get; set; }

    /// <summary>The weight decay added to the gradients. Null: 0.0001.</summary>
    public double? WeightDecay { get; set; }

    /// <summary>Training steps over which the learning rate falls to <see cref="MinimumLearningRate"/>. Null: 100000.</summary>
    public int? LearningRateDecaySteps { get; set; }

    /// <summary>The power p of that decay, <c>(1 - step / steps)^p</c>. Null: 0.9.</summary>
    public double? LearningRateDecayPower { get; set; }

    /// <summary>The learning rate after the last decay step. Null: 1e-7, or <see cref="LearningRate"/> if that is lower.</summary>
    public double? MinimumLearningRate { get; set; }

    /// <summary>Checks the settings that are not null.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is outside its range.</exception>
    /// <exception cref="ArgumentException">A list has the wrong length, or two settings do not fit together.</exception>
    public void Validate()
    {
        foreach (var (name, value, positive) in new (string, double?, bool)[]
                 {
                     (nameof(BinarizationFactor), BinarizationFactor, true), (nameof(UnclipRatio), UnclipRatio, true),
                     (nameof(SimplificationTolerance), SimplificationTolerance, false), (nameof(MinimumTextWidth), MinimumTextWidth, false),
                     (nameof(MinimumTextSize), MinimumTextSize, false), (nameof(NegativeRatio), NegativeRatio, true),
                     (nameof(ProbabilityLossWeight), ProbabilityLossWeight, false), (nameof(ThresholdLossWeight), ThresholdLossWeight, false),
                     (nameof(BinaryLossWeight), BinaryLossWeight, false), (nameof(LearningRate), LearningRate, true),
                     (nameof(WeightDecay), WeightDecay, false), (nameof(LearningRateDecayPower), LearningRateDecayPower, true),
                     (nameof(MinimumLearningRate), MinimumLearningRate, false),
                 })
            if (value is { } number && !(number >= 0 && number <= double.MaxValue && (number > 0 || !positive)))
                throw new ArgumentOutOfRangeException(name, number, $"{name} must be finite and {(positive ? "above 0" : "at least 0")}.");
        foreach (var (name, value) in new (string, double?)[]
                 {
                     (nameof(ConfidenceThreshold), ConfidenceThreshold), (nameof(MapThreshold), MapThreshold),
                     (nameof(MinimumThreshold), MinimumThreshold), (nameof(MaximumThreshold), MaximumThreshold),
                 })
            if (value is { } fraction && !(fraction >= 0 && fraction <= 1))
                throw new ArgumentOutOfRangeException(name, fraction, $"{name} must be from 0 to 1.");
        if (ShrinkRatio is { } ratio && !(ratio > 0 && ratio < 1))
            throw new ArgumentOutOfRangeException(nameof(ShrinkRatio), ratio, "ShrinkRatio must be above 0 and below 1.");
        if (Momentum is { } momentum && !(momentum >= 0 && momentum < 1))
            throw new ArgumentOutOfRangeException(nameof(Momentum), momentum, "Momentum must be at least 0 and below 1.");
        foreach (var (name, value) in new (string, int?)[]
                 {
                     (nameof(ShortestSide), ShortestSide), (nameof(LongestSide), LongestSide), (nameof(LearningRateDecaySteps), LearningRateDecaySteps),
                 })
            if (value < 1) throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least 1.");
        if (PyramidChannels is { } channels && (channels < 4 || channels % 4 != 0))
            throw new ArgumentOutOfRangeException(nameof(PyramidChannels), channels, "PyramidChannels must be a positive multiple of 4.");
        foreach (var (name, values, positive) in new (string, double[]?, bool)[] { (nameof(Mean), Mean, false), (nameof(StandardDeviation), StandardDeviation, true) })
        {
            if (values is null) continue;
            if (values.Length != 3) throw new ArgumentException($"{name} needs three values, one per channel; got {values.Length}.", name);
            if (values.Any(v => double.IsNaN(v) || double.IsInfinity(v) || (positive && v <= 0)))
                throw new ArgumentOutOfRangeException(name, $"{name} must hold finite numbers{(positive ? " above 0" : "")}.");
        }
        if ((ShortestSide ?? 736) > (LongestSide ?? 1333))
            throw new ArgumentException($"ShortestSide ({ShortestSide ?? 736}) exceeds LongestSide ({LongestSide ?? 1333}).", nameof(ShortestSide));
        if ((MinimumThreshold ?? 0.3) >= (MaximumThreshold ?? 0.7))
            throw new ArgumentException(
                $"MinimumThreshold ({MinimumThreshold ?? 0.3}) must be below MaximumThreshold ({MaximumThreshold ?? 0.7}).", nameof(MinimumThreshold));
        if (MinimumLearningRate > (LearningRate ?? 0.007))
            throw new ArgumentException($"MinimumLearningRate ({MinimumLearningRate}) exceeds LearningRate ({LearningRate ?? 0.007}).", nameof(MinimumLearningRate));
    }
}
