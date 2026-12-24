using AiDotNet.ComputerVision.Detection.TextDetection;

namespace AiDotNet.Models.Options;

/// <summary>
/// Hyperparameters of CRAFT (Baek et al., "Character Region Awareness for Text Detection", CVPR 2019).
/// </summary>
/// <remarks>
/// <para>
/// A null setting takes the authors' value: for detection that of clovaai/CRAFT-pytorch (MIT licence), whose published weights the
/// model loads, and for training that of the CRAFT training code in EasyOCR (Apache-2.0). Where that differs from the paper, the
/// setting says so. A plain <see cref="TextDetectionOptions{T}"/> gives the same model as this class with every setting null.
/// </para>
/// <para>
/// <see cref="TextDetectionOptions{T}.Backbone"/> must stay null: CRAFT is built on VGG16 with batch normalization.
/// <see cref="TextDetectionOptions{T}.ConfidenceThreshold"/> is the character score a text must reach somewhere and is 0.7 when
/// null; that highest score, at most 1, is the text's confidence. <see cref="TextDetectionOptions{T}.InputSize"/> null
/// keeps the image's proportions within <see cref="Magnification"/> and <see cref="LongestSide"/>; a size set there wins over those
/// two, must consist of multiples of 32 and stretches the image to it.
/// </para>
/// <para><b>For Beginners:</b> The defaults find words in photographs; change them only to experiment or to train.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class CRAFTOptions<T> : TextDetectionOptions<T>
{
    /// <summary>
    /// Channels of the decoder's first stage, a multiple of 32; every later stage has half as many. Null: 512. The published weights
    /// need 512.
    /// </summary>
    public int? DecoderWidth { get; set; }

    /// <summary>Mean subtracted from each channel (red, green, blue) of an image with values 0..255. Null: 123.675, 116.28, 103.53.</summary>
    public double[]? Mean { get; set; }

    /// <summary>Value each channel is divided by after the mean is subtracted. Null: 58.395, 57.12, 57.375.</summary>
    public double[]? StandardDeviation { get; set; }

    /// <summary>
    /// How much an image is enlarged before the network sees it, unless <see cref="LongestSide"/> allows less. Null: 1.5. Without
    /// effect when <see cref="TextDetectionOptions{T}.InputSize"/> is set.
    /// </summary>
    public double? Magnification { get; set; }

    /// <summary>
    /// The most an image's longer side may have after the resize. Null: 1280. Without effect when
    /// <see cref="TextDetectionOptions{T}.InputSize"/> is set.
    /// </summary>
    public int? LongestSide { get; set; }

    /// <summary>Character score above which a pixel belongs to a character. Null: 0.4.</summary>
    public double? CharacterThreshold { get; set; }

    /// <summary>Link score above which a pixel joins two characters to one text. Null: 0.4.</summary>
    public double? LinkThreshold { get; set; }

    /// <summary>The number of score-map pixels a text needs, each two by two pixels of the network's input. Null: 10.</summary>
    public int? MinimumPixels { get; set; }

    /// <summary>
    /// Whether a bent text is reported as the polygon along it instead of the smallest rectangle around it. A straight text keeps its
    /// rectangle. Null: false, or true with <see cref="UseLinkRefiner"/>.
    /// </summary>
    public bool? ReturnPolygons { get; set; }

    /// <summary>
    /// Whether a second small network improves the link scores, so that whole lines are found instead of words. Its weights come from
    /// its own published file, read by a second call of <c>LoadWeightsAsync</c>; only mirrors still have that file, and its origin cannot be
    /// verified. The authors published no training for it, so
    /// training leaves it as it is. Null: false.
    /// </summary>
    public bool? UseLinkRefiner { get; set; }

    /// <summary>
    /// Whether training looks for the characters of a word itself where the target has a transcription but no character boxes (the
    /// paper's weak supervision). Otherwise the word is divided evenly. Null: true.
    /// </summary>
    public bool? UseWeakSupervision { get; set; }

    /// <summary>In weak supervision, the character score above which a pixel starts a character. Null: 0.75. The paper does not say.</summary>
    public double? CharacterForeground { get; set; }

    /// <summary>
    /// In weak supervision, the character score below which a pixel lies between characters, at most <see cref="CharacterForeground"/>.
    /// Null: 0.05. The paper does not say.
    /// </summary>
    public double? CharacterBackground { get; set; }

    /// <summary>
    /// The weight in the loss of a word that is divided evenly, which happens to a word whose found characters earn no more than this.
    /// Null: 0.5.
    /// </summary>
    public double? MinimumWordConfidence { get; set; }

    /// <summary>Standard deviation of the Gaussian drawn into a character's box, as a fraction of the box's side. Null: 0.2. The paper does not say.</summary>
    public double? GaussianDeviation { get; set; }

    /// <summary>How far the corners of a character's box move outwards before the Gaussian is drawn, as a fraction of their distance from its middle. Null: 0.5.</summary>
    public double? CharacterEnlargement { get; set; }

    /// <summary>The same for the box between two characters. Null: 0.5.</summary>
    public double? LinkEnlargement { get; set; }

    /// <summary>Target score from which a pixel counts as text in the loss. Null: 0.1.</summary>
    public double? PositiveThreshold { get; set; }

    /// <summary>How many of the hardest background pixels the loss counts per text pixel, above 0. Null: 1; the paper uses 3.</summary>
    public double? NegativeRatio { get; set; }

    /// <summary>The least number of background pixels the loss counts in an image that has enough of them. Null: 1000.</summary>
    public int? MinimumNegatives { get; set; }

    /// <summary>Learning rate of Adam. Null: 0.0001.</summary>
    public double? LearningRate { get; set; }

    /// <summary>Training steps after which the learning rate is multiplied by <see cref="LearningRateDecayFactor"/>, again and again. Null: 15000.</summary>
    public int? LearningRateDecaySteps { get; set; }

    /// <summary>What the learning rate is multiplied by, above 0 and at most 1. Null: 0.2.</summary>
    public double? LearningRateDecayFactor { get; set; }

    /// <summary>L2 weight decay, added to the gradient before Adam. Null: 0.00001.</summary>
    public double? WeightDecay { get; set; }

    /// <summary>Throws when a setting is out of range or two do not fit together.</summary>
    /// <exception cref="ArgumentException">A setting is out of range; the message names it and its range.</exception>
    public void Validate()
    {
        foreach (var (name, value, positive) in new (string, double?, bool)[]
                 {
                     (nameof(Magnification), Magnification, true), (nameof(CharacterThreshold), CharacterThreshold, false),
                     (nameof(LinkThreshold), LinkThreshold, false), (nameof(GaussianDeviation), GaussianDeviation, true),
                     (nameof(CharacterEnlargement), CharacterEnlargement, false), (nameof(LinkEnlargement), LinkEnlargement, false),
                     (nameof(NegativeRatio), NegativeRatio, true), (nameof(LearningRate), LearningRate, true),
                     (nameof(WeightDecay), WeightDecay, false),
                 })
            if (value is { } number && !(number >= 0 && number <= double.MaxValue && (number > 0 || !positive)))
                throw new ArgumentOutOfRangeException(name, number, $"{name} must be finite and {(positive ? "above 0" : "at least 0")}.");
        foreach (var (name, value) in new (string, double?)[]
                 {
                     (nameof(ConfidenceThreshold), ConfidenceThreshold), (nameof(CharacterForeground), CharacterForeground),
                     (nameof(CharacterBackground), CharacterBackground), (nameof(MinimumWordConfidence), MinimumWordConfidence),
                 })
            if (value is { } fraction && !(fraction >= 0 && fraction <= 1))
                throw new ArgumentOutOfRangeException(name, fraction, $"{name} must be from 0 to 1.");
        foreach (var (name, value) in new (string, double?)[]
                 {
                     (nameof(PositiveThreshold), PositiveThreshold), (nameof(LearningRateDecayFactor), LearningRateDecayFactor),
                 })
            if (value is { } share && !(share > 0 && share <= 1))
                throw new ArgumentOutOfRangeException(name, share, $"{name} must be above 0 and at most 1.");
        foreach (var (name, value) in new (string, int?)[]
                 {
                     (nameof(LongestSide), LongestSide), (nameof(MinimumPixels), MinimumPixels), (nameof(MinimumNegatives), MinimumNegatives),
                     (nameof(LearningRateDecaySteps), LearningRateDecaySteps),
                 })
            if (value < 1) throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least 1.");
        if (DecoderWidth is { } width && (width < 32 || width % 32 != 0))
            throw new ArgumentOutOfRangeException(nameof(DecoderWidth), width, "DecoderWidth must be a positive multiple of 32.");
        foreach (var (name, values, positive) in new (string, double[]?, bool)[] { (nameof(Mean), Mean, false), (nameof(StandardDeviation), StandardDeviation, true) })
        {
            if (values is null) continue;
            if (values.Length != 3) throw new ArgumentException($"{name} needs three values, one per channel; got {values.Length}.", name);
            if (values.Any(v => double.IsNaN(v) || double.IsInfinity(v) || (positive && v <= 0)))
                throw new ArgumentOutOfRangeException(name, $"{name} must hold finite numbers{(positive ? " above 0" : "")}.");
        }
        if ((CharacterBackground ?? 0.05) > (CharacterForeground ?? 0.75))
            throw new ArgumentException(
                $"CharacterBackground ({CharacterBackground ?? 0.05}) exceeds CharacterForeground ({CharacterForeground ?? 0.75}).", nameof(CharacterBackground));
    }
}
