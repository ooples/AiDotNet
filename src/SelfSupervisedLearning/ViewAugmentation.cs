using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>How an augmentation resizes the part of the image it cut out.</summary>
public enum CropInterpolation
{
    /// <summary>Linear interpolation between neighbouring pixels.</summary>
    Bilinear,

    /// <summary>Cubic interpolation.</summary>
    Bicubic,
}

/// <summary>
/// The random changes that turn an image into a view: crop, flip, colour jitter, grayscale, blur and solarization, drawn for every
/// image on its own.
/// </summary>
/// <remarks>
/// <para>Images are <c>[B, C, H, W]</c> with values from 0 to 1. Colours change only in images with three channels; brightness and
/// contrast change in all. Data of another shape has no pixels to change: its features are corrupted as in SCARF (Bahri et al. 2022),
/// see <see cref="FeatureCorruption"/>.</para>
/// <para><b>For Beginners:</b> A method learns that two differently changed copies of one picture show the same thing. Each published
/// method has its own mixture of changes; the methods set it for you.</para>
/// </remarks>
public sealed class ViewAugmentation
{
    /// <summary>Gets or sets the smallest share of the image's area that is cut out. Default: 0.08.</summary>
    public double MinimumCropArea { get; set; } = 0.08;

    /// <summary>Gets or sets the largest share of the image's area that is cut out. Default: 1.</summary>
    public double MaximumCropArea { get; set; } = 1;

    /// <summary>Gets or sets the smallest ratio of width to height of the crop. Default: 3/4.</summary>
    public double MinimumAspectRatio { get; set; } = 3.0 / 4;

    /// <summary>Gets or sets the largest ratio of width to height of the crop. Default: 4/3.</summary>
    public double MaximumAspectRatio { get; set; } = 4.0 / 3;

    /// <summary>Gets or sets the height and width of the view in pixels. Default: null (the size of the image).</summary>
    public int? OutputSize { get; set; }

    /// <summary>Gets or sets how the crop is resized. Default: bicubic.</summary>
    public CropInterpolation Interpolation { get; set; } = CropInterpolation.Bicubic;

    /// <summary>Gets or sets how often the view is mirrored. Default: 0.5.</summary>
    public double FlipProbability { get; set; } = 0.5;

    /// <summary>Gets or sets how often the colours are changed. Default: 0.8.</summary>
    public double ColorJitterProbability { get; set; } = 0.8;

    /// <summary>Gets or sets the largest change of brightness, as a share. Default: 0.4.</summary>
    public double Brightness { get; set; } = 0.4;

    /// <summary>Gets or sets the largest change of contrast, as a share. Default: 0.4.</summary>
    public double Contrast { get; set; } = 0.4;

    /// <summary>Gets or sets the largest change of saturation, as a share. Default: 0.2.</summary>
    public double Saturation { get; set; } = 0.2;

    /// <summary>Gets or sets the largest shift of the hue, from 0 to 0.5 of the colour circle. Default: 0.1.</summary>
    public double Hue { get; set; } = 0.1;

    /// <summary>Gets or sets how often the view loses its colours. Default: 0.2.</summary>
    public double GrayscaleProbability { get; set; } = 0.2;

    /// <summary>Gets or sets how often the view is blurred. Default: 0.5.</summary>
    public double BlurProbability { get; set; } = 0.5;

    /// <summary>Gets or sets the smallest standard deviation of the blur in pixels. Default: 0.1.</summary>
    public double MinimumBlur { get; set; } = 0.1;

    /// <summary>Gets or sets the largest standard deviation of the blur in pixels. Default: 2.</summary>
    public double MaximumBlur { get; set; } = 2;

    /// <summary>Gets or sets how often bright pixels are inverted. Default: 0.</summary>
    public double SolarizeProbability { get; set; }

    /// <summary>Gets or sets the value from which a pixel is inverted. Default: 0.5.</summary>
    public double SolarizeThreshold { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the share of features that take the value of another sample of the batch, for data that is not an image. Default:
    /// 0.6, as in SCARF.
    /// </summary>
    public double FeatureCorruption { get; set; } = 0.6;

    /// <summary>Creates a copy of these settings.</summary>
    public ViewAugmentation Clone() => (ViewAugmentation)MemberwiseClone();

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        if (!(MinimumCropArea > 0 && MinimumCropArea <= MaximumCropArea && MaximumCropArea <= 1))
            throw new ArgumentException($"The crop area must grow from above 0 to at most 1; got {MinimumCropArea} to {MaximumCropArea}.", nameof(MinimumCropArea));
        if (!(MinimumAspectRatio > 0 && MinimumAspectRatio <= MaximumAspectRatio))
            throw new ArgumentException($"The aspect ratio must be positive and grow; got {MinimumAspectRatio} to {MaximumAspectRatio}.", nameof(MinimumAspectRatio));
        if (!(MinimumBlur > 0 && MinimumBlur <= MaximumBlur))
            throw new ArgumentException($"The blur must be positive and grow; got {MinimumBlur} to {MaximumBlur}.", nameof(MinimumBlur));
        if (OutputSize is { } size) Guard.Positive(size);
        Require(FlipProbability, nameof(FlipProbability), 1);
        Require(ColorJitterProbability, nameof(ColorJitterProbability), 1);
        Require(GrayscaleProbability, nameof(GrayscaleProbability), 1);
        Require(BlurProbability, nameof(BlurProbability), 1);
        Require(SolarizeProbability, nameof(SolarizeProbability), 1);
        Require(FeatureCorruption, nameof(FeatureCorruption), 1);
        Require(Hue, nameof(Hue), 0.5);
        Require(Brightness, nameof(Brightness), double.MaxValue);
        Require(Contrast, nameof(Contrast), double.MaxValue);
        Require(Saturation, nameof(Saturation), double.MaxValue);
    }

    private static void Require(double value, string name, double limit)
    {
        if (!(value >= 0 && value <= limit)) throw new ArgumentOutOfRangeException(name, value, $"The value must be from 0 to {limit}.");
    }
}
