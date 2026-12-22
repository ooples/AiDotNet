namespace AiDotNet.Models.Options;

/// <summary>
/// How <c>Predict</c> tells images with values from 0 to 1 from images with values from 0 to 255, for a model that was
/// trained on pixel values divided by 255.
/// </summary>
/// <remarks>
/// <para>
/// Used while <c>TransformNewInputs</c> is <c>Automatic</c>. There is one decision per call, over all values of the
/// input, in this order:
/// </para>
/// <list type="number">
/// <item>A value below <see cref="MinimumValue"/>, above <see cref="PixelMaximum"/> or not finite: the input fits neither
/// range. It is left as it is, with a notice.</item>
/// <item>A largest value above <see cref="ScaledMaximum"/>: the whole input is divided by 255.</item>
/// <item>Otherwise the input counts as scaled and is left as it is. When all its values are whole numbers it could also
/// be an almost black image from 0 to 255, so there is a notice.</item>
/// </list>
/// <para>
/// One call must not mix images of both ranges: that cannot be recognised. Set <c>TransformNewInputs</c> to <c>On</c> or
/// <c>Off</c> when you know what the inputs are. The notice is shown once per result, on the console and as
/// <c>NewInputsNotice</c> in the properties of its metadata.
/// </para>
/// <para>
/// The defaults leave room for the overshoot of resizing without clipping. Measured, not proven, over many scales and
/// positions, an image from 0 to 1 reached at most 1.31 (bicubic, a = -0.5), 1.50 (bicubic, a = -0.75), 1.71 (Lanczos-3)
/// and 2.00 (Lanczos-4), and an image from 0 to 255 reached 434.9 with Lanczos-3. Lanczos-4 can take an image from 0 to
/// 255 above the limit; it then gets a notice.
/// </para>
/// <para><b>For Beginners:</b> Some programs store a white pixel as 1, others as 255. The model learned one of the two.
/// These numbers let it recognise which one it is given. You rarely need to change them.</para>
/// </remarks>
public sealed class PixelValueLimits
{
    /// <summary>Creates the limits.</summary>
    /// <param name="scaledMaximum">Up to this largest value an input counts as scaled. At least 1.</param>
    /// <param name="pixelMaximum">Up to this largest value an input counts as pixels from 0 to 255.</param>
    /// <param name="minimumValue">Below this an input fits neither range. Not above 0.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// A value is not finite, or the limits are not in the order given above.
    /// </exception>
    public PixelValueLimits(double scaledMaximum = 2, double pixelMaximum = 435, double minimumValue = -0.71)
    {
        // Negated comparisons, so that NaN fails them.
        if (!(scaledMaximum >= 1) || double.IsInfinity(scaledMaximum))
        {
            throw new ArgumentOutOfRangeException(nameof(scaledMaximum), scaledMaximum,
                "Must be finite and at least 1, the value of a white pixel in a scaled image.");
        }

        if (!(pixelMaximum > scaledMaximum) || double.IsInfinity(pixelMaximum))
        {
            throw new ArgumentOutOfRangeException(nameof(pixelMaximum), pixelMaximum,
                $"Must be finite and above scaledMaximum ({scaledMaximum}).");
        }

        if (!(minimumValue <= 0) || double.IsInfinity(minimumValue))
        {
            throw new ArgumentOutOfRangeException(nameof(minimumValue), minimumValue, "Must be finite and not above 0.");
        }

        ScaledMaximum = scaledMaximum;
        PixelMaximum = pixelMaximum;
        MinimumValue = minimumValue;
    }

    /// <summary>Up to this largest value an input counts as scaled. Default 2.</summary>
    public double ScaledMaximum { get; }

    /// <summary>Up to this largest value an input counts as pixels from 0 to 255. Default 435.</summary>
    public double PixelMaximum { get; }

    /// <summary>
    /// Below this an input fits neither range. It is checked first and does not follow the other two. Default -0.71.
    /// </summary>
    /// <remarks>
    /// Images scaled to -1..1, or by a mean and a standard deviation, go lower than that, and must not pass as pixels.
    /// Resizing alone took an image from 0 to 1 down to -0.71 with Lanczos-3. An image from 0 to 255 with such negative
    /// values gets a notice instead of being divided.
    /// </remarks>
    public double MinimumValue { get; }
}
