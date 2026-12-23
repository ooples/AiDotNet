namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// The kinds of wavelet transform.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> All of them split a series into a smooth part and details of several time scales, and all can be
/// reversed. They differ in how many numbers they keep.</para>
/// </remarks>
public enum WaveletAlgorithmType
{
    /// <summary>
    /// The discrete wavelet transform. Each level halves the number of values. The series is mirrored at its ends.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The fastest and most compact one, for any length.</para>
    /// </remarks>
    DWT,

    /// <summary>
    /// The maximal overlap discrete wavelet transform of Percival and Walden (2000). Each level keeps the full length. The series
    /// is repeated in a circle.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The usual choice for analysing time series: it takes any length, and shifting the series only
    /// shifts the result.</para>
    /// </remarks>
    MODWT,

    /// <summary>
    /// The stationary wavelet transform, with the coefficients of PyWavelets' <c>swt</c>. It gives the same parts as the MODWT;
    /// only the coefficients differ in scale, alignment and direction of the filter. The length must be a multiple of 2 to the power of the number of levels.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use it to compare coefficients with other programs that offer this transform.</para>
    /// </remarks>
    SWT
}
