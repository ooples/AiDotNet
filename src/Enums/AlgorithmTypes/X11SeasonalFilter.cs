namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// The moving averages X-11 smooths the season with, over the values of the same month in different years.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A short filter lets the seasonal pattern change quickly from year to year, a long one keeps it
/// steady. Auto measures which one suits the data.</para>
/// </remarks>
public enum X11SeasonalFilter
{
    /// <summary>
    /// The filter is chosen from the data: S3x3, S3x5 or S3x9.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> The noisier the data, the longer the filter.</para></remarks>
    Auto,

    /// <summary>
    /// An average over 3 years.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> For a pattern that changes fast.</para></remarks>
    S3x1,

    /// <summary>
    /// A 3-year average of 3-year averages, over 5 years.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> For a pattern that changes noticeably.</para></remarks>
    S3x3,

    /// <summary>
    /// A 3-year average of 5-year averages, over 7 years.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> A good middle course for most economic data.</para></remarks>
    S3x5,

    /// <summary>
    /// A 3-year average of 9-year averages, over 11 years.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> For a slowly changing pattern in noisy data.</para></remarks>
    S3x9,

    /// <summary>
    /// A 3-year average of 15-year averages, over 17 years. A series of less than 20 years uses Stable instead.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> For long series whose pattern hardly changes.</para></remarks>
    S3x15,

    /// <summary>
    /// The average over all years.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> The pattern is the same every year. Series of less than 5 years always use this
    /// one.</para></remarks>
    Stable
}
