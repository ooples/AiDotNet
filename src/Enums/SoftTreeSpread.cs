namespace AiDotNet.Enums;

/// <summary>
/// How the spread of a column is measured when a soft tree's temperature is relative to it.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A soft tree blends its two sides near a threshold. How near depends on how widely the
/// column's values are spread, and this chooses the way that spread is measured.</para>
/// </remarks>
public enum SoftTreeSpread
{
    /// <summary>
    /// The standard deviation of the column in the training data. A few extreme values make it larger, and so the
    /// blending softer.
    /// </summary>
    StandardDeviation = 0,

    /// <summary>
    /// The distance between the 25th and the 75th percentile, divided by 1.349 so that it equals the standard deviation
    /// for normal data. Extreme values hardly affect it. A column where it is 0 uses its standard deviation instead.
    /// </summary>
    InterquartileRange = 1,
}
