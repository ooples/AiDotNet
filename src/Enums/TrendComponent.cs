namespace AiDotNet.Enums;

/// <summary>
/// Whether a series has a trend, and how the trend combines with its level.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> An additive trend adds the same amount every step ("20 more sales each month"); a
/// multiplicative one multiplies by the same factor ("2% more sales each month").</para>
/// </remarks>
public enum TrendComponent
{
    /// <summary>No trend: forecasts stay at the last level.</summary>
    None = 0,

    /// <summary>The level changes by a fixed amount each step.</summary>
    Additive = 1,

    /// <summary>The level changes by a fixed ratio each step. The series must stay above zero.</summary>
    Multiplicative = 2,
}
