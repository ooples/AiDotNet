namespace AiDotNet.Enums;

/// <summary>
/// How the trend of a <see cref="AiDotNet.TimeSeries.ProphetModel{T, TInput, TOutput}"/> grows.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Linear suits most series. Choose logistic when the series cannot grow past a known limit, such as the number of people in a town, and flat when it has no trend at all.</para>
/// </remarks>
public enum ProphetGrowth
{
    /// <summary>A straight line whose slope may change at the changepoints.</summary>
    Linear = 0,

    /// <summary>An S-shaped curve that levels off at the capacity, which has to be given.</summary>
    Logistic = 1,

    /// <summary>No growth: a constant level.</summary>
    Flat = 2,
}
