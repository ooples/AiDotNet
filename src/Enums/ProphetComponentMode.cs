namespace AiDotNet.Enums;

/// <summary>
/// How a seasonality, holiday or regressor of a <see cref="AiDotNet.TimeSeries.ProphetModel{T, TInput, TOutput}"/> combines with the trend.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Additive means "100 more sales every December"; multiplicative means "20% more sales every December", so the effect grows with the trend.</para>
/// </remarks>
public enum ProphetComponentMode
{
    /// <summary>The effect is added to the trend.</summary>
    Additive = 0,

    /// <summary>The effect is a share of the trend.</summary>
    Multiplicative = 1,
}
