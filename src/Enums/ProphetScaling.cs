namespace AiDotNet.Enums;

/// <summary>
/// How a <see cref="AiDotNet.TimeSeries.ProphetModel{T, TInput, TOutput}"/> scales the series before fitting it.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The scaling decides what the prior scales are measured against. The default suits most series; choose MinMax for a series that varies little compared with its level, such as values between 10,000 and 10,010.</para>
/// </remarks>
public enum ProphetScaling
{
    /// <summary>Divide by the largest absolute value.</summary>
    AbsMax = 0,

    /// <summary>Map the smallest value to 0 and the largest to 1.</summary>
    MinMax = 1,
}
