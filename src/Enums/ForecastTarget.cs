namespace AiDotNet.Enums;

/// <summary>
/// What a forecasting network learns of a series.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A network can learn the next values themselves, or how far they are from the last value it
/// sees. The second helps with a series that leaves the range it had in training, such as one that keeps rising: the
/// network then has to know only the usual changes, not levels it never saw.</para>
/// </remarks>
public enum ForecastTarget
{
    /// <summary>The values of the series.</summary>
    Value,

    /// <summary>
    /// The distance from the last value the network reads: that value is subtracted from what the network reads and
    /// learns, and added back to every forecast.
    /// </summary>
    ChangeFromLastValue,
}
