namespace AiDotNet.Enums;

/// <summary>
/// How a forecaster scales each series of the input window before the network, and its forecast afterwards.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Series can live on very different scales, such as a price near 5 and another near 5000. Scaling
/// each one by its own recent values lets one network handle both. The scaling is undone on the forecast.
/// </para>
/// </remarks>
public enum ForecastInputScaling
{
    /// <summary>Subtract the window's mean and divide by its standard deviation.</summary>
    StandardDeviation = 0,

    /// <summary>Divide by the window's mean absolute value, without a shift. Suits counts.</summary>
    MeanAbsolute = 1,

    /// <summary>Use the values as they are.</summary>
    None = 2,
}
