namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// Whether SEATS works on the logarithms of a series.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Choose Log when the seasonal swings grow with the level of the series, as they do for most sales
/// and economic data. Auto decides with a test.</para>
/// </remarks>
public enum SEATSTransformation
{
    /// <summary>
    /// The series itself. It is the sum of its components.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> "In December we sell 500 more."</para></remarks>
    None,

    /// <summary>
    /// The logarithms. The series is the product of its components, and all values must be positive.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> "In December we sell 20% more."</para></remarks>
    Log,

    /// <summary>
    /// Logarithms, unless the ARIMA model fits clearly better without them. A series with values of 0 or below never gets them.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> Use this when a chart of the data doesn't tell.</para></remarks>
    Auto
}
