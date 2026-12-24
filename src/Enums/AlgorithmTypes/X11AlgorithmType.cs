namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// How X-11 puts a series together from its trend, its season and the irregular rest.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Look at a chart of the data. If the seasonal swings grow with the level of the series, choose
/// MultiplicativeAdjustment. If they stay the same size, choose AdditiveAdjustment. Auto decides with a test.</para>
/// </remarks>
public enum X11AlgorithmType
{
    /// <summary>
    /// The series is the sum of its components.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> "In December we sell 500 more." This one also takes values of 0 and
    /// below.</para></remarks>
    AdditiveAdjustment = 0,

    /// <summary>
    /// The series is the product of its components.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> "In December we sell 20% more." Most economic series behave this way. All values must
    /// be positive.</para></remarks>
    MultiplicativeAdjustment = 1,

    /// <summary>
    /// The logarithm of the series is the sum of the logarithms of its components.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> Close to MultiplicativeAdjustment, but works with averages that a few very small or
    /// large values distort less. All values must be positive.</para></remarks>
    LogAdditiveAdjustment = 2,

    /// <summary>
    /// Multiplicative or additive, whichever an ARIMA model (0,1,1)(0,1,1) of the series supports better.
    /// </summary>
    /// <remarks><para><b>For Beginners:</b> Use this when the chart doesn't tell. A series with values of 0 or below is always
    /// additive.</para></remarks>
    Auto = 3
}
