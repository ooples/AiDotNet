namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// Which observations the Hodrick-Prescott filter uses for the trend at a point in time.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> To describe the past, use all observations. To test a forecast or a trading rule, use only what
/// was known at each time, or the test knows the future.</para>
/// </remarks>
public enum HodrickPrescottAlgorithmType
{
    /// <summary>
    /// The filter of Hodrick and Prescott: every trend value uses the whole series.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This gives the smoothest trend. The last values change when new observations arrive.</para>
    /// </remarks>
    TwoSided,

    /// <summary>
    /// Every trend value uses only the observations up to its time (Stock and Watson, 1999): it is the last trend value that
    /// the two-sided filter gives for that part of the series.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> New observations never change earlier values. In exchange, the trend is less smooth and
    /// follows turning points later. The first two values are the observations themselves.</para>
    /// </remarks>
    OneSided
}
