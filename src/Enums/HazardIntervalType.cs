namespace AiDotNet.Enums;

/// <summary>
/// How the confidence limits of a Nelson-Aalen cumulative hazard are computed from its variance.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Keep <see cref="Log"/>. Its limits are never negative. Choose another type only to match
/// results from other software.</para>
/// </remarks>
public enum HazardIntervalType
{
    /// <summary>
    /// log H: the only formula of lifelines.
    /// </summary>
    Log,

    /// <summary>
    /// The arcsine of exp(-H / 2), after Klein and Moeschberger.
    /// </summary>
    ArcSine,

    /// <summary>
    /// H itself, the textbook formula. The lower limit is cut off at 0.
    /// </summary>
    Plain
}
