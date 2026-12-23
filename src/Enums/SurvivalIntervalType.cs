namespace AiDotNet.Enums;

/// <summary>
/// How the confidence limits of a Kaplan-Meier survival curve are computed from Greenwood's variance.
/// </summary>
/// <remarks>
/// <para>
/// Each type assumes that a different function of the survival probability is normally distributed, puts the limits around
/// that, and turns them back into probabilities. They agree for many subjects and differ for few.
/// </para>
/// <para><b>For Beginners:</b> Keep <see cref="LogLog"/>. It behaves well with few subjects and never leaves the range from
/// 0 to 1. Choose another type only to match results from other software.</para>
/// </remarks>
public enum SurvivalIntervalType
{
    /// <summary>
    /// log(-log S), also called the exponential Greenwood formula: the only formula of lifelines and
    /// scikit-survival, <c>conf.type = "log-log"</c> in R.
    /// </summary>
    LogLog,

    /// <summary>
    /// log S: the default of R <c>survival::survfit</c>. The upper limit is cut off at 1.
    /// </summary>
    Log,

    /// <summary>
    /// log(S / (1 - S)): <c>conf.type = "logit"</c> in R.
    /// </summary>
    Logit,

    /// <summary>
    /// The arcsine of the square root of S: <c>conf.type = "arcsin"</c> in R.
    /// </summary>
    ArcSine,

    /// <summary>
    /// S itself, the textbook formula. The limits are cut off at 0 and 1, and are too narrow with few subjects.
    /// </summary>
    Plain
}
