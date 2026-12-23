namespace AiDotNet.Enums;

/// <summary>
/// How the Nelson-Aalen estimate treats events that happen at the same time.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> If 2 of 10 subjects have the event on the same day, either both count at once (2/10), or one
/// just before the other (1/10 + 1/9). The second fits data whose times were only rounded to the same day.</para>
/// </remarks>
public enum NelsonAalenTieMethod
{
    /// <summary>
    /// All d events at a time count at once: d/n, with the variance d/n^2. The default of scikit-survival, and of R
    /// <c>survival::survfit</c> with <c>ctype = 1</c>.
    /// </summary>
    AllAtOnce,

    /// <summary>
    /// One event after the other: 1/n + 1/(n-1) + ... for the d events, with the variance 1/n^2 + 1/(n-1)^2 + ... The
    /// default of lifelines, and <c>ctype = 2</c> in R (Fleming and Harrington 1984).
    /// </summary>
    OneAfterAnother
}
