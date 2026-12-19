namespace AiDotNet.Enums;

/// <summary>
/// How the Cox partial likelihood treats subjects whose events happen at the same time.
/// </summary>
/// <remarks>
/// <para>
/// With d tied events at one time, Breslow (1974) gives each of them the whole risk set as its denominator. Efron
/// (1977) removes the tied subjects' average risk weight step by step: the l-th of the d events (l = 0..d-1) uses
/// the risk-set sum minus l/d of the tied subjects' sum. Efron is closer to the exact (discrete) likelihood when
/// there are many ties and is the default of R <c>survival::coxph</c> and lifelines <c>CoxPHFitter</c>; statsmodels
/// <c>PHReg</c> defaults to Breslow. Without tied event times the two are the same.
/// </para>
/// <para><b>For Beginners:</b> When several people have the event at the same recorded time, the model has to
/// guess in which order they happened. Breslow takes a simple shortcut; Efron averages over the orders and is
/// usually more accurate. Pick <see cref="Breslow"/> only to reproduce results from software that uses it.</para>
/// </remarks>
public enum CoxTieMethod
{
    /// <summary>
    /// Efron's approximation (the default in R survival and lifelines).
    /// </summary>
    Efron,

    /// <summary>
    /// Breslow's approximation (the default in statsmodels PHReg).
    /// </summary>
    Breslow
}
