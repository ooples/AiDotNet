namespace AiDotNet.Enums;

/// <summary>
/// How an S4 layer turns its continuous-time state space model into the discrete one it runs over a sequence.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> S4 is defined in continuous time, but a sequence arrives in steps of size dt.
/// Bilinear (the S4 default) is the trapezoidal rule; zero-order hold assumes the input is constant across each
/// step and uses the exact matrix exponential.
/// </para>
/// </remarks>
public enum S4Discretization
{
    /// <summary>Bilinear (Tustin) transform: A' = (I - dt/2 A)^-1 (I + dt/2 A), B' = (I - dt/2 A)^-1 dt B. The S4 default.</summary>
    Bilinear,

    /// <summary>Zero-order hold: A' = exp(dt A), B' = A^-1 (exp(dt A) - I) B.</summary>
    ZOH,
}
