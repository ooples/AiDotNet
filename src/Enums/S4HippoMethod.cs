namespace AiDotNet.Enums;

/// <summary>
/// The HiPPO matrix an S4 state space model starts from (Gu et al., "HiPPO: Recurrent Memory with Optimal
/// Polynomial Projections", NeurIPS 2020; Gu, Goel and Re, "Efficiently Modeling Long Sequences with Structured
/// State Spaces", ICLR 2022).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> HiPPO fixes how the state summarizes the history it has seen. LegS, the S4 default,
/// weights all of the history equally; the others suit a fixed window, an exponentially fading past, or periodic
/// signals.
/// </para>
/// </remarks>
public enum S4HippoMethod
{
    /// <summary>Scaled Legendre (LegS): uniform weight over the whole history. The S4 default.</summary>
    LegS,

    /// <summary>Translated Legendre (LegT): uniform weight over a sliding window. Needs a rank-2 correction.</summary>
    LegT,

    /// <summary>Translated Laguerre (LagT): exponentially decaying weight on the past.</summary>
    LagT,

    /// <summary>Translated Fourier (FouT): a sine and cosine basis over a sliding window. Needs an even state size.</summary>
    Fourier,
}
