namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// The variants of empirical mode decomposition (EMD).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> EMD splits a series into oscillations of different speed. When a fast oscillation comes and goes, the
/// plain method can mix it with a slow one; the ensemble variants prevent that with added noise.</para>
/// </remarks>
public enum EMDAlgorithmType
{
    /// <summary>The original method of Huang et al. (1998).</summary>
    /// <remarks><para><b>For Beginners:</b> Fast and without randomness. Try it first.</para></remarks>
    Standard,

    /// <summary>The mean of the results for many copies of the series with noise added (EEMD, Wu and Huang 2009).</summary>
    /// <remarks>
    /// <para>The trend is what the averaged oscillations leave of the series. It differs from the one of PyEMD's EEMD, which
    /// averages the oscillations together with what is left of other copies.</para>
    /// <para><b>For Beginners:</b> Separates oscillations better and takes longer. A little of the noise stays in the
    /// result.</para>
    /// </remarks>
    Ensemble,

    /// <summary>The ensemble method that averages after each oscillation (CEEMDAN, in the version of Colominas et al. 2014).</summary>
    /// <remarks><para><b>For Beginners:</b> Like Ensemble, but with fewer spurious oscillations.</para></remarks>
    CompleteEnsemble,

    /// <summary>The method for several series at once (Rehman and Mandic 2010).</summary>
    /// <remarks><para><b>For Beginners:</b> Finds the same oscillations in series that belong together, such as several sensors of one
    /// machine.</para></remarks>
    Multivariate
}
