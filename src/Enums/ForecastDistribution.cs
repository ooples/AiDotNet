namespace AiDotNet.Enums;

/// <summary>
/// The probability distribution a forecaster outputs for every future value.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A plain forecast is one number. A forecaster with a distribution also learns how uncertain that
/// number is, so it can answer questions such as "which value will not be exceeded 90% of the time?".
/// </para>
/// </remarks>
public enum ForecastDistribution
{
    /// <summary>No distribution: one value per step.</summary>
    None = 0,

    /// <summary>Student's t: like the normal distribution, but large surprises are more likely.</summary>
    StudentT = 1,

    /// <summary>The normal (Gaussian) distribution.</summary>
    Normal = 2,

    /// <summary>The negative binomial distribution, for counts: whole numbers of at least 0.</summary>
    NegativeBinomial = 3,
}
