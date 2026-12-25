namespace AiDotNet.Enums;

/// <summary>The distribution of the target of a generalized additive model.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> Pick the one that fits what you predict: any number (Normal), a count (Poisson), a positive
/// amount (Gamma or InverseGaussian), or yes and no as 1 and 0 (Binomial).
/// </para>
/// </remarks>
public enum AdditiveModelDistribution
{
    /// <summary>Any real value with the same spread everywhere.</summary>
    Normal,

    /// <summary>Counts or rates of 0 or more, whose variance equals their mean.</summary>
    Poisson,

    /// <summary>Positive values whose variance grows with the square of the mean.</summary>
    Gamma,

    /// <summary>Positive values whose variance grows with the cube of the mean.</summary>
    InverseGaussian,

    /// <summary>0 or 1, or a proportion in between. The model predicts the probability of 1.</summary>
    Binomial,
}
