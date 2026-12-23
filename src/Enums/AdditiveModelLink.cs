namespace AiDotNet.Enums;

/// <summary>What the sum of a generalized additive model's effects stands for.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> With the identity link the effects add up to the prediction itself. With the log link they
/// add up to its logarithm, so each effect multiplies the prediction. With the logit link they add up to the log-odds.
/// </para>
/// </remarks>
public enum AdditiveModelLink
{
    /// <summary>
    /// Identity for the normal distribution, logit for the binomial and log for the others.
    /// </summary>
    Automatic,

    /// <summary>The mean itself.</summary>
    Identity,

    /// <summary>The logarithm of the mean.</summary>
    Log,

    /// <summary>The log-odds of the mean. For the binomial distribution only.</summary>
    Logit,

    /// <summary>One divided by the mean.</summary>
    Inverse,
}
