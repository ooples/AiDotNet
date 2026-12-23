namespace AiDotNet.Finance.Risk;

/// <summary>
/// The outcome of Kupiec's proportion-of-failures test: did losses exceed the predicted value at risk as often as they should?
/// </summary>
/// <remarks>
/// <para>
/// Kupiec 1995, "Techniques for Verifying the Accuracy of Risk Measurement Models", Journal of Derivatives 3(2). With
/// <c>x</c> exceptions in <c>n</c> observations and an expected rate <c>p</c>, the statistic is
/// <c>-2 ln[(1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x)]</c>, which follows a chi-square distribution with one degree of freedom
/// when the model is right.
/// </para>
/// <para>
/// <b>For Beginners:</b> A 95% value at risk should be exceeded in about 5 of 100 cases. Three or eight may still be chance.
/// The test tells how surprising the count is: a <see cref="PValue"/> below the significance level means the model
/// is probably wrong. A model that passes isn't proven right.
/// </para>
/// </remarks>
public sealed class KupiecTestResult
{
    internal KupiecTestResult(int observations, int exceptions, double expectedRate, double significanceLevel)
    {
        if (observations <= 0) throw new ArgumentOutOfRangeException(nameof(observations));
        if (exceptions < 0 || exceptions > observations) throw new ArgumentOutOfRangeException(nameof(exceptions));
        if (!(expectedRate > 0 && expectedRate < 1)) throw new ArgumentOutOfRangeException(nameof(expectedRate));
        if (!(significanceLevel > 0 && significanceLevel < 1))
            throw new ArgumentOutOfRangeException(nameof(significanceLevel), significanceLevel, "Must be between 0 and 1.");
        Observations = observations;
        Exceptions = exceptions;
        ExpectedRate = expectedRate;
        SignificanceLevel = significanceLevel;
        double rate = (double)exceptions / observations;
        Statistic = Math.Max(0.0, 2 * (LogLikelihood(rate) - LogLikelihood(expectedRate)));
        PValue = Helpers.StatisticalSpecialFunctions.Erfc(Math.Sqrt(Statistic / 2));

        // 0 * ln(0) counts as 0.
        double LogLikelihood(double p)
            => (exceptions > 0 ? exceptions * Math.Log(p) : 0) + (exceptions < observations ? (observations - exceptions) * Math.Log(1 - p) : 0);
    }

    /// <summary>Gets the number of losses that were compared with a prediction.</summary>
    public int Observations { get; }

    /// <summary>Gets how many losses were larger than the prediction.</summary>
    public int Exceptions { get; }

    /// <summary>Gets the share of losses that should be larger: 1 minus the confidence level.</summary>
    public double ExpectedRate { get; }

    /// <summary>Gets the likelihood-ratio statistic. 0 means that the count is exactly as expected.</summary>
    public double Statistic { get; }

    /// <summary>Gets the probability of a statistic at least this large when the model is right.</summary>
    public double PValue { get; }

    /// <summary>Gets the level below which <see cref="PValue"/> rejects the model.</summary>
    public double SignificanceLevel { get; }

    /// <summary>Gets whether the test rejects the model.</summary>
    public bool IsRejected => PValue < SignificanceLevel;
}
