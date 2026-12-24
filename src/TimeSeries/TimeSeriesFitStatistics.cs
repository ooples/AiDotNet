namespace AiDotNet.TimeSeries;

/// <summary>
/// How well a fitted model explains its training series, penalised for the number of parameters it used.
/// </summary>
/// <remarks>
/// <para>
/// The values are the ones statsmodels reports for the same model on the same series.
/// </para>
/// <para><b>For Beginners:</b> A model with more parameters always fits the training data better, so the fit alone cannot
/// tell you which model to choose. The information criteria (AIC, BIC and their variants) charge for every parameter.
/// Fit several models to the same series and prefer the one with the lowest value.</para>
/// </remarks>
public sealed class TimeSeriesFitStatistics
{
    internal TimeSeriesFitStatistics(double logLikelihood, double aic, double aicc, double bic, double hqic)
    {
        LogLikelihood = logLikelihood;
        Aic = aic;
        Aicc = aicc;
        Bic = bic;
        Hqic = hqic;
    }

    /// <summary>Gets the maximised log-likelihood of the training series.</summary>
    public double LogLikelihood { get; }

    /// <summary>Gets Akaike's information criterion.</summary>
    public double Aic { get; }

    /// <summary>Gets Akaike's information criterion corrected for short series; infinite when the series is too short for it.</summary>
    public double Aicc { get; }

    /// <summary>Gets the Bayesian information criterion.</summary>
    public double Bic { get; }

    /// <summary>Gets the Hannan-Quinn information criterion; not a number for exponential smoothing, where statsmodels defines none.</summary>
    public double Hqic { get; }
}
