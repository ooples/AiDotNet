using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.KaplanMeierEstimator{T}"/>, the Kaplan-Meier estimate of the survival curve.
/// </summary>
/// <remarks>
/// <para><b>Reference:</b> Kaplan and Meier (1958), <see href="https://doi.org/10.2307/2281868">Nonparametric Estimation from Incomplete Observations</see>.</para>
/// <para>This nonparametric estimator fits a single curve for the cohort with one survival probability per
/// distinct event time. It fits no feature coefficients.</para>
/// <para><b>For Beginners:</b> Identify observed events with <see cref="SurvivalModelOptions.EventColumn"/> or
/// <see cref="SurvivalModelOptions.EventColumnName"/>. Choose the output with <see cref="SurvivalModelOptions.PredictionType"/>.
/// Use <see cref="SurvivalModelOptions.PredictionTime"/> for a probability at a particular time or
/// <see cref="SurvivalModelOptions.PredictionSurvivalShare"/> for the time when a chosen share remains event-free.</para>
/// </remarks>
[NoPaperDefaults(
    "Kaplan and Meier 1958, full text searched. AiDotNet selects the event-column and prediction settings for its data and output interfaces.")]
public class KaplanMeierEstimatorOptions : SurvivalModelOptions
{
    /// <summary>Creates the default settings.</summary>
    public KaplanMeierEstimatorOptions()
    {
    }

    /// <summary>Creates a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public KaplanMeierEstimatorOptions(KaplanMeierEstimatorOptions other)
        : base(other)
    {
    }
}
