using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.NelsonAalenEstimator{T}"/>, the Nelson-Aalen estimate of the cumulative hazard.
/// </summary>
/// <remarks>
/// <para><b>Reference:</b> Aalen (1978), <see href="https://doi.org/10.1214/aos/1176344247">Nonparametric Inference for a Family of Counting Processes</see>. The full text was unavailable.</para>
/// <para>This nonparametric estimator fits a single curve for the cohort with one cumulative hazard value per
/// distinct event time. It fits no feature coefficients.</para>
/// <para><b>For Beginners:</b> Identify observed events with <see cref="SurvivalModelOptions.EventColumn"/> or
/// <see cref="SurvivalModelOptions.EventColumnName"/>. Choose the output with <see cref="SurvivalModelOptions.PredictionType"/>.
/// Use <see cref="SurvivalModelOptions.PredictionTime"/> for a probability at a particular time or
/// <see cref="SurvivalModelOptions.PredictionSurvivalShare"/> for the time when a chosen share remains event-free.</para>
/// </remarks>
[NoPaperDefaults(
    "Aalen 1978: the full text was not accessible. AiDotNet selects the event-column and prediction settings for its data and output interfaces.")]
public class NelsonAalenEstimatorOptions : SurvivalModelOptions
{
    /// <summary>Creates the default settings.</summary>
    public NelsonAalenEstimatorOptions()
    {
    }

    /// <summary>Creates a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public NelsonAalenEstimatorOptions(NelsonAalenEstimatorOptions other)
        : base(other)
    {
    }
}
