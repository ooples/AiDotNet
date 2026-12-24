using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.NelsonAalenEstimator{T}"/>, the Nelson-Aalen estimate of the cumulative hazard.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Identify the event column and choose the output with <see cref="SurvivalModelOptions.PredictionType"/>.
/// Use <see cref="SurvivalModelOptions.PredictionTime"/> for a probability at a given time or
/// <see cref="SurvivalModelOptions.PredictionSurvivalShare"/> for the time at which a given fraction remains event-free.
/// </para>
/// <para>The estimator accumulates one hazard increment per distinct event time and has no fitted feature coefficients.</para>
/// <para><b>Reference:</b> Aalen (1978), <see href="https://doi.org/10.1214/aos/1176344247">Nonparametric Inference for a Family of Counting Processes</see>.</para>
/// </remarks>
[NoPaperDefaults(
    "The full text of Aalen (1978) was unavailable for verification. Event column and prediction settings belong to the AiDotNet interface.")]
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
