using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.KaplanMeierEstimator{T}"/>, the Kaplan-Meier estimate of the survival curve.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Identify the event column and choose the output with <see cref="SurvivalModelOptions.PredictionType"/>.
/// Use <see cref="SurvivalModelOptions.PredictionTime"/> for a probability at a given time or
/// <see cref="SurvivalModelOptions.PredictionSurvivalShare"/> for the time at which a given fraction remains event-free.
/// </para>
/// <para>The product-limit estimate has one survival step per distinct event time and no fitted feature coefficients.</para>
/// <para><b>Reference:</b> Kaplan and Meier (1958), <see href="https://doi.org/10.2307/2281868">Nonparametric Estimation from Incomplete Observations</see>.</para>
/// </remarks>
[NoPaperDefaults(
    "Kaplan and Meier (1958) was checked in full. Event column and prediction settings belong to the AiDotNet interface.")]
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
