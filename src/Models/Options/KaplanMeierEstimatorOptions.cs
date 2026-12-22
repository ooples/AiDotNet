namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.KaplanMeierEstimator{T}"/>, the Kaplan-Meier estimate of the survival curve.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This estimate is computed directly from the data, so only the shared settings that say where the events are apply.
/// </para>
/// </remarks>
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
