using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.NelsonAalenEstimator{T}"/>, the Nelson-Aalen estimate of the cumulative hazard.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This estimate is computed directly from the data, so only the shared settings that say where the events are apply.
/// </para>
/// </remarks>
[NoPaperDefaults(
    "Aalen 1978: the full text was not accessible, so it was not checked. The only settings here say where the events are in the data.")]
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
