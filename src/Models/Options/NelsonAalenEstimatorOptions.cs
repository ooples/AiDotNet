using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.NelsonAalenEstimator{T}"/>, the Nelson-Aalen estimate of the cumulative hazard.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This estimate is computed directly from the data. Its own settings choose how equal times count, and the confidence limits.
/// </para>
/// </remarks>
[NoPaperDefaults(
    "Aalen 1978: the full text was not accessible, so it was not checked. The confidence settings follow lifelines, the tie method scikit-survival.")]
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
        Ties = other.Ties;
        ConfidenceLevel = other.ConfidenceLevel;
        ConfidenceIntervalType = other.ConfidenceIntervalType;
    }

    /// <summary>
    /// Gets or sets how events that happen at the same time add to the hazard.
    /// </summary>
    /// <value><see cref="NelsonAalenTieMethod.AllAtOnce"/> by default, as in scikit-survival. lifelines uses the other method.</value>
    public NelsonAalenTieMethod Ties { get; set; } = NelsonAalenTieMethod.AllAtOnce;

    /// <summary>
    /// Gets or sets how sure the confidence limits are, as a share.
    /// </summary>
    /// <value>0.95 by default, for 95% limits. Above 0 and below 1.</value>
    /// <remarks>
    /// <para>
    /// The limits hold for each time on its own, not for the whole curve at once. Changing this needs no new training.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> If you repeated the study many times, about 95 of 100 such intervals would contain the true
    /// value. A higher level gives wider limits.
    /// </para>
    /// </remarks>
    public double ConfidenceLevel { get; set; } = 0.95;

    /// <summary>
    /// Gets or sets the formula of the confidence limits.
    /// </summary>
    /// <value><see cref="HazardIntervalType.Log"/> by default, as in lifelines.</value>
    public HazardIntervalType ConfidenceIntervalType { get; set; } = HazardIntervalType.Log;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();

        RequireConfidenceLevel(ConfidenceLevel, nameof(ConfidenceLevel));
        if (!Enum.IsDefined(typeof(HazardIntervalType), ConfidenceIntervalType))
        {
            throw new ArgumentOutOfRangeException(nameof(ConfidenceIntervalType), ConfidenceIntervalType, "Unknown interval type.");
        }

        if (!Enum.IsDefined(typeof(NelsonAalenTieMethod), Ties))
        {
            throw new ArgumentOutOfRangeException(nameof(Ties), Ties, "Unknown tie method.");
        }
    }
}
