using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.KaplanMeierEstimator{T}"/>, the Kaplan-Meier estimate of the survival curve.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This estimate is computed directly from the data. Its own settings only choose its confidence limits.
/// </para>
/// </remarks>
[NoPaperDefaults(
    "Kaplan and Meier 1958, full text searched: the paper has no counterpart to the settings that say where the events are. The confidence settings follow lifelines.")]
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
        ConfidenceLevel = other.ConfidenceLevel;
        ConfidenceIntervalType = other.ConfidenceIntervalType;
    }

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
    /// <value><see cref="SurvivalIntervalType.LogLog"/> by default, as in lifelines.</value>
    public SurvivalIntervalType ConfidenceIntervalType { get; set; } = SurvivalIntervalType.LogLog;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();

        RequireConfidenceLevel(ConfidenceLevel, nameof(ConfidenceLevel));
        if (!Enum.IsDefined(typeof(SurvivalIntervalType), ConfidenceIntervalType))
        {
            throw new ArgumentOutOfRangeException(nameof(ConfidenceIntervalType), ConfidenceIntervalType, "Unknown interval type.");
        }
    }
}
