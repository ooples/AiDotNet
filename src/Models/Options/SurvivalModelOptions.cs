using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>Settings shared by the survival models.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> These settings say at which times, and by which rules, a survival model is scored on new
/// subjects. The defaults suit most data.</para>
/// </remarks>
public class SurvivalModelOptions : ModelOptions
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public SurvivalModelOptions()
    {
    }

    /// <summary>Initializes a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public SurvivalModelOptions(SurvivalModelOptions other)
        : base(other)
    {
        ScoringTimes = other.ScoringTimes is null ? null : (double[])other.ScoringTimes.Clone();
        ScoringTruncationTime = other.ScoringTruncationTime;
        CensoringWeightTies = other.CensoringWeightTies;
    }

    /// <summary>
    /// Gets or sets the times at which the integrated Brier score and the time-dependent AUC compare the predictions
    /// with what happened.
    /// </summary>
    /// <value>Null (the default) takes every event time of the scored subjects before the end of their follow-up.</value>
    public double[]? ScoringTimes { get; set; }

    /// <summary>
    /// Gets or sets the time tau that limits Uno's concordance index: only events before it count.
    /// </summary>
    /// <value>Null (the default) counts every event.</value>
    /// <remarks>
    /// Choose a time at which subjects are still under observation. Few subjects are left near the end of a study, so
    /// events there have large weights and make the index less certain.
    /// </remarks>
    public double? ScoringTruncationTime { get; set; }

    /// <summary>
    /// Gets or sets the censoring weight of an event that shares its time with a censoring.
    /// </summary>
    /// <value>The default is <see cref="Enums.CensoringWeightTies.BeforeCensoring"/>.</value>
    /// <remarks>
    /// The papers (Graf et al. 1999; Uno et al. 2007 and 2011) print <see cref="Enums.CensoringWeightTies.AtCensoring"/>,
    /// which gives events at such shared times larger weights; without shared times both settings give the same scores.
    /// </remarks>
    public CensoringWeightTies CensoringWeightTies { get; set; } = CensoringWeightTies.BeforeCensoring;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting has a value that can't be used.</exception>
    public virtual void Validate()
    {
        if (ScoringTimes is not null)
        {
            if (ScoringTimes.Length == 0)
            {
                throw new ArgumentException(
                    "ScoringTimes is empty. Give at least one time, or null for the event times of the scored subjects.",
                    nameof(ScoringTimes));
            }

            foreach (double time in ScoringTimes)
            {
                if (double.IsNaN(time) || double.IsInfinity(time) || time < 0)
                {
                    throw new ArgumentOutOfRangeException(nameof(ScoringTimes), time,
                        "Every scoring time must be a finite number that is not negative.");
                }
            }
        }

        if (ScoringTruncationTime is double limit && (double.IsNaN(limit) || double.IsInfinity(limit) || limit <= 0))
        {
            throw new ArgumentOutOfRangeException(nameof(ScoringTruncationTime), limit,
                "The truncation time must be a finite number above zero, or null for none.");
        }

        if (CensoringWeightTies != CensoringWeightTies.BeforeCensoring
            && CensoringWeightTies != CensoringWeightTies.AtCensoring)
        {
            throw new ArgumentOutOfRangeException(nameof(CensoringWeightTies), CensoringWeightTies,
                "Unknown rule for censoring weights.");
        }
    }
}
