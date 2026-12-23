using AiDotNet.Enums;
using Newtonsoft.Json;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings every survival model shares: which column of the training data says whether the event happened, and what
/// <c>Predict</c> returns, and the times that scores look at.
/// </summary>
/// <remarks>
/// <para>
/// The event column is used by <c>Train(x, y)</c>, where <c>y</c> holds the times. Events passed separately, as in
/// <c>Build(features, times, events)</c> or <c>FitSurvival(x, times, events)</c>, are used as they are.
/// </para>
/// <para>
/// <b>For Beginners:</b> Survival data says how long each subject was followed and whether the event was seen in that
/// time. This tells the model where to find the second part.
/// </para>
/// </remarks>
public class SurvivalModelOptions : ModelOptions
{
    private int? _eventColumn;

    /// <summary>Creates the default settings: the first column holds the events.</summary>
    public SurvivalModelOptions()
    {
    }

    /// <summary>Creates a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public SurvivalModelOptions(SurvivalModelOptions other)
        : base(other)
    {
        _eventColumn = other._eventColumn;
        EventColumnSpecified = other.EventColumnSpecified;
        EventColumnName = other.EventColumnName;
        PredictionType = other.PredictionType;
        PredictionTime = other.PredictionTime;
        PredictionSurvivalShare = other.PredictionSurvivalShare;
        ScoringTruncationTime = other.ScoringTruncationTime;
        ScoringTimes = (double[]?)other.ScoringTimes?.Clone();
    }

    /// <summary>
    /// Gets or sets the column of <c>x</c> that holds the events, counted from 0.
    /// </summary>
    /// <value>0, the first column, by default. Null means that every event happened, so no column is read.</value>
    /// <remarks>
    /// <para>
    /// The column holds 1 where the event was observed and 0 where the subject was censored. Anything else is
    /// refused. A 0/1 feature in this column can't be told apart from events, so check the layout of your data.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> "Censored" means the study ended, or the subject left, before the event was seen. Use null
    /// only when you saw the event for every subject.
    /// </para>
    /// </remarks>
    public int? EventColumn
    {
        get => EventColumnSpecified ? _eventColumn : 0;
        set
        {
            _eventColumn = value;
            EventColumnSpecified = true;
        }
    }

    /// <summary>
    /// Whether <see cref="EventColumn"/> was set, so that its default doesn't contradict <see cref="EventColumnName"/>.
    /// </summary>
    /// <remarks>
    /// Json.NET leaves <see cref="EventColumn"/> out while this is false and sets it when it reads the column: it looks
    /// for a member with this exact name, so renaming it would break that.
    /// </remarks>
    [JsonIgnore]
    internal bool EventColumnSpecified { get; set; }

    /// <summary>
    /// Gets or sets the name of the column of <c>x</c> that holds the events.
    /// </summary>
    /// <value>Null by default: <see cref="EventColumn"/> decides.</value>
    /// <remarks>
    /// The name is looked up in the model's <c>FeatureNames</c>, which must then name every column of <c>x</c>, the
    /// event column included. If <see cref="EventColumn"/> is set too, both must mean the same column.
    /// </remarks>
    public string? EventColumnName { get; set; }

    /// <summary>
    /// Gets or sets what <c>Predict</c> returns.
    /// </summary>
    /// <value><see cref="SurvivalPredictionType.SurvivalTime"/>, the median survival time, by default.</value>
    /// <remarks>
    /// <para>
    /// The survival curve itself comes from <c>PredictSurvivalProbability</c>, whatever this is.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> With the default, a prediction is in the same unit as the times you trained with. Choose the
    /// risk to rank subjects, or the survival probability to ask how many are still without the event at one time.
    /// </para>
    /// </remarks>
    public SurvivalPredictionType PredictionType { get; set; } = SurvivalPredictionType.SurvivalTime;

    /// <summary>
    /// Gets or sets the time for which <c>Predict</c> returns the survival probability.
    /// </summary>
    /// <value>
    /// Null by default. Needed with <see cref="SurvivalPredictionType.SurvivalProbability"/>, and refused without it.
    /// </value>
    public double? PredictionTime { get; set; }

    /// <summary>
    /// Gets or sets the share for which <c>Predict</c> returns the survival time: the part of such subjects that has
    /// <b>not</b> had the event yet at that time.
    /// </summary>
    /// <value>0.5, the median, by default. Above 0 and below 1.</value>
    /// <remarks>
    /// <para>
    /// This is p of <c>predict_percentile</c> in lifelines. A high share gives an early time: at 0.9, 10% have had the
    /// event. A low share gives a late one: at 0.1, 90% have. If the curve never comes down to the share, the time is
    /// infinite. It is used with <see cref="SurvivalPredictionType.SurvivalTime"/> only, and any other value than 0.5 is
    /// refused without it. <c>PredictMedianSurvivalTime</c> always uses 0.5.
    /// </para>
    /// </remarks>
    public double PredictionSurvivalShare { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the time up to which events count in Uno's concordance index.
    /// </summary>
    /// <value>
    /// Null by default: all events count that the censoring of the training data allows a weight for.
    /// </value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Near the end of a study few subjects are left, so late events get very large weights. A limit
    /// before the end makes the score steadier.
    /// </para>
    /// </remarks>
    public double? ScoringTruncationTime { get; set; }

    /// <summary>
    /// Gets or sets the times at which the integrated Brier score and the time-dependent AUC look at the predictions.
    /// </summary>
    /// <value>Null by default: the event times of the training data inside the follow-up of the scored rows.</value>
    /// <remarks>
    /// <para>
    /// The integrated Brier score needs at least two different times. Every time must lie inside the follow-up of the rows
    /// you score.
    /// </para>
    /// </remarks>
    public double[]? ScoringTimes { get; set; }

    /// <summary>
    /// Checks the settings.
    /// </summary>
    /// <exception cref="ArgumentException">A setting is out of range, or two settings contradict each other.</exception>
    public virtual void Validate()
    {
        if (EventColumn < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(EventColumn), EventColumn,
                "EventColumn is a column number counted from 0, or null if every event happened.");
        }

        ValidatePrediction();
        ValidateScoring();

        if (EventColumnName is null) return;

        if (string.IsNullOrWhiteSpace(EventColumnName))
        {
            throw new ArgumentException("EventColumnName is empty. Name a column, or use null for none.",
                nameof(EventColumnName));
        }

        if (EventColumn is null)
        {
            throw new ArgumentException(
                $"EventColumn is null, which means that every event happened, but EventColumnName is " +
                $"'{EventColumnName}'. Set only one of them.",
                nameof(EventColumnName));
        }
    }

    private void ValidatePrediction()
    {
        if (!Enum.IsDefined(typeof(SurvivalPredictionType), PredictionType))
        {
            throw new ArgumentOutOfRangeException(nameof(PredictionType), PredictionType, "Unknown prediction type.");
        }

        if (!(PredictionSurvivalShare > 0.0 && PredictionSurvivalShare < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(PredictionSurvivalShare), PredictionSurvivalShare,
                "PredictionSurvivalShare is the share still without the event: above 0 and below 1.");
        }

        if (PredictionType != SurvivalPredictionType.SurvivalTime && PredictionSurvivalShare != 0.5)
        {
            throw new ArgumentException(
                $"PredictionSurvivalShare is only used when PredictionType is SurvivalTime, but it is {PredictionType}.",
                nameof(PredictionSurvivalShare));
        }

        if (PredictionType != SurvivalPredictionType.SurvivalProbability)
        {
            if (PredictionTime is not null)
            {
                throw new ArgumentException(
                    $"PredictionTime is only used when PredictionType is SurvivalProbability, but it is {PredictionType}.",
                    nameof(PredictionTime));
            }

            return;
        }

        if (PredictionTime is not double time)
        {
            throw new ArgumentException(
                "PredictionType is SurvivalProbability, so set PredictionTime to the time you want the probability for.",
                nameof(PredictionTime));
        }

        RequirePositiveTime(time, nameof(PredictionTime));
    }

    private void ValidateScoring()
    {
        if (ScoringTruncationTime is double limit)
        {
            RequirePositiveTime(limit, nameof(ScoringTruncationTime));
        }

        if (ScoringTimes is null) return;

        if (ScoringTimes.Length == 0)
        {
            throw new ArgumentException("ScoringTimes is empty. Name at least one time, or use null.", nameof(ScoringTimes));
        }

        foreach (double time in ScoringTimes)
        {
            RequirePositiveTime(time, nameof(ScoringTimes));
        }
    }

    private protected static void RequireConfidenceLevel(double level, string setting)
    {
        if (!(level > 0.0 && level < 1.0))
        {
            throw new ArgumentOutOfRangeException(setting, level, $"{setting} must be above 0 and below 1, such as 0.95.");
        }
    }

    private protected static void RequirePenalty(double penalty, string setting)
    {
        if (double.IsNaN(penalty) || double.IsInfinity(penalty) || penalty < 0.0)
        {
            throw new ArgumentOutOfRangeException(setting, penalty, $"{setting} must be 0 or a positive number.");
        }
    }

    private static void RequirePositiveTime(double time, string setting)
    {
        if (double.IsNaN(time) || double.IsInfinity(time) || time <= 0.0)
        {
            throw new ArgumentOutOfRangeException(setting, time, $"{setting} must be positive and finite.");
        }
    }
}
