using AiDotNet.SurvivalAnalysis;

namespace AiDotNet.Statistics;

/// <summary>
/// How well a survival model ranks and predicts the times of a set of rows, taking censoring into account.
/// </summary>
/// <remarks>
/// <para>
/// A score is null when these rows do not allow it: it is not known who had the event, no two rows can be compared, or no
/// event time lies in their follow-up.
/// </para>
/// <para>
/// <b>For Beginners:</b> Ordinary scores such as R² compare a predicted number with the true one. Here the true time is
/// unknown for everyone who was still without the event at the end, so these scores only use what is known about them.
/// </para>
/// </remarks>
public sealed class SurvivalStats
{
    private readonly Dictionary<MetricType, string> _reasons = new();

    /// <summary>
    /// Initializes scores that could not be calculated.
    /// </summary>
    internal SurvivalStats(string reason)
        : this(_ => throw new InvalidOperationException(reason))
    {
    }

    /// <summary>
    /// Calculates all four scores.
    /// </summary>
    /// <param name="calculate">Calculates one score, or throws an error that says why these rows do not allow it.</param>
    internal SurvivalStats(Func<MetricType, double> calculate)
    {
        ConcordanceIndex = Calculate(calculate, MetricType.ConcordanceIndex);
        IntegratedBrierScore = Calculate(calculate, MetricType.IntegratedBrierScore);
        UnoConcordanceIndex = Calculate(calculate, MetricType.UnoConcordanceIndex);
        TimeDependentAUC = Calculate(calculate, MetricType.TimeDependentAUC);
    }

    /// <summary>
    /// Gets how often the model gives the higher risk to the one of two rows that had the event first.
    /// </summary>
    /// <value>From 0 to 1; higher is better, and 0.5 is no better than chance.</value>
    public double? ConcordanceIndex { get; private set; }

    /// <summary>
    /// Gets the squared error of the predicted survival probabilities, averaged over time.
    /// </summary>
    /// <value>Lower is better; a model that always says 50% scores 0.25.</value>
    public double? IntegratedBrierScore { get; private set; }

    /// <summary>
    /// Gets Uno's concordance index, which does not depend on how many rows are censored.
    /// </summary>
    /// <value>From 0 to 1; higher is better, and 0.5 is no better than chance.</value>
    public double? UnoConcordanceIndex { get; private set; }

    /// <summary>
    /// Gets how well the model tells apart who had the event by a time and who did not, averaged over times.
    /// </summary>
    /// <value>From 0 to 1; higher is better, and 0.5 is no better than chance.</value>
    public double? TimeDependentAUC { get; private set; }

    /// <summary>
    /// Gets 1 minus the concordance index, for code that needs a loss. Rows without an index count as the worst.
    /// </summary>
    internal double Loss => 1.0 - (ConcordanceIndex ?? 0.0);

    /// <summary>
    /// The four scores that apply to survival models.
    /// </summary>
    internal static bool Has(MetricType metric) => metric is MetricType.ConcordanceIndex or MetricType.IntegratedBrierScore
        or MetricType.UnoConcordanceIndex or MetricType.TimeDependentAUC;

    /// <summary>
    /// Returns one score, or null when these rows do not allow it.
    /// </summary>
    internal double? Get(MetricType metric) => metric switch
    {
        MetricType.ConcordanceIndex => ConcordanceIndex,
        MetricType.IntegratedBrierScore => IntegratedBrierScore,
        MetricType.UnoConcordanceIndex => UnoConcordanceIndex,
        MetricType.TimeDependentAUC => TimeDependentAUC,
        _ => throw new ArgumentException($"Metric {metric} is not available in SurvivalStats.", nameof(metric)),
    };

    /// <summary>
    /// Returns one score, or throws an error that says why these rows do not allow it.
    /// </summary>
    internal double Require(MetricType metric) => Get(metric) ?? throw new InvalidOperationException(
        $"{metric} could not be calculated. {(_reasons.TryGetValue(metric, out var reason) ? reason : string.Empty)}");

    /// <summary>
    /// Scores a survival model on rows it has predicted, or returns null for any other model.
    /// </summary>
    /// <remarks>
    /// R², squared error and the other ordinary scores do not apply: a predicted time can be infinite, and the true time of a
    /// censored row is unknown.
    /// </remarks>
    internal static DataSetStats<T, TInput, TOutput>? TryScore<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput>? model, TInput x, TOutput y, TOutput predictions)
    {
        if (model is not SurvivalModelBase<T> survival || x is not Matrix<T> rows || y is not Vector<T> times)
        {
            return null;
        }

        return new DataSetStats<T, TInput, TOutput>
        {
            ErrorStats = ErrorStats<T>.NotApplicable(),
            PredictionStats = PredictionStats<T>.NotApplicable(),
            ActualBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = times }),
            SurvivalStats = survival.Score(rows, times),
            Predicted = predictions,
            Features = x,
            Actual = y,
            IsDataProvided = true
        };
    }

    private double? Calculate(Func<MetricType, double> calculate, MetricType metric)
    {
        try
        {
            return calculate(metric);
        }
        catch (Exception exception) when (exception is InvalidOperationException or ArgumentException)
        {
            _reasons[metric] = exception.Message;
            return null;
        }
    }
}
