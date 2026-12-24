using AiDotNet.SurvivalAnalysis;
using Newtonsoft.Json;

namespace AiDotNet.Statistics;

/// <summary>
/// How well a survival model ranks the times of a set of rows, taking censoring into account.
/// </summary>
/// <remarks>
/// <para>
/// The score is null when these rows do not allow it: it is not known who had the event, or no two rows can be compared.
/// </para>
/// <para>
/// <b>For Beginners:</b> Ordinary scores such as R² compare a predicted number with the true one. Here the true time is
/// unknown for everyone who was still without the event at the end, so this score only uses what is known about them.
/// </para>
/// </remarks>
public sealed class SurvivalStats
{
    private readonly Lazy<(double? Index, string Reason)> _score;

    // Restores a saved score.
    [JsonConstructor]
    private SurvivalStats(double? concordanceIndex, string? reason)
        => _score = new Lazy<(double?, string)>(() => (concordanceIndex, reason ?? string.Empty));

    [JsonProperty]
    private string Reason => _score.Value.Reason;

    /// <summary>
    /// Initializes a score that could not be calculated.
    /// </summary>
    internal SurvivalStats(string reason) : this(null, reason) { }

    /// <summary>
    /// Calculates the score.
    /// </summary>
    /// <param name="concordanceIndex">Calculates the index, or throws an error that says why these rows do not allow it.</param>
    /// <param name="defer">Wait until the score is requested for a non-preferred optimization split.</param>
    internal SurvivalStats(Func<double> concordanceIndex, bool defer = false)
    {
        _score = new Lazy<(double?, string)>(() =>
        {
            try { return (concordanceIndex(), string.Empty); }
            catch (Exception exception) when (exception is InvalidOperationException or ArgumentException)
            {
                return (null, exception.Message);
            }
        });
        if (!defer) _ = _score.Value;
    }

    /// <summary>
    /// Gets how often the model gives the higher risk to the one of two rows that had the event first.
    /// </summary>
    /// <value>From 0 to 1; higher is better, and 0.5 is no better than chance.</value>
    public double? ConcordanceIndex => _score.Value.Index;

    /// <summary>
    /// Gets 1 minus the concordance index, for code that needs a loss. Rows without an index count as the worst.
    /// </summary>
    internal double Loss => 1.0 - (ConcordanceIndex ?? 0.0);

    /// <summary>
    /// Whether a metric applies to survival models.
    /// </summary>
    internal static bool Has(MetricType metric) => metric is MetricType.ConcordanceIndex;

    /// <summary>
    /// Returns one score, or null when these rows do not allow it.
    /// </summary>
    internal double? Get(MetricType metric) => metric switch
    {
        MetricType.ConcordanceIndex => ConcordanceIndex,
        _ => throw new ArgumentException($"Metric {metric} is not available in SurvivalStats.", nameof(metric)),
    };

    /// <summary>
    /// Returns one score, or throws an error that says why these rows do not allow it.
    /// </summary>
    internal double Require(MetricType metric) => Get(metric) ?? throw new InvalidOperationException(
        $"{metric} could not be calculated. {Reason}");

    /// <summary>
    /// Scores a survival model on rows it has predicted, or returns null for any other model.
    /// </summary>
    /// <remarks>
    /// R², squared error and the other ordinary scores do not apply: a predicted time can be infinite, and the true time of a
    /// censored row is unknown.
    /// </remarks>
    internal static DataSetStats<T, TInput, TOutput>? TryScore<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput>? model, TInput x, TOutput y, TOutput predictions, bool deferConcordance = false)
    {
        if (model is not SurvivalModelBase<T> survival || x is not Matrix<T> rows ||
            y is not Vector<T> times || predictions is not Vector<T> predicted)
        {
            return null;
        }

        return new DataSetStats<T, TInput, TOutput>
        {
            ErrorStats = ErrorStats<T>.NotApplicable(),
            PredictionStats = PredictionStats<T>.NotApplicable(),
            ActualBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = times }),
            PredictedBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = predicted }),
            SurvivalStats = survival.Score(rows, times, deferConcordance),
            Predicted = predictions,
            Features = x,
            Actual = y,
            IsDataProvided = true
        };
    }
}
