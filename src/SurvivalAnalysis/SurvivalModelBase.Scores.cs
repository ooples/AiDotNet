using AiDotNet.Models.Options;

namespace AiDotNet.SurvivalAnalysis;

public abstract partial class SurvivalModelBase<T>
{
    /// <summary>The distinct observed times of the training data, where its censoring curve can step.</summary>
    private Vector<double>? _censoringTimes;

    /// <summary>The training data's probability of staying uncensored, from each of these times on.</summary>
    private Vector<double>? _censoringSurvival;

    /// <summary>The settings the scores take their defaults from.</summary>
    private protected virtual SurvivalModelOptions ScoringSettings => new();

    /// <summary>
    /// Calculates the integrated Brier score on other subjects: how far the predicted survival probabilities are from what
    /// happened, averaged over time.
    /// </summary>
    /// <param name="x">The features of the subjects to score.</param>
    /// <param name="times">Their observed times: of the event or of the censoring.</param>
    /// <param name="events">Their event indicators: 0 for censored, anything else for an event.</param>
    /// <param name="evaluationTimes">
    /// The times to compare at, in any order. Null takes <see cref="SurvivalModelOptions.ScoringTimes"/>, and if that is
    /// null too, every event time of these subjects before the end of their follow-up.
    /// </param>
    /// <returns>The score. 0 is perfect, lower is better. With one evaluation time it is the Brier score at that time.</returns>
    /// <remarks>
    /// <para>
    /// The score of Graf, Schmoor, Sauerbrei and Schumacher (1999). Subjects censored before a time don't count there, and
    /// the others count more, by the censoring distribution of the training data. The mean over time uses the trapezoidal
    /// rule from the first to the last evaluation time.
    /// </para>
    /// <para><b>For Beginners:</b> If the model says "80% survive the first year", this checks how close such statements come
    /// to what happened. Always saying 50% scores 0.25, so a useful model stays below that.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when the data or an evaluation time can't be scored.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the model hasn't been trained on survival data.</exception>
    public T CalculateIntegratedBrierScore(
        Matrix<T> x, Vector<T> times, Vector<int> events, Vector<T>? evaluationTimes = null) =>
        IntegratedBrierScore(x, times, events, evaluationTimes, ScoringSettings);

    /// <summary>
    /// Calculates Uno's concordance index on other subjects: how often the subject with the higher predicted risk has the
    /// event first.
    /// </summary>
    /// <param name="x">The features of the subjects to score.</param>
    /// <param name="times">Their observed times: of the event or of the censoring.</param>
    /// <param name="events">Their event indicators: 0 for censored, anything else for an event.</param>
    /// <param name="truncationTime">
    /// Only events before this time count. Null takes <see cref="SurvivalModelOptions.ScoringTruncationTime"/>.
    /// </param>
    /// <returns>The index from 0 to 1. 1 is a perfect order, 0.5 is what guessing gives.</returns>
    /// <remarks>
    /// <para>
    /// The index of Uno, Cai, Pencina, D'Agostino and Wei (2011). Harrell's index (<see cref="CalculateConcordanceIndex"/>)
    /// depends on how many subjects were censored; this one corrects for it with the censoring distribution of the training
    /// data. Without censoring both are the same. Equal risks count one half.
    /// </para>
    /// <para><b>For Beginners:</b> Take two people. Does the model give the higher risk to the one whose event came first?
    /// This is the share of such pairs it gets right.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when the data or the truncation time can't be scored.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the model hasn't been trained on survival data.</exception>
    public T CalculateUnoConcordanceIndex(
        Matrix<T> x, Vector<T> times, Vector<int> events, double? truncationTime = null) =>
        UnoConcordanceIndex(x, times, events, truncationTime, ScoringSettings);

    /// <summary>
    /// Calculates the time-dependent AUC on other subjects: how well the predicted risk separates those with the event up
    /// to a time from those still free of it.
    /// </summary>
    /// <param name="x">The features of the subjects to score.</param>
    /// <param name="times">Their observed times: of the event or of the censoring.</param>
    /// <param name="events">Their event indicators: 0 for censored, anything else for an event.</param>
    /// <param name="evaluationTimes">
    /// The times to separate at, in any order. Null takes <see cref="SurvivalModelOptions.ScoringTimes"/>, and if that is
    /// null too, every event time of these subjects before the end of their follow-up.
    /// </param>
    /// <returns>The mean AUC from 0 to 1; 0.5 is what guessing gives. With one evaluation time it is the AUC at that time.</returns>
    /// <remarks>
    /// <para>
    /// The cumulative/dynamic AUC of Uno, Cai, Tian and Wei (2007) and of Hung and Chiang (2010), with the censoring
    /// distribution of the training data. The mean over the times follows Lambert and Chevret (2016): each time counts by
    /// the share of events since the one before it.
    /// </para>
    /// <para><b>For Beginners:</b> Pick a time, say one year. This is the chance that someone who had the event within the
    /// year got a higher risk from the model than someone who hadn't.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when the data or an evaluation time can't be scored.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the model hasn't been trained on survival data.</exception>
    public T CalculateTimeDependentAUC(
        Matrix<T> x, Vector<T> times, Vector<int> events, Vector<T>? evaluationTimes = null) =>
        TimeDependentAUC(x, times, events, evaluationTimes, ScoringSettings);

    /// <summary>The integrated Brier score with explicit settings.</summary>
    internal T IntegratedBrierScore(
        Matrix<T> x, Vector<T> times, Vector<int> events, Vector<T>? evaluationTimes, SurvivalModelOptions settings)
    {
        var scoring = PrepareScoring(x, times, events, settings);
        double[] at = EvaluationTimes(scoring, evaluationTimes, settings);
        Matrix<T> survival = PredictSurvivalProbability(x, ToNumericType(at));
        return NumOps.FromDouble(scoring.IntegratedBrierScore(
            Tensor<T>.FromMatrix(survival).Cast<double>().ToArray(), at));
    }

    /// <summary>Uno's concordance index with explicit settings.</summary>
    internal T UnoConcordanceIndex(
        Matrix<T> x, Vector<T> times, Vector<int> events, double? truncationTime, SurvivalModelOptions settings)
    {
        var scoring = PrepareScoring(x, times, events, settings);

        // Rounded to T like the observed times, so that an event exactly at the truncation time is recognized.
        double? limit = truncationTime ?? settings.ScoringTruncationTime;
        if (limit is double exact)
        {
            limit = NumOps.ToDouble(NumOps.FromDouble(exact));
        }

        return NumOps.FromDouble(scoring.ConcordanceIndex(ToDoubles(PredictHazardRatio(x)), limit));
    }

    /// <summary>The time-dependent AUC with explicit settings.</summary>
    internal T TimeDependentAUC(
        Matrix<T> x, Vector<T> times, Vector<int> events, Vector<T>? evaluationTimes, SurvivalModelOptions settings)
    {
        var scoring = PrepareScoring(x, times, events, settings);
        double[] at = EvaluationTimes(scoring, evaluationTimes, settings);
        return NumOps.FromDouble(scoring.MeanAreaUnderCurve(ToDoubles(PredictHazardRatio(x)), at));
    }

    /// <summary>Keeps the censoring distribution of the training data, which the scores weight subjects by.</summary>
    private void StoreCensoringDistribution(Vector<T> times, Vector<int> events)
    {
        var censoring = CensoringDistribution.Estimate(ToDoubles(times), events.ToArray());
        _censoringTimes = new Vector<double>(censoring.StepTimes);
        _censoringSurvival = new Vector<double>(censoring.Survival);
    }

    private SurvivalScoring PrepareScoring(
        Matrix<T> x, Vector<T> times, Vector<int> events, SurvivalModelOptions settings)
    {
        EnsureFitted();
        settings.Validate();
        if (_censoringTimes is null || _censoringSurvival is null)
        {
            throw new InvalidOperationException(
                "This model doesn't know how its training data was censored, because it was saved by an older version or "
                + "built from parameters. Train it again to score it.");
        }

        if (x.Rows != times.Length)
        {
            throw new ArgumentException($"There are {x.Rows} rows of features but {times.Length} times.", nameof(times));
        }

        return new SurvivalScoring(
            ToDoubles(times),
            events.ToArray(),
            new CensoringDistribution(_censoringTimes.ToArray(), _censoringSurvival.ToArray()),
            settings.CensoringWeightTies);
    }

    private double[] EvaluationTimes(SurvivalScoring scoring, Vector<T>? given, SurvivalModelOptions settings)
    {
        if (given is not null)
        {
            if (given.Length == 0)
            {
                throw new ArgumentException("There are no evaluation times.", "evaluationTimes");
            }

            return SortedTimes.Distinct(ToDoubles(given));
        }

        // Rounded to T like the observed times.
        return settings.ScoringTimes is double[] configured
            ? SortedTimes.Distinct(ToDoubles(ToNumericType(configured)))
            : scoring.DefaultEvaluationTimes();
    }

    private static double[] ToDoubles(Vector<T> values) =>
        values.Length == 0 ? Array.Empty<double>() : values.AsTensor().Cast<double>().ToArray();

    private static Vector<T> ToNumericType(double[] values) =>
        new Tensor<double>(values, new[] { values.Length }).Cast<T>().ToVector();
}
