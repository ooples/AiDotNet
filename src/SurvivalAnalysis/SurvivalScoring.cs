using System.Globalization;
using AiDotNet.Enums;

namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// Scores of survival predictions on censored subjects, by inverse probability of censoring weighting.
/// </summary>
/// <remarks>
/// <para>
/// A subject censored before a time t can't say whether the event happened by t. The scores leave such subjects out and
/// give the others the weight 1 / P(still observed), so that they stand for the ones left out.
/// </para>
/// <para>
/// References: E. Graf, C. Schmoor, W. Sauerbrei, M. Schumacher (1999), Statistics in Medicine 18, 2529-2545;
/// H. Uno, T. Cai, L. Tian, L. J. Wei (2007), JASA 102, 527-537; H. Hung, C.-T. Chiang (2010), Canadian Journal of
/// Statistics 38, 8-26; H. Uno, T. Cai, M. J. Pencina, R. B. D'Agostino, L. J. Wei (2011), Statistics in Medicine 30,
/// 1105-1117; J. Lambert, S. Chevret (2016), Statistical Methods in Medical Research 25, 2088-2102.
/// </para>
/// </remarks>
internal sealed class SurvivalScoring
{
    private readonly double[] _times;
    private readonly int[] _events;
    private readonly CensoringDistribution _censoring;
    private readonly CensoringWeightTies _ties;
    private readonly double _lastTime;
    private readonly bool _lastTimeHasCensoring;

    /// <summary>Prepares the scores of one group of subjects.</summary>
    /// <param name="times">The observed times of the scored subjects.</param>
    /// <param name="events">Their event indicators; 0 means censored.</param>
    /// <param name="censoring">The censoring distribution, usually that of the training data.</param>
    /// <param name="ties">The weight of an event that shares its time with a censoring.</param>
    internal SurvivalScoring(double[] times, int[] events, CensoringDistribution censoring, CensoringWeightTies ties)
    {
        if (times.Length == 0)
        {
            throw new ArgumentException("There are no subjects to score.", nameof(times));
        }

        if (events.Length != times.Length)
        {
            throw new ArgumentException(
                $"There are {times.Length} times but {events.Length} event indicators.", nameof(events));
        }

        _lastTime = times[0];
        foreach (double time in times)
        {
            if (double.IsNaN(time) || double.IsInfinity(time) || time <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(times), time, "Observed times must be finite and above zero.");
            }

            _lastTime = Math.Max(_lastTime, time);
        }

        for (int i = 0; i < times.Length; i++)
        {
            _lastTimeHasCensoring |= events[i] == 0 && times[i] == _lastTime;
        }

        _times = times;
        _events = events;
        _censoring = censoring;
        _ties = ties;
    }

    /// <summary>
    /// The times used when the caller gives none: the distinct event times before the last observed time, as far as the
    /// censoring distribution still gives them a weight.
    /// </summary>
    internal double[] DefaultEvaluationTimes()
    {
        var eventTimes = new List<double>();
        for (int i = 0; i < _times.Length; i++)
        {
            if (_events[i] != 0 && _times[i] < _lastTime && _censoring.At(_times[i]) > 0)
            {
                eventTimes.Add(_times[i]);
            }
        }

        if (eventTimes.Count == 0)
        {
            throw new ArgumentException(
                "None of the scored subjects has an event before the end of follow-up, so there is no time to score at. "
                + "Score more subjects or give the evaluation times.");
        }

        return SortedTimes.Distinct(eventTimes.ToArray());
    }

    /// <summary>
    /// The inverse probability of censoring weight of every subject at time t: 1 / P(event seen) for an event up to t,
    /// 1/G(t) for a subject observed beyond t, and 0 for a subject censored up to t.
    /// </summary>
    internal double[] Weights(double time)
    {
        RequireFollowUp(time);
        var weights = new double[_times.Length];
        for (int i = 0; i < weights.Length; i++)
        {
            if (_times[i] > time)
            {
                weights[i] = Inverse(_censoring.At(time), time);
            }
            else if (_events[i] != 0)
            {
                weights[i] = EventWeight(_times[i]);
            }
        }

        return weights;
    }

    /// <summary>
    /// The Brier score of Graf et al. at each time: the weighted mean of (1{T &gt; t} - S(t|x))².
    /// </summary>
    /// <param name="survival">Predicted survival probabilities by subject, then time (row after row).</param>
    /// <param name="evaluationTimes">The times of the columns.</param>
    internal double[] BrierScores(double[] survival, double[] evaluationTimes)
    {
        int n = _times.Length;
        int columns = evaluationTimes.Length;
        if (survival.Length != n * columns)
        {
            throw new ArgumentException(
                $"Expected {n} x {columns} survival probabilities but got {survival.Length}.", nameof(survival));
        }

        RequireNumbers(survival, nameof(survival));
        var scores = new double[columns];
        for (int k = 0; k < columns; k++)
        {
            double[] weights = Weights(evaluationTimes[k]);
            double sum = 0;
            for (int i = 0; i < n; i++)
            {
                double observed = _times[i] > evaluationTimes[k] ? 1.0 : 0.0;
                double error = observed - survival[i * columns + k];
                sum += weights[i] * error * error;
            }

            scores[k] = sum / n;
        }

        return scores;
    }

    /// <summary>
    /// The integrated Brier score: the mean of the Brier score over the span of the evaluation times, by the trapezoidal
    /// rule. With one time it is the Brier score at that time.
    /// </summary>
    internal double IntegratedBrierScore(double[] survival, double[] evaluationTimes)
    {
        RequireAscending(evaluationTimes);
        double[] scores = BrierScores(survival, evaluationTimes);
        int last = scores.Length - 1;
        if (last == 0)
        {
            return scores[0];
        }

        double area = 0;
        for (int k = 1; k <= last; k++)
        {
            area += 0.5 * (scores[k] + scores[k - 1]) * (evaluationTimes[k] - evaluationTimes[k - 1]);
        }

        return area / (evaluationTimes[last] - evaluationTimes[0]);
    }

    /// <summary>
    /// Uno's concordance index: among the pairs in which subject i is known to have the event first, the share in which i
    /// also has the higher risk, each pair weighted by the squared weight of i's event.
    /// </summary>
    /// <remarks>
    /// The paper assumes continuous times and risks. With ties, a subject censored at the time of i's event outlived that
    /// event, so the pair counts, as in Harrell's index; two events at the same time have no order and don't count; equal
    /// risks count one half. Only events before the truncation time count. O(n log n).
    /// </remarks>
    /// <param name="risk">The predicted risks; higher means an earlier event.</param>
    /// <param name="truncationTime">The time tau of the paper, or null for none.</param>
    internal double ConcordanceIndex(double[] risk, double? truncationTime)
    {
        RequireRisks(risk);
        if (truncationTime is double limit && (double.IsNaN(limit) || double.IsInfinity(limit) || limit <= 0))
        {
            throw new ArgumentOutOfRangeException(nameof(truncationTime), limit,
                "The truncation time must be a finite number above zero.");
        }

        double[] levels = SortedTimes.Distinct(risk);
        var laterSubjects = new PrefixSums(levels.Length);
        int later = 0;
        int[] order = OrderBy(_times);
        double pairs = 0;
        double concordant = 0;

        // From the last time to the first, so that the tree always holds the subjects who outlived the current time.
        for (int end = order.Length; end > 0;)
        {
            double time = _times[order[end - 1]];
            int start = end;
            while (start > 0 && _times[order[start - 1]] == time)
            {
                start--;
            }

            for (int p = start; p < end; p++)
            {
                if (_events[order[p]] == 0)
                {
                    laterSubjects.Add(Array.BinarySearch(levels, risk[order[p]]), 1);
                    later++;
                }
            }

            if (later > 0 && (truncationTime is not double tau || time < tau))
            {
                for (int p = start; p < end; p++)
                {
                    if (_events[order[p]] == 0)
                    {
                        continue;
                    }

                    double weight = EventWeight(time);
                    int level = Array.BinarySearch(levels, risk[order[p]]);
                    double lower = laterSubjects.SumOfFirst(level);
                    double equal = laterSubjects.SumOfFirst(level + 1) - lower;
                    pairs += weight * weight * later;
                    concordant += weight * weight * (lower + 0.5 * equal);
                }
            }

            for (int p = start; p < end; p++)
            {
                if (_events[order[p]] != 0)
                {
                    laterSubjects.Add(Array.BinarySearch(levels, risk[order[p]]), 1);
                    later++;
                }
            }

            end = start;
        }

        if (pairs == 0)
        {
            throw new ArgumentException(
                "No two scored subjects can be compared: an event before the truncation time with a subject observed longer is needed.");
        }

        return concordant / pairs;
    }

    /// <summary>
    /// The cumulative/dynamic AUC at time t: the weighted probability that a subject with the event up to t has a higher
    /// risk than a subject still free of it after t. Equal risks count one half.
    /// </summary>
    /// <remarks>The subjects observed beyond t all have the weight 1/G(t), which cancels.</remarks>
    internal double AreaUnderCurve(double[] risk, double time)
    {
        RequireRisks(risk);
        return AreaUnderCurve(risk, OrderBy(risk), time)
            ?? throw new ArgumentOutOfRangeException(nameof(time), time,
                "The AUC needs a scored subject with an event up to this time.");
    }

    /// <summary>
    /// The mean of the AUC over the events up to the last evaluation time.
    /// </summary>
    /// <remarks>
    /// The mean of Lambert and Chevret, the integral of AUC(t) against the distribution of the event times. The AUC at an
    /// evaluation time stands for the events since the evaluation time before it, the first one for all events up to it.
    /// So its weight is the drop of the scored subjects' Kaplan-Meier curve over that span, and one time gives its own AUC.
    /// </remarks>
    internal double MeanAreaUnderCurve(double[] risk, double[] evaluationTimes)
    {
        RequireRisks(risk);
        RequireAscending(evaluationTimes);
        var counts = SurvivalCounts.Count(_times, _events);
        double[] survival = counts.EventSurvival();
        int[] byRisk = OrderBy(risk);
        double previous = 1;
        double sum = 0;
        double total = 0;
        foreach (double time in evaluationTimes)
        {
            int steps = SortedTimes.CountAtOrBefore(counts.Times, time);
            double current = steps == 0 ? 1.0 : survival[steps - 1];
            double drop = previous - current;
            previous = current;
            if (drop > 0 && AreaUnderCurve(risk, byRisk, time) is double area)
            {
                sum += drop * area;
                total += drop;
            }
        }

        if (total == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(evaluationTimes),
                "None of the scored subjects has an event up to the last evaluation time, so there is no AUC.");
        }

        return sum / total;
    }

    private double? AreaUnderCurve(double[] risk, int[] byRisk, double time)
    {
        if (time >= _lastTime)
        {
            throw new ArgumentOutOfRangeException(nameof(time), time,
                "The AUC needs a scored subject observed beyond the evaluation time; the last one was observed until "
                + Text(_lastTime) + ".");
        }

        double cases = 0;
        double concordant = 0;
        int controls = 0;
        for (int start = 0; start < byRisk.Length;)
        {
            double tiedCases = 0;
            int tiedControls = 0;
            int end = start;
            for (; end < byRisk.Length && risk[byRisk[end]] == risk[byRisk[start]]; end++)
            {
                int subject = byRisk[end];
                if (_times[subject] > time)
                {
                    tiedControls++;
                }
                else if (_events[subject] != 0)
                {
                    tiedCases += EventWeight(_times[subject]);
                }
            }

            concordant += tiedCases * (controls + 0.5 * tiedControls);
            cases += tiedCases;
            controls += tiedControls;
            start = end;
        }

        return cases > 0 ? concordant / (cases * controls) : null;
    }

    private double EventWeight(double time) => Inverse(_censoring.ForEvent(time, _ties), time);

    private static double Inverse(double probability, double time)
    {
        if (probability > 0)
        {
            return 1.0 / probability;
        }

        throw new ArgumentOutOfRangeException(nameof(time), time,
            "The censoring distribution gives nobody a chance to be observed at this time, so subjects there have no "
            + "weight. Score at earlier times, or set an earlier truncation time.");
    }

    private void RequireFollowUp(double time)
    {
        if (double.IsNaN(time) || double.IsInfinity(time) || time < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(time), time,
                "Evaluation times must be finite numbers that are not negative.");
        }

        if (time >= _lastTime && _lastTimeHasCensoring)
        {
            throw new ArgumentOutOfRangeException(nameof(time), time,
                "Nobody was observed beyond this time, and the last subject was censored at " + Text(_lastTime)
                + ". Evaluation times must be earlier than that.");
        }
    }

    private void RequireRisks(double[] risk)
    {
        if (risk.Length != _times.Length)
        {
            throw new ArgumentException($"There are {_times.Length} subjects but {risk.Length} risks.", nameof(risk));
        }

        RequireNumbers(risk, nameof(risk));
    }

    private static void RequireNumbers(double[] values, string name)
    {
        if (Array.Exists(values, double.IsNaN))
        {
            throw new ArgumentException("The model predicted NaN for a scored subject.", name);
        }
    }

    private void RequireAscending(double[] evaluationTimes)
    {
        if (evaluationTimes.Length == 0)
        {
            throw new ArgumentException("There are no evaluation times.", nameof(evaluationTimes));
        }

        for (int k = 0; k < evaluationTimes.Length; k++)
        {
            RequireFollowUp(evaluationTimes[k]);
            if (k > 0 && evaluationTimes[k] <= evaluationTimes[k - 1])
            {
                throw new ArgumentException("The evaluation times must be ascending and distinct.", nameof(evaluationTimes));
            }
        }
    }

    private static int[] OrderBy(double[] keys)
    {
        var order = new int[keys.Length];
        for (int i = 0; i < order.Length; i++)
        {
            order[i] = i;
        }

        Array.Sort((double[])keys.Clone(), order);
        return order;
    }

    private static string Text(double value) => value.ToString(CultureInfo.InvariantCulture);
}
