using AiDotNet.Enums;

namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// The Kaplan-Meier estimate of G(t) = P(C &gt; t), the probability that a subject is not censored up to time t, and the
/// inverse probability of censoring weights made from it.
/// </summary>
/// <remarks>
/// <para>
/// Here the censoring is what is waited for, and an event ends the wait. When both happen at the same time, the event
/// comes first: a subject censored at u was seen without the event at u. So the subjects with an event at u have left the
/// risk set of the censorings at u: G(u) = G(u-) * (1 - c / (r - d)), with r subjects observed up to u or longer, d events
/// and c censorings at u.
/// </para>
/// <para>
/// With that rule and the weight 1/G(u-) for events, the weights at any time t before the end of follow-up add up to the
/// number of subjects. Beyond the last observed time G keeps its last value.
/// </para>
/// </remarks>
internal sealed class CensoringDistribution
{
    private readonly double[] _times;
    private readonly double[] _survival;

    /// <summary>Restores a curve from its step times and its value from each of these times on.</summary>
    internal CensoringDistribution(double[] stepTimes, double[] survival)
    {
        if (stepTimes.Length != survival.Length)
        {
            throw new ArgumentException("The censoring curve needs one value for each of its times.", nameof(survival));
        }

        _times = stepTimes;
        _survival = survival;
    }

    /// <summary>The distinct observed times.</summary>
    internal double[] StepTimes => _times;

    /// <summary>G from each step time on.</summary>
    internal double[] Survival => _survival;

    /// <summary>Estimates the curve from observed times and event indicators (0 = censored).</summary>
    internal static CensoringDistribution Estimate(double[] times, int[] events)
    {
        var steps = SurvivalCounts.Count(times, events);
        var survival = new double[steps.Times.Length];
        double current = 1;
        for (int k = 0; k < survival.Length; k++)
        {
            int atRisk = steps.AtRisk[k] - steps.Events[k];
            if (atRisk > 0)
            {
                current *= (double)(atRisk - steps.Censored[k]) / atRisk;
            }

            survival[k] = current;
        }

        return new CensoringDistribution(steps.Times, survival);
    }

    /// <summary>G(t): the probability of being observed beyond t.</summary>
    internal double At(double time) => Value(SortedTimes.CountAtOrBefore(_times, time));

    /// <summary>G(t-): the probability of being observed up to t.</summary>
    internal double Before(double time) => Value(SortedTimes.CountBefore(_times, time));

    /// <summary>The probability of seeing an event that happens at the given time.</summary>
    internal double ForEvent(double time, CensoringWeightTies ties) =>
        ties == CensoringWeightTies.AtCensoring ? At(time) : Before(time);

    private double Value(int steps) => steps == 0 ? 1.0 : _survival[steps - 1];
}
