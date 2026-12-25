namespace AiDotNet.SurvivalAnalysis;

/// <summary>The curves at the leaves of survival trees.</summary>
/// <remarks>
/// References: H. Ishwaran, U. B. Kogalur, E. H. Blackstone, M. S. Lauer (2008), "Random survival forests", Annals of
/// Applied Statistics 2, 841-860, section 3; E. L. Kaplan, P. Meier (1958), "Nonparametric estimation from
/// incomplete observations", JASA 53, 457-481.
/// </remarks>
internal static class SurvivalForestCurves
{
    /// <summary>
    /// The curves of one leaf: the Nelson-Aalen cumulative hazard, the sum of d / Y over the leaf's event times up to t,
    /// and the Kaplan-Meier survival, the product of 1 - d / Y. After the last row of the leaf both keep their last value.
    /// </summary>
    /// <param name="times">The observed times of the leaf's rows, in any order.</param>
    /// <param name="events">Their event indicators; 0 means censored.</param>
    /// <param name="eventTimes">The times to evaluate at, ascending.</param>
    /// <returns>Both curves at each of the times.</returns>
    internal static (double[] CumulativeHazard, double[] Survival) Leaf(double[] times, int[] events, double[] eventTimes)
    {
        if (times.Length == 0 || events.Length != times.Length)
        {
            throw new ArgumentException("A leaf needs at least one row, with a time and an event indicator each.", nameof(times));
        }

        var counts = SurvivalCounts.Count(times, events);
        var cumulativeHazard = new double[eventTimes.Length];
        var survival = new double[eventTimes.Length];
        double hazardSoFar = 0;
        double survivalSoFar = 1;
        int step = 0;
        for (int k = 0; k < eventTimes.Length; k++)
        {
            for (; step < counts.Times.Length && counts.Times[step] <= eventTimes[k]; step++)
            {
                hazardSoFar += (double)counts.Events[step] / counts.AtRisk[step];
                survivalSoFar *= (double)(counts.AtRisk[step] - counts.Events[step]) / counts.AtRisk[step];
            }

            cumulativeHazard[k] = hazardSoFar;
            survival[k] = survivalSoFar;
        }

        return (cumulativeHazard, survival);
    }
}
