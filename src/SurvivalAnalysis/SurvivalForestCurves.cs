namespace AiDotNet.SurvivalAnalysis;

/// <summary>The curves at the leaves of survival trees, their mean over a forest, and the risk made from it.</summary>
/// <remarks>
/// References: H. Ishwaran, U. B. Kogalur, E. H. Blackstone, M. S. Lauer (2008), "Random survival forests", Annals of
/// Applied Statistics 2, 841-860, sections 3.2, 3.3 and 5.2; E. L. Kaplan, P. Meier (1958), "Nonparametric estimation from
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

    /// <summary>The ensemble curve of each subject, equation (3.3): the mean over the trees of the curve of its leaf.</summary>
    /// <param name="leafCurves">One row per leaf of any tree, one column per time.</param>
    /// <param name="leafOfSubject">For each tree, the row of <paramref name="leafCurves"/> that each subject falls into.</param>
    /// <returns>One row per subject, one column per time.</returns>
    internal static double[,] Average(double[,] leafCurves, int[][] leafOfSubject)
    {
        if (leafOfSubject.Length == 0)
        {
            throw new ArgumentException("The forest has no trees.", nameof(leafOfSubject));
        }

        int subjects = leafOfSubject[0].Length;
        int columns = leafCurves.GetLength(1);
        var mean = new double[subjects, columns];
        foreach (int[] leaves in leafOfSubject)
        {
            if (leaves.Length != subjects)
            {
                throw new ArgumentException("Every tree needs a leaf for every subject.", nameof(leafOfSubject));
            }

            for (int i = 0; i < subjects; i++)
            {
                for (int k = 0; k < columns; k++)
                {
                    mean[i, k] += leafCurves[leaves[i], k];
                }
            }
        }

        for (int i = 0; i < subjects; i++)
        {
            for (int k = 0; k < columns; k++)
            {
                mean[i, k] /= leafOfSubject.Length;
            }
        }

        return mean;
    }

    /// <summary>
    /// The predicted outcome of section 5.2: the sum of a subject's ensemble cumulative hazard over the distinct event
    /// times. A higher value means an earlier event.
    /// </summary>
    /// <param name="ensembleCumulativeHazard">One row per subject, one column per distinct event time.</param>
    /// <returns>One number per subject.</returns>
    internal static double[] Risk(double[,] ensembleCumulativeHazard)
    {
        var risk = new double[ensembleCumulativeHazard.GetLength(0)];
        for (int i = 0; i < risk.Length; i++)
        {
            for (int k = 0; k < ensembleCumulativeHazard.GetLength(1); k++)
            {
                risk[i] += ensembleCumulativeHazard[i, k];
            }
        }

        return risk;
    }
}
