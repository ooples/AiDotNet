namespace AiDotNet.SurvivalAnalysis;

/// <summary>For each distinct observed time: how many subjects were still observed, had the event, or were censored.</summary>
internal sealed class SurvivalCounts
{
    private SurvivalCounts(double[] times, int[] atRisk, int[] events, int[] censored)
    {
        Times = times;
        AtRisk = atRisk;
        Events = events;
        Censored = censored;
    }

    /// <summary>The distinct observed times, ascending.</summary>
    internal double[] Times { get; }

    /// <summary>The subjects observed up to each time or longer.</summary>
    internal int[] AtRisk { get; }

    /// <summary>The events at each time.</summary>
    internal int[] Events { get; }

    /// <summary>The censorings at each time.</summary>
    internal int[] Censored { get; }

    /// <summary>Counts from observed times and event indicators (0 = censored).</summary>
    internal static SurvivalCounts Count(double[] times, int[] events)
    {
        double[] distinct = SortedTimes.Distinct(times);
        var eventCounts = new int[distinct.Length];
        var censoredCounts = new int[distinct.Length];
        for (int i = 0; i < times.Length; i++)
        {
            int k = Array.BinarySearch(distinct, times[i]);
            if (events[i] != 0)
            {
                eventCounts[k]++;
            }
            else
            {
                censoredCounts[k]++;
            }
        }

        var atRisk = new int[distinct.Length];
        int remaining = times.Length;
        for (int k = 0; k < distinct.Length; k++)
        {
            atRisk[k] = remaining;
            remaining -= eventCounts[k] + censoredCounts[k];
        }

        return new SurvivalCounts(distinct, atRisk, eventCounts, censoredCounts);
    }

    /// <summary>The Kaplan-Meier curve of the event, from each distinct time on.</summary>
    internal double[] EventSurvival()
    {
        var survival = new double[Times.Length];
        double current = 1;
        for (int k = 0; k < survival.Length; k++)
        {
            current *= (double)(AtRisk[k] - Events[k]) / AtRisk[k];
            survival[k] = current;
        }

        return survival;
    }
}
