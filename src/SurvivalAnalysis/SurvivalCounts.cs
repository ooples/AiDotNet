namespace AiDotNet.SurvivalAnalysis;

/// <summary>For each distinct observed time: how many subjects were still observed and how many had the event.</summary>
internal sealed class SurvivalCounts
{
    private SurvivalCounts(double[] times, int[] atRisk, int[] events)
    {
        Times = times;
        AtRisk = atRisk;
        Events = events;
    }

    /// <summary>The distinct observed times, ascending.</summary>
    internal double[] Times { get; }

    /// <summary>The subjects observed up to each time or longer.</summary>
    internal int[] AtRisk { get; }

    /// <summary>The events at each time.</summary>
    internal int[] Events { get; }

    /// <summary>Counts from observed times and event indicators (0 = censored).</summary>
    internal static SurvivalCounts Count(double[] times, int[] events)
    {
        double[] distinct = Distinct(times);
        var eventCounts = new int[distinct.Length];
        var rowCounts = new int[distinct.Length];
        for (int i = 0; i < times.Length; i++)
        {
            int k = Array.BinarySearch(distinct, times[i]);
            rowCounts[k]++;
            if (events[i] != 0)
            {
                eventCounts[k]++;
            }
        }

        var atRisk = new int[distinct.Length];
        int remaining = times.Length;
        for (int k = 0; k < distinct.Length; k++)
        {
            atRisk[k] = remaining;
            remaining -= rowCounts[k];
        }

        return new SurvivalCounts(distinct, atRisk, eventCounts);
    }

    /// <summary>The distinct values, ascending.</summary>
    private static double[] Distinct(double[] values)
    {
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        int count = 0;
        for (int i = 0; i < sorted.Length; i++)
        {
            if (count == 0 || sorted[i] != sorted[count - 1])
            {
                sorted[count++] = sorted[i];
            }
        }

        Array.Resize(ref sorted, count);
        return sorted;
    }
}
