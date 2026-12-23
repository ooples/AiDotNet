namespace AiDotNet.SurvivalAnalysis;

/// <summary>Sorting and searching of times.</summary>
internal static class SortedTimes
{
    /// <summary>The distinct values, ascending.</summary>
    internal static double[] Distinct(double[] values)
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

    /// <summary>How many of the ascending values are smaller than the given one.</summary>
    internal static int CountBefore(double[] sorted, double value) => Search(sorted, value, countEqual: false);

    /// <summary>How many of the ascending values are smaller than or equal to the given one.</summary>
    internal static int CountAtOrBefore(double[] sorted, double value) => Search(sorted, value, countEqual: true);

    private static int Search(double[] sorted, double value, bool countEqual)
    {
        int low = 0;
        int high = sorted.Length;
        while (low < high)
        {
            int middle = low + (high - low) / 2;
            if (sorted[middle] < value || (countEqual && sorted[middle] == value))
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        return low;
    }
}
