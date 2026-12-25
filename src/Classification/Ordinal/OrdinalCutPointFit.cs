namespace AiDotNet.Classification.Ordinal;

/// <summary>Chooses the borders between ordered grades that give the most training rows their own grade.</summary>
internal static class OrdinalCutPointFit
{
    /// <summary>The K - 1 borders in ascending order; a prediction above border k belongs to a grade above k.</summary>
    /// <remarks>
    /// The exact optimum over all ordered borders, by dynamic programming over the sorted predictions. Equal predictions
    /// always get the same grade. Of equally good places for a border, the lowest is taken.
    /// </remarks>
    /// <param name="predictions">The regression's predictions on the training rows.</param>
    /// <param name="grades">The grade index of every row, from 0.</param>
    /// <param name="count">The number of grades K.</param>
    public static double[] Fit(double[] predictions, int[] grades, int count)
    {
        if (count <= 1) return Array.Empty<double>();
        int n = predictions.Length;
        var order = Enumerable.Range(0, n).OrderBy(i => predictions[i]).ToArray();

        // best[i]: the fewest errors of the first i rows with the grades handled so far. from[k][i]: where grade k + 1 starts
        // in that solution when it ends at i.
        var best = new long[n + 1];
        for (int i = 0; i < n; i++) best[i + 1] = best[i] + (grades[order[i]] == 0 ? 0 : 1);
        var from = new int[count - 1][];
        for (int k = 1; k < count; k++)
        {
            var next = new long[n + 1];
            var start = new int[n + 1];
            long sum = 0, lowest = long.MaxValue;
            int lowestAt = 0;
            for (int i = 0; i <= n; i++)
            {
                if (i > 0) sum += grades[order[i - 1]] == k ? 0 : 1;
                bool canCut = i == 0 || i == n || predictions[order[i]] > predictions[order[i - 1]];
                if (canCut && best[i] - sum < lowest)
                {
                    lowest = best[i] - sum;
                    lowestAt = i;
                }

                next[i] = lowest + sum;
                start[i] = lowestAt;
            }

            best = next;
            from[k - 1] = start;
        }

        var borders = new double[count - 1];
        for (int k = count - 2, end = n; k >= 0; k--)
        {
            end = from[k][end];
            borders[k] = Border(predictions, order, end);
        }

        return borders;
    }

    /// <summary>The border before the i-th smallest prediction; one grade outside the predictions at either end.</summary>
    private static double Border(double[] predictions, int[] order, int i)
    {
        if (i == 0) return predictions[order[0]] - 1.0;
        double below = predictions[order[i - 1]];
        return i == order.Length ? below + 1.0 : below + (predictions[order[i]] - below) / 2.0;
    }
}
