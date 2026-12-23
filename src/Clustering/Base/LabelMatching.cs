namespace AiDotNet.Clustering.Base;

/// <summary>Matches the clusters of one clustering to those of another, because their numbers are arbitrary.</summary>
internal static class LabelMatching
{
    /// <summary>The permutation p maximizing sum_a weights[a, p[a]] (Hungarian algorithm on the negated weights).</summary>
    public static int[] MaximumAssignment(double[,] weights, int k)
    {
        // Kuhn-Munkres with potentials, 1-based rows and columns; column 0 is the virtual start
        var u = new double[k + 1];
        var v = new double[k + 1];
        var match = new int[k + 1];
        var way = new int[k + 1];
        for (int row = 1; row <= k; row++)
        {
            match[0] = row;
            int column = 0;
            var minimum = Enumerable.Repeat(double.PositiveInfinity, k + 1).ToArray();
            var used = new bool[k + 1];
            do
            {
                used[column] = true;
                int current = match[column], next = 0;
                double delta = double.PositiveInfinity;
                for (int j = 1; j <= k; j++)
                {
                    if (used[j]) continue;
                    double reduced = -weights[current - 1, j - 1] - u[current] - v[j];
                    if (reduced < minimum[j])
                    {
                        minimum[j] = reduced;
                        way[j] = column;
                    }

                    if (minimum[j] < delta)
                    {
                        delta = minimum[j];
                        next = j;
                    }
                }

                for (int j = 0; j <= k; j++)
                {
                    if (used[j])
                    {
                        u[match[j]] += delta;
                        v[j] -= delta;
                    }
                    else
                    {
                        minimum[j] -= delta;
                    }
                }

                column = next;
            }
            while (match[column] != 0);

            do
            {
                int previous = way[column];
                match[column] = match[previous];
                column = previous;
            }
            while (column != 0);
        }

        var assignment = new int[k];
        for (int j = 1; j <= k; j++) assignment[match[j] - 1] = j - 1;
        return assignment;
    }

    /// <summary>
    /// Renumbers labels so that they agree with the reference labels on as many rows as possible. Both are 0 to k-1.
    /// </summary>
    public static int[] Match(int[] labels, int[] reference, int k)
    {
        var overlap = new double[k, k];
        for (int i = 0; i < labels.Length; i++) overlap[labels[i], reference[i]]++;
        var number = MaximumAssignment(overlap, k);
        return labels.Select(label => number[label]).ToArray();
    }
}
