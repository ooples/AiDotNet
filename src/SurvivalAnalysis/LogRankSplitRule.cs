namespace AiDotNet.SurvivalAnalysis;

/// <summary>A split of a tree node by one feature.</summary>
internal readonly struct LogRankSplit
{
    internal LogRankSplit(int leftCount, double statistic)
    {
        LeftCount = leftCount;
        Statistic = statistic;
    }

    /// <summary>The number of rows on the left.</summary>
    internal int LeftCount { get; }

    /// <summary>The absolute standardized log-rank statistic.</summary>
    internal double Statistic { get; }
}

/// <summary>
/// The log-rank splitting rule of survival trees: the split whose two groups have the most different survival.
/// </summary>
/// <remarks>
/// <para>
/// At the distinct event times t_j let Y_j rows be at risk, d_j have the event, and Y_jL be at risk on the left. The
/// statistic of a split is
/// sum_j (d_jL - Y_jL d_j / Y_j) / sqrt(sum_j d_j (Y_jL / Y_j) (1 - Y_jL / Y_j) (Y_j - d_j) / (Y_j - 1)).
/// </para>
/// <para>
/// Rows move from right to left one at a time. A row with time t adds (its event) - sum over t_j &lt;= t of d_j / Y_j to
/// the numerator. The variance is A - B, with A = sum_j w_j Y_j Y_jL, B = sum_j w_j Y_jL² and
/// w_j = d_j (Y_j - d_j) / ((Y_j - 1) Y_j²), and both follow from running sums. So all splits of a feature together take
/// O(n log n) time and O(n) memory.
/// </para>
/// <para>
/// References: M. LeBlanc, J. Crowley (1993), "Survival trees by goodness of split", JASA 88, 457-467; H. Ishwaran,
/// U. B. Kogalur, E. H. Blackstone, M. S. Lauer (2008), "Random survival forests", Annals of Applied Statistics 2, 841-860.
/// </para>
/// </remarks>
internal static class LogRankSplitRule
{
    // Splits whose statistics differ by less than this share are equal except for rounding.
    private const double RelativeRounding = 1e-10;

    /// <summary>Precomputed node-level survival tables shared across all candidate features at a single tree node.</summary>
    internal readonly struct NodeContext
    {
        internal NodeContext(double[] distinctTimes, double[] hazard, double[] linear, double[] square, bool hasVariance)
        {
            DistinctTimes = distinctTimes;
            Hazard = hazard;
            Linear = linear;
            Square = square;
            HasVariance = hasVariance;
        }

        internal double[] DistinctTimes { get; }
        internal double[] Hazard { get; }
        internal double[] Linear { get; }
        internal double[] Square { get; }
        internal bool HasVariance { get; }
    }

    internal static NodeContext PrepareNode(double[] times, int[] events)
    {
        var counts = SurvivalCounts.Count(times, events);
        int steps = counts.Times.Length;
        var hazard = new double[steps];
        var linear = new double[steps];
        var square = new double[steps];
        double hazardSum = 0;
        double linearSum = 0;
        double squareSum = 0;
        for (int j = 0; j < steps; j++)
        {
            double atRisk = counts.AtRisk[j];
            double deaths = counts.Events[j];
            hazardSum += deaths / atRisk;
            if (atRisk > 1)
            {
                double spread = deaths * (atRisk - deaths) / (atRisk - 1);
                linearSum += spread / atRisk;
                squareSum += spread / (atRisk * atRisk);
            }

            hazard[j] = hazardSum;
            linear[j] = linearSum;
            square[j] = squareSum;
        }

        return new NodeContext(counts.Times, hazard, linear, square, linearSum != 0);
    }

    internal static LogRankSplit? FindBest(NodeContext ctx, double[] sortedValues, double[] times, int[] events, int n, int minLeafSize)
    {
        if (!ctx.HasVariance || n < 2 || minLeafSize > n - minLeafSize)
        {
            return null;
        }

        var distinctTimes = ctx.DistinctTimes;
        var hazard = ctx.Hazard;
        var linear = ctx.Linear;
        var square = ctx.Square;
        int steps = distinctTimes.Length;

        var leftSquares = new PrefixSums(steps);
        var leftRows = new PrefixSums(steps);
        double difference = 0;
        double varianceLinear = 0;
        double varianceSquare = 0;
        LogRankSplit? best = null;
        for (int i = 0; i < n - minLeafSize; i++)
        {
            int k = Array.BinarySearch(distinctTimes, times[i]);
            difference += (events[i] != 0 ? 1.0 : 0.0) - hazard[k];
            varianceLinear += linear[k];

            double rowsUpToHere = leftRows.SumOfFirst(k + 1);
            double shared = leftSquares.SumOfFirst(k + 1) + square[k] * (i - rowsUpToHere);
            varianceSquare += 2 * shared + square[k];
            leftSquares.Add(k, square[k]);
            leftRows.Add(k, 1);

            int left = i + 1;
            if (left < minLeafSize || sortedValues[i] == sortedValues[i + 1])
            {
                continue;
            }

            double variance = varianceLinear - varianceSquare;
            if (variance <= 0)
            {
                continue;
            }

            double statistic = Math.Abs(difference) / Math.Sqrt(variance);
            if (best is not LogRankSplit current || statistic > current.Statistic * (1 + RelativeRounding))
            {
                best = new LogRankSplit(left, statistic);
            }
        }

        return best;
    }

    /// <summary>Finds the split with the largest statistic; of equal ones, the one with the fewest rows on the left.</summary>
    /// <param name="sortedValues">The feature values, ascending, or their ranks. Equal values stay together.</param>
    /// <param name="times">The observed times, or their ranks, in the order of the values.</param>
    /// <param name="events">The event indicators in the same order; 0 means censored.</param>
    /// <param name="minLeafSize">The smallest number of rows on each side.</param>
    /// <returns>The split, or null when none is allowed or none has a variance.</returns>
    internal static LogRankSplit? FindBest(double[] sortedValues, double[] times, int[] events, int minLeafSize)
    {
        int n = sortedValues.Length;
        if (times.Length != n || events.Length != n)
        {
            throw new ArgumentException("Values, times and events must have the same length.");
        }

        if (minLeafSize < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(minLeafSize), minLeafSize, "A leaf needs at least one row.");
        }

        if (n < 2 || minLeafSize > n - minLeafSize)
        {
            return null;
        }

        // Cumulative sums over the distinct observed times; times without an event add nothing.
        var counts = SurvivalCounts.Count(times, events);
        int steps = counts.Times.Length;
        var hazard = new double[steps];
        var linear = new double[steps];
        var square = new double[steps];
        double hazardSum = 0;
        double linearSum = 0;
        double squareSum = 0;
        for (int j = 0; j < steps; j++)
        {
            double atRisk = counts.AtRisk[j];
            double deaths = counts.Events[j];
            hazardSum += deaths / atRisk;
            if (atRisk > 1)
            {
                double spread = deaths * (atRisk - deaths) / (atRisk - 1);
                linearSum += spread / atRisk;
                squareSum += spread / (atRisk * atRisk);
            }

            hazard[j] = hazardSum;
            linear[j] = linearSum;
            square[j] = squareSum;
        }

        if (linearSum == 0)
        {
            return null;
        }

        var leftSquares = new PrefixSums(steps);
        var leftRows = new PrefixSums(steps);
        double difference = 0;
        double varianceLinear = 0;
        double varianceSquare = 0;
        LogRankSplit? best = null;
        for (int i = 0; i < n - minLeafSize; i++)
        {
            // The last observed time this row is at risk at.
            int k = Array.BinarySearch(counts.Times, times[i]);
            difference += (events[i] != 0 ? 1.0 : 0.0) - hazard[k];
            varianceLinear += linear[k];

            // Y_jL grows by one at every step up to k, so B grows by the sum of w_j (2 Y_jL + 1) over these steps. The sum
            // of w_j Y_jL is that of square[min(k, own step)] over the rows on the left.
            double rowsUpToHere = leftRows.SumOfFirst(k + 1);
            double shared = leftSquares.SumOfFirst(k + 1) + square[k] * (i - rowsUpToHere);
            varianceSquare += 2 * shared + square[k];
            leftSquares.Add(k, square[k]);
            leftRows.Add(k, 1);

            int left = i + 1;
            if (left < minLeafSize || !(sortedValues[i] < sortedValues[i + 1]))
            {
                continue;
            }

            double variance = varianceLinear - varianceSquare;
            if (variance <= RelativeRounding * varianceLinear)
            {
                continue;
            }

            // A split with a statistic of 0 is still a split: the features may only separate the rows together.
            double statistic = Math.Abs(difference) <= RelativeRounding * left ? 0.0 : Math.Abs(difference) / Math.Sqrt(variance);
            if (best is not LogRankSplit current || statistic > current.Statistic * (1 + RelativeRounding))
            {
                best = new LogRankSplit(left, statistic);
            }
        }

        return best;
    }
}
