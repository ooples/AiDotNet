namespace AiDotNet.TreeBoosting;

/// <summary>What an explainable boosting model fits: one curve per feature and a grid per chosen pair of features.</summary>
internal sealed class AdditiveModelFit
{
    internal AdditiveModelFit(double intercept, double[][] shapes, List<(int F1, int F2)> pairs, int[] pairBins,
        double[][] pairTerms, int rounds)
    {
        Intercept = intercept;
        Shapes = shapes;
        Pairs = pairs;
        PairBins = pairBins;
        PairTerms = pairTerms;
        Rounds = rounds;
    }

    /// <summary>The bags' mean intercept, before the model corrects it on all rows.</summary>
    internal double Intercept { get; }

    internal double[][] Shapes { get; }

    internal List<(int F1, int F2)> Pairs { get; }

    /// <summary>Per feature: how many bins it has in a pair's grid.</summary>
    internal int[] PairBins { get; }

    /// <summary>Per pair: its grid, row by row, with the first feature's bins as rows.</summary>
    internal double[][] PairTerms { get; }

    /// <summary>The most rounds that any bag boosted the curves for.</summary>
    internal int Rounds { get; }

    /// <summary>What the curves and the pairs add up to for every row, without the intercept.</summary>
    internal double[] Scores(int[][] bins)
    {
        int rows = bins.Length == 0 ? 0 : bins[0].Length;
        var scores = new double[rows];
        for (int f = 0; f < Shapes.Length; f++)
        {
            for (int i = 0; i < rows; i++) scores[i] += Shapes[f][bins[f][i]];
        }

        for (int p = 0; p < Pairs.Count; p++)
        {
            var (f1, f2) = Pairs[p];
            for (int i = 0; i < rows; i++)
            {
                scores[i] += PairTerms[p][AdditiveModelFitter.CoarseBin(bins[f1][i], Shapes[f1].Length, PairBins[f1]) * PairBins[f2]
                    + AdditiveModelFitter.CoarseBin(bins[f2][i], Shapes[f2].Length, PairBins[f2])];
            }
        }

        return scores;
    }
}

/// <summary>
/// Fits the curves and pairs of the two explainable boosting models as InterpretML 0.7.8's EBMModel.fit does: every
/// outer bag boosts the curves on its own training rows and ranks the pairs on top of them, the ranks are averaged, the
/// best pairs are boosted in every bag, and the bags are averaged.
/// </summary>
internal static class AdditiveModelFitter
{
    /// <param name="bins">Per feature: the bin of every row.</param>
    /// <param name="binCounts">Per feature: how many bins it has.</param>
    /// <param name="targets">The target of every row; 0 or 1 for log loss.</param>
    /// <param name="splits">Per outer bag: its training rows and its validation rows.</param>
    /// <param name="mains">How to boost the curves.</param>
    /// <param name="pairs">How to boost the pairs.</param>
    /// <param name="pairCount">How many pairs to fit; 0 fits none.</param>
    /// <param name="pairFeatures">Only the first this many features can be in a pair.</param>
    /// <param name="maxPairBins">The most bins per feature in a pair's grid.</param>
    /// <param name="random">The model's generator.</param>
    internal static AdditiveModelFit Fit(int[][] bins, int[] binCounts, double[] targets,
        IReadOnlyList<(int[] Train, int[] Validation)> splits, AdditiveBoostingSettings mains, AdditiveBoostingSettings pairs,
        int pairCount, int pairFeatures, int maxPairBins, Random random)
    {
        int features = bins.Length, rows = targets.Length, bags = splits.Count;
        var curves = Enumerable.Range(0, features).Select(f => new AdditiveTerm(binCounts[f], 1, bins[f])).ToList();
        var shapes = binCounts.Select(count => new double[count]).ToArray();
        var scores = new double[bags][];
        double intercept = 0;
        long rounds = 0;
        for (int bag = 0; bag < bags; bag++)
        {
            var (train, validation) = splits[bag];
            double start = StartingScore(train, targets, mains.LogLoss);

            // Divided before the sum, so intercepts near the largest double do not overflow it.
            intercept += start / bags;
            var (bagShapes, steps) = AdditiveTermBooster.Boost(curves, targets, Enumerable.Repeat(start, rows).ToArray(),
                train, validation, mains, random);
            if (features > 0) rounds = Math.Max(rounds, (steps + features - 1) / features);

            scores[bag] = Enumerable.Repeat(start, rows).ToArray();
            for (int f = 0; f < features; f++)
            {
                double[] shape = AdditiveShapes.Smooth(bagShapes[f], mains.ShapeSmoothing);
                for (int b = 0; b < shape.Length; b++) shapes[f][b] += shape[b] / bags;
                for (int i = 0; i < rows; i++) scores[bag][i] += shape[bins[f][i]];
            }
        }

        var pairBins = binCounts.Select(count => Math.Min(count, maxPairBins)).ToArray();
        var chosen = new List<(int F1, int F2)>();
        var grids = Array.Empty<double[]>();
        if (pairCount > 0)
        {
            var coarse = Enumerable.Range(0, features)
                .Select(f => bins[f].Select(bin => CoarseBin(bin, binCounts[f], pairBins[f])).ToArray()).ToArray();
            AdditiveTerm Grid((int F1, int F2) pair) => new(pairBins[pair.F1], pairBins[pair.F2],
                coarse[pair.F1].Zip(coarse[pair.F2], (first, second) => first * pairBins[pair.F2] + second).ToArray());

            var candidates = new List<(int F1, int F2)>();
            for (int f1 = 0; f1 < Math.Min(features, pairFeatures); f1++)
            {
                for (int f2 = f1 + 1; f2 < Math.Min(features, pairFeatures); f2++)
                {
                    if (pairBins[f1] >= 2 && pairBins[f2] >= 2) candidates.Add((f1, f2));
                }
            }

            // One grid at a time, as there can be very many candidates.
            var strengths = Enumerable.Range(0, bags).Select(_ => new double[candidates.Count]).ToArray();
            for (int c = 0; c < candidates.Count; c++)
            {
                var grid = Grid(candidates[c]);
                for (int bag = 0; bag < bags; bag++)
                {
                    strengths[bag][c] = AdditiveTermBooster.InteractionStrength(grid, splits[bag].Train, targets, scores[bag], pairs);
                }
            }

            chosen = PoolPairRanks(candidates, strengths, pairCount);
            var terms = chosen.Select(Grid).ToList();
            grids = terms.Select(term => new double[term.Size]).ToArray();
            for (int bag = 0; bag < bags; bag++)
            {
                var (bagGrids, _) = AdditiveTermBooster.Boost(terms, targets, scores[bag], splits[bag].Train,
                    splits[bag].Validation, pairs, random);
                for (int p = 0; p < grids.Length; p++)
                {
                    for (int cell = 0; cell < grids[p].Length; cell++) grids[p][cell] += bagGrids[p][cell] / bags;
                }
            }
        }

        return new AdditiveModelFit(intercept, shapes, chosen, pairBins, grids, (int)Math.Min(int.MaxValue, rounds));
    }

    /// <summary>Whether two bags with the same training rows could still differ.</summary>
    internal static bool IsRandom(AdditiveBoostingSettings settings)
        => settings.SmoothingRounds > 0 || settings.GreedyRatio > 0 || !settings.FixedOrder
            || settings.SubsampleRatio < 1.0 || settings.InnerBags > 0;

    /// <summary>
    /// The bin of a pair's grid that a feature's bin belongs to: the bins are split into <paramref name="coarseCount"/>
    /// contiguous, near-equal groups. Fitting and prediction both use this map, so a cell is the same set of bins in both.
    /// </summary>
    internal static int CoarseBin(int bin, int binCount, int coarseCount)
    {
        if (binCount <= 0 || coarseCount <= 0) return 0;
        int inside = Math.Min(Math.Max(bin, 0), binCount - 1);
        return (int)((long)inside * coarseCount / binCount);
    }

    /// <summary>
    /// The pairs to boost, as InterpretML 0.7.8 merges its bags' FAST rankings: each bag orders the pairs by strength,
    /// strongest first (ties: larger feature indices first, Python's reverse tuple sort), a pair's rank in each bag is
    /// averaged with a running mean, and the <paramref name="count"/> pairs of lowest mean rank are kept (ties: smaller
    /// feature indices first).
    /// </summary>
    internal static List<(int F1, int F2)> PoolPairRanks(IReadOnlyList<(int F1, int F2)> candidates,
        IReadOnlyList<double[]> bagStrengths, int count)
    {
        var meanRank = new double[candidates.Count];
        for (int bag = 0; bag < bagStrengths.Count; bag++)
        {
            var strengths = bagStrengths[bag];
            var order = Enumerable.Range(0, candidates.Count)
                .OrderByDescending(c => strengths[c]).ThenByDescending(c => candidates[c].F1).ThenByDescending(c => candidates[c].F2)
                .ToArray();
            for (int rank = 0; rank < order.Length; rank++)
            {
                int c = order[rank];
                meanRank[c] += (rank - meanRank[c]) / (bag + 1);
            }
        }

        return Enumerable.Range(0, candidates.Count)
            .OrderBy(c => meanRank[c]).ThenBy(c => candidates[c].F1).ThenBy(c => candidates[c].F2)
            .Take(Math.Max(0, count)).Select(c => candidates[c]).ToList();
    }

    /// <summary>The number of pairs to fit: the given one, or the share per feature, rounded up.</summary>
    internal static int PairCount(int? pairs, double pairsPerFeature, int features)
        => pairs ?? (int)Math.Min(int.MaxValue, Math.Ceiling(pairsPerFeature * features));

    /// <summary>Throws when a setting of the boosting cannot be used, instead of quietly fitting something else.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The setting <paramref name="option"/> cannot be used.</exception>
    internal static void Require(bool usable, string option, object? value, string rule)
    {
        if (!usable) throw new ArgumentOutOfRangeException(option, value, $"{option} must be {rule}.");
    }

    /// <summary>The mean target, or its log-odds for log loss.</summary>
    private static double StartingScore(int[] rows, double[] targets, bool logLoss)
    {
        double mean = 0;
        foreach (int i in rows) mean += targets[i] / rows.Length;
        if (!logLoss) return mean;
        double p = Math.Min(Math.Max(mean, 1e-12), 1 - 1e-12);
        return Math.Log(p / (1 - p));
    }
}

/// <summary>
/// What the two explainable boosting models share: the checks of their penalties, the L1 step, and the smoothing of a
/// fitted curve.
/// </summary>
internal static class AdditiveShapes
{
    /// <summary>Throws when a penalty or the smoothing strength is negative, NaN or infinite.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value cannot be used.</exception>
    internal static double RequireStrength(double value, string option)
    {
        if (!(value >= 0) || double.IsInfinity(value))
        {
            throw new ArgumentOutOfRangeException(option, value, $"{option} must be finite and at least 0.");
        }

        return value;
    }

    /// <summary>
    /// The curve with every bin averaged with its two neighbours: <c>(own + s * left + s * right) / (1 + 2 s)</c>, where
    /// an end bin stands in for its missing neighbour. A strength of 0, or fewer than three bins, changes nothing.
    /// </summary>
    internal static double[] Smooth(double[] shape, double strength)
    {
        if (strength == 0 || shape.Length < 3)
        {
            return shape;
        }

        int last = shape.Length - 1;
        // Scale the denominator first so even two very large neighbour weights cannot overflow.
        double scale = Math.Max(1, strength);
        double total = 1 / scale + 2 * (strength / scale);
        double own = (1 / scale) / total;
        double neighbour = (strength / scale) / total;
        var smoothed = new double[shape.Length];
        for (int b = 0; b <= last; b++)
        {
            double left = shape[Math.Max(0, b - 1)];
            double right = shape[Math.Min(last, b + 1)];
            smoothed[b] = own * shape[b] + neighbour * left + neighbour * right;
        }

        return smoothed;
    }
}
