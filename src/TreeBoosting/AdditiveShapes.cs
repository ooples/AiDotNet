namespace AiDotNet.TreeBoosting;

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
            BuildCancellation.ThrowIfRequested();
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
                BuildCancellation.ThrowIfRequested();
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
                BuildCancellation.ThrowIfRequested();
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

    /// <summary>The refusal of a model whose file lacks the pairs it was trained with.</summary>
    internal static InvalidOperationException PairsNotInFile()
        => new("This model was saved by a version before 0.238.0, which left its feature interactions out of the file. It would "
            + "give wrong answers without them. Train it again.");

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
/// One additive term of an explainable boosting model: the cell of every row on a grid of
/// <see cref="Rows"/> x <see cref="Columns"/> bins. A single-feature term has one column.
/// </summary>
internal sealed class AdditiveTerm
{
    internal AdditiveTerm(int rows, int columns, int[] cells)
    {
        Rows = rows;
        Columns = columns;
        Cells = cells;
    }

    internal int Rows { get; }

    internal int Columns { get; }

    /// <summary>Per data row: row bin * <see cref="Columns"/> + column bin.</summary>
    internal int[] Cells { get; }

    internal int Size => Rows * Columns;
}

/// <summary>The settings of one boosting stage (main effects or pairs).</summary>
internal sealed class AdditiveBoostingSettings
{
    /// <summary>Log loss of targets 0 and 1 on scores in log-odds, instead of squared error.</summary>
    internal bool LogLoss { get; set; }

    internal double LearningRate { get; set; }

    internal int MaxLeaves { get; set; }

    internal int MinSamplesLeaf { get; set; }

    internal double MinHessian { get; set; }

    internal double L1 { get; set; }

    internal double L2 { get; set; }

    internal double ShapeSmoothing { get; set; }

    internal int SmoothingRounds { get; set; }

    internal double GreedyRatio { get; set; }

    internal double CyclicProgress { get; set; }

    internal int MaxRounds { get; set; }

    internal int StepsPerTurn { get; set; } = 1;

    /// <summary>0 turns early stopping off.</summary>
    internal int EarlyStoppingRounds { get; set; }

    internal double EarlyStoppingTolerance { get; set; }

    internal double SubsampleRatio { get; set; } = 1.0;

    /// <summary>Bootstrap samples whose steps are averaged; 0 fits every step to the rows themselves.</summary>
    internal int InnerBags { get; set; }

    internal bool FixedOrder { get; set; }
}

/// <summary>
/// Boosts the additive terms of an explainable boosting model for squared error or log loss, as InterpretML 0.7.8 does
/// (_ebm/_boost.py and libebm's PartitionOneDimensionalBoosting, PartitionMultiDimensionalTree, PartitionRandomBoosting
/// and PartitionMultiDimensionalStraight).
/// </summary>
/// <remarks>
/// <para>
/// Boosting starts with smoothing rounds, in which every term in turn is cut at uniformly random bins; the average of
/// many random steps is a smooth curve. Then come cycles of one cyclic round and GreedyRatio greedy rounds. The cyclic
/// round only measures what a step on each term would gain (unless CyclicProgress says to apply it), and each greedy step
/// goes to the term with the largest last known gain.
/// </para>
/// <para>
/// Early stopping counts single steps, not rounds, over a window of EarlyStoppingRounds times the number of terms, and
/// starts after the smoothing rounds. The terms with the lowest held-out error at any step are returned.
/// </para>
/// </remarks>
internal static class AdditiveTermBooster
{
    /// <summary>
    /// Boosts <paramref name="terms"/> on top of <paramref name="scores"/>, which this changes. Returns the selected
    /// terms, before ShapeSmoothing is applied to them, and the number of steps taken.
    /// </summary>
    internal static (double[][] Terms, long Steps) Boost(IReadOnlyList<AdditiveTerm> terms, double[] targets,
        double[] scores, int[] trainRows, int[] validationRows, AdditiveBoostingSettings settings, Random random)
    {
        int count = terms.Count;
        var current = terms.Select(term => new double[term.Size]).ToArray();
        if (count == 0 || trainRows.Length == 0)
        {
            return (current, 0);
        }

        bool stopping = settings.EarlyStoppingRounds > 0 && validationRows.Length > 0;
        var best = current;
        var changed = new bool[count];
        double[] held = Array.Empty<double>();
        double[][] shownTerms = Array.Empty<double[]>();
        double bestError = double.PositiveInfinity, oldBest = double.PositiveInfinity;
        double[] window = Array.Empty<double>();
        int windowIndex = 0;
        if (stopping && settings.MaxRounds > 0)
        {
            // The held-out rows are scored with the shape smoothing applied, as the model will return the terms. The
            // starting scores are a candidate too, so a first step that worsens the held-out error is not kept.
            best = terms.Select(term => new double[term.Size]).ToArray();
            shownTerms = terms.Select(term => new double[term.Size]).ToArray();
            held = validationRows.Select(i => scores[i]).ToArray();
            bestError = Loss(validationRows, targets, held, settings.LogLoss);
            // A window longer than the whole run never fills, so its length needs no more than that.
            window = Enumerable.Repeat(double.PositiveInfinity,
                checked(Math.Min(settings.EarlyStoppingRounds, settings.MaxRounds) * count)).ToArray();
        }

        long maxSteps = (long)settings.MaxRounds * count;
        long greedySteps = (long)Math.Ceiling(Math.Min(settings.GreedyRatio, settings.MaxRounds) * count);
        double progress = greedySteps > 0 ? settings.CyclicProgress : 1.0;
        double progressState = progress;
        int smoothingRounds = settings.SmoothingRounds;
        bool shuffle = greedySteps > 0 || !settings.FixedOrder;

        var order = Enumerable.Range(0, count).ToArray();
        var gains = new SortedSet<(double NegativeGain, int Tie, int Term)>();
        (double NegativeGain, int Tie, int Term)? cachedKey = null;
        double[] cachedUpdate = Array.Empty<double>();
        var samples = new[] { trainRows };
        if (settings.InnerBags > 0)
        {
            samples = Enumerable.Range(0, settings.InnerBags)
                .Select(_ => trainRows.Select(_ => trainRows[random.Next(trainRows.Length)]).ToArray()).ToArray();
        }

        long steps = 0;
        long state = 0;
        while (steps < maxSteps)
        {
            BuildCancellation.ThrowIfRequested();
            if (settings.InnerBags == 0 && state % count == 0)
            {
                samples[0] = Subsample(trainRows, settings.SubsampleRatio, random);
            }

            int t;
            bool apply;
            if (state >= 0)
            {
                if (state == 0)
                {
                    cachedKey = null;
                    gains.Clear();
                    if (shuffle) Shuffle(order, count, random);
                }

                t = order[state];
                apply = progressState >= 1.0 || smoothingRounds > 0;
            }
            else
            {
                var top = gains.Min;
                gains.Remove(top);
                t = top.Term;
                apply = true;
            }

            double[] update;
            (double NegativeGain, int Tie, int Term) key;
            if (cachedKey is { } cached && state < 0)
            {
                // The first greedy step repeats the best step the cyclic round has just measured.
                key = cached;
                update = cachedUpdate;
                cachedKey = null;
            }
            else
            {
                double gain;
                (update, gain) = AveragedStep(terms[t], samples, targets, scores, settings, smoothingRounds > 0, random);
                key = (double.IsNaN(gain) ? 0.0 : -gain, random.Next(), t);
                if (!apply && (cachedKey is not { } least || key.CompareTo(least) < 0))
                {
                    cachedKey = key;
                    cachedUpdate = update;
                }
            }

            gains.Add(key);
            if (apply)
            {
                steps++;
                Apply(terms[t], update, current[t], scores, trainRows);
                for (int extra = 1; extra < settings.StepsPerTurn; extra++)
                {
                    (update, _) = AveragedStep(terms[t], samples, targets, scores, settings, smoothingRounds > 0, random);
                    Apply(terms[t], update, current[t], scores, trainRows);
                }

                changed[t] = true;
                if (stopping)
                {
                    double error = HeldOutError(t);
                    double least = Math.Min(Math.Abs(bestError), Math.Abs(oldBest));
                    double tolerance = double.IsInfinity(least) || double.IsNaN(least) ? 0.0 : least * settings.EarlyStoppingTolerance;
                    if (error <= bestError)
                    {
                        for (int k = 0; k < count; k++)
                        {
                            if (!changed[k]) continue;
                            Array.Copy(current[k], best[k], current[k].Length);
                            changed[k] = false;
                        }

                        bestError = error;
                    }

                    // The random cuts of the smoothing rounds make single steps too uneven to stop on.
                    if (smoothingRounds <= 0)
                    {
                        oldBest = Math.Min(window[windowIndex], oldBest);
                        window[windowIndex] = error;
                        windowIndex = (windowIndex + 1) % window.Length;
                        if (!double.IsInfinity(oldBest) && oldBest - tolerance <= Smallest(window)) break;
                    }
                }
            }

            state++;
            if (state >= count)
            {
                if (smoothingRounds > 0)
                {
                    state = 0;
                    smoothingRounds--;
                }
                else
                {
                    state = -greedySteps;
                    if (progressState >= 1.0) progressState -= 1.0;
                    progressState += progress;
                }
            }
        }

        return (best, steps);

        // Moves the held-out scores by what the changed term contributes now, and returns their loss.
        double HeldOutError(int t)
        {
            var cells = terms[t].Cells;
            var shown = AdditiveShapes.Smooth(current[t], settings.ShapeSmoothing);
            var before = shownTerms[t];
            for (int v = 0; v < validationRows.Length; v++)
            {
                int cell = cells[validationRows[v]];
                held[v] += shown[cell] - before[cell];
            }

            Array.Copy(shown, before, shown.Length);
            return Loss(validationRows, targets, held, settings.LogLoss);
        }
    }
    /// <summary>
    /// How strongly a pair of features interacts, as the FAST ranking measures it: the largest gain of one
    /// cut through each feature, which leaves four quadrants of at least MinSamplesLeaf rows. 0 when no such cut exists.
    /// </summary>
    internal static double InteractionStrength(AdditiveTerm term, int[] rows, double[] targets, double[] scores,
        AdditiveBoostingSettings settings)
    {
        var cells = Histogram(term, rows, targets, scores, settings.LogLoss);
        var grid = new PrefixGrid(cells, term.Rows, term.Columns);
        double l1 = settings.L1, l2 = settings.L2, minHessian = settings.MinHessian;
        int minLeaf = Math.Max(1, settings.MinSamplesLeaf);
        double best = 0;
        for (int r = 1; r < term.Rows; r++)
        {
            for (int c = 1; c < term.Columns; c++)
            {
                var topLeft = grid.Block(0, r, 0, c);
                var topRight = grid.Block(0, r, c, term.Columns);
                var bottomLeft = grid.Block(r, term.Rows, 0, c);
                var bottomRight = grid.Block(r, term.Rows, c, term.Columns);
                if (!topLeft.Holds(minLeaf, minHessian) || !topRight.Holds(minLeaf, minHessian)
                    || !bottomLeft.Holds(minLeaf, minHessian) || !bottomRight.Holds(minLeaf, minHessian))
                {
                    continue;
                }

                best = Math.Max(best, topLeft.Score(l1, l2) + topRight.Score(l1, l2) + bottomLeft.Score(l1, l2) + bottomRight.Score(l1, l2));
            }
        }

        return best > 0 ? best - grid.Block(0, term.Rows, 0, term.Columns).Score(l1, l2) : 0.0;
    }

    private static (double[] Update, double Gain) AveragedStep(AdditiveTerm term, int[][] samples, double[] targets,
        double[] scores, AdditiveBoostingSettings settings, bool randomCuts, Random random)
    {
        var (update, gain) = Step(term, samples[0], targets, scores, settings, randomCuts, random);
        if (samples.Length == 1) return (update, gain);
        for (int bag = 1; bag < samples.Length; bag++)
        {
            var (more, moreGain) = Step(term, samples[bag], targets, scores, settings, randomCuts, random);
            for (int cell = 0; cell < update.Length; cell++) update[cell] += more[cell];
            gain += moreGain;
        }

        for (int cell = 0; cell < update.Length; cell++) update[cell] /= samples.Length;
        return (update, gain / samples.Length);
    }

    /// <summary>One step on a term: the change of every cell, and the gain of its cuts.</summary>
    private static (double[] Update, double Gain) Step(AdditiveTerm term, int[] rows, double[] targets, double[] scores,
        AdditiveBoostingSettings settings, bool randomCuts, Random random)
    {
        if (rows.Length < Math.Max(1, settings.MinSamplesLeaf))
        {
            // Too few rows for even one leaf: a single row must not move the whole term.
            return (new double[term.Size], 0.0);
        }

        var cells = Histogram(term, rows, targets, scores, settings.LogLoss);
        if (randomCuts)
        {
            return RandomStep(cells, term, settings, random);
        }

        return term.Columns == 1 ? CurveStep(cells, settings) : PairStep(cells, term, settings);
    }

    /// <summary>
    /// Cuts every feature of the term at MaxLeaves - 1 uniformly random places. MinSamplesLeaf does not apply here, as in
    /// InterpretML.
    /// </summary>
    private static (double[] Update, double Gain) RandomStep(Cells cells, AdditiveTerm term,
        AdditiveBoostingSettings settings, Random random)
    {
        int[] rowEnds = RandomSlices(term.Rows, settings.MaxLeaves, random);
        int[] columnEnds = RandomSlices(term.Columns, settings.MaxLeaves, random);
        var update = new double[term.Size];
        var total = default(Leaf);
        double children = 0;
        int rowStart = 0;
        foreach (int rowEnd in rowEnds)
        {
            int columnStart = 0;
            foreach (int columnEnd in columnEnds)
            {
                var leaf = default(Leaf);
                for (int r = rowStart; r < rowEnd; r++)
                {
                    for (int c = columnStart; c < columnEnd; c++)
                    {
                        int cell = r * term.Columns + c;
                        leaf = leaf.Plus(cells[cell]);
                    }
                }

                total = total.Plus(leaf);
                children += leaf.Score(settings.L1, settings.L2);
                Fill(update, term.Columns, rowStart, rowEnd, columnStart, columnEnd, leaf, settings);
                columnStart = columnEnd;
            }

            rowStart = rowEnd;
        }

        return (update, Math.Max(0.0, children - total.Score(settings.L1, settings.L2)));
    }

    /// <summary>The ends of the slices that <paramref name="leaves"/> - 1 distinct random cuts make of the bins.</summary>
    private static int[] RandomSlices(int bins, int leaves, Random random)
    {
        int cuts = Math.Min(leaves, bins) - 1;
        if (cuts <= 0) return new[] { bins };
        if (cuts == 1) return new[] { 1 + random.Next(bins - 1), bins };
        var places = Enumerable.Range(1, bins - 1).ToArray();
        Shuffle(places, cuts, random);
        var ends = new int[cuts + 1];
        Array.Copy(places, ends, cuts);
        ends[cuts] = bins;
        Array.Sort(ends);
        return ends;
    }

    /// <summary>
    /// One step on a single feature: a tree of at most MaxLeaves leaves on its bins, grown by the cut of largest gain.
    /// With no cut to make, the whole feature moves by its mean residual.
    /// </summary>
    private static (double[] Update, double Gain) CurveStep(Cells cells, AdditiveBoostingSettings settings)
    {
        int minLeaf = Math.Max(1, settings.MinSamplesLeaf);
        var leaves = new List<(int From, int To, int Cut, double Gain)>();
        void Add(int at, int from, int to)
        {
            var (cut, gain) = BestCut(cells, from, to, minLeaf, settings.MinHessian, settings.L1, settings.L2);
            leaves.Insert(at, (from, to, cut, gain));
        }

        Add(0, 0, cells.Sums.Length);
        double total = 0;
        while (leaves.Count < settings.MaxLeaves)
        {
            int widest = -1;
            for (int k = 0; k < leaves.Count; k++)
            {
                if (leaves[k].Cut >= 0 && (widest < 0 || leaves[k].Gain > leaves[widest].Gain)) widest = k;
            }

            if (widest < 0) break;
            var (from, to, cut, gain) = leaves[widest];
            total += gain;
            leaves.RemoveAt(widest);
            Add(widest, cut, to);
            Add(widest, from, cut);
        }

        var update = new double[cells.Sums.Length];
        foreach (var (from, to, _, _) in leaves)
        {
            Fill(update, 1, from, to, 0, 1, Sum(cells, from, to), settings);
        }

        return (update, total);
    }

    /// <summary>
    /// The cut c in (from, to) of largest gain over bins [from, c) and [c, to), both holding at least
    /// <paramref name="minLeaf"/> rows; -1 when no cut qualifies or none has positive gain.
    /// </summary>
    private static (int Cut, double Gain) BestCut(Cells cells, int from, int to, int minLeaf,
        double minHessian, double l1, double l2)
    {
        var total = Sum(cells, from, to);
        double parent = total.Score(l1, l2);
        var left = default(Leaf);
        int bestCut = -1;
        double bestGain = 0.0;
        for (int c = from + 1; c < to; c++)
        {
            left = left.Plus(cells[c - 1]);
            var right = total.Minus(left);
            if (!left.Holds(minLeaf, minHessian)) continue;
            if (!right.Holds(minLeaf, minHessian)) break;
            double children = left.Score(l1, l2) + right.Score(l1, l2);
            double gain = children - parent;

            // A relative rounding tolerance, so the decision does not depend on the units of the target.
            if (gain > bestGain && gain > 1e-12 * children)
            {
                bestGain = gain;
                bestCut = c;
            }
        }

        return (bestCut, bestGain);
    }

    /// <summary>
    /// One step on a pair: one cut through one feature, then one cut through the other feature on one side of it. That
    /// makes three leaves whatever MaxLeaves says, as in InterpretML. Without an admissible pair of cuts the whole term
    /// moves by its mean residual.
    /// </summary>
    private static (double[] Update, double Gain) PairStep(Cells cells, AdditiveTerm term,
        AdditiveBoostingSettings settings)
    {
        int rows = term.Rows, columns = term.Columns, minLeaf = Math.Max(1, settings.MinSamplesLeaf);
        double l1 = settings.L1, l2 = settings.L2, minHessian = settings.MinHessian;
        var grid = new PrefixGrid(cells, rows, columns);
        var whole = grid.Block(0, rows, 0, columns);
        double bestScore = double.NegativeInfinity;
        var best = (OnRows: true, Outer: 0, InnerLow: true, Inner: 0);
        foreach (bool onRows in new[] { true, false })
        {
            int outerBins = onRows ? rows : columns, innerBins = onRows ? columns : rows;
            for (int outer = 1; outer < outerBins; outer++)
            {
                foreach (bool innerLow in new[] { true, false })
                {
                    int from = innerLow ? 0 : outer, to = innerLow ? outer : outerBins;
                    var split = onRows ? grid.Block(from, to, 0, columns) : grid.Block(0, rows, from, to);
                    var other = whole.Minus(split);
                    if (!other.Holds(minLeaf, minHessian) || split.Count < 2 * minLeaf) continue;
                    double otherScore = other.Score(l1, l2);
                    for (int inner = 1; inner < innerBins; inner++)
                    {
                        var low = onRows ? grid.Block(from, to, 0, inner) : grid.Block(0, inner, from, to);
                        if (!low.Holds(minLeaf, minHessian)) continue;
                        var high = split.Minus(low);
                        if (!high.Holds(minLeaf, minHessian)) break;
                        double score = otherScore + low.Score(l1, l2) + high.Score(l1, l2);

                        // Two ways of cutting can part the occupied cells alike; rounding must not choose between them,
                        // or a rescaled target would give another model.
                        if (score > bestScore + 1e-12 * Math.Abs(bestScore) || double.IsNegativeInfinity(bestScore))
                        {
                            bestScore = score;
                            best = (onRows, outer, innerLow, inner);
                        }
                    }
                }
            }
        }

        var update = new double[term.Size];
        double gain = bestScore - whole.Score(l1, l2);
        if (!(gain > 1e-12 * Math.Abs(bestScore)))
        {
            Fill(update, columns, 0, rows, 0, columns, whole, settings);
            return (update, 0.0);
        }

        // The three leaves as ranges of the outer feature (from, to) and the inner feature (low, high).
        int outerEnd = best.OnRows ? rows : columns, innerEnd = best.OnRows ? columns : rows;
        int splitFrom = best.InnerLow ? 0 : best.Outer, splitTo = best.InnerLow ? best.Outer : outerEnd;
        FillLeaf(best.InnerLow ? best.Outer : 0, best.InnerLow ? outerEnd : best.Outer, 0, innerEnd);
        FillLeaf(splitFrom, splitTo, 0, best.Inner);
        FillLeaf(splitFrom, splitTo, best.Inner, innerEnd);
        return (update, gain);

        void FillLeaf(int from, int to, int low, int high)
        {
            var (r0, r1, c0, c1) = best.OnRows ? (from, to, low, high) : (low, high, from, to);
            Fill(update, columns, r0, r1, c0, c1, grid.Block(r0, r1, c0, c1), settings);
        }
    }

    private static void Fill(double[] update, int columns, int rowFrom, int rowTo, int columnFrom, int columnTo, Leaf leaf,
        AdditiveBoostingSettings settings)
    {
        double value = settings.LearningRate * leaf.Value(settings.L1, settings.L2);
        for (int r = rowFrom; r < rowTo; r++)
        {
            for (int c = columnFrom; c < columnTo; c++) update[r * columns + c] = value;
        }
    }

    private static void Apply(AdditiveTerm term, double[] update, double[] current, double[] scores, int[] rows)
    {
        for (int cell = 0; cell < update.Length; cell++) current[cell] += update[cell];
        int[] cells = term.Cells;
        foreach (int i in rows) scores[i] += update[cells[i]];
    }

    private static Cells Histogram(AdditiveTerm term, int[] rows, double[] targets, double[] scores, bool logLoss)
    {
        var sums = new double[term.Size];
        var counts = new double[term.Size];
        var hessians = logLoss ? new double[term.Size] : counts;
        int[] cells = term.Cells;
        foreach (int i in rows)
        {
            int cell = cells[i];
            counts[cell] += 1.0;
            if (logLoss)
            {
                double p = Probability(scores[i]);
                sums[cell] += targets[i] - p;
                hessians[cell] += p * (1 - p);
            }
            else
            {
                sums[cell] += targets[i] - scores[i];
            }
        }

        return new Cells(sums, hessians, counts);
    }

    /// <summary>The probability of target 1 at a score in log-odds.</summary>
    internal static double Probability(double score)
        => score >= 0 ? 1.0 / (1.0 + Math.Exp(-score)) : Math.Exp(score) / (1.0 + Math.Exp(score));

    private static Leaf Sum(Cells cells, int from, int to)
    {
        var sum = default(Leaf);
        for (int b = from; b < to; b++) sum = sum.Plus(cells[b]);
        return sum;
    }

    private static double Loss(int[] rows, double[] targets, double[] held, bool logLoss)
    {
        double total = 0;
        for (int v = 0; v < rows.Length; v++)
        {
            double target = targets[rows[v]];
            if (logLoss)
            {
                // log(1 + exp(-score)) for target 1 and log(1 + exp(score)) for target 0, without overflow.
                double margin = target > 0.5 ? -held[v] : held[v];
                total += margin > 0 ? margin + Math.Log(1 + Math.Exp(-margin)) : Math.Log(1 + Math.Exp(margin));
            }
            else
            {
                total += (target - held[v]) * (target - held[v]);
            }
        }

        return total / rows.Length;
    }

    private static double Smallest(double[] values)
    {
        double smallest = double.PositiveInfinity;
        foreach (double value in values)
        {
            if (value < smallest) smallest = value;
        }

        return smallest;
    }

    /// <summary>All rows, or a share of them drawn without replacement.</summary>
    private static int[] Subsample(int[] rows, double ratio, Random random)
    {
        if (ratio >= 1.0) return rows;
        int size = Math.Max(1, (int)(rows.Length * ratio));
        var copy = (int[])rows.Clone();
        Shuffle(copy, size, random);
        Array.Resize(ref copy, size);
        return copy;
    }

    /// <summary>After the call the first <paramref name="count"/> entries are a uniform random selection in random order.</summary>
    internal static void Shuffle(int[] values, int count, Random random)
    {
        int limit = Math.Min(count, values.Length - 1);
        for (int i = 0; i < limit; i++)
        {
            int j = i + random.Next(values.Length - i);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    /// <summary>Per cell of a term: the negative gradients, the hessians (squared error: the rows) and the rows.</summary>
    private readonly struct Cells
    {
        internal Cells(double[] sums, double[] hessians, double[] counts)
        {
            Sums = sums;
            Hessians = hessians;
            Counts = counts;
        }

        internal double[] Sums { get; }

        internal double[] Hessians { get; }

        internal double[] Counts { get; }

        internal Leaf this[int cell] => new(Sums[cell], Hessians[cell], Counts[cell]);
    }

    /// <summary>The totals of a group of cells.</summary>
    private readonly struct Leaf
    {
        private readonly double _sum;

        internal Leaf(double sum, double hessian, double count)
        {
            _sum = sum;
            Hessian = hessian;
            Count = count;
        }

        private double Hessian { get; }

        internal double Count { get; }

        internal Leaf Plus(Leaf other) => new(_sum + other._sum, Hessian + other.Hessian, Count + other.Count);

        internal Leaf Minus(Leaf other) => new(_sum - other._sum, Hessian - other.Hessian, Count - other.Count);

        internal bool Holds(int minRows, double minHessian) => Count >= minRows && Hessian >= minHessian;

        internal double Value(double l1, double l2)
            => Count > 0 && Hessian > 0 ? TreeGrower.Shrink(_sum, l1) / (Hessian + l2) : 0.0;

        /// <summary>How much the loss drops when the leaf takes its value.</summary>
        internal double Score(double l1, double l2)
        {
            if (!(Count > 0 && Hessian > 0)) return 0.0;
            double shrunk = TreeGrower.Shrink(_sum, l1);
            return shrunk * shrunk / (Hessian + l2);
        }
    }

    /// <summary>Running totals of a grid, so that the totals of any block take four lookups.</summary>
    private sealed class PrefixGrid
    {
        private readonly Leaf[] _totals;
        private readonly int _stride;

        internal PrefixGrid(Cells cells, int rows, int columns)
        {
            _stride = columns + 1;
            _totals = new Leaf[(rows + 1) * _stride];
            for (int r = 0; r < rows; r++)
            {
                var row = default(Leaf);
                for (int c = 0; c < columns; c++)
                {
                    row = row.Plus(cells[r * columns + c]);
                    int at = (r + 1) * _stride + c + 1;
                    _totals[at] = _totals[at - _stride].Plus(row);
                }
            }
        }

        internal Leaf Block(int rowFrom, int rowTo, int columnFrom, int columnTo)
        {
            int top = rowFrom * _stride, bottom = rowTo * _stride;
            return _totals[bottom + columnTo].Minus(_totals[top + columnTo])
                .Minus(_totals[bottom + columnFrom]).Plus(_totals[top + columnFrom]);
        }
    }
}
