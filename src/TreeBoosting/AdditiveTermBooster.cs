namespace AiDotNet.TreeBoosting;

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
