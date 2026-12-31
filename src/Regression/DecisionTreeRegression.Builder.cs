using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Regression;

/// <content>
/// The one tree builder behind every training path: any split criterion, best or random thresholds, with or without
/// sample weights. The rules follow scikit-learn's DepthFirstTreeBuilder and splitters (sklearn/tree/_tree.pyx and
/// _splitter.pyx, 1.10).
/// </content>
public partial class DecisionTreeRegression<T>
{
    // scikit-learn's EPSILON, sys.float_info.epsilon: an impurity this small is rounding error, not spread.
    private const double PureNodeImpurity = 2.220446049250313e-16;

    /// <summary>The fitted tree, for ensembles that hold trees of this type.</summary>
    internal DecisionTreeNode<T>? GetRoot() => Root;

    /// <summary>Replaces the fitted tree, keeping the model's settings.</summary>
    internal void SetRoot(DecisionTreeNode<T> root) => Root = root;

    /// <summary>The fitted tree.</summary>
    internal DecisionTreeNode<T>? FittedRoot => Root;

    /// <summary>Turns the features of a tree trained on some columns of a wider matrix into that matrix's own.</summary>
    internal void RenumberFeatures(int[] columns, int featureCount)
    {
        foreach (var node in TreeNodes.ParentsFirst(Root))
        {
            if (!node.IsLeaf) node.FeatureIndex = columns[node.FeatureIndex];
        }

        ImportancesFromTree(featureCount);
    }

    /// <summary>
    /// Fits the tree on the given rows of feature-major columns, without copying the rows into a matrix first.
    /// </summary>
    /// <param name="columns">The features, <c>columns[feature][row]</c>.</param>
    /// <param name="target">The target of every row.</param>
    /// <param name="rows">The rows to train on. A row may appear more than once, as in a bootstrap sample.</param>
    /// <param name="weights">The weight of every row, or null when all rows count the same.</param>
    /// <param name="spreads">Receives the spread of every column whose values the root sorts, when given.</param>
    internal void TrainOnColumns(double[][] columns, double[] target, int[] rows, double[]? weights = null,
        ColumnSpreads? spreads = null)
    {
        foreach (var column in columns)
        {
            if (column.Length != target.Length)
                throw new ArgumentException(
                    $"Target count ({target.Length}) must match every column's row count ({column.Length}).", nameof(target));
        }

        if (weights is not null && weights.Length != target.Length)
            throw new ArgumentException(
                $"Weight count ({weights.Length}) must match the number of rows ({target.Length}).", nameof(weights));

        foreach (int row in rows)
        {
            if ((uint)row >= (uint)target.Length)
                throw new ArgumentOutOfRangeException(nameof(rows), $"Row {row} is outside the {target.Length} training rows.");
        }

        // Both public fits and ensemble members enter here. Keep one seeded stream for this build only.
        // TreeFit is strictly single-threaded per tree, so a plain System.Random avoids LockedRandom lock overhead.
        int usedSeed = AiDotNet.Helpers.FitSeed.Choose(_options.Seed);
        UsedSeed = usedSeed;
#pragma warning disable AIDN072
        var random = new Random(usedSeed);
#pragma warning restore AIDN072

        // Rows of weight zero take no part in the fit: they fill no leaf and place no threshold.
        int[] used = weights is null ? (int[])rows.Clone() : Array.FindAll(rows, row => weights[row] > 0.0);
        if (used.Length == 0)
        {
            double mean = 0.0;
            foreach (int row in rows) mean += target[row] / rows.Length;
            Root = new DecisionTreeNode<T> { IsLeaf = true, Prediction = NumOps.FromDouble(mean) };
        }
        else
        {
            var fit = new TreeFit(columns, target, weights, used, random, _options.SplitCriterion == SplitCriterion.MeanAbsoluteError)
            {
                Spreads = used.Length == target.Length ? spreads : null,
            };
            Root = BuildTree(fit, used.Length);
        }

        ImportancesFromTree(columns.Length);
    }

    private void TrainOnMatrix(Matrix<T> x, Vector<T> y, double[]? weights)
    {
        var rows = new int[x.Rows];
        for (int i = 0; i < rows.Length; i++) rows[i] = i;
        var columns = ToColumns(x);
        var spreads = ColumnSpreads.Empty(columns.Length);
        TrainOnColumns(columns, ToDoubles(y), rows, weights, spreads);
        // The columns the root did not visit, because it was a leaf or drew other features.
        spreads.MeasureRest(columns);
        SetColumnSpreads(spreads);
    }

    /// <summary>The training data of one fit and the buffers its split searches share, so a node allocates none.</summary>
    private sealed class TreeFit
    {
        public TreeFit(double[][] columns, double[] target, double[]? weights, int[] rows, Random random, bool absoluteError)
        {
            Columns = columns;
            Target = target;
            Weights = weights;
            Rows = rows;
            Random = random;
            int n = rows.Length;
            Keys = new double[n];
            Order = new int[n];
            Missing = new int[n];
            Right = new int[n];
            FeatureKeys = new long[columns.Length];
            Features = new int[columns.Length];
            foreach (int row in rows) TotalWeight += WeightOf(row);
            if (absoluteError) Absolute = new AbsoluteErrorScan(n, target.Length);
        }

        public double[][] Columns { get; }
        public double[] Target { get; }
        public double[]? Weights { get; }
        public int[] Rows { get; }
        public double TotalWeight { get; }
        public double[] Keys { get; }
        public int[] Order { get; }
        public int[] Missing { get; }
        public int[] Right { get; }
        public Random Random { get; }
        public long[] FeatureKeys { get; }
        public int[] Features { get; }
        public AbsoluteErrorScan? Absolute { get; }

        /// <summary>Where the root records the spreads of the columns it sorts; null when nobody asked.</summary>
        public ColumnSpreads? Spreads { get; set; }

        public double WeightOf(int row) => Weights is null ? 1.0 : Weights[row];
    }

    /// <summary>The totals of one node.</summary>
    private readonly struct NodeTotals(double weight, double sum, double sumSquares, double impurity, double median = 0, double origin = 0)
    {
        public double Weight { get; } = weight;
        public double Origin { get; } = origin;
        public double Sum { get; } = sum;
        public double SumSquares { get; } = sumSquares;
        public double Impurity { get; } = impurity;
        public double Median { get; } = median;
    }

    /// <summary>The best split found so far in a node.</summary>
    private struct SplitChoice
    {
        public int Feature;
        public double Threshold;
        public double Reduction;
        public bool MissingLeft;
        public bool SawMissing;
    }

    // Depth first and left before right, as scikit-learn's DepthFirstTreeBuilder, with the open nodes on a stack of its own:
    // without a depth limit a tree can be deeper than the thread's stack.
    private DecisionTreeNode<T> BuildTree(TreeFit fit, int count)
    {
        var root = BuildNode(fit, 0, count, 0);
        var pending = new Stack<(DecisionTreeNode<T> Parent, bool Left, int Start, int Depth)>();
        Expect(root, 0, 0);
        while (pending.Count > 0)
        {
            var (parent, left, start, depth) = pending.Pop();
            var child = BuildNode(fit, start, left ? parent.LeftSampleCount : parent.RightSampleCount, depth);
            if (left) parent.Left = child;
            else parent.Right = child;
            Expect(child, start, depth);
        }

        return root;

        void Expect(DecisionTreeNode<T> node, int start, int depth)
        {
            if (node.IsLeaf) return;
            pending.Push((node, false, start + node.LeftSampleCount, depth + 1));
            pending.Push((node, true, start, depth + 1));
        }
    }

    // One node, without its children; its rows are left in the order left side, right side.
    private DecisionTreeNode<T> BuildNode(TreeFit fit, int start, int count, int depth)
    {
        BuildCancellation.ThrowIfRequested();
        var rows = new ReadOnlySpan<int>(fit.Rows, start, count);
        var totals = Measure(fit, rows);
        int minLeaf = Math.Max(1, _options.MinSamplesLeaf);
        if (depth >= _options.MaxDepth || count < _options.MinSamplesSplit)
        {
            return MakeLeaf(fit, rows, totals);
        }

        int numFeatures = fit.Columns.Length;
        int featuresToConsider = (int)Math.Min(numFeatures, Math.Max(1, _options.MaxFeatures * numFeatures));
        DrawFeatures(fit);

        // A pure node is a leaf, as in scikit-learn's tree builder (impurity <= EPSILON). Without this, a node whose
        // targets are all equal still split on whichever zero-gain boundary came first: a gradient-boosting stage on
        // Iris grew a depth-3 tree where scikit-learn grows one split, and new points were routed by those
        // arbitrary splits.
        if (totals.Impurity <= PureNodeImpurity || count < 2 * minLeaf)
        {
            return MakeLeaf(fit, rows, totals);
        }

        // Constant features cannot be split, so they do not use up the draw unless something else was found:
        // scikit-learn keeps drawing until one drawn feature varies within the node.
        fit.Absolute?.RankTargets(fit.Target, rows);
        var best = new SplitChoice { Feature = -1, Reduction = double.NegativeInfinity };
        int constants = 0;
        for (int visited = 0; visited < numFeatures && (visited < featuresToConsider || visited <= constants); visited++)
        {
            bool varies = UseRandomThresholds
                ? TryRandomSplit(fit, rows, fit.Features[visited], totals, minLeaf, ref best)
                : TryBestSplit(fit, rows, fit.Features[visited], totals, minLeaf, ref best);
            if (!varies) constants++;
        }

        // The decrease is weighted by the share of the training weight that reaches this node.
        if (best.Feature == -1
            || (totals.Weight / fit.TotalWeight * best.Reduction) + PureNodeImpurity < _options.MinImpurityDecrease)
        {
            return MakeLeaf(fit, rows, totals);
        }

        // Stable partition of the segment: the left rows first, each side in its original order.
        var column = fit.Columns[best.Feature];
        var segment = new Span<int>(fit.Rows, start, count);
        int leftCount = 0, rightCount = 0;
        for (int i = 0; i < count; i++)
        {
            int row = segment[i];
            if (GoesLeft(column[row], best.Threshold, best.MissingLeft)) segment[leftCount++] = row;
            else fit.Right[rightCount++] = row;
        }

        // A side is empty only when nothing moved.
        if (leftCount == 0 || rightCount == 0)
        {
            return MakeLeaf(fit, rows, totals);
        }

        new ReadOnlySpan<int>(fit.Right, 0, rightCount).CopyTo(segment.Slice(leftCount));

        return new DecisionTreeNode<T>
        {
            FeatureIndex = best.Feature,
            SplitValue = NumOps.FromDouble(best.Threshold),
            IsLeaf = false,
            // A split that saw no missing value in training sends one to the larger child when it predicts.
            MissingGoesLeft = best.SawMissing ? best.MissingLeft : leftCount > rightCount,
            NodeImportance = NumOps.FromDouble(best.Reduction * totals.Weight),
            NodeImpurity = NumOps.FromDouble(totals.Impurity),
            LeftSampleCount = leftCount,
            RightSampleCount = rightCount,
        };
    }

    private static bool GoesLeft(double value, double threshold, bool missingLeft) =>
        value < threshold || (missingLeft && double.IsNaN(value));

    /// <summary>
    /// Draws a uniformly random feature order by sorting random keys; the feature index breaks ties, so the order is
    /// that of a stable sort by key.
    /// </summary>
    private static void DrawFeatures(TreeFit fit)
    {
        var keys = fit.FeatureKeys;
        for (int f = 0; f < keys.Length; f++) keys[f] = ((long)fit.Random.Next() << 32) | (uint)f;
        Array.Sort(keys);
        for (int k = 0; k < keys.Length; k++) fit.Features[k] = (int)(keys[k] & 0xFFFFFFFFL);
    }

    private NodeTotals Measure(TreeFit fit, ReadOnlySpan<int> rows)
    {
        // Center both the node and its split scans to preserve small differences on large target offsets.
        double origin = fit.Target[rows[0]];
        double weight = 0.0, sum = 0.0, squares = 0.0;
        foreach (int row in rows)
        {
            double w = fit.WeightOf(row);
            double y = fit.Target[row] - origin;
            weight += w;
            sum += w * y;
            squares += w * y * y;
        }

        if (fit.Absolute is { } absolute)
        {
            var (median, error) = absolute.Median(fit, rows);
            return new NodeTotals(weight, sum, squares, error / weight, median);
        }

        double mean = sum / weight;
        return new NodeTotals(weight, sum, squares, (squares / weight) - (mean * mean), origin: origin);
    }

    // Subtracting a large opposite-signed origin can round away the entire mean. Sum the
    // original targets with compensation only at leaves, keeping split scans centered.
    private static double LeafMean(TreeFit fit, ReadOnlySpan<int> rows, double weight)
    {
        double sum = 0, correction = 0;
        foreach (int row in rows)
        {
            double term = fit.WeightOf(row) * fit.Target[row];
            double next = sum + term;
            correction += Math.Abs(sum) >= Math.Abs(term) ? (sum - next) + term : (term - next) + sum;
            sum = next;
        }

        double mean = (sum + correction) / weight;
        if (!double.IsInfinity(mean) && !double.IsNaN(mean)) return mean;

        // A finite mean can still have an overflowing weighted sum.
        double scale = 0;
        foreach (int row in rows) scale = Math.Max(scale, Math.Abs(fit.Target[row]));
        if (scale == 0) return 0;
        sum = 0;
        foreach (int row in rows) sum += fit.WeightOf(row) * (fit.Target[row] / scale);
        return scale * (sum / weight);
    }

    private DecisionTreeNode<T> MakeLeaf(TreeFit fit, ReadOnlySpan<int> rows, NodeTotals totals) => new()
    {
        IsLeaf = true,
        Prediction = NumOps.FromDouble(fit.Absolute is null ? LeafMean(fit, rows, totals.Weight) : totals.Median),
        NodeImpurity = NumOps.FromDouble(totals.Impurity),
    };

    /// <summary>Tries every threshold of one feature. Returns false when the feature is constant in the node.</summary>
    private bool TryBestSplit(
        TreeFit fit, ReadOnlySpan<int> rows, int feature, NodeTotals totals, int minLeaf, ref SplitChoice best)
    {
        var column = fit.Columns[feature];
        int observed = 0, missing = 0;
        foreach (int row in rows)
        {
            double value = column[row];
            if (double.IsNaN(value))
            {
                fit.Missing[missing++] = row;
                continue;
            }

            fit.Keys[observed] = value;
            fit.Order[observed++] = row;
        }

        if (observed == 0) return false;
        Array.Sort(fit.Keys, fit.Order, 0, observed);
        if (rows.Length == fit.Rows.Length) fit.Spreads?.SetFromSorted(feature, new ReadOnlySpan<double>(fit.Keys, 0, observed));
        if (missing == 0 && fit.Keys[0] == fit.Keys[observed - 1]) return false;

        // Rows without a value go to one side together; both sides are tried, right first.
        Array.Copy(fit.Missing, 0, fit.Order, observed, missing);
        ScanThresholds(fit, feature, observed, missing, missingLeft: false, totals, minLeaf, ref best);
        if (missing > 0)
        {
            Array.Copy(fit.Order, 0, fit.Order, missing, observed);
            Array.Copy(fit.Missing, 0, fit.Order, 0, missing);
            ScanThresholds(fit, feature, observed, missing, missingLeft: true, totals, minLeaf, ref best);
        }

        return true;
    }

    [AiDotNet.Attributes.ScalarKernel("A sweep with running sums: each candidate threshold extends the previous one's left side by one row.")]
    private void ScanThresholds(
        TreeFit fit, int feature, int observed, int missing, bool missingLeft, NodeTotals totals, int minLeaf,
        ref SplitChoice best)
    {
        int count = observed + missing;
        var keys = fit.Keys;
        var order = fit.Order;

        // Fast path for unweighted MSE/Friedman without missing values (the common case).
        if (fit.Weights is null && fit.Absolute is null && missing == 0)
        {
            double totalSum = totals.Sum;
            double invN = 1.0 / count;
            double totalTerm = totalSum * totalSum * invN;
            if (double.IsInfinity(totalTerm))
            {
                totalTerm = (totalSum * invN) * totalSum;
            }
            double origin = totals.Origin;
            var target = fit.Target;
            double fastLeftSum = 0.0;
            int maxP = count - minLeaf;
            for (int p = 0; p < maxP; p++)
            {
                fastLeftSum += target[order[p]] - origin;
                int nextP = p + 1;
                if (nextP >= minLeaf && keys[nextP] != keys[p])
                {
                    double rightSum = totalSum - fastLeftSum;
                    double score = (fastLeftSum * fastLeftSum / nextP) + (rightSum * rightSum / (count - nextP));
                    if (double.IsInfinity(score))
                    {
                        score = (fastLeftSum / nextP) * fastLeftSum
                            + (rightSum / (count - nextP)) * rightSum;
                    }
                    double reduction = (score - totalTerm) * invN;
                    if (reduction > best.Reduction)
                    {
                        best.Reduction = reduction;
                        best.Feature = feature;
                        best.Threshold = SplitBetween(keys[p], keys[nextP]);
                        best.MissingLeft = false;
                        best.SawMissing = false;
                    }
                }
            }

            return;
        }

        fit.Absolute?.Scan(fit, count);

        double leftWeight = 0.0, leftSum = 0.0, leftSquares = 0.0;
        for (int p = 0; p < count; p++)
        {
            // Position p puts the first p rows of the order on the left. It is a candidate between two distinct values,
            // and between all the values and the missing rows.
            int k = missingLeft ? p - missing : p;
            bool boundary = k > 0 && (k == observed || keys[k] != keys[k - 1]) && (missingLeft || k <= observed);
            if (boundary && p >= minLeaf && count - p >= minLeaf)
            {
                double reduction = fit.Absolute is { } absolute
                    ? totals.Impurity - ((absolute.LeftError[p] + absolute.RightError[p]) / totals.Weight)
                    : VarianceReduction(totals, leftWeight, leftSum, leftSquares);
                if (reduction > best.Reduction)
                {
                    best.Reduction = reduction;
                    best.Feature = feature;
                    best.Threshold = k == observed ? double.PositiveInfinity : SplitBetween(keys[k - 1], keys[k]);
                    best.MissingLeft = missingLeft;
                    best.SawMissing = missing > 0;
                }
            }

            int row = order[p];
            double w = fit.WeightOf(row);
            double y = fit.Target[row] - totals.Origin;
            leftWeight += w;
            leftSum += w * y;
            leftSquares += w * y * y;
        }
    }

    /// <summary>
    /// Tries one threshold drawn uniformly between the node's smallest and largest value of the feature (extremely
    /// randomized trees). Returns false when the feature is constant in the node.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One pass per candidate feature over the node's rows, accumulating the two sides of a single random threshold.")]
    private bool TryRandomSplit(
        TreeFit fit, ReadOnlySpan<int> rows, int feature, NodeTotals totals, int minLeaf, ref SplitChoice best)
    {
        var column = fit.Columns[feature];
        double min = double.PositiveInfinity, max = double.NegativeInfinity;
        int missing = 0;
        foreach (int row in rows)
        {
            double value = column[row];
            if (double.IsNaN(value)) { missing++; continue; }
            if (value < min) min = value;
            if (value > max) max = value;
        }

        if (missing == rows.Length || (missing == 0 && !(max > min))) return false;

        bool missingLeft = missing > 0 && fit.Random.Next(2) == 1;
        double threshold = Representable(min + (fit.Random.NextDouble() * (max - min)), min, max);

        int left = 0, right = 0;
        double leftWeight = 0.0, leftSum = 0.0, leftSquares = 0.0;
        foreach (int row in rows)
        {
            if (!GoesLeft(column[row], threshold, missingLeft))
            {
                fit.Right[right++] = row;
                continue;
            }

            double w = fit.WeightOf(row);
            double y = fit.Target[row] - totals.Origin;
            leftWeight += w;
            leftSum += w * y;
            leftSquares += w * y * y;
            fit.Order[left++] = row;
        }

        if (left < minLeaf || right < minLeaf) return true;

        double reduction;
        if (fit.Absolute is { } absolute)
        {
            double leftError = absolute.Median(fit, new ReadOnlySpan<int>(fit.Order, 0, left)).Error;
            double rightError = absolute.Median(fit, new ReadOnlySpan<int>(fit.Right, 0, right)).Error;
            reduction = totals.Impurity - ((leftError + rightError) / totals.Weight);
        }
        else
        {
            reduction = VarianceReduction(totals, leftWeight, leftSum, leftSquares);
        }

        if (reduction > best.Reduction)
        {
            best.Reduction = reduction;
            best.Feature = feature;
            best.Threshold = threshold;
            best.MissingLeft = missingLeft;
            best.SawMissing = missing > 0;
        }

        return true;
    }

    /// <summary>
    /// The drop in weighted variance. Squared error and Friedman's score use it too: within a node all three are
    /// increasing functions of the same quantity, wL * wR * (meanL - meanR)^2, so they choose the same split.
    /// </summary>
    private static double VarianceReduction(NodeTotals totals, double leftWeight, double leftSum, double leftSquares)
    {
        double rightWeight = totals.Weight - leftWeight;
        double leftMean = leftSum / leftWeight;
        double rightMean = (totals.Sum - leftSum) / rightWeight;
        double leftVariance = (leftSquares / leftWeight) - (leftMean * leftMean);
        double rightVariance = ((totals.SumSquares - leftSquares) / rightWeight) - (rightMean * rightMean);
        return totals.Impurity
            - ((leftWeight / totals.Weight * leftVariance) + (rightWeight / totals.Weight * rightVariance));
    }

    // scikit-learn sends x <= t left, for t halfway between the two values the split separates. The rows are routed by
    // x < threshold here, so the threshold is the next value above t.
    private double SplitBetween(double lower, double upper)
    {
        double midpoint = (lower / 2) + (upper / 2);
        // scikit-learn's own fallback: a midpoint that rounds onto the upper value becomes the lower value.
        if (midpoint >= upper) midpoint = lower;
        return Representable(NextUp(midpoint), lower, upper);
    }

    // The threshold is stored as T. Between two neighbouring floats the midpoint rounds onto one of them, and rounded
    // onto the lower one it would send that value right at prediction after training had sent it left.
    private double Representable(double threshold, double lower, double upper)
    {
        double stored = NumOps.ToDouble(NumOps.FromDouble(threshold));
        return stored > lower && stored <= upper ? stored : upper;
    }

    private static double NextUp(double value)
    {
        if (double.IsNaN(value) || double.IsPositiveInfinity(value)) return value;
        if (value == 0.0) return double.Epsilon;
        long bits = BitConverter.DoubleToInt64Bits(value);
        return BitConverter.Int64BitsToDouble(value > 0.0 ? bits + 1 : bits - 1);
    }

    /// <summary>
    /// Sums of absolute deviations from the weighted median, for every split position of an ordered node. A Fenwick tree
    /// over the target ranks holds the weight and the weighted target of one side, so each added row costs O(log n)
    /// instead of a fresh sort of both sides.
    /// </summary>
    private sealed class AbsoluteErrorScan(int rows, int targets)
    {
        private readonly int[] _rankOfRow = new int[targets];
        private readonly double[] _sorted = new double[rows];
        private readonly int[] _sortedRows = new int[rows];
        private readonly double[] _weightTree = new double[rows + 1];
        private readonly double[] _sumTree = new double[rows + 1];
        private int _count;
        private double _weight;
        private double _sum;

        /// <summary>At position p, the absolute error of the first p rows of the order.</summary>
        public double[] LeftError { get; } = new double[rows + 1];

        /// <summary>At position p, the absolute error of the rows from p on.</summary>
        public double[] RightError { get; } = new double[rows + 1];

        /// <summary>Ranks the node's targets; every scan of the node uses these ranks.</summary>
        public void RankTargets(double[] target, ReadOnlySpan<int> rows)
        {
            SortTargets(target, rows);
            for (int i = 0; i < rows.Length; i++) _rankOfRow[_sortedRows[i]] = i;
        }

        public void Scan(TreeFit fit, int count)
        {
            Reset(count);
            LeftError[0] = 0.0;
            for (int p = 0; p < count; p++)
            {
                Add(fit, fit.Order[p]);
                LeftError[p + 1] = Error();
            }

            Reset(count);
            RightError[count] = 0.0;
            for (int p = count - 1; p >= 0; p--)
            {
                Add(fit, fit.Order[p]);
                RightError[p] = Error();
            }
        }

        /// <summary>
        /// The weighted median of the rows and their absolute error around it. When exactly half the weight lies at or
        /// below a value, the median is the average of that value and the next, as in scikit-learn.
        /// </summary>
        public (double Median, double Error) Median(TreeFit fit, ReadOnlySpan<int> rows)
        {
            // A buffer of its own: a random split asks for the median of its two sides between scans of ranked targets.
            var values = new double[rows.Length];
            var weights = new double[rows.Length];
            double total = 0.0;
            for (int i = 0; i < rows.Length; i++)
            {
                values[i] = fit.Target[rows[i]];
                weights[i] = fit.WeightOf(rows[i]);
                total += weights[i];
            }

            Array.Sort(values, weights);
            double below = 0.0;
            int m = 0;
            while (m < values.Length - 1 && below + weights[m] < 0.5 * total) below += weights[m++];
            bool half = m < values.Length - 1 && below + weights[m] == 0.5 * total;
            double median = half ? (values[m] / 2) + (values[m + 1] / 2) : values[m];

            double error = 0.0;
            for (int i = 0; i < values.Length; i++) error += weights[i] * Math.Abs(values[i] - median);
            return (median, error);
        }

        private void SortTargets(double[] target, ReadOnlySpan<int> rows)
        {
            for (int i = 0; i < rows.Length; i++)
            {
                _sorted[i] = target[rows[i]];
                _sortedRows[i] = rows[i];
            }

            Array.Sort(_sorted, _sortedRows, 0, rows.Length);
        }

        private void Reset(int count)
        {
            _count = count;
            _weight = 0.0;
            _sum = 0.0;
            Array.Clear(_weightTree, 0, count + 1);
            Array.Clear(_sumTree, 0, count + 1);
        }

        private void Add(TreeFit fit, int row)
        {
            double w = fit.WeightOf(row);
            double wy = w * fit.Target[row];
            _weight += w;
            _sum += wy;
            for (int i = _rankOfRow[row] + 1; i <= _count; i += i & -i)
            {
                _weightTree[i] += w;
                _sumTree[i] += wy;
            }
        }

        // The error around the smallest value with at least half the weight at or below it. Any median gives the same sum.
        private double Error()
        {
            int position = 0;
            double weightBelow = 0.0, sumBelow = 0.0;
            int step = 1;
            while (step <= _count / 2) step <<= 1;
            for (; step > 0; step >>= 1)
            {
                int next = position + step;
                if (next <= _count && weightBelow + _weightTree[next] < 0.5 * _weight)
                {
                    position = next;
                    weightBelow += _weightTree[next];
                    sumBelow += _sumTree[next];
                }
            }

            double median = _sorted[Math.Min(position, _count - 1)];
            return (_sum - sumBelow) - (median * (_weight - weightBelow)) + (median * weightBelow) - sumBelow;
        }
    }
}
