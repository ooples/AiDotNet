using System.Runtime.CompilerServices;

namespace AiDotNet.TreeBoosting;

/// <summary>The limits and penalties a tree is grown under.</summary>
internal sealed class TreeGrowthSettings
{
    /// <summary>Most leaves, or null for no limit; at least 2.</summary>
    public int? MaxLeafNodes { get; set; }

    /// <summary>Most splits on a path, or null for no limit; at least 1.</summary>
    public int? MaxDepth { get; set; }

    public int MinSamplesLeaf { get; set; } = 1;

    /// <summary>Smallest hessian sum of a child.</summary>
    public double MinHessian { get; set; } = 1e-3;

    public double L2 { get; set; }

    /// <summary>Share of the allowed features drawn for each node.</summary>
    public double FeatureShare { get; set; } = 1;

    /// <summary>Factor on every leaf value.</summary>
    public double LearningRate { get; set; } = 0.1;

    /// <summary>Per feature 1 (prediction may only rise), -1 (only fall) or 0; null for none.</summary>
    public int[]? Monotonic { get; set; }

    /// <summary>Groups of features that may appear together on a path; null for no limit.</summary>
    public int[][]? InteractionGroups { get; set; }
}

/// <summary>
/// Grows one tree at a time on histograms, best split first, with scikit-learn's split, tie and missing-value rules.
/// Buffers are reused between trees.
/// </summary>
/// <remarks>
/// Work is divided by feature, and every feature's sums are added in row order by one thread, so the tree does not
/// depend on the number of threads.
/// </remarks>
internal sealed class TreeGrower
{
    // Gradient sum, hessian sum (unused with unit hessians) and row count.
    private const int Stride = 3;
    private const double MinCategorySupport = 10;
    private const int ParallelValues = 1 << 15;
    private const int RowsPerPartitionBlock = 8192;

    private readonly BinnedData _data;
    private readonly TreeGrowthSettings _settings;
    private readonly bool _unitHessian;
    private readonly Random _random;
    private readonly ParallelOptions _parallel;
    private readonly int[] _offsets;
    private readonly int _histogramLength;
    private readonly int[] _allFeatures;
    private readonly HashSet<int>[]? _groups;
    private readonly int[] _rows;
    private readonly int[] _rightRows;
    // Single precision, as in scikit-learn: sums of these in double are nearly exact, so splits that divide the rows
    // alike get equal gains and the first feature wins, instead of whichever one rounding favours.
    private readonly float[] _gradients;
    private readonly float[] _hessians;
    private readonly float[] _nodeGradients;
    private readonly float[] _nodeHessians;
    private readonly Stack<double[]> _freeHistograms = new();
    private readonly SplitCandidate[] _leftSplits;
    private readonly SplitCandidate[] _rightSplits;
    private readonly List<GrowingNode> _leaves = new();

    /// <param name="data">The binned training rows.</param>
    /// <param name="settings">The limits and penalties.</param>
    /// <param name="unitHessian">True when every hessian is 1; the hessians passed to Grow are then ignored.</param>
    /// <param name="random">Draws features when <see cref="TreeGrowthSettings.FeatureShare"/> is below 1.</param>
    /// <param name="parallel">The thread limit.</param>
    public TreeGrower(BinnedData data, TreeGrowthSettings settings, bool unitHessian, Random random, ParallelOptions parallel)
    {
        _data = data;
        _settings = settings;
        _unitHessian = unitHessian;
        _random = random;
        _parallel = parallel;

        int features = data.Features.Length;
        _offsets = new int[features];
        int bins = 0;
        for (int f = 0; f < features; f++)
        {
            _offsets[f] = bins * Stride;
            bins += data.Features[f].TotalBins;
        }

        _histogramLength = bins * Stride;
        // Equal gains go to the first feature; scikit-learn moves the categorical features to the front.
        _allFeatures = Enumerable.Range(0, features).OrderBy(f => data.Features[f].IsCategorical ? 0 : 1).ToArray();
        _groups = settings.InteractionGroups?.Select(group => new HashSet<int>(group)).ToArray();
        _rows = new int[data.Rows];
        _rightRows = new int[data.Rows];
        int hessianRows = unitHessian ? 0 : data.Rows;
        _gradients = new float[data.Rows];
        _hessians = new float[hessianRows];
        _nodeGradients = new float[data.Rows];
        _nodeHessians = new float[hessianRows];
        _leftSplits = new SplitCandidate[features];
        _rightSplits = new SplitCandidate[features];
    }

    // An unlimited ParallelOptions says -1.
    private int Threads => _parallel.MaxDegreeOfParallelism > 0 ? _parallel.MaxDegreeOfParallelism : Environment.ProcessorCount;

    /// <summary>Grows a tree; its leaves stay readable through <see cref="ForEachLeaf"/> until the next call.</summary>
    public void Grow(double[] gradients, double[] hessians)
    {
        _leaves.Clear();
        double gradientSum = 0;
        double hessianSum = _unitHessian ? _rows.Length : 0;
        for (int i = 0; i < _rows.Length; i++)
        {
            _rows[i] = i;
            _gradients[i] = (float)gradients[i];
            gradientSum += _gradients[i];
            if (!_unitHessian)
            {
                _hessians[i] = (float)hessians[i];
                hessianSum += _hessians[i];
            }
        }

        var root = new GrowingNode
        {
            RowCount = _rows.Length,
            GradientSum = gradientSum,
            HessianSum = hessianSum,
            Lower = double.NegativeInfinity,
            Upper = double.PositiveInfinity,
            Features = _allFeatures,
        };
        Root = root;
        if (_groups is not null)
        {
            root.Groups = Enumerable.Range(0, _groups.Length).ToArray();
            root.Features = AllowedFeatures(root.Groups);
        }

        if (root.RowCount < 2 * _settings.MinSamplesLeaf || hessianSum < _settings.MinHessian)
        {
            _leaves.Add(root);
            return;
        }

        root.Histogram = RentHistogram();
        SearchSplits(root, null, null);

        var open = new List<GrowingNode>();
        PushOrClose(open, root);
        while (open.Count > 0) SplitNext(open);

        foreach (GrowingNode leaf in _leaves) leaf.Value *= _settings.LearningRate;
    }

    private GrowingNode Root { get; set; } = new();

    /// <summary>Visits each leaf with the rows it holds, <c>rows[start]</c> to <c>rows[start + count - 1]</c>.</summary>
    public void ForEachLeaf(Action<GrowingNode, int[]> visit)
    {
        void Visit(int leaf) => visit(_leaves[leaf], _rows);

        if (_rows.Length < ParallelValues) for (int i = 0; i < _leaves.Count; i++) Visit(i);
        else Parallel.For(0, _leaves.Count, _parallel, Visit);
    }

    /// <summary>The tree as grown, with the leaf values it has now.</summary>
    public BoostedTree ToTree()
    {
        var nodes = new List<BoostedTree.Node>();
        var sets = new List<ulong[]>();
        Append(Root);
        return new BoostedTree(nodes.ToArray(), sets.ToArray());

        int Append(GrowingNode source)
        {
            int index = nodes.Count;
            if (source.Left is null || source.Right is null)
            {
                nodes.Add(new BoostedTree.Node { Feature = -1, Value = source.Value, CategorySet = -1, Rows = source.RowCount });
                return index;
            }

            SplitCandidate split = source.Split;
            nodes.Add(default);
            int set = -1;
            double threshold = 0;
            if (split.LeftCategories is not null)
            {
                set = sets.Count;
                sets.Add(split.LeftCategories);
            }
            else
            {
                double[] edges = _data.Features[split.Feature].Edges;
                // A split after the last bin separates the missing values from all others.
                threshold = split.Bin < edges.Length ? edges[split.Bin] : double.PositiveInfinity;
            }

            int left = Append(source.Left);
            int right = Append(source.Right);
            nodes[index] = new BoostedTree.Node
            {
                Feature = split.Feature,
                Value = threshold,
                Left = left,
                Right = right,
                CategorySet = set,
                MissingGoesLeft = split.MissingGoesLeft,
                Gain = split.Gain,
                Rows = source.RowCount,
            };
            return index;
        }
    }

    private void SplitNext(List<GrowingNode> open)
    {
        GrowingNode node = BestFirstQueue.Pop(open);
        SplitCandidate split = node.Split;
        int leftCount = Partition(node, split);
        int leaves = _leaves.Count + open.Count + 2;

        var left = new GrowingNode
        {
            Depth = node.Depth + 1,
            Start = node.Start,
            RowCount = leftCount,
            GradientSum = split.LeftGradient,
            HessianSum = split.LeftHessian,
            Value = split.LeftValue,
            Lower = node.Lower,
            Upper = node.Upper,
            Features = node.Features,
        };
        var right = new GrowingNode
        {
            Depth = node.Depth + 1,
            Start = node.Start + leftCount,
            RowCount = node.RowCount - leftCount,
            GradientSum = node.GradientSum - split.LeftGradient,
            HessianSum = node.HessianSum - split.LeftHessian,
            Value = split.RightValue,
            Lower = node.Lower,
            Upper = node.Upper,
            Features = node.Features,
        };
        node.Left = left;
        node.Right = right;

        if (!_data.Features[split.Feature].HasMissing)
        {
            // Nothing was missing in training, so a missing value goes with the majority.
            node.Split.MissingGoesLeft = left.RowCount > right.RowCount;
        }

        if (_groups is not null && node.Groups is not null)
        {
            // The children keep the groups that hold every feature used so far.
            int[] groups = node.Groups.Where(g => _groups[g].Contains(split.Feature)).ToArray();
            left.Groups = right.Groups = groups;
            left.Features = right.Features = AllowedFeatures(groups);
        }

        if (leaves == _settings.MaxLeafNodes)
        {
            _leaves.Add(left);
            _leaves.Add(right);
            ReleaseHistogram(node);
            foreach (GrowingNode waiting in open)
            {
                ReleaseHistogram(waiting);
                _leaves.Add(waiting);
            }

            open.Clear();
            return;
        }

        int direction = _settings.Monotonic is null ? 0 : _settings.Monotonic[split.Feature];
        if (direction != 0)
        {
            double middle = (left.Value + right.Value) / 2;
            if (direction > 0) left.Upper = right.Lower = middle;
            else left.Lower = right.Upper = middle;
        }

        bool depthReached = left.Depth == _settings.MaxDepth;
        bool splitLeft = !depthReached && left.RowCount >= 2 * _settings.MinSamplesLeaf;
        bool splitRight = !depthReached && right.RowCount >= 2 * _settings.MinSamplesLeaf;
        if (splitLeft || splitRight)
        {
            // Sum the rows of the smaller child only; the larger one's histogram is the parent's minus that.
            GrowingNode smaller = left.RowCount < right.RowCount ? left : right;
            GrowingNode larger = ReferenceEquals(smaller, left) ? right : left;
            smaller.Histogram = RentHistogram();
            larger.Histogram = node.Histogram;
            node.Histogram = null;
            SearchSplits(smaller, larger, (splitLeft, splitRight, left));
        }

        ReleaseHistogram(node);
        if (splitLeft) PushOrClose(open, left);
        else Close(left);
        if (splitRight) PushOrClose(open, right);
        else Close(right);
    }

    private void PushOrClose(List<GrowingNode> open, GrowingNode node)
    {
        if (node.Split.Gain > 0) BestFirstQueue.Push(open, node);
        else Close(node);
    }

    private void Close(GrowingNode node)
    {
        ReleaseHistogram(node);
        _leaves.Add(node);
    }

    private int[] AllowedFeatures(int[] groups)
    {
        HashSet<int>[] all = _groups ?? Array.Empty<HashSet<int>>();
        return _allFeatures.Where(f => groups.Any(g => all[g].Contains(f))).ToArray();
    }

    private double[] RentHistogram() => _freeHistograms.Count > 0 ? _freeHistograms.Pop() : new double[_histogramLength];

    private void ReleaseHistogram(GrowingNode node)
    {
        if (node.Histogram is null) return;
        _freeHistograms.Push(node.Histogram);
        node.Histogram = null;
    }

    /// <summary>
    /// Fills the histogram of <paramref name="summed"/> from its rows, subtracts it from the parent's in
    /// <paramref name="rest"/>, and finds the best split of each node that may split.
    /// </summary>
    private void SearchSplits(GrowingNode summed, GrowingNode? rest, (bool Left, bool Right, GrowingNode LeftNode)? wanted)
    {
        bool searchSummed = wanted is null || (ReferenceEquals(summed, wanted.Value.LeftNode) ? wanted.Value.Left : wanted.Value.Right);
        bool searchRest = wanted is not null && (ReferenceEquals(summed, wanted.Value.LeftNode) ? wanted.Value.Right : wanted.Value.Left);

        // Drawn left child first, whichever child is smaller, and before any thread starts.
        bool[]? drawnSummed = null;
        bool[]? drawnRest = null;
        if (_settings.FeatureShare < 1)
        {
            bool summedFirst = wanted is null || ReferenceEquals(summed, wanted.Value.LeftNode);
            if (summedFirst && searchSummed) drawnSummed = DrawFeatures(summed.Features);
            if (searchRest && rest is not null) drawnRest = DrawFeatures(rest.Features);
            if (!summedFirst && searchSummed) drawnSummed = DrawFeatures(summed.Features);
        }

        double[] histogram = summed.Histogram ?? throw new InvalidOperationException("The node has no histogram.");
        double[]? restHistogram = rest?.Histogram;
        bool everyRow = summed.RowCount == _rows.Length;
        float[] rowGradients = _gradients;
        float[] rowHessians = _hessians;
        if (!everyRow)
        {
            // Copied once per node, so each feature reads them in sequence.
            rowGradients = _nodeGradients;
            rowHessians = _nodeHessians;
            for (int i = 0; i < summed.RowCount; i++)
            {
                int row = _rows[summed.Start + i];
                rowGradients[i] = _gradients[row];
                if (!_unitHessian) rowHessians[i] = _hessians[row];
            }
        }

        int[] features = summed.Features;

        void Search(int position)
        {
            int f = features[position];
            Accumulate(f, summed, everyRow, rowGradients, rowHessians, histogram);
            if (restHistogram is not null)
            {
                int end = _offsets[f] + _data.Features[f].TotalBins * Stride;
                for (int i = _offsets[f]; i < end; i++) restHistogram[i] -= histogram[i];
            }

            _leftSplits[position] = searchSummed && (drawnSummed is null || drawnSummed[f])
                ? FindSplit(f, summed, histogram)
                : SplitCandidate.None;
            _rightSplits[position] = searchRest && rest is not null && restHistogram is not null && (drawnRest is null || drawnRest[f])
                ? FindSplit(f, rest, restHistogram)
                : SplitCandidate.None;
        }

        if ((long)summed.RowCount * features.Length < ParallelValues) for (int i = 0; i < features.Length; i++) Search(i);
        else Parallel.For(0, features.Length, _parallel, Search);

        summed.Split = Best(_leftSplits, features.Length);
        if (rest is not null) rest.Split = Best(_rightSplits, features.Length);
    }

    private static SplitCandidate Best(SplitCandidate[] candidates, int count)
    {
        SplitCandidate best = SplitCandidate.None;
        for (int i = 0; i < count; i++)
        {
            if (candidates[i].Gain > best.Gain) best = candidates[i];
        }

        return best;
    }

    private bool[] DrawFeatures(int[] features)
    {
        int count = Math.Max(1, (int)Math.Ceiling(_settings.FeatureShare * features.Length));
        var pool = (int[])features.Clone();
        var drawn = new bool[_allFeatures.Length];
        for (int i = 0; i < count; i++)
        {
            int j = _random.Next(i, pool.Length);
            drawn[pool[j]] = true;
            pool[j] = pool[i];
        }

        return drawn;
    }

    private void Accumulate(int feature, GrowingNode node, bool everyRow, float[] gradients, float[] hessians, double[] histogram)
    {
        int offset = _offsets[feature];
        Array.Clear(histogram, offset, _data.Features[feature].TotalBins * Stride);
        if (_data.Narrow[feature] is { } narrow) Sum(new ByteBins(narrow), node, everyRow, gradients, hessians, histogram, offset);
        else if (_data.Wide[feature] is { } wide) Sum(new WideBins(wide), node, everyRow, gradients, hessians, histogram, offset);
    }

    private void Sum<TBins>(TBins bins, GrowingNode node, bool everyRow, float[] gradients, float[] hessians,
        double[] histogram, int offset)
        where TBins : struct, IBinColumn
    {
        int count = node.RowCount;
        // Every bin number is below the feature's TotalBins (BinOf), so the cells stay inside its part of the histogram.
        // Without that check per row the loop runs about as fast as native code.
        ref double cells = ref histogram[offset];
        if (everyRow)
        {
            for (int i = 0; i < count; i++) Add(ref Unsafe.Add(ref cells, bins[i] * Stride), gradients, hessians, i);
        }
        else
        {
            ReadOnlySpan<int> rows = _rows.AsSpan(node.Start, count);
            for (int i = 0; i < rows.Length; i++) Add(ref Unsafe.Add(ref cells, bins[rows[i]] * Stride), gradients, hessians, i);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Add(ref double cell, float[] gradients, float[] hessians, int i)
    {
        cell += gradients[i];
        if (!_unitHessian) Unsafe.Add(ref cell, 1) += hessians[i];
        Unsafe.Add(ref cell, 2) += 1;
    }

    // Keeps the row order on both sides and returns the number of rows that go left.
    private int Partition(GrowingNode node, SplitCandidate split)
    {
        if (_data.Narrow[split.Feature] is { } narrow) return Partition(new ByteBins(narrow), node, split);
        if (_data.Wide[split.Feature] is { } wide) return Partition(new WideBins(wide), node, split);
        throw new InvalidOperationException($"Feature {split.Feature} has no bins.");
    }

    private int Partition<TBins>(TBins bins, GrowingNode node, SplitCandidate split)
        where TBins : struct, IBinColumn
    {
        int count = node.RowCount;
        int blocks = Math.Min(Threads, count / RowsPerPartitionBlock);
        if (blocks <= 1)
        {
            int left = PartitionBlock(bins, node.Start, node.Start + count, split);
            Array.Copy(_rightRows, node.Start, _rows, node.Start + left, count - left);
            return left;
        }

        // Each block splits its own rows in place; the left parts and then the right parts are joined in block order,
        // which gives the same rows in the same order as one pass.
        var starts = new int[blocks + 1];
        for (int b = 0; b <= blocks; b++) starts[b] = node.Start + (int)((long)count * b / blocks);
        var lefts = new int[blocks];
        Parallel.For(0, blocks, _parallel, b => lefts[b] = PartitionBlock(bins, starts[b], starts[b + 1], split));

        int target = node.Start;
        for (int b = 0; b < blocks; b++)
        {
            Array.Copy(_rows, starts[b], _rows, target, lefts[b]);
            target += lefts[b];
        }

        int leftRows = target - node.Start;
        for (int b = 0; b < blocks; b++)
        {
            int right = starts[b + 1] - starts[b] - lefts[b];
            Array.Copy(_rightRows, starts[b], _rows, target, right);
            target += right;
        }

        return leftRows;
    }

    /// <summary>
    /// Moves the rows that go left to the front of the block and the others to the same place in the spare array.
    /// Both writes always happen and only one counter moves, because which side a row takes cannot be predicted.
    /// </summary>
    private int PartitionBlock<TBins>(TBins bins, int start, int end, SplitCandidate split)
        where TBins : struct, IBinColumn
    {
        int[] rows = _rows;
        int[] others = _rightRows;
        int left = start;
        int right = start;
        if (split.LeftCategories is { } categories)
        {
            for (int i = start; i < end; i++)
            {
                int row = rows[i];
                int bin = bins[row];
                int goesLeft = (int)(categories[bin >> 6] >> (bin & 63) & 1);
                rows[left] = row;
                others[right] = row;
                left += goesLeft;
                right += 1 - goesLeft;
            }

            return left - start;
        }

        // The missing bin lies after every present one, so on its own it goes right.
        int limit = split.Bin;
        int missing = split.MissingGoesLeft ? _data.Features[split.Feature].Count : -1;
        for (int i = start; i < end; i++)
        {
            int row = rows[i];
            int bin = bins[row];
            int goesLeft = bin <= limit | bin == missing ? 1 : 0;
            rows[left] = row;
            others[right] = row;
            left += goesLeft;
            right += 1 - goesLeft;
        }

        return left - start;
    }

    private SplitCandidate FindSplit(int feature, GrowingNode node, double[] histogram)
    {
        FeatureBins bins = _data.Features[feature];
        if (bins.IsCategorical) return FindCategorySplit(feature, node, histogram);

        SplitCandidate best = SplitCandidate.None;
        ScanBins(feature, node, histogram, missingGoesLeft: false, ref best);
        if (bins.HasMissing) ScanBins(feature, node, histogram, missingGoesLeft: true, ref best);
        return best;
    }

    private void ScanBins(int feature, GrowingNode node, double[] histogram, bool missingGoesLeft, ref SplitCandidate best)
    {
        FeatureBins bins = _data.Features[feature];
        int offset = _offsets[feature];
        int hessianCell = _unitHessian ? 2 : 1;
        var left = new Running();
        if (missingGoesLeft) left.Add(histogram, offset + bins.Count * Stride, hessianCell);

        // With missing values on the right, a split after the last bin puts only them there.
        int end = bins.HasMissing && !missingGoesLeft ? bins.Count : bins.Count - 1;
        for (int bin = 0; bin < end; bin++)
        {
            left.Add(histogram, offset + bin * Stride, hessianCell);
            if (left.Rows < _settings.MinSamplesLeaf) continue;
            if (node.RowCount - left.Rows < _settings.MinSamplesLeaf) break;
            if (left.Hessian < _settings.MinHessian) continue;
            if (node.HessianSum - left.Hessian < _settings.MinHessian) break;

            Consider(feature, node, left, bin, missingGoesLeft, ref best);
        }
    }

    private bool Consider(int feature, GrowingNode node, in Running left, int bin, bool missingGoesLeft, ref SplitCandidate best)
    {
        double rightGradient = node.GradientSum - left.Gradient;
        double leftValue = LeafValue(left.Gradient, left.Hessian, node);
        double rightValue = LeafValue(rightGradient, node.HessianSum - left.Hessian, node);
        int direction = _settings.Monotonic is null ? 0 : _settings.Monotonic[feature];
        if ((direction > 0 && leftValue > rightValue) || (direction < 0 && leftValue < rightValue)) return false;

        // A node's loss is its gradient sum times its bounded value.
        double gain = node.GradientSum * node.Value - left.Gradient * leftValue - rightGradient * rightValue;
        if (!(gain > best.Gain) || !(gain > 0)) return false;

        best = new SplitCandidate
        {
            Feature = feature,
            Bin = bin,
            Gain = gain,
            MissingGoesLeft = missingGoesLeft,
            LeftGradient = left.Gradient,
            LeftHessian = left.Hessian,
            LeftValue = leftValue,
            RightValue = rightValue,
        };
        return true;
    }

    // Children stay within the node's bounds, which monotonic constraints above it have set.
    private double LeafValue(double gradient, double hessian, GrowingNode node)
    {
        double value = -gradient / (hessian + _settings.L2 + 1e-15);
        if (value < node.Lower) return node.Lower;
        return value > node.Upper ? node.Upper : value;
    }

    /// <summary>
    /// Orders the categories by gradient over hessian and splits that order in two, scanning from both ends to the
    /// middle. Categories with too little hessian always go right.
    /// </summary>
    private SplitCandidate FindCategorySplit(int feature, GrowingNode node, double[] histogram)
    {
        FeatureBins bins = _data.Features[feature];
        int offset = _offsets[feature];
        int hessianCell = _unitHessian ? 2 : 1;
        double support = node.RowCount / node.HessianSum;
        var order = new List<(int Bin, double Value)>(bins.TotalBins);
        for (int bin = 0; bin < bins.TotalBins; bin++)
        {
            double hessian = histogram[offset + bin * Stride + hessianCell];
            if (hessian * support >= MinCategorySupport)
            {
                order.Add((bin, histogram[offset + bin * Stride] / (hessian + MinCategorySupport)));
            }
        }

        SplitCandidate best = SplitCandidate.None;
        if (order.Count <= 1) return best;

        (int Bin, double Value)[] sorted = order.OrderBy(entry => entry.Value).ToArray();
        int bestCount = 0;
        bool bestFromStart = true;
        for (int pass = 0; pass < 2; pass++)
        {
            bool fromStart = pass == 0;
            int middle = (sorted.Length + 1) / 2 - (fromStart ? 0 : 1);
            var left = new Running();
            for (int i = 0; i < middle; i++)
            {
                left.Add(histogram, offset + sorted[fromStart ? i : sorted.Length - 1 - i].Bin * Stride, hessianCell);
                if (left.Rows < _settings.MinSamplesLeaf || left.Hessian < _settings.MinHessian) continue;
                if (node.RowCount - left.Rows < _settings.MinSamplesLeaf
                    || node.HessianSum - left.Hessian < _settings.MinHessian) break;

                if (Consider(feature, node, left, 0, false, ref best))
                {
                    bestCount = i + 1;
                    bestFromStart = fromStart;
                }
            }
        }

        if (bestCount == 0) return best;

        var goesLeft = new ulong[(bins.TotalBins + 63) / 64];
        for (int i = 0; i < bestCount; i++)
        {
            int bin = sorted[bestFromStart ? i : sorted.Length - 1 - i].Bin;
            goesLeft[bin >> 6] |= 1UL << (bin & 63);
        }

        best.LeftCategories = goesLeft;
        best.MissingGoesLeft = bins.HasMissing && (goesLeft[bins.Count >> 6] >> (bins.Count & 63) & 1) != 0;
        return best;
    }

    private struct Running
    {
        public double Gradient;
        public double Hessian;
        public int Rows;

        public void Add(double[] histogram, int cell, int hessianCell)
        {
            Gradient += histogram[cell];
            Hessian += histogram[cell + hessianCell];
            Rows += (int)histogram[cell + 2];
        }
    }

    internal struct SplitCandidate
    {
        public static readonly SplitCandidate None = new() { Feature = -1, Gain = -1 };

        public int Feature;
        public int Bin;
        public double Gain;
        public bool MissingGoesLeft;
        public double LeftGradient;
        public double LeftHessian;
        public double LeftValue;
        public double RightValue;
        public ulong[]? LeftCategories;
    }

    internal sealed class GrowingNode
    {
        public int Depth;
        public int Start;
        public int RowCount;
        public double GradientSum;
        public double HessianSum;
        public double Value;
        public double Lower;
        public double Upper;
        public int[] Features = Array.Empty<int>();
        public int[]? Groups;
        public double[]? Histogram;
        public SplitCandidate Split;
        public GrowingNode? Left;
        public GrowingNode? Right;
    }

    /// <summary>
    /// A binary heap with the largest gain on top. It moves entries exactly as Python's heapq does, because with equal
    /// gains the order decides which nodes get split before the leaf limit is reached.
    /// </summary>
    private static class BestFirstQueue
    {
        public static void Push(List<GrowingNode> heap, GrowingNode node)
        {
            heap.Add(node);
            SiftDown(heap, 0, heap.Count - 1);
        }

        public static GrowingNode Pop(List<GrowingNode> heap)
        {
            GrowingNode last = heap[heap.Count - 1];
            heap.RemoveAt(heap.Count - 1);
            if (heap.Count == 0) return last;

            GrowingNode top = heap[0];
            heap[0] = last;
            SiftUp(heap);
            return top;
        }

        private static bool Before(GrowingNode a, GrowingNode b) => a.Split.Gain > b.Split.Gain;

        private static void SiftDown(List<GrowingNode> heap, int start, int position)
        {
            GrowingNode item = heap[position];
            while (position > start)
            {
                int parent = (position - 1) >> 1;
                if (!Before(item, heap[parent])) break;
                heap[position] = heap[parent];
                position = parent;
            }

            heap[position] = item;
        }

        private static void SiftUp(List<GrowingNode> heap)
        {
            int position = 0;
            GrowingNode item = heap[0];
            int child = 1;
            while (child < heap.Count)
            {
                int right = child + 1;
                if (right < heap.Count && !Before(heap[child], heap[right])) child = right;
                heap[position] = heap[child];
                position = child;
                child = 2 * position + 1;
            }

            heap[position] = item;
            SiftDown(heap, 0, position);
        }
    }
}
