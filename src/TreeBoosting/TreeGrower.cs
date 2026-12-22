using System.Runtime.CompilerServices;
#if NET8_0_OR_GREATER
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
#endif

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

    /// <summary>Gradient sums move this far towards 0 before they count, as with LightGBM's lambda_l1.</summary>
    public double L1 { get; set; }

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

/// <summary>Features searched together: up to four byte columns, or a single wide one.</summary>
internal sealed class SearchPiece
{
    public SearchPiece(int[] positions) => Positions = positions;

    /// <summary>The places of the features in the order the grower tries them.</summary>
    public int[] Positions { get; }

    /// <summary>The bin numbers side by side; null for a wide column.</summary>
    public uint[]? Packed { get; private set; }

    public void Pack(BinnedData data, int[] features)
    {
        byte[][] columns = Positions.Select(p => data.Narrow[features[p]]).OfType<byte[]>().ToArray();
        if (columns.Length == Positions.Length) Packed = data.Pack(columns);
    }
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
    // A bin's cells are its gradient sum and row count or, when hessians differ, its gradient sum, hessian sum, row count
    // and an unused cell. Either way one vector addition updates them all.
    private readonly int _stride;
    private readonly int _hessianCell;
    private readonly int _countCell;
    private const double MinCategorySupport = 10;
    private const int ParallelValues = 1 << 15;
    private const int RowsPerBlock = 8192;

    private readonly BinnedData _data;
    private readonly TreeGrowthSettings _settings;
    private readonly bool _unitHessian;
    private readonly Random _random;
    private readonly ParallelOptions _parallel;
    private readonly int[] _offsets;
    private readonly int _histogramLength;

    // The search shares out these pieces when a node may use every feature: four byte columns each, or one wide column.
    private readonly SearchPiece[] _pieces;
    private readonly int[] _allFeatures;
    private readonly HashSet<int>[]? _groups;
    private readonly int[] _rows;
    private readonly int[] _leftRows;
    private readonly int[] _rightRows;
    // Single precision, as in scikit-learn: sums of these in double are nearly exact, so splits that divide the rows
    // alike get equal gains and the first feature wins, instead of whichever one rounding favours.
    // Per row the gradient, followed by the hessian unless that is 1 for every row.
    private readonly float[] _gradients;
    private readonly float[] _nodeGradients;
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

        _stride = unitHessian ? 2 : 4;
        // The row count is also the hessian sum when every hessian is 1.
        _hessianCell = 1;
        _countCell = unitHessian ? 1 : 2;
        int features = data.Features.Length;
        _offsets = new int[features];
        int bins = 0;
        for (int f = 0; f < features; f++)
        {
            _offsets[f] = bins * _stride;
            bins += data.Features[f].TotalBins;
        }

        _histogramLength = bins * _stride;
        // Equal gains go to the first feature; scikit-learn moves the categorical features to the front.
        _allFeatures = Enumerable.Range(0, features).OrderBy(f => data.Features[f].IsCategorical ? 0 : 1).ToArray();
        _pieces = Pieces();
        WorkSharing.For(_pieces.Length, parallel, p => _pieces[p].Pack(data, _allFeatures));
        _groups = settings.InteractionGroups?.Select(group => new HashSet<int>(group)).ToArray();
        _rows = new int[data.Rows];
        _leftRows = new int[data.Rows];
        _rightRows = new int[data.Rows];
        int perRow = unitHessian ? 1 : 2;
        _gradients = new float[data.Rows * perRow];
        _nodeGradients = new float[data.Rows * perRow];
        _leftSplits = new SplitCandidate[features];
        _rightSplits = new SplitCandidate[features];
    }

    /// <summary>Grows a tree; its leaves stay readable through <see cref="ForEachLeaf"/> until the next call.</summary>
    public void Grow(double[] gradients, double[] hessians)
    {
        _leaves.Clear();
        // Summed by blocks of a fixed size, so the sums do not depend on the number of threads.
        var sums = new (double Gradient, double Hessian)[(_rows.Length + RowsPerBlock - 1) / RowsPerBlock];
        WorkSharing.For(sums.Length, _parallel, b =>
            sums[b] = Load(gradients, hessians, b * RowsPerBlock, Math.Min(_rows.Length, (b + 1) * RowsPerBlock)));
        double gradientSum = 0;
        double hessianSum = _unitHessian ? _rows.Length : 0;
        foreach (var (gradient, hessian) in sums)
        {
            gradientSum += gradient;
            hessianSum += hessian;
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
        SearchSplits(root, null, null, gathered: false);

        var open = new List<GrowingNode>();
        PushOrClose(open, root);
        while (open.Count > 0) SplitNext(open);

        foreach (GrowingNode leaf in _leaves) leaf.Value *= _settings.LearningRate;
    }

    // Puts the rows from one index to another back in their own places, with their gradients, and returns the sums.
    private (double Gradient, double Hessian) Load(double[] gradients, double[] hessians, int from, int to)
    {
        double gradientSum = 0;
        double hessianSum = 0;
        for (int i = from; i < to; i++)
        {
            _rows[i] = i;
            float gradient = (float)gradients[i];
            gradientSum += gradient;
            if (_unitHessian)
            {
                _gradients[i] = gradient;
            }
            else
            {
                float hessian = (float)hessians[i];
                hessianSum += hessian;
                _gradients[2 * i] = gradient;
                _gradients[2 * i + 1] = hessian;
            }
        }

        return (gradientSum, hessianSum);
    }

    private GrowingNode Root { get; set; } = new();

    /// <summary>Visits each leaf with the rows it holds, <c>rows[start]</c> to <c>rows[start + count - 1]</c>.</summary>
    public void ForEachLeaf(Action<GrowingNode, int[]> visit)
    {
        void Visit(int leaf) => visit(_leaves[leaf], _rows);

        if (_rows.Length < ParallelValues) for (int i = 0; i < _leaves.Count; i++) Visit(i);
        else WorkSharing.For(_leaves.Count, _parallel, Visit);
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
        int leaves = _leaves.Count + open.Count + 2;
        (int leftCount, bool gathered) = Partition(node, split, gather: leaves != _settings.MaxLeafNodes);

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
            SearchSplits(smaller, larger, (splitLeft, splitRight, left), gathered);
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

    private double[] RentHistogram() => _freeHistograms.Count > 0 ? _freeHistograms.Pop() : new double[_histogramLength + _stride];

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
    /// <param name="summed">The node whose rows are summed.</param>
    /// <param name="rest">Its larger sibling, or null for the root.</param>
    /// <param name="wanted">Which child may split, or null for the root.</param>
    /// <param name="gathered">Whether the partition has already copied the gradients of <paramref name="summed"/>.</param>
    private void SearchSplits(GrowingNode summed, GrowingNode? rest, (bool Left, bool Right, GrowingNode LeftNode)? wanted,
        bool gathered)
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
        if (!everyRow)
        {
            // Copied once per node, so each feature reads them in sequence.
            rowGradients = _nodeGradients;
            if (!gathered) Gather(summed.Start, 0, summed.RowCount);
        }

        int[] features = summed.Features;

        void SearchGroup(int piece)
        {
            SearchPiece group = _pieces[piece];
            if (group.Packed is { } packed) Accumulate(packed, group.Positions, summed, everyRow, rowGradients, histogram);
            else Accumulate(_allFeatures[group.Positions[0]], summed, everyRow, rowGradients, histogram);
            foreach (int position in group.Positions) Finish(position);
        }

        void SearchFeature(int position)
        {
            Accumulate(features[position], summed, everyRow, rowGradients, histogram);
            Finish(position);
        }

        void Finish(int position)
        {
            int f = features[position];
            if (restHistogram is not null)
            {
                int length = _data.Features[f].TotalBins * _stride;
                Subtract(histogram.AsSpan(_offsets[f], length), restHistogram.AsSpan(_offsets[f], length));
            }

            _leftSplits[position] = searchSummed && (drawnSummed is null || drawnSummed[f])
                ? FindSplit(f, summed, histogram)
                : SplitCandidate.None;
            _rightSplits[position] = searchRest && rest is not null && restHistogram is not null && (drawnRest is null || drawnRest[f])
                ? FindSplit(f, rest, restHistogram)
                : SplitCandidate.None;
        }

        // A small node costs a pass over the bins rather than over its rows.
        bool small = (long)summed.RowCount * features.Length + _histogramLength < ParallelValues;
        bool everyFeature = ReferenceEquals(features, _allFeatures);
        int pieces = everyFeature ? _pieces.Length : features.Length;
        Action<int> search = everyFeature ? SearchGroup : SearchFeature;
        if (small) for (int i = 0; i < pieces; i++) search(i);
        else WorkSharing.For(pieces, _parallel, search);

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

    private void Gather(int start, int from, int to)
    {
        float[] source = _gradients;
        float[] target = _nodeGradients;
        ReadOnlySpan<int> rows = _rows.AsSpan(start + from, to - from);
        if (_unitHessian)
        {
            for (int i = 0; i < rows.Length; i++) target[from + i] = source[rows[i]];
            return;
        }

        for (int i = 0; i < rows.Length; i++)
        {
            target[2 * (from + i)] = source[2 * rows[i]];
            target[2 * (from + i) + 1] = source[2 * rows[i] + 1];
        }
    }

    private static void Subtract(ReadOnlySpan<double> values, Span<double> from)
    {
        int i = 0;
#if NET8_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated)
        {
            ref double source = ref MemoryMarshal.GetReference(values);
            ref double target = ref MemoryMarshal.GetReference(from);
            for (; i <= from.Length - Vector256<double>.Count; i += Vector256<double>.Count)
            {
                (Vector256.LoadUnsafe(ref target, (nuint)i) - Vector256.LoadUnsafe(ref source, (nuint)i)).StoreUnsafe(ref target, (nuint)i);
            }
        }
#endif
        for (; i < from.Length; i++) from[i] -= values[i];
    }

    private SearchPiece[] Pieces()
    {
        int[] narrow = Enumerable.Range(0, _allFeatures.Length).Where(p => _data.Narrow[_allFeatures[p]] is not null).ToArray();
        return narrow.Select((position, i) => (position, i)).GroupBy(pair => pair.i / 4, pair => pair.position)
            .Select(group => new SearchPiece(group.ToArray()))
            .Concat(Enumerable.Range(0, _allFeatures.Length).Except(narrow).Select(position => new SearchPiece(new[] { position })))
            .ToArray();
    }

    private void Accumulate(uint[] packed, int[] positions, GrowingNode node, bool everyRow, float[] gradients, double[] histogram)
    {
        // A piece of fewer than four columns adds its empty bytes to the spare cell behind the last bin.
        Span<int> offsets = stackalloc int[4];
        offsets.Fill(_histogramLength);
        for (int c = 0; c < positions.Length; c++)
        {
            int f = _allFeatures[positions[c]];
            offsets[c] = _offsets[f];
            histogram.AsSpan(_offsets[f], _data.Features[f].TotalBins * _stride).Clear();
        }

        ReadOnlySpan<int> rows = everyRow ? default : _rows.AsSpan(node.Start, node.RowCount);
        ReadOnlySpan<float> values = gradients.AsSpan(0, node.RowCount * (_unitHessian ? 1 : 2));
        ref double first = ref histogram[0];
        ref double cells0 = ref Unsafe.Add(ref first, offsets[0]);
        ref double cells1 = ref Unsafe.Add(ref first, offsets[1]);
        ref double cells2 = ref Unsafe.Add(ref first, offsets[2]);
        ref double cells3 = ref Unsafe.Add(ref first, offsets[3]);
        int count = node.RowCount;
        if (_unitHessian)
        {
            for (int i = 0; i < count; i++)
            {
                uint bins = packed[everyRow ? i : rows[i]];
                float gradient = values[i];
                Add(ref Unsafe.Add(ref cells0, (int)(bins & 255) * 2), gradient);
                Add(ref Unsafe.Add(ref cells1, (int)(bins >> 8 & 255) * 2), gradient);
                Add(ref Unsafe.Add(ref cells2, (int)(bins >> 16 & 255) * 2), gradient);
                Add(ref Unsafe.Add(ref cells3, (int)(bins >> 24) * 2), gradient);
            }

            return;
        }

        for (int i = 0; i < count; i++)
        {
            uint bins = packed[everyRow ? i : rows[i]];
            ReadOnlySpan<float> pair = values.Slice(2 * i, 2);
            AddPair(ref Unsafe.Add(ref cells0, (int)(bins & 255) * 4), pair);
            AddPair(ref Unsafe.Add(ref cells1, (int)(bins >> 8 & 255) * 4), pair);
            AddPair(ref Unsafe.Add(ref cells2, (int)(bins >> 16 & 255) * 4), pair);
            AddPair(ref Unsafe.Add(ref cells3, (int)(bins >> 24) * 4), pair);
        }
    }

    private void Accumulate(int feature, GrowingNode node, bool everyRow, float[] gradients, double[] histogram)
    {
        Span<double> cells = histogram.AsSpan(_offsets[feature], _data.Features[feature].TotalBins * _stride);
        cells.Clear();
        ReadOnlySpan<int> rows = everyRow ? default : _rows.AsSpan(node.Start, node.RowCount);
        ReadOnlySpan<float> values = gradients.AsSpan(0, node.RowCount * (_unitHessian ? 1 : 2));
        if (_data.Narrow[feature] is { } narrow) Sum(new ByteBins(narrow), rows, values, cells);
        else if (_data.Wide[feature] is { } wide) Sum(new WideBins(wide), rows, values, cells);
    }

    /// <summary>
    /// Adds each row to its bin, in row order. No rows given means all rows. Every bin number is below the feature's
    /// TotalBins (<see cref="BinnedData"/> assigns them), so the cells are addressed without a check per row.
    /// </summary>
    /// <remarks>Four bin numbers are read ahead of their additions, so a slow read of one does not hold up the others.</remarks>
    private void Sum<TBins>(TBins bins, ReadOnlySpan<int> rows, ReadOnlySpan<float> values, Span<double> cells)
        where TBins : struct, IBinColumn
    {
        int stride = _stride;
        int width = stride / 2;
        int count = values.Length / width;
        bool every = rows.IsEmpty;
        ref double first = ref cells[0];
        int i = 0;
        for (; i <= count - 4; i += 4)
        {
            int bin0, bin1, bin2, bin3;
            if (every)
            {
                bin0 = bins[i];
                bin1 = bins[i + 1];
                bin2 = bins[i + 2];
                bin3 = bins[i + 3];
            }
            else
            {
                ReadOnlySpan<int> four = rows.Slice(i, 4);
                bin0 = bins[four[0]];
                bin1 = bins[four[1]];
                bin2 = bins[four[2]];
                bin3 = bins[four[3]];
            }

            if (width == 1)
            {
                ReadOnlySpan<float> gradients = values.Slice(i, 4);
                Add(ref Unsafe.Add(ref first, bin0 * 2), gradients[0]);
                Add(ref Unsafe.Add(ref first, bin1 * 2), gradients[1]);
                Add(ref Unsafe.Add(ref first, bin2 * 2), gradients[2]);
                Add(ref Unsafe.Add(ref first, bin3 * 2), gradients[3]);
            }
            else
            {
                ReadOnlySpan<float> pairs = values.Slice(2 * i, 8);
                AddPair(ref Unsafe.Add(ref first, bin0 * 4), pairs);
                AddPair(ref Unsafe.Add(ref first, bin1 * 4), pairs.Slice(2));
                AddPair(ref Unsafe.Add(ref first, bin2 * 4), pairs.Slice(4));
                AddPair(ref Unsafe.Add(ref first, bin3 * 4), pairs.Slice(6));
            }
        }

        for (; i < count; i++)
        {
            ref double cell = ref Unsafe.Add(ref first, bins[every ? i : rows[i]] * stride);
            if (width == 1) Add(ref cell, values[i]);
            else AddPair(ref cell, values.Slice(2 * i, 2));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Add(ref double cell, float gradient)
    {
#if NET8_0_OR_GREATER
        (Vector128.LoadUnsafe(ref cell) + Vector128.Create(gradient, 1.0)).StoreUnsafe(ref cell);
#else
        cell += gradient;
        Unsafe.Add(ref cell, 1) += 1;
#endif
    }

    // A gradient and a hessian.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddPair(ref double cell, ReadOnlySpan<float> pair)
    {
#if NET8_0_OR_GREATER
        Vector128<double> wide = Vector128.WidenLower(Vector128.CreateScalarUnsafe(MemoryMarshal.Read<long>(MemoryMarshal.AsBytes(pair))).AsSingle());
        (Vector256.LoadUnsafe(ref cell) + Vector256.Create(wide, Vector128.CreateScalar(1.0))).StoreUnsafe(ref cell);
#else
        cell += pair[0];
        Unsafe.Add(ref cell, 1) += pair[1];
        Unsafe.Add(ref cell, 2) += 1;
#endif
    }

    /// <summary>
    /// Moves the rows that go left before the others and keeps the order on both sides. Returns how many go left and
    /// whether the gradients of the smaller side, the one to sum next, were copied on the way.
    /// </summary>
    private (int LeftCount, bool Gathered) Partition(GrowingNode node, SplitCandidate split, bool gather)
    {
        if (_data.Narrow[split.Feature] is { } narrow) return Partition(new ByteBins(narrow), node, split, gather);
        if (_data.Wide[split.Feature] is { } wide) return Partition(new WideBins(wide), node, split, gather);
        throw new InvalidOperationException($"Feature {split.Feature} has no bins.");
    }

    private (int LeftCount, bool Gathered) Partition<TBins>(TBins bins, GrowingNode node, SplitCandidate split, bool gather)
        where TBins : struct, IBinColumn
    {
        int count = node.RowCount;
        int threads = WorkSharing.Threads(_parallel);
        int blocks = Math.Min(2 * threads, count / RowsPerBlock);
        if (threads == 1 || blocks <= 1)
        {
            int left = PartitionBlock(bins, node.Start, node.Start + count, split, _rows);
            Array.Copy(_rightRows, node.Start, _rows, node.Start + left, count - left);
            return (left, false);
        }

        // Each block splits its own rows into the spare arrays; the left parts and then the right parts are joined in
        // block order, which gives the same rows in the same order as one pass.
        var starts = new int[blocks + 1];
        for (int b = 0; b <= blocks; b++) starts[b] = node.Start + (int)((long)count * b / blocks);
        var lefts = new int[blocks];
        WorkSharing.For(blocks, _parallel, b => lefts[b] = PartitionBlock(bins, starts[b], starts[b + 1], split, _leftRows));

        // How many rows of each side lie in the blocks before this one.
        var leftsBefore = new int[blocks + 1];
        for (int b = 0; b < blocks; b++) leftsBefore[b + 1] = leftsBefore[b] + lefts[b];
        int leftRows = leftsBefore[blocks];
        bool leftIsSmaller = leftRows < count - leftRows;
        WorkSharing.For(blocks, _parallel, b =>
        {
            int left = leftsBefore[b];
            int right = starts[b] - node.Start - left;
            int rightRows = starts[b + 1] - starts[b] - lefts[b];
            Array.Copy(_leftRows, starts[b], _rows, node.Start + left, lefts[b]);
            Array.Copy(_rightRows, starts[b], _rows, node.Start + leftRows + right, rightRows);
            if (!gather) return;
            if (leftIsSmaller) Gather(node.Start, left, left + lefts[b]);
            else Gather(node.Start + leftRows, right, right + rightRows);
        });

        return (leftRows, gather);
    }

    /// <summary>
    /// Writes the rows that go left to <paramref name="kept"/> and the others to the spare array, both from the block's
    /// start on. <paramref name="kept"/> may be the row array itself.
    /// Both writes always happen and only one counter moves, because which side a row takes cannot be predicted.
    /// </summary>
    private int PartitionBlock<TBins>(TBins bins, int start, int end, SplitCandidate split, int[] kept)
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
                kept[left] = row;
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
            kept[left] = row;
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
        ReadOnlySpan<double> cells = histogram.AsSpan(_offsets[feature], bins.TotalBins * _stride);
        var left = new Running();
        if (missingGoesLeft) left.Add(cells.Slice(bins.Count * _stride), _hessianCell, _countCell);

        bool ordered = _settings.Monotonic is { } directions && directions[feature] != 0;
        int stride = _stride;
        int hessianCell = _hessianCell;
        int countCell = _countCell;
        double minRows = _settings.MinSamplesLeaf;
        double minHessian = _settings.MinHessian;
        double l1 = _settings.L1;
        double l2 = _settings.L2;
        double gradientSum = node.GradientSum;
        double hessianSum = node.HessianSum;
        double rowCount = node.RowCount;
        double lower = node.Lower;
        double upper = node.Upper;
        double nodeLoss = Shrink(gradientSum, l1) * node.Value;
        double bestGain = Math.Max(best.Gain, 0);

        // With missing values on the right, a split after the last bin puts only them there.
        int end = bins.HasMissing && !missingGoesLeft ? bins.Count : bins.Count - 1;
        for (int bin = 0; bin < end; bin++)
        {
            ReadOnlySpan<double> cell = cells.Slice(bin * stride, stride);
            double gradient = cell[0];
            double hessian = cell[hessianCell];
            double rows = cell[countCell];
            // Nothing changes in an empty bin, and an equal gain never replaces an earlier one.
            if (rows == 0 && gradient == 0 && hessian == 0) continue;
            left.Gradient += gradient;
            left.Hessian += hessian;
            left.Rows += rows;
            if (left.Rows < minRows) continue;
            if (rowCount - left.Rows < minRows) break;
            if (left.Hessian < minHessian) continue;
            double rightHessian = hessianSum - left.Hessian;
            if (rightHessian < minHessian) break;

            if (!ordered)
            {
                // The gain that Consider computes; only a candidate that beats the best goes there.
                double leftGradient = Shrink(left.Gradient, l1);
                double rightGradient = Shrink(gradientSum - left.Gradient, l1);
                double leftValue = Bounded(-leftGradient / (left.Hessian + l2 + 1e-15), lower, upper);
                double rightValue = Bounded(-rightGradient / (rightHessian + l2 + 1e-15), lower, upper);
                if (!(nodeLoss - leftGradient * leftValue - rightGradient * rightValue > bestGain)) continue;
            }

            if (Consider(feature, node, left, bin, missingGoesLeft, ref best)) bestGain = best.Gain;
        }
    }

    private bool Consider(int feature, GrowingNode node, in Running left, int bin, bool missingGoesLeft, ref SplitCandidate best)
    {
        double leftGradient = Shrink(left.Gradient, _settings.L1);
        double rightGradient = Shrink(node.GradientSum - left.Gradient, _settings.L1);
        double leftValue = LeafValue(leftGradient, left.Hessian, node);
        double rightValue = LeafValue(rightGradient, node.HessianSum - left.Hessian, node);
        int direction = _settings.Monotonic is null ? 0 : _settings.Monotonic[feature];
        if ((direction > 0 && leftValue > rightValue) || (direction < 0 && leftValue < rightValue)) return false;

        // A node's loss is its shrunk gradient sum times its bounded value.
        double gain = Shrink(node.GradientSum, _settings.L1) * node.Value - leftGradient * leftValue - rightGradient * rightValue;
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double Shrink(double gradient, double l1)
    {
        if (l1 == 0) return gradient;
        if (gradient > l1) return gradient - l1;
        return gradient < -l1 ? gradient + l1 : 0;
    }

    // The gradient is already shrunk. Children stay within the node's bounds, which monotonic constraints above it have set.
    private double LeafValue(double gradient, double hessian, GrowingNode node)
        => Bounded(-gradient / (hessian + _settings.L2 + 1e-15), node.Lower, node.Upper);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Bounded(double value, double lower, double upper)
    {
        if (value < lower) return lower;
        return value > upper ? upper : value;
    }

    /// <summary>
    /// Orders the categories by gradient over hessian and splits that order in two, scanning from both ends to the
    /// middle. Categories with too little hessian always go right.
    /// </summary>
    private SplitCandidate FindCategorySplit(int feature, GrowingNode node, double[] histogram)
    {
        FeatureBins bins = _data.Features[feature];
        ReadOnlySpan<double> cells = histogram.AsSpan(_offsets[feature], bins.TotalBins * _stride);
        double support = node.RowCount / node.HessianSum;
        var order = new List<(int Bin, double Value)>(bins.TotalBins);
        for (int bin = 0; bin < bins.TotalBins; bin++)
        {
            double hessian = cells[bin * _stride + _hessianCell];
            if (hessian * support >= MinCategorySupport)
            {
                order.Add((bin, cells[bin * _stride] / (hessian + MinCategorySupport)));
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
                left.Add(cells.Slice(sorted[fromStart ? i : sorted.Length - 1 - i].Bin * _stride), _hessianCell, _countCell);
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
        public double Rows;

        public void Add(ReadOnlySpan<double> bin, int hessianCell, int countCell)
        {
            Gradient += bin[0];
            Hessian += bin[hessianCell];
            Rows += bin[countCell];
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
