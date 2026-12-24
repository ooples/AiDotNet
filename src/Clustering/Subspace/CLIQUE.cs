using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.Subspace;

/// <summary>
/// CLIQUE (CLustering In QUEst) subspace clustering algorithm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CLIQUE is a density-based, grid-based algorithm for finding subspace clusters.
/// It automatically identifies the relevant subspaces where clusters exist.
/// </para>
/// <para>
/// Algorithm steps:
/// 1. Partition each dimension into equal-width intervals
/// 2. Find dense 1-D units (cells with points >= threshold)
/// 3. Use Apriori principle to find dense k-D units
/// 4. Merge connected dense units into clusters
/// </para>
/// <para>
/// A row's label is its cluster in one subspace, and -1 without one. That is the subspace with the most rows in its clusters, with
/// as many columns as <see cref="CLIQUEOptions{T}.MinLabelCoverage"/> allows. The clusters of different subspaces can
/// overlap, so a row can be in several: <see cref="SubspaceClusters"/> has all of them.
/// </para>
/// <para><b>For Beginners:</b> CLIQUE solves "the curse of dimensionality":
///
/// Problem: In high-dimensional data, distances become meaningless,
/// and traditional clustering fails.
///
/// Solution: Find clusters in subspaces (subsets of dimensions) where
/// the data is actually clustered.
///
/// Example: In a 100-feature dataset, a cluster might only be visible
/// when looking at features 3, 17, and 42 together.
///
/// CLIQUE automatically discovers these hidden subspaces!
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new CLIQUE&lt;double&gt;(new CLIQUEOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Automatic Subspace Clustering of High Dimensional Data for Data Mining Applications", "https://doi.org/10.1145/276304.276314", Year = 1998, Authors = "Rakesh Agrawal, Johannes Gehrke, Dimitrios Gunopulos, Prabhakar Raghavan")]
public partial class CLIQUE<T> : ClusteringBase<T>
{
    private readonly CLIQUEOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    private protected override bool UsesDistanceMetric => false;
    private List<SubspaceClusterInternal>? _subspaceClustersInternal;
    private int _labelDimensions;
    private int[]? _clusterLabels;
    private Vector<T> _minBounds = new Vector<T>(0);
    private Vector<T> _maxBounds = new Vector<T>(0);
    private Vector<T> _intervalWidths = new Vector<T>(0);

    /// <summary>
    /// Internal cluster representation with dense units for prediction.
    /// </summary>
    private class SubspaceClusterInternal
    {
        public int ClusterId { get; set; }
        public int[] Dimensions { get; set; } = Array.Empty<int>();
        public List<DenseUnit> DenseUnits { get; set; } = new List<DenseUnit>();
        public HashSet<int> Points { get; set; } = new HashSet<int>();
    }

    /// <summary>
    /// Initializes a new CLIQUE instance.
    /// </summary>
    /// <param name="options">The CLIQUE configuration options.</param>
    public CLIQUE(CLIQUEOptions<T>? options = null)
        : base(options ?? new CLIQUEOptions<T>())
    {
        _options = (CLIQUEOptions<T>)Options;
        OptionsGiven = options is not null;
    }

    /// <inheritdoc/>
    private protected override string OptionsNeededAfterLoading => "NumIntervals";

    /// <summary>
    /// Gets the discovered subspace clusters.
    /// </summary>
    public IReadOnlyList<SubspaceCluster>? SubspaceClusters => _subspaceClustersInternal?
        .Select(c => new SubspaceCluster
        {
            ClusterId = c.ClusterId,
            Dimensions = OriginalFeatures(c.Dimensions),
            Points = c.Points,
            NumUnits = c.DenseUnits.Count
        }).ToList().AsReadOnly();

    /// <inheritdoc />
    private protected override void RegisterOlderFiles(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        ClearInOlderFiles(state, "CLIQUE._labelDimensions", () => (_labelDimensions, _clusterLabels) = (0, null));
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (CLIQUE<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        ValidateInputData(x);

        int n = x.Rows;
        int d = x.Columns;
        NumFeatures = d;

        // Compute data bounds and the grid cell of every value
        ComputeBounds(x);
        var cells = CellIndices(x);

        // Compute density threshold as absolute count
        // A unit is dense if its fraction of the rows is above the threshold, as in the paper. In small data that could be one row,
        // and then every cell with a row would be dense, so a unit has at least two unless MinPoints says otherwise.
        int densityThreshold = _options.MinPoints > 0
            ? _options.MinPoints
            : Math.Max(2, (int)Math.Floor(n * _options.DensityThreshold * (1 + 1e-12)) + 1);

        // Find dense units with one more dimension at a time, only where every part with one dimension less has dense units
        // (the Apriori principle)
        int maxDim = _options.MaxSubspaceDimensions > 0
            ? Math.Min(_options.MaxSubspaceDimensions, d)
            : d;
        RequireSubspaceLimitOnSample(cells, n, d, densityThreshold, maxDim);
        var allDenseUnits = FindDenseUnits(cells, n, d, densityThreshold, maxDim, (largestUnits, further) =>
            throw TooManySubspaces(
                further > 0 ? largestUnits.Count : largestUnits.Count - 1,
                RowsWithinLimit(largestUnits, n, maxDim, _options.MaxSubspaces), n));

        // Group dense units into clusters
        _subspaceClustersInternal = MergeIntoSubspaceClusters(allDenseUnits);

        // Clusters of different subspaces can overlap, so the labels come from one subspace. A row outside its clusters is
        // noise. The clusters of the same number of dimensions in other subspaces get no number.
        var labelSubspace = LabelSubspace(n);
        _labelDimensions = labelSubspace.Length;
        var labelClusters = LabelClusters();
        int next = 0;
        _clusterLabels = labelClusters.Select(cluster => cluster.Dimensions.SequenceEqual(labelSubspace) ? next++ : -1).ToArray();
        Labels = ClusteringTensorOps.FromIntArray<T>(AssignLabels(n, labelClusters, _clusterLabels));
        NumClusters = next;

        // Compute cluster centers
        ComputeClusterCenters(x);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).

        IsTrained = true;
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();
        ValidatePredictInput(x);

        if (_subspaceClustersInternal is null || _subspaceClustersInternal.Count == 0)
        {
            return Engine.Fill(x.Rows, NumOps.FromDouble(-1));
        }

        return AssignLabelsForNewData(x);
    }

    /// <summary>
    /// Assigns labels to new data by checking if points fall within stored dense units.
    /// </summary>
    private Vector<T> AssignLabelsForNewData(Matrix<T> x)
    {
        int n = x.Rows;
        int d = x.Columns;

        // A file of a release up to 0.236 labels with every subspace, the largest first, and puts rows outside the range of the
        // training data in the outer cells.
        bool older = _labelDimensions == 0;
        var cells = CellIndices(x, clamp: older);
        var labels = Enumerable.Repeat(-1, n).ToArray();

        // Each dense unit's cluster, per subspace, with the clusters in the order in which the fit labelled with them
        var clusters = older
            ? (_subspaceClustersInternal ?? new List<SubspaceClusterInternal>()).OrderByDescending(c => c.Dimensions.Length).ToList()
            : LabelClusters();
        var subspaces = Enumerable.Range(0, clusters.Count).Where(c => _clusterLabels is null || _clusterLabels[c] >= 0)
            .GroupBy(c => string.Join(",", clusters[c].Dimensions)).Select(group =>
            {
                var units = new Dictionary<int[], int>(CellComparer.Instance);
                foreach (int cluster in group)
                {
                    foreach (var unit in clusters[cluster].DenseUnits) units[unit.Cells] = cluster;
                }

                return (clusters[group.First()].Dimensions, Units: units);
            }).ToArray();
        for (int i = 0; i < n; i++)
        {
            int first = int.MaxValue;
            foreach (var (dimensions, units) in subspaces)
            {
                if (units.TryGetValue(dimensions.Select(column => cells[i * d + column]).ToArray(), out int cluster)) first = Math.Min(first, cluster);
            }

            if (first < int.MaxValue) labels[i] = older ? clusters[first].ClusterId : _clusterLabels is null ? first : _clusterLabels[first];
        }

        return ClusteringTensorOps.FromIntArray<T>(labels);
    }

    private void ComputeBounds(Matrix<T> x)
    {
        int d = x.Columns;
        var rows = HostDoubles.Of(x);
        var least = Enumerable.Repeat(double.PositiveInfinity, d).ToArray();
        var most = Enumerable.Repeat(double.NegativeInfinity, d).ToArray();
        for (int at = 0; at < rows.Length; at++)
        {
            least[at % d] = Math.Min(least[at % d], rows[at]);
            most[at % d] = Math.Max(most[at % d], rows[at]);
        }

        _minBounds = HostDoubles.ToVector<T>(least);
        _maxBounds = HostDoubles.ToVector<T>(most);

        // Width of one interval per dimension (1 for constant dimensions)
        _intervalWidths = HostDoubles.ToVector<T>(least.Zip(most, (low, high) => high > low ? (high - low) / _options.NumIntervals : 1).ToArray());
    }

    /// <summary>
    /// Grid cell of every value, row-major [n * d]: floor((value - min) / width), with the largest training value in the last
    /// cell. A value outside the range of the training rows is in no cell (-1).
    /// </summary>
    private int[] CellIndices(Matrix<T> x, bool clamp = false)
    {
        int d = x.Columns;
        var rows = HostDoubles.Of(x);
        double[] least = HostDoubles.Of(_minBounds), most = HostDoubles.Of(_maxBounds);
        var cells = new int[rows.Length];
        for (int at = 0; at < rows.Length; at++)
        {
            double low = least[at % d], high = most[at % d], value = rows[at];
            if (clamp) value = Math.Max(low, Math.Min(high, value));
            cells[at] = !(value >= low && value <= high) ? -1
                : high > low ? Math.Min((int)((value - low) / ((high - low) / _options.NumIntervals)), _options.NumIntervals - 1) : 0;
        }

        return cells;
    }

    /// <summary>The dense units of one subspace.</summary>
    private sealed class Subspace
    {
        public Subspace(int[] dimensions, List<DenseUnit> units)
        {
            Dimensions = dimensions;
            Units = units;
        }

        public int[] Dimensions { get; }

        public List<DenseUnit> Units { get; }
    }

    // Splits the units of the subspace without its last column by the cells of that column. Most cells are not dense, so the rows
    // are counted first and lists are made only for dense cells.
    private Subspace DenseUnits(int[] cells, int d, int[] dimensions, List<DenseUnit> parents, int densityThreshold)
    {
        int column = dimensions[dimensions.Length - 1];
        var units = new List<DenseUnit>();
        var counts = new int[_options.NumIntervals];
        var dense = new List<int>();
        foreach (var parent in parents)
        {
            dense.Clear();
            foreach (int row in parent.Points)
            {
                int cell = cells[row * d + column];
                if (++counts[cell] == densityThreshold) dense.Add(cell);
            }

            dense.Sort();
            foreach (int cell in dense)
            {
                var points = new List<int>(counts[cell]);
                foreach (int row in parent.Points)
                {
                    if (cells[row * d + column] == cell) points.Add(row);
                }

                var unitCells = new int[dimensions.Length];
                Array.Copy(parent.Cells, unitCells, dimensions.Length - 1);
                unitCells[dimensions.Length - 1] = cell;
                units.Add(new DenseUnit { Dimensions = dimensions, Cells = unitCells, Points = points, Count = points.Count });
            }

            foreach (int row in parent.Points) counts[cells[row * d + column]] = 0;
        }

        return new Subspace(dimensions, units);
    }

    // All dense units. When more subspaces than MaxSubspaces have them, tooMany is called and must throw. It gets, per number of
    // dimensions searched to the end, the rows in the largest unit of each subspace, and the subspaces found so far with one more.
    private List<DenseUnit> FindDenseUnits(int[] cells, int n, int d, int densityThreshold, int maxDim, Action<List<int[]>, int> tooMany)
    {
        var allDenseUnits = new List<DenseUnit>();
        var allRows = new List<DenseUnit> { new DenseUnit { Points = Enumerable.Range(0, n).ToList(), Count = n } };
        var largestUnits = new List<int[]>();
        void CheckLimit(int further)
        {
            int limit = _options.MaxSubspaces;
            if (limit > 0 && largestUnits.Sum(size => (long)size.Length) + further > limit) tooMany(largestUnits, further);
        }

        var level = Enumerable.Range(0, d)
            .Select(column => DenseUnits(cells, d, new[] { column }, allRows, densityThreshold))
            .Where(subspace => subspace.Units.Count > 0).ToList();
        for (int k = 1; level.Count > 0; k++)
        {
            largestUnits.Add(level.Select(subspace => subspace.Units.Max(unit => unit.Count)).ToArray());
            CheckLimit(0);
            if (_options.PruneSubspaces) level = PruneByDescriptionLength(level);
            allDenseUnits.AddRange(level.SelectMany(subspace => subspace.Units));
            if (k == maxDim) break;
            if (_options.MaxSubspaces > 0) CheckLimit(FewestInNextLevel(cells, d, level, densityThreshold));
            level = NextLevel(cells, d, level, densityThreshold, CheckLimit);
        }

        return allDenseUnits;
    }

    // With many rows a search that is too large would take long and use much memory before it reaches the limit. So it runs on some
    // rows first, with a threshold so far above the expected count (five standard deviations of a Poisson count and five rows)
    // that a unit which is not dense in all rows practically never passes. If even that finds too many subspaces, so would the
    // whole search. A search that is just above the limit can still pass here and stop later.
    private void RequireSubspaceLimitOnSample(int[] cells, int n, int d, int densityThreshold, int maxDim)
    {
        const int SampleRows = 2000;
        if (n < 5 * SampleRows || _options.MaxSubspaces == 0 || _options.PruneSubspaces) return;

        var random = RandomHelper.CreateSeededRandom(0);
        var rows = Enumerable.Range(0, n).ToArray();
        var sample = new int[SampleRows * d];
        for (int i = 0; i < SampleRows; i++)
        {
            int chosen = random.Next(i, n);
            (rows[i], rows[chosen]) = (rows[chosen], rows[i]);
            Array.Copy(cells, rows[i] * d, sample, i * d, d);
        }

        double expected = (double)densityThreshold / n * SampleRows;
        int threshold = (int)Math.Ceiling(expected + 5 * Math.Sqrt(expected) + 5);
        FindDenseUnits(sample, SampleRows, d, threshold, maxDim, (largestUnits, _) =>
        {
            // The number of dimensions is certain, from the number of columns. The number of rows is estimated on the safe side.
            int dimensions = 0;
            long total = 0;
            while (dimensions < maxDim && total <= _options.MaxSubspaces) total += Combinations(d, ++dimensions, _options.MaxSubspaces);
            double sampled = RowsWithinLimit(largestUnits, SampleRows, maxDim, _options.MaxSubspaces);
            throw TooManySubspaces(
                total > _options.MaxSubspaces ? dimensions - 1 : dimensions,
                (int)Math.Min(n, Math.Ceiling((sampled + 5 * Math.Sqrt(sampled) + 5) * n / SampleRows)), n);
        });
    }

    // dimensions and rows are a MaxSubspaceDimensions and a MinPoints that stay within the limit, or 0 and n if there is none.
    private InvalidOperationException TooManySubspaces(int dimensions, int rows, int n)
    {
        var advice = new List<string>();
        if (dimensions > 0) advice.Add($"set MaxSubspaceDimensions = {dimensions}");
        if (!_options.PruneSubspaces)
        {
            double share = Math.Ceiling((rows - 1) * 1000.0 / n) / 1000;
            if (_options.MinPoints > 0 && rows < n)
                advice.Add($"raise MinPoints to {rows}");
            else if (_options.MinPoints == 0 && share < 1)
                advice.Add("raise DensityThreshold to " + share.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture));
            advice.Add("try PruneSubspaces = true, which is faster but can miss clusters");
        }

        advice.Add("raise MaxSubspaces if there is time and memory for a longer search");
        return new InvalidOperationException(
            $"CLIQUE stopped: more than {_options.MaxSubspaces} subspaces have dense units (MaxSubspaces). To train on this data, " +
            string.Join(", or ", advice) + ".");
    }

    // The smallest number of rows per dense unit for which the subspaces cannot be more than limit.
    private static int RowsWithinLimit(List<int[]> largestUnits, int n, int maxDim, int limit)
    {
        int low = 1, high = n;
        while (low < high)
        {
            int middle = low + (high - low) / 2;
            if (MostSubspaces(largestUnits.Select(level => level.Count(rows => rows >= middle)).ToArray(), maxDim, limit) <= limit)
                high = middle;
            else
                low = middle + 1;
        }

        return low;
    }

    // The largest number of subspaces when those of the first sizes are counted. Every part of a subspace with dense units has
    // dense units too, so the Kruskal-Katona theorem limits each size by the one before it. Stops above limit.
    private static long MostSubspaces(int[] counts, int maxDim, int limit)
    {
        long total = counts.Sum(count => (long)count);
        long size = counts[counts.Length - 1];
        for (int k = counts.Length; k < maxDim && size > 0 && total <= limit; k++)
        {
            // size = C(a, k) + C(b, k - 1) + ... with the largest a, then the largest b, and so on; the next size is at most
            // C(a, k + 1) + C(b, k) + ...
            long next = 0;
            for (int i = k; i > 0 && size > 0; i--)
            {
                int items = i;
                while (Combinations(items + 1, i, size) <= size) items++;
                size -= Combinations(items, i, size);
                next += Combinations(items, i + 1, limit);
            }

            size = next;
            total += size;
        }

        return total;
    }

    // The ways to choose k of the items, or limit + 1 if there are more than limit.
    private static long Combinations(int items, int k, long limit)
    {
        if (k > items) return 0;
        long result = 1;
        for (int i = 1; i <= Math.Min(k, items - k); i++)
        {
            result = result * (items - i + 1) / i;
            if (result > limit) return limit + 1;
        }

        return result;
    }

    // Section 3.1.2 of the paper: sort by the rows in dense units, and cut where the description of the kept and the dropped part
    // (each its rounded mean and the distances from it, in bits) is shortest. At the first of equal cuts, fewer are kept.
    private static List<Subspace> PruneByDescriptionLength(List<Subspace> level)
    {
        if (level.Count < 2) return level;
        var sorted = level.Select(subspace => (Subspace: subspace, Rows: subspace.Units.Sum(unit => (long)unit.Count)))
            .OrderByDescending(item => item.Rows)
            .ThenBy(item => item.Subspace.Dimensions, Comparer<int[]>.Create(CompareDimensions)).ToArray();

        // Only distinct coverages need a logarithm, so a cut costs at most one step per distinct value.
        var counts = sorted.GroupBy(item => item.Rows).Select(group => (Rows: group.Key, Count: group.Count())).ToArray();
        double total = sorted.Sum(item => (double)item.Rows);
        double keptSum = 0, shortest = double.PositiveInfinity;
        int best = 1;
        for (int cut = 1; cut < sorted.Length; cut++)
        {
            keptSum += sorted[cut - 1].Rows;
            double keptMean = Math.Ceiling(keptSum / cut);
            double droppedMean = Math.Ceiling((total - keptSum) / (sorted.Length - cut));
            double length = Bits(keptMean) + Bits(droppedMean);
            int left = cut;
            foreach (var (rows, count) in counts)
            {
                int kept = Math.Min(left, count);
                left -= kept;
                length += kept * Bits(Math.Abs(rows - keptMean)) + (count - kept) * Bits(Math.Abs(rows - droppedMean));
            }

            if (length >= shortest - 1e-9) continue; // equal cuts can differ by rounding
            shortest = length;
            best = cut;
        }

        return sorted.Take(best).Select(item => item.Subspace).ToList();
    }

    // The bits of a number; 0 and 1 take none.
    private static double Bits(double value) => value > 1 ? Math.Log(value) / Math.Log(2) : 0;

    private static int CompareDimensions(int[] left, int[] right)
    {
        for (int i = 0; i < left.Length; i++)
        {
            if (left[i] != right[i]) return left[i].CompareTo(right[i]);
        }

        return 0;
    }

    // How many subspaces of the next level have dense units at least, or 0 if there are not enough candidates to exceed MaxSubspaces.
    // Many candidates have none, so their number alone says little: some are searched, and the share with dense units, less five
    // standard deviations, is used for all. So a search that is too large stops before a whole level is built.
    private int FewestInNextLevel(int[] cells, int d, List<Subspace> level, int densityThreshold)
    {
        const int SampleSize = 1024;
        var random = RandomHelper.CreateSeededRandom(0);
        var sample = new List<(int[] Dimensions, Subspace Parent)>(SampleSize);
        int candidates = 0;
        foreach (var pair in JoinedDimensions(level))
        {
            candidates++;
            if (sample.Count < SampleSize)
            {
                sample.Add(pair);
                continue;
            }

            // Every candidate ends up in the sample with the same probability.
            int place = random.Next(candidates);
            if (place < SampleSize) sample[place] = pair;
        }

        if (candidates <= Math.Max(SampleSize, _options.MaxSubspaces)) return 0;
        int dense = 0;
        Parallel.For(0, sample.Count, i =>
        {
            if (DenseUnits(cells, d, sample[i].Dimensions, sample[i].Parent.Units, densityThreshold).Units.Count > 0)
                Interlocked.Increment(ref dense);
        });
        double share = (double)dense / SampleSize;
        double fewest = (share - 5 * Math.Sqrt(share * (1 - share) / SampleSize)) * candidates;
        return (int)Math.Max(0, Math.Min(fewest, int.MaxValue));
    }

    private List<Subspace> NextLevel(int[] cells, int d, List<Subspace> level, int densityThreshold, Action<int> checkLimit)
    {
        // The limit is checked after each batch, so a search that is too large stops early. Results keep the order of the pairs.
        const int BatchSize = 1024;
        var next = new List<Subspace>();
        var batch = new List<(int[] Dimensions, Subspace Parent)>(BatchSize);
        void SearchBatch()
        {
            var found = new Subspace[batch.Count];
            Parallel.For(0, found.Length, i => found[i] = DenseUnits(cells, d, batch[i].Dimensions, batch[i].Parent.Units, densityThreshold));
            batch.Clear();
            next.AddRange(found.Where(subspace => subspace.Units.Count > 0));
            checkLimit(next.Count);
        }

        foreach (var pair in JoinedDimensions(level))
        {
            batch.Add(pair);
            if (batch.Count == BatchSize) SearchBatch();
        }

        SearchBatch();
        return next;
    }

    // Each set of columns with one more than those of level whose parts with one column less are all in level.
    private static IEnumerable<(int[] Dimensions, Subspace Parent)> JoinedDimensions(List<Subspace> level)
    {
        static string Key(IEnumerable<int> dimensions) => string.Join(",", dimensions);
        var known = new HashSet<string>(level.Select(subspace => Key(subspace.Dimensions)));
        foreach (var group in level.GroupBy(subspace => Key(subspace.Dimensions.Take(subspace.Dimensions.Length - 1))))
        {
            // The columns of a subspace are in ascending order, so each larger one comes from exactly one pair.
            var members = group.OrderBy(subspace => subspace.Dimensions[subspace.Dimensions.Length - 1]).ToArray();
            for (int i = 0; i < members.Length; i++)
            {
                for (int j = i + 1; j < members.Length; j++)
                {
                    var joined = members[i].Dimensions.Concat(members[j].Dimensions.Skip(members[j].Dimensions.Length - 1)).ToArray();
                    if (joined.All(left => known.Contains(Key(joined.Where(column => column != left))))) yield return (joined, members[i]);
                }
            }
        }
    }

    private sealed class CellComparer : IEqualityComparer<int[]>
    {
        public static readonly CellComparer Instance = new();

        public bool Equals(int[]? x, int[]? y) => x is null || y is null ? ReferenceEquals(x, y) : x.SequenceEqual(y);

        public int GetHashCode(int[] cells) => cells.Aggregate(17, (hash, cell) => unchecked(hash * 31 + cell));
    }

    private List<SubspaceClusterInternal> MergeIntoSubspaceClusters(List<DenseUnit> denseUnits)
    {
        // Group by subspace (dimensions)
        var subspaceGroups = denseUnits
            .GroupBy(u => string.Join(",", u.Dimensions))
            .ToDictionary(g => g.Key, g => g.ToList());

        var clusters = new List<SubspaceClusterInternal>();

        foreach (var group in subspaceGroups)
        {
            var dims = group.Value[0].Dimensions;
            var unitsInSubspace = group.Value;

            // Connect adjacent dense units
            var visited = new bool[unitsInSubspace.Count];
            var unitAt = new Dictionary<int[], int>(CellComparer.Instance);
            for (int i = 0; i < unitsInSubspace.Count; i++) unitAt[unitsInSubspace[i].Cells] = i;

            for (int i = 0; i < unitsInSubspace.Count; i++)
            {
                if (visited[i]) continue;

                // BFS to find connected components
                var cluster = new SubspaceClusterInternal
                {
                    ClusterId = clusters.Count,
                    Dimensions = dims.ToArray(),
                    DenseUnits = new List<DenseUnit>(),
                    Points = new HashSet<int>()
                };

                var queue = new Queue<int>();
                queue.Enqueue(i);
                visited[i] = true;

                while (queue.Count > 0)
                {
                    int current = queue.Dequeue();
                    var unit = unitsInSubspace[current];
                    cluster.DenseUnits.Add(unit);

                    foreach (int pt in unit.Points)
                    {
                        cluster.Points.Add(pt);
                    }

                    // Units are connected if they share a face: one cell apart in exactly one dimension
                    var cells = (int[])unit.Cells.Clone();
                    for (int column = 0; column < cells.Length; column++)
                    {
                        foreach (int step in new[] { -1, 1 })
                        {
                            cells[column] += step;
                            if (unitAt.TryGetValue(cells, out int j) && !visited[j])
                            {
                                visited[j] = true;
                                queue.Enqueue(j);
                            }

                            cells[column] -= step;
                        }
                    }
                }

                clusters.Add(cluster);
            }
        }

        return clusters;
    }

    // The paper prefers subspaces whose dense units hold many rows (their coverage). This takes the subspace with the highest
    // coverage at the largest number of dimensions that is reached without falling below MinLabelCoverage.
    private int[] LabelSubspace(int n)
    {
        var chosen = Array.Empty<int>();
        foreach (var level in (_subspaceClustersInternal ?? new List<SubspaceClusterInternal>())
            .GroupBy(cluster => cluster.Dimensions.Length).OrderBy(level => level.Key))
        {
            var (dimensions, rows) = level.GroupBy(cluster => string.Join(",", cluster.Dimensions))
                .Select(subspace => (subspace.First().Dimensions, Rows: subspace.Sum(cluster => cluster.Points.Count)))
                .OrderByDescending(subspace => subspace.Rows).First();
            if (chosen.Length > 0 && rows < _options.MinLabelCoverage * n) break;
            chosen = dimensions;
        }

        return chosen;
    }

    /// <summary>The clusters with as many dimensions as the subspace that labels rows, in order of discovery.</summary>
    private List<SubspaceClusterInternal> LabelClusters()
        => (_subspaceClustersInternal ?? new List<SubspaceClusterInternal>())
            .Where(c => c.Dimensions.Length == _labelDimensions)
            .ToList();

    /// <summary>The label of the cluster with a number that contains each point, or -1.</summary>
    private static int[] AssignLabels(int n, List<SubspaceClusterInternal> clusters, int[] clusterLabels)
    {
        var labels = Enumerable.Repeat(-1, n).ToArray();
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < clusters.Count; c++)
            {
                if (clusterLabels[c] >= 0 && clusters[c].Points.Contains(i))
                {
                    labels[i] = clusterLabels[c];
                    break;
                }
            }
        }

        return labels;
    }

    private void ComputeClusterCenters(Matrix<T> x)
    {
        if (NumClusters == 0)
        {
            ClusterCenters = null;
            return;
        }

        // Mean of each cluster's members (labels outside [0, NumClusters) are ignored, empty clusters stay zero)
        ClusterCenters = ClusteringTensorOps.ClusterMeans(
            x, Labels ?? throw new InvalidOperationException("Labels has not been initialized."), NumClusters, out _);
    }

    private void ValidateInputData(Matrix<T> x)
    {
        if (x.Rows == 0 || x.Columns == 0) throw new ArgumentException("Input data cannot be empty.");
        HostDoubles.RequireFinite(HostDoubles.Of(x), "Input data contains NaN or Infinity values.");
        if (_options.NumIntervals < 1) throw new ArgumentException($"NumIntervals must be at least 1, not {_options.NumIntervals}.");
        if (_options.MinPoints < 0) throw new ArgumentException($"MinPoints must be 0 (use DensityThreshold) or more, not {_options.MinPoints}.");
        if (_options.MinPoints == 0 && !(_options.DensityThreshold >= 0 && _options.DensityThreshold < 1))
        {
            throw new ArgumentException($"DensityThreshold must be at least 0 and below 1, not {_options.DensityThreshold}.");
        }

        if (_options.MaxSubspaceDimensions < 0)
        {
            throw new ArgumentException($"MaxSubspaceDimensions must be 0 (no limit) or more, not {_options.MaxSubspaceDimensions}.");
        }

        if (_options.MaxSubspaces < 0)
        {
            throw new ArgumentException($"MaxSubspaces must be 0 (no limit) or more, not {_options.MaxSubspaces}.");
        }

        if (!(_options.MinLabelCoverage >= 0 && _options.MinLabelCoverage <= 1))
        {
            throw new ArgumentException($"MinLabelCoverage must be between 0 and 1, not {_options.MinLabelCoverage}.");
        }
    }

    private void ValidatePredictInput(Matrix<T> x)
    {
        if (x.Columns != NumFeatures)
        {
            throw new ArgumentException($"Expected {NumFeatures} features, got {x.Columns}.");
        }
    }

    private class DenseUnit
    {
        public int[] Dimensions { get; set; } = Array.Empty<int>();
        public int[] Cells { get; set; } = Array.Empty<int>();
        public List<int> Points { get; set; } = new List<int>();
        public int Count { get; set; }
    }
}

/// <summary>
/// Represents a cluster discovered in a subspace.
/// </summary>
public class SubspaceCluster
{
    /// <summary>
    /// Unique identifier for this cluster.
    /// </summary>
    public int ClusterId { get; set; }

    /// <summary>
    /// The dimensions (feature indices) that define this subspace.
    /// </summary>
    public int[] Dimensions { get; set; } = Array.Empty<int>();

    /// <summary>
    /// The number of dense units in this cluster.
    /// </summary>
    public int NumUnits { get; set; }

    /// <summary>
    /// The indices of points belonging to this cluster.
    /// </summary>
    public HashSet<int> Points { get; set; } = new HashSet<int>();

    /// <summary>
    /// Number of points in this cluster.
    /// </summary>
    public int Size => Points.Count;

    /// <summary>
    /// Dimensionality of the subspace.
    /// </summary>
    public int Dimensionality => Dimensions.Length;
}
