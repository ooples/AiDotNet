using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Lanes = System.Numerics.Vector<double>;
using Simd = System.Numerics.Vector;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using Local Correlation Integral (LOCI).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> LOCI is a density-based outlier detection method that automatically
/// determines the appropriate neighborhood size. It computes a Multi-Granularity Deviation
/// Factor (MDEF) that indicates how much a point's local density deviates from its
/// neighborhood's density.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. At each change of the sampling neighbourhood or of any member's count, count neighbours within alpha * r
///    (the paper's exact algorithm, its figure 4, visits only the distances d from the point itself and d / alpha; the
///    definition is over every radius, so the largest ratio here is equal or higher)
/// 2. MDEF(p, r) = 1 - n(p, alpha r) / mean of n(q, alpha r) over the sampling neighbourhood N(p, r)
///    (Papadimitriou et al. 2003), and sigma_MDEF the standard deviation of those counts over that mean
/// 3. The score is the largest MDEF / sigma_MDEF over the radii whose sampling neighbourhood holds at least
///    MinNeighbors points; the paper flags MDEF &gt; 3 sigma_MDEF. A point denser than its neighbourhood (negative MDEF)
///    scores low.
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you don't want to manually tune neighborhood size
/// - Data has varying local densities
/// - You want automatic threshold determination
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Alpha: 0.5 (neighborhood multiplier)
/// - MinNeighbors: 20
/// - Deviations: 3, the paper's cut-off, unless a contamination share is given
/// </para>
/// <para>
/// Reference: Papadimitriou, S., et al. (2003). "LOCI: Fast Outlier Detection Using
/// the Local Correlation Integral." ICDE.
/// </para>
/// <para>
/// PyOD's LOCI scores differ; set <c>allRadii: false</c> and a contamination of 0.1 to get them. The query rows also
/// differ: PyOD scores a new batch only against itself, this detector always against the training rows.
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("LOCI: Fast Outlier Detection Using the Local Correlation Integral", "https://doi.org/10.1109/ICDE.2003.1260802", Year = 2003, Authors = "Spiros Papadimitriou, Hiroyuki Kitagawa, Phillip B. Gibbons, Christos Faloutsos")]
public partial class LOCIDetector<T> : AnomalyDetectorBase<T>
{
    // Version 2: count changes between neighbours also affect the maximum and calibrated threshold.
    private protected override int ScoringVersion => 2;

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "Older versions examined a fixed set of radii instead of every critical one.";

    private readonly double _alpha;
    private readonly int _minNeighbors;
    private readonly double _deviations;
    private readonly bool _allRadii;
    [Buffer]
    private Matrix<T>? _trainingData;

    // What scoring needs of the training rows alone. Not saved: a loaded model works it out at its first call.
    [Scratch]
    private Prepared? _prepared;

    /// <summary>
    /// Gets the alpha parameter (sampling neighborhood ratio).
    /// </summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Gets the smallest sampling neighbourhood size at which MDEF is evaluated (the paper's n_min, 20).
    /// </summary>
    public int MinNeighbors => _minNeighbors;

    /// <summary>
    /// Gets the number of standard deviations from which a point is an outlier (the paper's k_sigma, 3).
    /// </summary>
    public double Deviations => _deviations;

    /// <summary>
    /// Gets whether a point's score is the largest ratio over all radii, as in the paper, instead of PyOD's.
    /// </summary>
    public bool AllRadii => _allRadii;

    private protected override bool HasOwnThreshold => true;

    private protected override double OwnThreshold => _deviations;

    /// <summary>
    /// Creates a new LOCI anomaly detector.
    /// </summary>
    /// <param name="alpha">
    /// Neighborhood multiplier. The counting neighborhood radius is alpha times the sampling radius r.
    /// Default is 0.5. Must be between 0 and 1.
    /// </param>
    /// <param name="minNeighbors">
    /// Smallest sampling neighbourhood N(p, r) at which MDEF is evaluated (the paper's n_min). Default is 20. With fewer
    /// training rows, only the neighbourhoods that hold them all are evaluated.
    /// </param>
    /// <param name="contamination">
    /// Expected proportion of anomalies. Null, the default, labels by <paramref name="deviations"/>, the paper's rule; a
    /// value sets the cut-off so that this share of the training rows is flagged.
    /// </param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="deviations">
    /// With <paramref name="contamination"/> null, a point is an outlier when MDEF exceeds this many of its standard
    /// deviations. Default is 3. With <paramref name="allRadii"/> false it also ends the search over radii.
    /// </param>
    /// <param name="allRadii">
    /// True, the default, scores a point by its largest ratio over all radii (the paper). False does what PyOD does: it
    /// takes the ratio at the first radius that exceeds <paramref name="deviations"/>, or else at the last radius, counts
    /// points strictly within alpha * r, and evaluates a radius when the mean count, not the neighbourhood, reaches
    /// <paramref name="minNeighbors"/>. Where all counts are equal PyOD's ratio is 0 / 0; it is 0 here.
    /// This changes the scores only. PyOD also labels a fixed share of the rows, so set <paramref name="contamination"/> to
    /// 0.1, its default, to get its labels as well.
    /// </param>
    public LOCIDetector(double alpha = 0.5, int minNeighbors = 20, double? contamination = null, int randomSeed = 42,
        double deviations = 3, bool allRadii = true)
        : base(contamination, randomSeed)
    {
        if (!(alpha > 0) || alpha > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(alpha),
                "Alpha must be between 0 (exclusive) and 1 (inclusive). Recommended value is 0.5.");
        }

        if (minNeighbors < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(minNeighbors),
                "MinNeighbors must be at least 1. Recommended value is 20.");
        }

        if (!(deviations > 0) || double.IsInfinity(deviations))
        {
            throw new ArgumentOutOfRangeException(nameof(deviations), "Deviations must be positive. Recommended value is 3.");
        }

        _alpha = alpha;
        _minNeighbors = minNeighbors;
        _deviations = deviations;
        _allRadii = allRadii;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Rows < 3)
        {
            throw new ArgumentException(
                "LOCI requires at least 3 samples.",
                nameof(X));
        }

        if (X.Rows > LociSweep.MaxRows)
        {
            throw new ArgumentException(
                $"LOCI compares every pair of rows at every radius and takes at most {LociSweep.MaxRows} rows. Train on a sample.",
                nameof(X));
        }

        var prepared = new Prepared(RowDistances.Create(X), _allRadii);
        var scores = Score(prepared, prepared.Rows.Fitted, fitting: true);

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _trainingData = X.Clone();
        _prepared = prepared;
        SetThresholdFromContamination(RowDistances.ToVector<T>(scores));
        _isFitted = true;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Each row joins the training points as one more point and is scored on its own. A row equal to a training row gets
    /// the score that row had in training.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        if (_trainingData is not { } trainingData)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        var rows = RowDistances.Create(trainingData);
        var query = rows.Prepare(X);
        var prepared = _prepared;
        if (prepared is null || !prepared.Rows.HasSameRows(rows))
        {
            prepared = new Prepared(rows, _allRadii);
            _prepared = prepared;
        }

        return RowDistances.ToVector<T>(Score(prepared, query, fitting: false));
    }

    // Never changed once made, so that calls at the same time can share it
    private sealed class Prepared
    {
        // 64 MB, up to 2,895 rows
        private const long MaxKeptDistances = 1 << 23;

        public Prepared(RowDistances rows, bool allRadii)
        {
            Rows = rows;
            long n = rows.Count;
            if (allRadii) Pairs = n * (n - 1) / 2 <= LociSweep.MaxKeptPairs ? new LociSweep.PairOrder(rows) : null;
            else Sorted = n * (n + 1) <= MaxKeptDistances ? SortedDistances(rows, 0, rows.Count) : null;
        }

        public RowDistances Rows { get; }

        // The pairs of training rows in ascending order of their distance, or null for too many
        public LociSweep.PairOrder? Pairs { get; }

        // For the radii of PyOD: see SortedDistances, or null for too many
        public double[][]? Sorted { get; }
    }

    private double[] Score(Prepared prepared, RowDistances.Query query, bool fitting)
    {
        var rows = prepared.Rows;
        if (_allRadii)
        {
            var centers = Enumerable.Range(0, query.Count).Select(q => fitting ? q : rows.FirstEqual(query, q)).ToArray();
            return LociSweep.Scores(rows, query, centers, _alpha, Math.Min(_minNeighbors, rows.Count), pairs: prepared.Pairs);
        }

        return PyodScores(rows, prepared.Sorted, query, q => !fitting && rows.FirstEqual(query, q) < 0);
    }

    // Doubles held at once for the sorted distances, and again for the sums per radius (128 MB each). Below 4,096 training
    // rows all their distances fit; with more they are worked through in blocks, so memory grows with the rows, not their square.
    private const int MaxHeldDistances = 1 << 24;

    // PyOD examines only the centre's own radii, uses a strict counting boundary and stops at the first score beyond the
    // threshold. Each block of training rows adds its counts to every query row; the sums are whole numbers, so neither the
    // blocks nor the threads change them.
    private double[] PyodScores(RowDistances rows, double[][]? kept, RowDistances.Query query, Func<int, bool> joins)
    {
        int n = rows.Count;
        const int held = MaxHeldDistances;
        int blockRows = Math.Max(1, Math.Min(n, held / (n + 1)));
        // A query row holds 6 arrays of about 2 n values
        int queriesAtOnce = Math.Max(1, Math.Min(query.Count, held / (12 * n)));
        var all = kept ?? (blockRows == n ? SortedDistances(rows, 0, n) : null);
        var scores = new double[query.Count];
        for (int start = 0; start < query.Count; start += queriesAtOnce)
        {
            int first = start;
            var sums = new Sums[Math.Min(queriesAtOnce, query.Count - first)];
            ForEachRow(rows, query, first, sums.Length, (q, distances) => sums[q - first] = new Sums(distances, joins(q), _alpha));
            for (int block = 0; block < n; block += blockRows)
            {
                int blockStart = block;
                int count = Math.Min(blockRows, n - block);
                var sorted = all ?? SortedDistances(rows, block, count);
                BuildCancellation.ParallelForOrSerial(0, sums.Length, Work(sums.Length, n, count),
                    q => sums[q].Add(sorted, blockStart, count));
            }

            for (int q = 0; q < sums.Length; q++) scores[first + q] = Score(sums[q]);
        }

        return scores;
    }

    private static long Work(int queries, int n, int count) => (long)Math.Min(1e18, 2.0 * queries * n * count);

    private static void ForEachRow(RowDistances rows, RowDistances.Query query, int first, int count, Action<int, double[]> action)
    {
        BuildCancellation.ParallelForOrSerial(first, first + count, Work(count, rows.Count, rows.Columns), i =>
        {
            var distances = new double[rows.Count];
            rows.Fill(query, i, distances);
            action(i, distances);
        });
    }

    // The distances of some training rows to all training rows, themselves included, in ascending order and ended by NaN.
    private static double[][] SortedDistances(RowDistances rows, int first, int count)
    {
        var sorted = new double[count][];
        ForEachRow(rows, rows.Fitted, first, count, (i, distances) =>
        {
            Array.Sort(distances);
            var ended = new double[distances.Length + 1];
            Array.Copy(distances, ended, distances.Length);
            ended[distances.Length] = double.NaN;
            sorted[i - first] = ended;
        });
        return sorted;
    }

    // The radii at which PyOD evaluates one point p, d and d / alpha for the distances d from p, and the sums of the counts of
    // its neighbours at each of them.
    private sealed class Sums
    {
        private readonly int[] _order;

        public Sums(double[] distances, bool joins, double alpha)
        {
            Joins = joins;
            int n = distances.Length;
            _order = new int[n];
            for (int i = 0; i < n; i++) _order[i] = i;
            Own = distances;
            Array.Sort(Own, _order);

            Radii = new double[2 * n];
            Limits = new double[2 * n + 1];
            for (int i = 0; i < n; i++)
            {
                Radii[2 * i] = Own[i];
                Radii[2 * i + 1] = Own[i] / alpha;
            }

            Array.Sort(Radii);
            int zeros = 0;
            while (zeros < Radii.Length && !(Radii[zeros] > 0.0)) zeros++;
            Events = Radii.Length - zeros;
            Array.Copy(Radii, zeros, Radii, 0, Events);
            double limit = 0.0;
            for (int e = 0; e < Events; e++)
            {
                limit = Math.Max(limit, Radii[e] * alpha);
                // Leaving out the points at the limit is the same as counting up to the number just below it
                Limits[e] = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(limit) - 1);
            }

            Limits[Events] = double.PositiveInfinity;
            Totals = new double[Events];
            Squares = new double[Events];
        }

        // Whether p is a new point next to the training rows: it then adds 1 to the counts it falls in
        public bool Joins { get; }

        // The distances from p in ascending order
        public double[] Own { get; }

        public int Events { get; }

        public double[] Radii { get; }

        public double[] Limits { get; }

        // The sums over the neighbourhood per radius. Whole numbers this size are exact in double.
        public double[] Totals { get; }

        public double[] Squares { get; }

        // Adds the counts of the training rows [first, first + count), given their sorted distances, nearest to p first.
        public void Add(double[][] sorted, int first, int count)
        {
            var firstCounts = new double[Events + 1];
            var secondCounts = new double[Events + 1];
            int enters = 0;
            int counted = 0;
            int waiting = -1;
            for (int point = 0; point < _order.Length; point++)
            {
                if (_order[point] < first || _order[point] >= first + count) continue;
                if (waiting < 0)
                {
                    waiting = point;
                    continue;
                }

                if (!AddPair(waiting, point)) return;
                waiting = -1;
            }

            if (waiting >= 0) AddPair(waiting, waiting);

            bool AddPair(int point, int second)
            {
                while (enters < Events && Radii[enters] < Own[point]) enters++;
                if (enters == Events) return false;
                CountBoth(sorted[_order[point] - first], sorted[_order[second] - first], Limits, enters, Events, firstCounts, secondCounts);
                Collect(firstCounts, point);
                if (second > point)
                {
                    while (enters < Events && Radii[enters] < Own[second]) enters++;
                    Collect(secondCounts, second);
                }

                return true;
            }

            void Collect(double[] counts, int point)
            {
                while (counted < Events && Limits[counted] < Own[point]) counted++;
                AddCounts(counts, enters, Joins ? Math.Max(enters, counted) : Events, 0.0, Totals, Squares);
                if (Joins) AddCounts(counts, Math.Max(enters, counted), Events, 1.0, Totals, Squares);
            }
        }
    }

    // MDEF(p, r) / sigma_MDEF(p, r) at the first radius of p where it exceeds the cut-off, or at the last one. With counts c over the N points within r it equals
    // (sum c - N c_p) / sqrt(N sum c^2 - (sum c)^2), and the sums are whole numbers, so nothing is lost to rounding.
    private double Score(Sums sums)
    {
        var own = sums.Own;
        int n = own.Length;
        long joined = sums.Joins ? 1 : 0;
        int within = 0;
        int ownCount = 0;
        double best = double.NegativeInfinity;
        for (int e = 0; e < sums.Events; e++)
        {
            while (within < n && own[within] <= sums.Radii[e]) within++;
            while (ownCount < n && own[ownCount] <= sums.Limits[e]) ownCount++;
            long size = within + joined;

            // A new point is a member of its own neighbourhood
            long center = ownCount + joined;
            long total = (long)sums.Totals[e] + joined * center;
            double spread = LociSweep.Spread(size, total, sums.Squares[e] + joined * center * center);
            double ratio = spread > 0 ? (total - size * center) / Math.Sqrt(spread) : 0.0;
            if (total >= _minNeighbors * size)
            {
                best = ratio;
                if (ratio > _deviations) break;
            }
        }

        // Every point is a copy of this one, or the mean count never reached the minimum
        return double.IsNegativeInfinity(best) ? 0.0 : best;
    }

    // For the limits [start, events): how many of the ascending distances are at most each limit, for two points at once.
    // A merge whose steps add 0 or 1 instead of branching, because which side advances is unpredictable; the two merges
    // overlap in the processor. Distances end in NaN and limits in infinity, so no step leaves the arrays.
    private static void CountBoth(double[] first, double[] second, double[] limits, int start, int events,
        double[] firstCounts, double[] secondCounts)
    {
        int n = first.Length - 1;
        int a = AtMost(first, n, limits[start]);
        int b = AtMost(second, n, limits[start]);
        int i = start;
        int j = start;
        int both = n + events - start - Math.Max(a, b);
        for (int step = 0; step < both; step++)
        {
            firstCounts[i] = a;
            secondCounts[j] = b;
            int advanceFirst = first[a] <= limits[i] ? 1 : 0;
            int advanceSecond = second[b] <= limits[j] ? 1 : 0;
            a += advanceFirst;
            i += 1 - advanceFirst;
            b += advanceSecond;
            j += 1 - advanceSecond;
        }

        while (i < events)
        {
            while (first[a] <= limits[i]) a++;
            firstCounts[i++] = a;
        }

        while (j < events)
        {
            while (second[b] <= limits[j]) b++;
            secondCounts[j++] = b;
        }
    }

    private static int AtMost(double[] ascending, int n, double limit)
    {
        int low = 0;
        int high = n;
        while (low < high)
        {
            int middle = (low + high) / 2;
            if (ascending[middle] <= limit) low = middle + 1;
            else high = middle;
        }

        return low;
    }

    private static void AddCounts(double[] counts, int start, int end, double extra, double[] sums, double[] squares)
    {
        int lanes = System.Numerics.Vector<double>.Count;
        var add = new System.Numerics.Vector<double>(extra);
        int e = start;
        for (; e <= end - lanes; e += lanes)
        {
            var count = new System.Numerics.Vector<double>(counts, e) + add;
            (new System.Numerics.Vector<double>(sums, e) + count).CopyTo(sums, e);
            (new System.Numerics.Vector<double>(squares, e) + count * count).CopyTo(squares, e);
        }

        for (; e < end; e++)
        {
            double count = counts[e] + extra;
            sums[e] += count;
            squares[e] += count * count;
        }
    }
}

/// <summary>
/// The LOCI score over every radius: the largest MDEF(p, r) / sigma_MDEF(p, r) of a point p (Papadimitriou et al. 2003).
/// </summary>
/// <remarks>
/// <para>
/// With the counts c(q) = n(q, alpha r) of the N points q within r of p, the ratio is (sum c - N c(p)) / sqrt(N sum c^2 -
/// (sum c)^2). It changes only where a point enters the neighbourhood of p, at r = d(p, q), or where a count grows, at r =
/// d(a, b) / alpha. The pairs a, b are taken in ascending order once. Every pair adds 1 to two counts, and the sums of every p
/// follow from that without counting again.
/// </para>
/// <para>
/// All sums are whole numbers that a double holds exactly up to <see cref="MaxRows"/>, and the difference of the two
/// products, which can be larger, is worked out exactly in decimal arithmetic. So the order of the additions cannot matter, and
/// the scores do not depend on the number of threads or on the sizes of the blocks. The work is the number of pairs times the number of
/// scored rows.
/// </para>
/// </remarks>
internal static class LociSweep
{
    // Pairs handled at a time (16 MB). The scored rows share them; between two batches each keeps only its sums.
    private const int BatchPairs = 1 << 20;

    // Distances held by one thread, 2 MB: about what the second-level cache of a core holds
    private const int BlockDistances = 1 << 18;
    private const int MaxBlockPoints = 64;

    // Distances held to put the pairs in order (at most 128 MB with their columns), and the fewest per row
    private const int OrderedDistances = 1 << 23;
    private const int MinRun = 128;

    // Pairs whose order is kept between calls: 64 MB, up to 5,793 rows
    internal const int MaxKeptPairs = 1 << 24;

    // The sum of the squared counts is at most the cube of the rows, which must stay below 2^53
    internal const int MaxRows = 200_000;

    // The largest whole number up to which a double holds all of them
    private const double ExactLimit = 9007199254740992.0;

    // Twice the rounding of the two products and their difference, relative to the larger product
    private const double ProductRounding = 4.440892098500626e-16;

    // A ratio is worked out only if its square may exceed the square of the best one, less this share for rounding
    private const double SquareMargin = 1.0 - 1e-12;

    /// <summary>The score of every query row.</summary>
    /// <param name="rows">The training rows.</param>
    /// <param name="query">The rows to score.</param>
    /// <param name="centers">For each query row the training row that it is, or -1 for a new point that joins them.</param>
    /// <param name="alpha">The counting radius as a share of the sampling radius, at most 1.</param>
    /// <param name="minimum">The fewest points in a neighbourhood that is evaluated.</param>
    /// <param name="batchPairs">Pairs handled at a time; the scores do not depend on it.</param>
    internal static double[] Scores(RowDistances rows, RowDistances.Query query, int[] centers, double alpha, int minimum,
        int batchPairs = BatchPairs, PairOrder? pairs = null)
    {
        int n = rows.Count;
        int lanes = Lanes.Count;
        int points = Math.Max(lanes, Math.Min(MaxBlockPoints, BlockDistances / n / lanes * lanes));
        var blocks = new Block[(query.Count + points - 1) / points];
        for (int i = 0; i < blocks.Length; i++)
        {
            int count = Math.Min(points, query.Count - i * points);
            // Only as wide as needed, which matters for a single row
            blocks[i] = new Block(i * points, count, (count + lanes - 1) / lanes * lanes, centers);
        }

        // The pairs in ascending order of their radius, and whether the next one has another
        int capacity = (int)Math.Min(batchPairs, Math.Max(1L, (long)n * (n - 1) / 2));
        var radii = new double[capacity];
        var first = new int[capacity];
        var second = new int[capacity];
        var counts = new double[n];
        for (int i = 0; i < n; i++) counts[i] = 1.0;

        using var streamed = pairs is null ? OrderedPairs(rows).GetEnumerator() : null;
        long taken = 0;
        bool more = streamed is null ? pairs is { Count: > 0 } : streamed.MoveNext();
        double done = double.NegativeInfinity;
        do
        {
            int size = 0;
            double following;
            if (streamed is null)
            {
                size = pairs?.Take(taken, first, second, radii) ?? 0;
                taken += size;
                more = pairs is not null && taken < pairs.Count;
                following = more && pairs is not null ? pairs.Distance(taken) : double.NaN;
                for (int e = 0; e < size; e++) radii[e] /= alpha;
            }
            else
            {
                for (; more && size < capacity; size++)
                {
                    (double distance, first[size], second[size]) = streamed.Current;
                    radii[size] = distance / alpha;
                    more = streamed.MoveNext();
                }

                following = more ? streamed.Current.Distance : double.NaN;
            }

            following /= alpha;
            double through = more ? radii[size - 1] : double.PositiveInfinity;
            var batch = new Batch(radii, first, second, size, following, done, through, counts);
            // One block of one batch takes well under a second, so a cancelled build ends between two of them
            BuildCancellation.ParallelForOrSerial(0, blocks.Length, (long)Math.Max(size, n) * query.Count,
                i => blocks[i].Add(batch, rows, query, alpha, minimum));
            for (int e = 0; e < size; e++)
            {
                counts[first[e]]++;
                counts[second[e]]++;
            }

            done = through;
        }
        while (more);

        var scores = new double[query.Count];
        for (int i = 0; i < blocks.Length; i++) blocks[i].CopyTo(scores);
        return scores;
    }

    /// <summary>N sum c^2 - (sum c)^2, without rounding before the result becomes a double.</summary>
    internal static double Spread(double size, double sum, double squares)
    {
        double product = size * squares;
        // (sum c)^2 is never the larger of the two
        if (product <= ExactLimit) return product - sum * sum;
        // By way of long, because a double becomes a decimal of 15 digits
        decimal total = (long)sum;
        return (double)((decimal)(long)size * (long)squares - total * total);
    }

    /// <summary>
    /// Where the ratio may exceed the best one. Products above 2^53 are rounded, so the spread is lowered by that much first:
    /// a place can be reported needlessly, but none is missed.
    /// </summary>
    internal static System.Numerics.Vector<long> MayBeat(Lanes size, Lanes sum, Lanes squares, Lanes own, Lanes bestSquares)
    {
        var above = sum - size * own;
        var product = size * squares;
        var spread = product - sum * sum - product * new Lanes(ProductRounding);
        return Simd.GreaterThan(above * Simd.Abs(above), bestSquares * spread);
    }

    // All pairs of rows in ascending order of their distance. Only the rows are kept, 4 bytes per pair, and the distances
    // worked out again. The order within equal distances does not matter: they count together.
    internal sealed class PairOrder
    {
        private readonly RowDistances _rows;
        private readonly int[] _pairs;

        public PairOrder(RowDistances rows)
        {
            _rows = rows;
            int n = rows.Count;
            _pairs = new int[checked(n * (n - 1) / 2)];
            var pairs = _pairs;
            var distances = new double[pairs.Length];
            BuildCancellation.ParallelForOrSerial(1, n, (long)pairs.Length * rows.Columns, row =>
            {
                int start = row * (row - 1) / 2;
                for (int column = 0; column < row; column++)
                {
                    distances[start + column] = rows.Between(row, column);
                    pairs[start + column] = row << 16 | column;
                }
            });
            Array.Sort(distances, pairs);
        }

        public int Count => _pairs.Length;

        public double Distance(long pair) => _rows.Between(_pairs[pair] >> 16, _pairs[pair] & 0xFFFF);

        // Writes the pairs from the given one on, as many as fit, and returns their number
        public int Take(long start, int[] first, int[] second, double[] distances)
        {
            const int part = 1 << 12;
            int size = (int)Math.Min(first.Length, Count - start);
            CpuParallelSettings.ParallelForOrSerial(0, (size + part - 1) / part, (long)size * _rows.Columns, p =>
            {
                for (int e = p * part; e < Math.Min(size, (p + 1) * part); e++)
                {
                    first[e] = _pairs[start + e] >> 16;
                    second[e] = _pairs[start + e] & 0xFFFF;
                    distances[e] = _rows.Between(first[e], second[e]);
                }
            });
            return size;
        }
    }

    // Merges the lower triangle of the distance matrix row by row, holding a run of the nearest columns per row rather than
    // the whole matrix. A row whose run is used up is sorted again and goes on by rank: the sort is the same every time, so
    // the end of a run can never drop or repeat a pair, also not among equal distances.
    private static IEnumerable<(double Distance, int A, int B)> OrderedPairs(RowDistances rows)
    {
        int longest = Math.Max(MinRun, OrderedDistances / rows.Count);
        var pending = new PriorityQueue<int, double>();
        var distances = new double[rows.Count][];
        var columns = new int[rows.Count][];
        var next = new int[rows.Count];
        BuildCancellation.ParallelForOrSerial(1, rows.Count, (long)rows.Count * rows.Count * rows.Columns, row =>
        {
            distances[row] = new double[Math.Min(longest, row)];
            columns[row] = new int[Math.Min(longest, row)];
            Refill(row);
        });
        for (int row = 1; row < rows.Count; row++) pending.Enqueue(row, distances[row][0]);

        while (pending.TryDequeue(out int row, out double distance))
        {
            int length = columns[row].Length;
            yield return (distance, row, columns[row][next[row] % length]);
            if (++next[row] == row) continue;
            if (next[row] % length == 0)
            {
                BuildCancellation.ThrowIfRequested();
                Refill(row);
            }

            pending.Enqueue(row, distances[row][next[row] % length]);
        }

        void Refill(int row)
        {
            var all = new double[row];
            var order = new int[row];
            for (int column = 0; column < row; column++)
            {
                all[column] = rows.Between(row, column);
                order[column] = column;
            }

            Array.Sort(all, order);
            int count = Math.Min(row - next[row], columns[row].Length);
            Array.Copy(all, next[row], distances[row], 0, count);
            Array.Copy(order, next[row], columns[row], 0, count);
        }
    }

    // The next pairs, and the state they start from. Following is the radius of the pair after them, or NaN. The points that
    // enter a neighbourhood at a radius in (After, Through] belong to this batch.
    private sealed class Batch
    {
        public Batch(double[] radii, int[] first, int[] second, int size, double following, double after, double through, double[] counts)
        {
            Radii = radii;
            First = first;
            Second = second;
            Size = size;
            Following = following;
            After = after;
            Through = through;
            Counts = counts;
        }

        public double[] Radii { get; }

        public int[] First { get; }

        public int[] Second { get; }

        public int Size { get; }

        public double Following { get; }

        public double After { get; }

        public double Through { get; }

        public double[] Counts { get; }
    }

    // Some of the points p, side by side so that one instruction updates several. Places without a point have infinite
    // distances and never change.
    private sealed class Block
    {
        private static readonly Lanes One = Lanes.One;
        private static readonly Lanes Two = new Lanes(2.0);

        private readonly int _start;
        private readonly int _points;
        private readonly int _width;
        private readonly int[] _centers;
        private readonly bool _anyJoins;

        // Per point: N, sum c, sum c^2, c(p), the best ratio and its square less the margin
        private readonly double[] _sizes;
        private readonly double[] _sums;
        private readonly double[] _squares;
        private readonly double[] _own;
        private readonly double[] _best;
        private readonly double[] _bestSquares;

        public Block(int start, int points, int width, int[] centers)
        {
            _start = start;
            _points = points;
            _width = width;
            _centers = new int[points];
            _sizes = new double[width];
            _sums = new double[width];
            _squares = new double[width];
            _own = new double[width];
            _best = new double[width];
            _bestSquares = new double[width];
            for (int p = 0; p < points; p++)
            {
                _centers[p] = centers[start + p];
                _own[p] = 1.0;
                if (_centers[p] >= 0) continue;
                // A new point is a member of its own neighbourhood from the start
                _anyJoins = true;
                _sizes[p] = _sums[p] = _squares[p] = 1.0;
            }
        }

        public void CopyTo(double[] scores) => Array.Copy(_best, 0, scores, _start, _points);

        public void Add(Batch batch, RowDistances rows, RowDistances.Query query, double alpha, int minimum)
        {
            int n = rows.Count;
            var counts = (double[])batch.Counts.Clone();
            // distances[q * width + p] is d(p, q); counting is the radius from which a new point p adds 1 to the count of q
            var distances = new double[n * _width];
            var counting = _anyJoins ? new double[n * _width] : distances;
            var entries = new Entries(batch.After, batch.Through);
            var line = new double[n];
            // The points that are a given training row, as a chain
            var slot = new int[n];
            var nextSlot = new int[_points];
            for (int q = 0; q < n; q++) slot[q] = -1;
            for (int p = 0; p < _width; p++)
            {
                bool exists = p < _points;
                bool joins = exists && _centers[p] < 0;
                if (exists) rows.Fill(query, _start + p, line);
                if (exists && !joins)
                {
                    nextSlot[p] = slot[_centers[p]];
                    slot[_centers[p]] = p;
                }

                for (int q = 0; q < n; q++)
                {
                    int at = q * _width + p;
                    distances[at] = exists ? line[q] : double.PositiveInfinity;
                    if (_anyJoins) counting[at] = joins ? line[q] / alpha : double.PositiveInfinity;
                    if (!exists) continue;
                    entries.Offer(line[q], q, p, false);
                    if (joins) entries.Offer(line[q] / alpha, q, p, true);
                }
            }

            entries.Sort();
            // Whether something changed at this radius that is still to be evaluated, also by the batch before
            bool pending = batch.Size > 0 && batch.Radii[0].Equals(batch.After);
            for (int e = 0; e < batch.Size; e++)
            {
                double radius = batch.Radii[e];
                pending |= Enter(entries, radius, counts, minimum);
                int a = batch.First[e];
                int b = batch.Second[e];
                double twiceA = 2.0 * counts[a]++ + 1.0;
                double twiceB = 2.0 * counts[b]++ + 1.0;
                for (int p = slot[a]; p >= 0; p = nextSlot[p]) _own[p]++;
                for (int p = slot[b]; p >= 0; p = nextSlot[p]) _own[p]++;
                // Pairs at the same radius count together
                bool last = !radius.Equals(e + 1 < batch.Size ? batch.Radii[e + 1] : batch.Following);
                if (last && !pending && !_anyJoins)
                {
                    CountAndEvaluate(distances, a * _width, b * _width, radius, twiceA, twiceB, minimum);
                    continue;
                }

                Count(distances, counting, a * _width, radius, twiceA);
                Count(distances, counting, b * _width, radius, twiceB);
                if (last) Evaluate(minimum);
                pending = !last;
            }

            Enter(entries, double.NaN, counts, minimum);
        }

        // A count grows from c to c + 1, which adds 1 to the sum and 2 c + 1 to the squares of every p that has the row within r.
        // For a new point p, c is 1 higher where p itself is counted.
        private void Count(double[] distances, double[] counting, int offset, double radius, double added)
        {
            var limit = new Lanes(radius);
            var square = new Lanes(added);
            for (int i = 0; i < _width; i += Lanes.Count)
            {
                var within = Simd.AsVectorDouble(Simd.LessThanOrEqual(new Lanes(distances, offset + i), limit));
                (new Lanes(_sums, i) + Simd.BitwiseAnd(within, One)).CopyTo(_sums, i);
                var squares = new Lanes(_squares, i) + Simd.BitwiseAnd(within, square);
                if (_anyJoins)
                {
                    var counted = Simd.AsVectorDouble(Simd.LessThanOrEqual(new Lanes(counting, offset + i), limit));
                    squares += Simd.BitwiseAnd(counted, Two);
                }

                squares.CopyTo(_squares, i);
            }
        }

        // Count for both rows of a pair and Evaluate in one pass. A point that has neither row within r keeps its ratio, which
        // was evaluated when it last changed.
        private void CountAndEvaluate(double[] distances, int first, int second, double radius, double addedFirst, double addedSecond,
            int minimum)
        {
            double[] sums = _sums, squares = _squares, sizes = _sizes, own = _own, bestSquares = _bestSquares;
            var limit = new Lanes(radius);
            var squareFirst = new Lanes(addedFirst);
            var squareSecond = new Lanes(addedSecond);
            var least = new Lanes(minimum);
            var rounding = new Lanes(ProductRounding);
            var none = System.Numerics.Vector<long>.Zero;
            for (int i = 0; i < sums.Length; i += Lanes.Count)
            {
                var withFirst = Simd.LessThanOrEqual(new Lanes(distances, first + i), limit);
                var withSecond = Simd.LessThanOrEqual(new Lanes(distances, second + i), limit);
                if (Simd.EqualsAll(Simd.BitwiseOr(withFirst, withSecond), none)) continue;
                var maskFirst = Simd.AsVectorDouble(withFirst);
                var maskSecond = Simd.AsVectorDouble(withSecond);
                var sum = new Lanes(sums, i) + Simd.BitwiseAnd(maskFirst, One) + Simd.BitwiseAnd(maskSecond, One);
                var square = new Lanes(squares, i) + Simd.BitwiseAnd(maskFirst, squareFirst) + Simd.BitwiseAnd(maskSecond, squareSecond);
                sum.CopyTo(sums, i);
                square.CopyTo(squares, i);

                // The test of MayBeat, written out because this is the innermost loop
                var size = new Lanes(sizes, i);
                var above = sum - size * new Lanes(own, i);
                var product = size * square;
                var spread = product - sum * sum - product * rounding;
                var better = Simd.BitwiseAnd(Simd.GreaterThan(above * Simd.Abs(above), new Lanes(bestSquares, i) * spread),
                    Simd.GreaterThanOrEqual(size, least));
                if (Simd.EqualsAll(better, none)) continue;
                for (int p = i; p < i + Lanes.Count; p++) EvaluateOne(p, minimum);
            }
        }

        private void Evaluate(int minimum)
        {
            var least = new Lanes(minimum);
            for (int i = 0; i < _width; i += Lanes.Count)
            {
                var size = new Lanes(_sizes, i);
                var better = Simd.BitwiseAnd(
                    MayBeat(size, new Lanes(_sums, i), new Lanes(_squares, i), new Lanes(_own, i), new Lanes(_bestSquares, i)),
                    Simd.GreaterThanOrEqual(size, least));
                if (Simd.EqualsAll(better, System.Numerics.Vector<long>.Zero)) continue;
                for (int p = i; p < i + Lanes.Count; p++) EvaluateOne(p, minimum);
            }
        }

        private void EvaluateOne(int p, int minimum)
        {
            if (_sizes[p] < minimum) return;
            double spread = Spread(_sizes[p], _sums[p], _squares[p]);
            if (!(spread > 0.0)) return;
            double ratio = (_sums[p] - _sizes[p] * _own[p]) / Math.Sqrt(spread);
            // The best starts at 0, the ratio at the largest radius, where all counts are equal
            if (!(ratio > _best[p])) return;
            _best[p] = ratio;
            _bestSquares[p] = ratio * ratio * SquareMargin;
        }

        // Lets the points up to the given radius of the next pair enter, or all that are left for NaN.
        // True if some entered at exactly that radius: they are evaluated after its pairs.
        private bool Enter(Entries entries, double radius, double[] counts, int minimum)
        {
            bool atRadius = false;
            while (entries.TryTake(radius, out int start, out int end, out double at))
            {
                for (int i = start; i < end; i++)
                {
                    var (q, p, counted) = entries[i];
                    if (counted) continue;
                    _sizes[p]++;
                    _sums[p] += counts[q];
                    _squares[p] += counts[q] * counts[q];
                }

                for (int i = start; i < end; i++)
                {
                    var (q, p, counted) = entries[i];
                    if (!counted) continue;
                    // The new point p and the row q now count each other
                    _sums[p] += 2.0;
                    _squares[p] += 2.0 * counts[q] + 1.0 + 2.0 * _own[p] + 1.0;
                    _own[p]++;
                }

                // Pairs at the same radius still have to be counted
                if (at.Equals(radius))
                {
                    atRadius = true;
                    continue;
                }

                for (int i = start; i < end; i++) EvaluateOne(entries[i].P, minimum);
            }

            return atRadius;
        }
    }

    // The points that enter a neighbourhood during one batch, in ascending order of the radius.
    private sealed class Entries
    {
        private readonly double _after;
        private readonly double _through;
        private readonly List<double> _radii = new List<double>();
        private readonly List<(int Q, int P, bool Counted)> _items = new List<(int, int, bool)>();
        private double[] _sorted = Array.Empty<double>();
        private (int Q, int P, bool Counted)[] _ordered = Array.Empty<(int, int, bool)>();
        private int _taken;

        public Entries(double after, double through)
        {
            _after = after;
            _through = through;
        }

        public (int Q, int P, bool Counted) this[int index] => _ordered[index];

        public void Offer(double radius, int q, int p, bool counted)
        {
            if (!(radius > _after && radius <= _through)) return;
            _radii.Add(radius);
            _items.Add((q, p, counted));
        }

        public void Sort()
        {
            _sorted = _radii.ToArray();
            _ordered = _items.ToArray();
            Array.Sort(_sorted, _ordered);
        }

        // The next entries that share one radius, if that is at most the limit (NaN: any)
        public bool TryTake(double limit, out int start, out int end, out double radius)
        {
            start = end = _taken;
            radius = start < _sorted.Length ? _sorted[start] : double.NaN;
            if (start == _sorted.Length || radius > limit) return false;
            while (end < _sorted.Length && _sorted[end].Equals(radius)) end++;
            _taken = end;
            return true;
        }
    }
}
