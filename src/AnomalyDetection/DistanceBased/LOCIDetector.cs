using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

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
/// 1. For every radius r at which a point's own neighbourhood or count changes (the paper's critical distances d and
///    d / alpha, its section 4), count the neighbours within alpha * r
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
    // Version 1: every critical radius is examined instead of 60 evenly spaced ones.
    private protected override int ScoringVersion => 1;

    private readonly double _alpha;
    private readonly int _minNeighbors;
    private readonly double _deviations;
    private readonly bool _allRadii;
    [Buffer]
    private Matrix<T>? _trainingData;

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

        var rows = RowDistances.Create(X);
        var scores = Scores(rows, rows.Fitted, _ => false);

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _trainingData = X.Clone();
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
        return RowDistances.ToVector<T>(Scores(rows, query, q => rows.FirstEqual(query, q) < 0));
    }

    // Doubles held at once for the sorted distances, and again for the sums per radius (128 MB each). Below 4,096 training
    // rows all their distances fit; with more they are worked through in blocks, so memory grows with the rows, not their square.
    internal static int MaxHeldDistances { get; set; } = 1 << 24;

    // The score of every query row. Each block of training rows adds its counts to every query row; the sums are whole
    // numbers, so the order of the blocks does not change them.
    private double[] Scores(RowDistances rows, RowDistances.Query query, Func<int, bool> joins)
    {
        int n = rows.Count;
        int held = MaxHeldDistances;
        int blockRows = Math.Max(1, Math.Min(n, held / (n + 1)));
        // A query row holds 6 arrays of about 2 n values
        int queriesAtOnce = Math.Max(1, Math.Min(query.Count, held / (12 * n)));
        var all = blockRows == n ? SortedDistances(rows, 0, n) : null;
        var scores = new double[query.Count];
        for (int start = 0; start < query.Count; start += queriesAtOnce)
        {
            int first = start;
            var sums = new Sums[Math.Min(queriesAtOnce, query.Count - first)];
            ForEachRow(rows, query, first, sums.Length, (q, distances) => sums[q - first] = new Sums(distances, joins(q), _alpha, _allRadii));
            for (int block = 0; block < n; block += blockRows)
            {
                int blockStart = block;
                int count = Math.Min(blockRows, n - block);
                var sorted = all ?? SortedDistances(rows, block, count);
                CpuParallelSettings.ParallelForOrSerial(0, sums.Length, Work(sums.Length, n, count),
                    q => sums[q].Add(sorted, blockStart, count));
            }

            for (int q = 0; q < sums.Length; q++) scores[first + q] = Score(sums[q]);
        }

        return scores;
    }

    private static long Work(int queries, int n, int count) => (long)Math.Min(1e18, 2.0 * queries * n * count);

    private static void ForEachRow(RowDistances rows, RowDistances.Query query, int first, int count, Action<int, double[]> action)
    {
        CpuParallelSettings.ParallelForOrSerial(first, first + count, Work(count, rows.Count, rows.Columns), i =>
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

    // The radii at which one point p is evaluated, and the sums of the counts of its neighbours at each of them.
    //
    // The radii are the distances d from p and d / alpha, the critical and alpha-critical distances of p. These are the ones
    // the exact algorithm visits (Papadimitriou et al. 2003, section 4, definition 4 and figure 4: "construct a sorted list D_i
    // of the critical and alpha-critical distances of p_i"). The count of a neighbour can also change between two of them, so
    // the largest ratio over every real r can be higher; the paper does not look for it, and it would cost n times as much.
    private sealed class Sums
    {
        private readonly int[] _order;

        public Sums(double[] distances, bool joins, double alpha, bool allRadii)
        {
            Joins = joins;
            int n = distances.Length;
            _order = new int[n];
            for (int i = 0; i < n; i++) _order[i] = i;
            Own = distances;
            Array.Sort(Own, _order);

            // The counting radius alpha * r is kept beside r, so that d / alpha counts exactly the points within d
            Radii = new double[2 * n];
            Limits = new double[2 * n + 1];
            for (int i = 0; i < n; i++)
            {
                Radii[2 * i] = Own[i];
                Limits[2 * i] = alpha * Own[i];
                Radii[2 * i + 1] = Own[i] / alpha;
                Limits[2 * i + 1] = Own[i];
            }

            Array.Sort(Radii, Limits, 0, 2 * n);
            int zeros = 0;
            while (zeros < Radii.Length && !(Radii[zeros] > 0.0)) zeros++;
            Events = Radii.Length - zeros;
            Array.Copy(Radii, zeros, Radii, 0, Events);
            Array.Copy(Limits, zeros, Limits, 0, Events);
            double limit = 0.0;
            for (int e = 0; e < Events; e++)
            {
                limit = Math.Max(limit, allRadii ? Limits[e] : Radii[e] * alpha);
                // Leaving out the points at the limit is the same as counting up to the number just below it
                Limits[e] = allRadii ? limit : BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(limit) - 1);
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

    // The largest MDEF(p, r) / sigma_MDEF(p, r) over the radii of p. With counts c over the N points within r it equals
    // (sum c - N c_p) / sqrt(N sum c^2 - (sum c)^2), and the sums are whole numbers, so nothing is lost to rounding.
    private double Score(Sums sums)
    {
        var own = sums.Own;
        int n = own.Length;
        long joined = sums.Joins ? 1 : 0;
        long minimum = Math.Min(_minNeighbors, n);
        int within = 0;
        int ownCount = 0;
        double best = double.NegativeInfinity;
        for (int e = 0; e < sums.Events; e++)
        {
            while (within < n && own[within] <= sums.Radii[e]) within++;
            while (ownCount < n && own[ownCount] <= sums.Limits[e]) ownCount++;
            long size = within + joined;
            if (_allRadii && size < minimum) continue;

            // A new point is a member of its own neighbourhood
            long center = ownCount + joined;
            long total = (long)sums.Totals[e] + joined * center;
            long spread = size * ((long)sums.Squares[e] + joined * center * center) - total * total;
            double ratio = spread > 0 ? (total - size * center) / Math.Sqrt(spread) : 0.0;
            if (_allRadii)
            {
                best = Math.Max(best, ratio);
            }
            else if (total >= _minNeighbors * size)
            {
                best = ratio;
                if (ratio > _deviations) break;
            }
        }

        // No radius was evaluated: every point is a copy of this one, or PyOD's mean count was never reached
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
