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
/// 1. For every radius r at which a point's neighbourhood changes, count the neighbours within alpha * r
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

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "Older versions examined a fixed set of radii instead of every critical one.";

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
        var sorted = SortedDistances(rows);
        var scores = new double[X.Rows];
        ForEachRow(rows, rows.Fitted, (i, distances) => scores[i] = Score(distances, sorted, false));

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
        var sorted = SortedDistances(rows);
        var scores = new double[X.Rows];
        ForEachRow(rows, query, (q, distances) => scores[q] = Score(distances, sorted, rows.FirstEqual(query, q) < 0));
        return RowDistances.ToVector<T>(scores);
    }

    private static void ForEachRow(RowDistances rows, RowDistances.Query query, Action<int, double[]> action)
    {
        // Scoring one row visits n points at each of 2 n radii
        long work = (long)Math.Min(1e18, 2.0 * query.Count * rows.Count * rows.Count);
        CpuParallelSettings.ParallelForOrSerial(0, query.Count, work, i =>
        {
            var distances = new double[rows.Count];
            rows.Fill(query, i, distances);
            action(i, distances);
        });
    }

    // Every training row's distances to all training rows, itself included, in ascending order and ended by NaN.
    private static double[][] SortedDistances(RowDistances rows)
    {
        var sorted = new double[rows.Count][];
        ForEachRow(rows, rows.Fitted, (i, distances) =>
        {
            Array.Sort(distances);
            var ended = new double[distances.Length + 1];
            Array.Copy(distances, ended, distances.Length);
            ended[distances.Length] = double.NaN;
            sorted[i] = ended;
        });
        return sorted;
    }

    // The largest MDEF(p, r) / sigma_MDEF(p, r) over the radii where the neighbourhood of p or its count changes: the
    // distances d from p and d / alpha (Papadimitriou et al. 2003, section 4). With counts c over the N points within r
    // it equals (sum c - N c_p) / sqrt(N sum c^2 - (sum c)^2), and the sums are whole numbers, so nothing is lost to
    // rounding. When joins is set, p is a new point next to the training rows: it adds 1 to the counts it falls in.
    private double Score(double[] distances, double[][] sorted, bool joins)
    {
        int n = distances.Length;
        var order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        var own = (double[])distances.Clone();
        Array.Sort(own, order);

        // The counting radius alpha * r is kept beside r, so that d / alpha counts exactly the points within d
        var radii = new double[2 * n];
        var limits = new double[2 * n + 1];
        for (int i = 0; i < n; i++)
        {
            radii[2 * i] = own[i];
            limits[2 * i] = _alpha * own[i];
            radii[2 * i + 1] = own[i] / _alpha;
            limits[2 * i + 1] = own[i];
        }

        Array.Sort(radii, limits, 0, 2 * n);
        int zeros = 0;
        while (zeros < radii.Length && !(radii[zeros] > 0.0)) zeros++;
        int events = radii.Length - zeros;
        Array.Copy(radii, zeros, radii, 0, events);
        Array.Copy(limits, zeros, limits, 0, events);
        double limit = 0.0;
        for (int e = 0; e < events; e++)
        {
            limit = Math.Max(limit, _allRadii ? limits[e] : radii[e] * _alpha);
            // Leaving out the points at the limit is the same as counting up to the number just below it
            limits[e] = _allRadii ? limit : BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(limit) - 1);
        }

        limits[events] = double.PositiveInfinity;

        // The sums over the neighbourhood per radius, collected point by point. Whole numbers this size are exact in double.
        var sums = new double[events];
        var squares = new double[events];
        var firstCounts = new double[events + 1];
        var secondCounts = new double[events + 1];
        int enters = 0;
        int counted = 0;
        for (int point = 0; point < n; point += 2)
        {
            while (enters < events && radii[enters] < own[point]) enters++;
            if (enters == events) break;
            int second = point + 1 < n ? point + 1 : point;
            CountBoth(sorted[order[point]], sorted[order[second]], limits, enters, events, firstCounts, secondCounts);
            Collect(firstCounts, point);
            if (second > point)
            {
                while (enters < events && radii[enters] < own[second]) enters++;
                Collect(secondCounts, second);
            }
        }

        void Collect(double[] counts, int point)
        {
            while (counted < events && limits[counted] < own[point]) counted++;
            AddCounts(counts, enters, joins ? Math.Max(enters, counted) : events, 0.0, sums, squares);
            if (joins) AddCounts(counts, Math.Max(enters, counted), events, 1.0, sums, squares);
        }

        long joined = joins ? 1 : 0;
        long minimum = Math.Min(_minNeighbors, n);
        int within = 0;
        int ownCount = 0;
        double best = double.NegativeInfinity;
        for (int e = 0; e < events; e++)
        {
            while (within < n && own[within] <= radii[e]) within++;
            while (ownCount < n && own[ownCount] <= limits[e]) ownCount++;
            long size = within + joined;
            if (_allRadii && size < minimum) continue;

            // A new point is a member of its own neighbourhood
            long center = ownCount + joined;
            long total = (long)sums[e] + joined * center;
            long spread = size * ((long)squares[e] + joined * center * center) - total * total;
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
