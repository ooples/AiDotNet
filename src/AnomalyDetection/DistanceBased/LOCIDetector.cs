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
        var scores = Score(rows, rows.Fitted, fitting: true);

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
        return RowDistances.ToVector<T>(Score(rows, query, fitting: false));
    }

    // Bound storage independently of the number of queries. Each centre retains only its own distances,
    // their order and one count per row. A batch shares the ordered stream of training-pair distances.
    private const int QueryBatchSize = 32;
    private const int NeighborsPerRun = 128;

    private double[] Score(RowDistances rows, RowDistances.Query query, bool fitting)
    {
        var scores = new double[query.Count];
        for (int start = 0; start < query.Count; start += QueryBatchSize)
        {
            var batch = new RadiusSweep[Math.Min(QueryBatchSize, query.Count - start)];
            for (int i = 0; i < batch.Length; i++)
            {
                int q = start + i;
                var distances = new double[rows.Count];
                rows.Fill(query, q, distances);
                int center = fitting ? q : rows.FirstEqual(query, q);
                if (_allRadii)
                    batch[i] = new RadiusSweep(distances, center, _alpha, Math.Min(_minNeighbors, rows.Count));
                else
                    scores[q] = PyodScore(distances, rows, center < 0);
            }
            if (!_allRadii) continue;

            // Both endpoints gain a neighbour when the counting radius reaches their distance.
            foreach (var (distance, a, b) in OrderedPairs(rows))
            {
                double radius = distance / _alpha;
                foreach (var sweep in batch) sweep.CountPair(radius, a, b);
            }
            for (int i = 0; i < batch.Length; i++) scores[start + i] = batch[i].Finish();
        }
        return scores;
    }

    // Merge the lower triangle row by row. Retain at most NeighborsPerRun entries per row rather
    // than the full distance matrix. On a refill, sort into the same scratch row and resume by rank.
    // The column breaks ties, so a run boundary can never drop or repeat a pair.
    private static IEnumerable<(double Distance, int A, int B)> OrderedPairs(RowDistances rows)
    {
        var pending = new PriorityQueue<int, double>();
        var buffer = new (double Distance, int Column)[rows.Count][];
        var scratch = new (double Distance, int Column)[rows.Count];
        var next = new int[rows.Count];
        for (int row = 1; row < rows.Count; row++)
        {
            buffer[row] = new (double, int)[Math.Min(NeighborsPerRun, row)];
            Refill(row);
            pending.Enqueue(row, buffer[row][0].Distance);
        }

        while (pending.TryDequeue(out int row, out double distance))
        {
            var run = buffer[row];
            yield return (distance, row, run[next[row] % run.Length].Column);
            if (++next[row] == row) continue;
            if (next[row] % run.Length == 0) Refill(row);
            pending.Enqueue(row, run[next[row] % run.Length].Distance);
        }

        void Refill(int row)
        {
            for (int col = 0; col < row; col++) scratch[col] = (rows.Between(row, col), col);
            Array.Sort(scratch, 0, row);
            Array.Copy(scratch, next[row], buffer[row], 0, Math.Min(row - next[row], buffer[row].Length));
        }
    }

    // At radius r, the sample contains points up to r away from the centre. Each member's count
    // includes the points up to alpha*r away from that member. Maintain their first two raw moments
    // as points enter the sample and as counts change, evaluating only after every tie at r is applied.
    private sealed class RadiusSweep
    {
        private readonly double[] _distances;
        private readonly int[] _order;
        private readonly int[] _counts;
        private readonly int _center;
        private readonly double _alpha;
        private readonly int _minimum;
        private int _entered;
        private int _joined;
        private double _radius;
        private double _sum;
        private double _squares;
        private double _best;

        internal RadiusSweep(double[] distances, int center, double alpha, int minimum)
        {
            _distances = distances;
            _alpha = alpha;
            _minimum = minimum;
            _order = Enumerable.Range(0, distances.Length).OrderBy(i => distances[i]).ToArray();
            // A novel query contributes one more point to every count it falls in, including its own.
            bool joins = center < 0;
            _center = joins ? distances.Length : center;
            _counts = Enumerable.Repeat(1, distances.Length + (joins ? 1 : 0)).ToArray();
            _joined = joins ? 0 : distances.Length;
            if (joins) _sum = _squares = 1;
        }

        internal void CountPair(double radius, int a, int b)
        {
            Advance(radius);
            Begin(radius);
            Increment(a);
            Increment(b);
        }

        internal double Finish()
        {
            Advance(double.PositiveInfinity);
            Evaluate();
            return _best;
        }

        private void Advance(double through)
        {
            int n = _order.Length;
            while (_entered < n || _joined < n)
            {
                double sampling = _entered < n ? _distances[_order[_entered]] : double.PositiveInfinity;
                double counting = _joined < n ? _distances[_order[_joined]] / _alpha : double.PositiveInfinity;
                double next = Math.Min(sampling, counting);
                if (next > through) break;
                Begin(next);
                if (_entered < n && sampling <= counting)
                {
                    double count = _counts[_order[_entered++]];
                    _sum += count;
                    _squares += count * count;
                }
                else
                {
                    Increment(_order[_joined++]);
                    Increment(_center);
                }
            }
        }

        private void Begin(double radius)
        {
            if (radius == _radius) return;
            Evaluate();
            _radius = radius;
        }

        private void Increment(int row)
        {
            int previous = _counts[row]++;
            if (row != _center && _distances[row] > _radius) return;
            _sum++;
            _squares += 2.0 * previous + 1.0;
        }

        private void Evaluate()
        {
            int size = _entered + (_center == _order.Length ? 1 : 0);
            if (_radius <= 0 || size < _minimum) return;
            double spread = size * _squares - _sum * _sum;
            // At the largest radius all counts are equal, so the maximum always includes zero.
            if (spread > 0)
                _best = Math.Max(_best, (_sum - size * (double)_counts[_center]) / Math.Sqrt(spread));
        }
    }

    // PyOD examines only the centre's own radii, uses a strict counting boundary and stops at the
    // first score beyond the threshold. Stream two sorted rows at a time into the per-radius sums.
    private double PyodScore(double[] distances, RowDistances rows, bool joins)
    {
        int n = distances.Length;
        var order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        var own = (double[])distances.Clone();
        Array.Sort(own, order);

        var radii = new double[2 * n];
        var limits = new double[2 * n + 1];
        for (int i = 0; i < n; i++)
        {
            radii[2 * i] = own[i];
            radii[2 * i + 1] = own[i] / _alpha;
        }

        Array.Sort(radii);
        int zeros = 0;
        while (zeros < radii.Length && !(radii[zeros] > 0.0)) zeros++;
        int events = radii.Length - zeros;
        Array.Copy(radii, zeros, radii, 0, events);
        double limit = 0.0;
        for (int e = 0; e < events; e++)
        {
            limit = Math.Max(limit, radii[e] * _alpha);
            // Leaving out the points at the limit is the same as counting up to the number just below it
            limits[e] = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(limit) - 1);
        }

        limits[events] = double.PositiveInfinity;

        // The sums over the neighbourhood per radius, collected point by point. Whole numbers this size are exact in double.
        var sums = new double[events];
        var squares = new double[events];
        var firstCounts = new double[events + 1];
        var secondCounts = new double[events + 1];
        var firstRow = new double[n + 1];
        var secondRow = new double[n + 1];
        firstRow[n] = secondRow[n] = double.NaN;
        var fitted = rows.Fitted;
        int enters = 0;
        int counted = 0;
        for (int point = 0; point < n; point += 2)
        {
            while (enters < events && radii[enters] < own[point]) enters++;
            if (enters == events) break;
            int second = point + 1 < n ? point + 1 : point;
            rows.Fill(fitted, order[point], firstRow);
            rows.Fill(fitted, order[second], secondRow);
            Array.Sort(firstRow, 0, n);
            Array.Sort(secondRow, 0, n);
            CountBoth(firstRow, secondRow, limits, enters, events, firstCounts, secondCounts);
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
        int within = 0;
        int ownCount = 0;
        double best = double.NegativeInfinity;
        for (int e = 0; e < events; e++)
        {
            while (within < n && own[within] <= radii[e]) within++;
            while (ownCount < n && own[ownCount] <= limits[e]) ownCount++;
            long size = within + joined;

            // A new point is a member of its own neighbourhood
            long center = ownCount + joined;
            long total = (long)sums[e] + joined * center;
            long spread = size * ((long)squares[e] + joined * center * center) - total * total;
            double ratio = spread > 0 ? (total - size * center) / Math.Sqrt(spread) : 0.0;
            if (total >= _minNeighbors * size)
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
