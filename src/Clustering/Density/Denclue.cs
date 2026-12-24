using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Density;

/// <summary>
/// DENCLUE (DENsity-based CLUstEring) implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DENCLUE uses kernel density estimation to model the overall point density,
/// then clusters points based on the local maxima (attractors) of the density
/// function. Points are assigned to the attractor they converge to via
/// gradient ascent (hill climbing).
/// </para>
/// <para>
/// Algorithm:
/// 1. For each point, perform hill climbing on the density function
/// 2. Points converging to the same attractor form a cluster
/// 3. Merge attractors that are very close together
/// 4. Mark points with low-density attractors as noise
/// 5. With <see cref="DenclueOptions{T}.ConnectAttractors"/>, join clusters whose attractors are linked by a path along which
///    the density stays at <see cref="DenclueOptions{T}.MinDensity"/> or above. They can have any shape.
/// </para>
/// <para><b>For Beginners:</b> DENCLUE is like finding mountain peaks.
///
/// The density function creates a "landscape":
/// - High-density areas are "mountains"
/// - Low-density areas are "valleys"
///
/// Each point "climbs uphill" to find its nearest peak.
/// Points reaching the same peak belong to the same cluster.
///
/// Advantages over DBSCAN:
/// - Can find clusters of varying densities
/// - Produces cluster centers (attractors)
/// - Handles noise naturally
///
/// Best for: Smooth, well-defined clusters where density varies.
/// </para>
/// <para>
/// The bandwidth and the density are in the units of the data, so scale the columns first (<c>ConfigurePreprocessing</c>) if
/// they have different units.
/// </para>
/// <para><b>Privacy:</b> a saved file contains all training rows, because the rule for new rows compares
/// with them. Do not share the file if the data is private.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new Denclue&lt;double&gt;(new DenclueOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Kernel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("DENCLUE: A New Approach for Discovering Density-Based Clusters in Large Spatial Databases", "https://link.springer.com/chapter/10.1007/978-1-4615-5669-5_7", Year = 1998, Authors = "Alexander Hinneburg, Daniel A. Keim")]
public partial class Denclue<T> : ClusteringBase<T>
{
    private readonly DenclueOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    private protected override bool UsesDistanceMetric => false;
    private T[][]? _attractors;
    private T[]? _attractorDensities;

    /// <summary>The cluster of each attractor.</summary>
    private int[] _attractorClusters = Array.Empty<int>();

    /// <summary>
    /// The training rows: the kernel density estimate that Predict climbs.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _densityRows;

    private double _bandwidth;
    private double _minDensity;
    private double _mergeDistance;

    // Only in files of releases up to 0.236, which scaled the rows before the fit.
    private Vector<T>? _featureMeans;
    private Vector<T>? _featureStds;

    /// <summary>
    /// Initializes a new DENCLUE instance.
    /// </summary>
    /// <param name="options">The DENCLUE options.</param>
    public Denclue(DenclueOptions<T>? options = null)
        : base(options ?? new DenclueOptions<T>())
    {
        NumericGuard.RejectIntegerTypes<T>("DENCLUE");
        _options = (DenclueOptions<T>)Options;
    }

    /// <summary>
    /// Gets the density attractors. Each is the center of a cluster, unless
    /// <see cref="DenclueOptions{T}.ConnectAttractors"/> joined some: then the densest one of a cluster is its center.
    /// </summary>
    public T[][]? Attractors => _attractors;

    /// <summary>
    /// Gets the bandwidth of the last fit: <see cref="DenclueOptions{T}.Bandwidth"/>, or the one chosen from the data.
    /// </summary>
    public double FittedBandwidth => _bandwidth;

    /// <summary>
    /// Gets the density values at each attractor.
    /// </summary>
    public T[]? AttractorDensities => _attractorDensities;

    /// <inheritdoc />

    /// <inheritdoc />
    private protected override void RegisterOlderFiles(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        ClearInOlderFiles(state, "Denclue._densityRows", () => _densityRows = null);
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (Denclue<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows;
        ValidateFit(x);
        NumFeatures = x.Columns;
        _densityRows = x.Clone();
        (_featureMeans, _featureStds) = (null, null);

        _bandwidth = _options.Bandwidth ?? ChooseBandwidth(x);
        _minDensity = _options.MinDensity ?? RowsForACluster * Math.Pow(2 * Math.PI * _bandwidth * _bandwidth, -x.Columns / 2.0) / n;
        _mergeDistance = _options.AttractorMergeThreshold ?? _bandwidth * MergePart;
        T minDensity = NumOps.FromDouble(_minDensity);
        T mergeThreshold = NumOps.FromDouble(_mergeDistance);

        // Find attractors for each point via hill climbing (all points climb together)
        var pointAttractors = HillClimb(x, x, _options.MaxIterations, out var pointDensities);
        var isNoise = ClusteringTensorOps.LessThanFlags(pointDensities, minDensity);
        var densities = pointDensities.ToArray();

        // Merge similar attractors and assign cluster labels (in point order)
        var attractorList = new List<Vector<T>>();
        var densityList = new List<T>();
        var labels = new int[n];

        for (int i = 0; i < n; i++)
        {
            if (isNoise[i])
            {
                // Noise point
                labels[i] = -1;
                continue;
            }

            // Find existing attractor this point matches
            var attractor = pointAttractors.GetRow(i);
            int matchedAttractor = FirstAttractorWithin(attractor, attractorList, mergeThreshold);

            if (matchedAttractor == -1)
            {
                // New attractor
                matchedAttractor = attractorList.Count;
                attractorList.Add(attractor);
                densityList.Add(densities[i]);
            }
            else if (IsHigher(densities[i], densityList[matchedAttractor]))
            {
                // Update attractor density if this one is higher
                attractorList[matchedAttractor] = attractor;
                densityList[matchedAttractor] = densities[i];
            }

            labels[i] = matchedAttractor;
        }

        // Store attractors
        _attractors = attractorList.Select(a => a.ToArray()).ToArray();
        _attractorDensities = densityList.ToArray();

        int k = attractorList.Count;
        var attractors = k > 0
            ? Matrix<T>.FromRows(attractorList.Cast<IEnumerable<T>>().ToArray())
            : new Matrix<T>(0, x.Columns);
        _attractorClusters = _options.ConnectAttractors && k > 1
            ? ConnectedAttractors(attractors, x)
            : Enumerable.Range(0, k).ToArray();
        NumClusters = k == 0 ? 0 : _attractorClusters.Max() + 1;

        // The densest attractor of each cluster is its center.
        var highest = Enumerable.Range(0, NumClusters)
            .Select(cluster => Enumerable.Range(0, k).Where(a => _attractorClusters[a] == cluster)
                .Aggregate((best, a) => IsHigher(densityList[a], densityList[best]) ? a : best))
            .ToArray();
        ClusterCenters = ClusteringTensorOps.SelectRows(attractors, highest);

        // Merging can move an attractor after earlier rows were labelled against its old position. Label every row
        // against the FINAL attractors with the rule Predict uses, so Predict reproduces Labels on the training rows.
        if (k > 0) labels = AssignToAttractors(pointAttractors, isNoise, attractors);
        Labels = ClusteringTensorOps.FromIntArray<T>(labels);

        IsTrained = true;
    }

    private void ValidateFit(Matrix<T> x)
    {
        if (x.Rows == 0 || x.Columns == 0) throw new ArgumentException("DENCLUE needs at least one row and one column.");
        if (ClusteringTensorOps.ContainsNonFinite(x)) throw new ArgumentException("Input data contains NaN or Infinity values.");
        if (_options.Bandwidth is { } bandwidth && (!(bandwidth > 0) || double.IsInfinity(bandwidth)))
        {
            throw new ArgumentException($"Bandwidth must be a finite number above zero, not {bandwidth}.");
        }

        if (_options.MinDensity is { } density && !(density >= 0)) throw new ArgumentException($"MinDensity must be zero or more, not {density}.");
        if (!(_options.ConvergenceThreshold >= 0))
        {
            throw new ArgumentException($"ConvergenceThreshold must be zero or more, not {_options.ConvergenceThreshold}.");
        }

        if (_options.AttractorMergeThreshold is { } merge && !(merge >= 0))
        {
            throw new ArgumentException($"AttractorMergeThreshold must be zero or more, not {merge}.");
        }

        if (_options.MaxIterations < 1) throw new ArgumentException($"MaxIterations must be at least 1, not {_options.MaxIterations}.");
    }

    // The defaults of MinDensity and AttractorMergeThreshold, in rows and in bandwidths.
    private const double RowsForACluster = 3;
    private const double MergePart = 0.1;

    /// <summary>
    /// The paper's choice of sigma: the number of attractors stays the same over the longest range of bandwidths. Ranges are compared by the
    /// ratio of their ends, and one with a single attractor does not count.
    /// </summary>
    private double ChooseBandwidth(Matrix<T> x)
    {
        const int candidates = 28, most = 500;
        int d = x.Columns;
        if (x.Rows > most)
        {
            var random = RandomHelper.CreateSeededRandom(0);
            x = ClusteringTensorOps.SelectRows(x, Enumerable.Range(0, x.Rows).OrderBy(_ => random.Next()).Take(most).OrderBy(row => row).ToArray());
        }

        int n = x.Rows;
        double[] rows = HostDoubles.Of(x);
        double variance = 0;
        for (int c = 0; c < d; c++)
        {
            double mean = 0, sum = 0;
            for (int row = 0; row < n; row++) mean += rows[row * d + c] / n;
            for (int row = 0; row < n; row++) sum += (rows[row * d + c] - mean) * (rows[row * d + c] - mean);
            variance += sum / Math.Max(1, n - 1) / d;
        }

        double spread = Math.Sqrt(variance);
        if (!(spread > 0)) return 1;

        // From the smallest bandwidth up, each one climbs from the tops of the one before: a wider kernel joins tops and hardly ever makes new ones.
        var tried = new List<(double Bandwidth, int Attractors)>();
        double[] starts = rows;
        for (int i = candidates - 1; i >= 0; i--)
        {
            double bandwidth = spread * 2 * Math.Pow(0.025, i / (candidates - 1.0));
            tried.Add((bandwidth, CountAttractors(ref starts, rows, d, bandwidth)));
        }

        tried.Reverse();
        int many = tried.FindIndex(3, candidate => candidate.Attractors > n / 4);
        if (many >= 0) tried.RemoveRange(many + 1, tried.Count - many - 1);

        double best = spread, longest = -1;
        for (int first = 0; first < tried.Count;)
        {
            int last = first;
            while (last + 1 < tried.Count && tried[last + 1].Attractors == tried[first].Attractors) last++;
            double ratio = tried[first].Bandwidth / tried[last].Bandwidth;
            if (tried[first].Attractors > 1 && ratio > longest)
            {
                longest = ratio;
                best = Math.Sqrt(tried[first].Bandwidth * tried[last].Bandwidth);
            }

            first = last + 1;
        }

        return best;
    }

    // The attractors with the density of at least RowsForACluster rows in one place. The starts become the different tops they lead to.
    private static int CountAttractors(ref double[] starts, double[] rows, int d, double bandwidth)
    {
        double[] tops = Climb(starts, rows, d, bandwidth, 1e-4 * bandwidth, 150, out var rowsAtTop);
        double near = MergePart * bandwidth * MergePart * bandwidth;
        var different = new List<double>();
        int count = 0;
        // The tops of clusters come first, so a top without enough rows never stands for one of them
        foreach (int i in Enumerable.Range(0, rowsAtTop.Length).OrderBy(i => rowsAtTop[i] >= RowsForACluster ? 0 : 1))
        {
            bool known = false;
            for (int other = 0; other < different.Count && !known; other += d)
            {
                double distance = 0;
                for (int c = 0; c < d; c++) distance += (tops[i * d + c] - different[other + c]) * (tops[i * d + c] - different[other + c]);
                known = distance < near;
            }

            if (known) continue;
            different.AddRange(new ArraySegment<double>(tops, i * d, d));
            if (rowsAtTop[i] >= RowsForACluster) count++;
        }

        starts = different.ToArray();
        return count;
    }

    /// <summary>
    /// Mean-shift hill climbing on the kernel density of the rows. Every point climbs until a step is shorter than the tolerance.
    /// </summary>
    /// <param name="starts">The points to climb from [points, columns].</param>
    /// <param name="rows">The data [rows, columns].</param>
    /// <param name="d">The number of columns.</param>
    /// <param name="bandwidth">The standard deviation of the kernel.</param>
    /// <param name="tolerance">The length of the last step.</param>
    /// <param name="steps">The most steps of a point.</param>
    /// <param name="weights">The sum of the kernel weights of all rows where each point ends.</param>
    private static double[] Climb(double[] starts, double[] rows, int d, double bandwidth, double tolerance, int steps, out double[] weights)
    {
        int count = starts.Length / d;
        var ends = new double[starts.Length];
        var sums = new double[count];
        Parallel.For(0, count, i =>
        {
            var point = new double[d];
            var next = new double[d];
            Array.Copy(starts, i * d, point, 0, d);
            bool climbing = steps > 0;
            for (int step = 0; ; step++)
            {
                sums[i] = Shift(point, rows, bandwidth, next);
                if (!climbing) break;
                double moved = 0;
                for (int c = 0; c < d; c++) moved += (next[c] - point[c]) * (next[c] - point[c]);
                (point, next) = (next, point);
                climbing = Math.Sqrt(moved) >= tolerance && step + 1 < steps;
            }

            Array.Copy(point, 0, ends, i * d, d);
        });
        weights = sums;
        return ends;
    }

    // The sum of the kernel weights at a point, and the weighted mean of the rows (the point itself if all weights are zero).
    private static double Shift(double[] point, double[] rows, double bandwidth, double[] mean)
    {
        int d = point.Length;
        double total = 0, twoH2 = 2 * bandwidth * bandwidth;
        Array.Clear(mean, 0, d);
        for (int start = 0; start < rows.Length; start += d)
        {
            double distance = 0;
            for (int c = 0; c < d; c++) distance += (point[c] - rows[start + c]) * (point[c] - rows[start + c]);
            double weight = Math.Exp(-distance / twoH2);
            total += weight;
            for (int c = 0; c < d; c++) mean[c] += weight * rows[start + c];
        }

        for (int c = 0; c < d; c++) mean[c] = total > 0 ? mean[c] / total : point[c];
        return total;
    }

    // The kernel density of a sum of weights: (2 pi h^2)^(-d/2) / n times the sum.
    private Vector<T> Densities(double[] weights, int rows, int d)
    {
        double scale = Math.Pow(2 * Math.PI * _bandwidth * _bandwidth, -d / 2.0) / rows;
        return HostDoubles.ToVector<T>(weights.Select(weight => weight * scale).ToArray());
    }

    // The paper joins two attractors when a path between them has at least MinDensity everywhere. The paths tried here go in
    // straight lines between the attractors and the training rows of that density, and the density is checked every quarter of a
    // bandwidth. Two points can only be joined directly if no point between them is too far from both. Clusters are numbered by their first attractor.
    private int[] ConnectedAttractors(Matrix<T> attractors, Matrix<T> data)
    {
        int k = attractors.Rows, d = data.Columns;
        HillClimb(data, data, 0, out var densities);
        var tooLow = ClusteringTensorOps.LessThanFlags(densities, NumOps.FromDouble(_minDensity));
        var dense = Enumerable.Range(0, data.Rows).Where(row => !tooLow[row]).ToArray();
        var points = HostDoubles.Of(attractors).Concat(HostDoubles.Of(ClusteringTensorOps.SelectRows(data, dense))).ToArray();
        int count = points.Length / d;
        double[] rows = HostDoubles.Of(data);
        var distance = ClusterRowDistances.Between<T>(null, d);
        double step = _bandwidth / 4;
        double twoH2 = 2 * _bandwidth * _bandwidth;
        double least = _minDensity * data.Rows * Math.Pow(Math.PI * twoH2, d / 2.0);

        // Beyond this distance, all rows together at one place do not give the density.
        double reach = 2 * _bandwidth * Math.Sqrt(2 * Math.Max(0, Math.Log(data.Rows / least)));

        bool StaysDense(int from, int to, double length)
        {
            int steps = (int)Math.Ceiling(length / step);
            var point = new double[d];
            for (int i = 1; i < steps; i++)
            {
                for (int c = 0; c < d; c++)
                {
                    point[c] = points[from * d + c] + (points[to * d + c] - points[from * d + c]) * i / steps;
                }

                double sum = 0;
                for (int row = 0; row < data.Rows && sum < least; row++)
                {
                    double between = distance(point, 0, rows, row * d);
                    sum += Math.Exp(-between * between / twoH2);
                }

                if (sum < least) return false;
            }

            return true;
        }

        var parent = Enumerable.Range(0, count).ToArray();
        int Root(int point)
        {
            while (parent[point] != point) point = parent[point] = parent[parent[point]];
            return point;
        }

        for (int i = 0; i < count; i++)
        {
            for (int j = 0; j < i; j++)
            {
                int a = Root(i), b = Root(j);
                if (a == b) continue;
                double length = distance(points, i * d, points, j * d);
                if (length <= reach && StaysDense(i, j, length)) parent[Math.Max(a, b)] = Math.Min(a, b);
            }
        }

        // An attractor's root is an attractor, because those come first and the lowest point is the root.
        var roots = Enumerable.Range(0, k).Select(Root).ToArray();
        var order = roots.Distinct().ToList();
        return roots.Select(root => order.IndexOf(root)).ToArray();
    }

    /// <summary>Index of the first attractor closer than the threshold (Euclidean), or -1.</summary>
    private static int FirstAttractorWithin(Vector<T> point, List<Vector<T>> attractors, T threshold)
    {
        if (attractors.Count == 0)
        {
            return -1;
        }

        var matrix = Matrix<T>.FromRows(attractors.Cast<IEnumerable<T>>().ToArray());
        var within = ClusteringTensorOps.LessThanFlags(ClusteringTensorOps.DistancesToPoint(point, matrix), threshold);
        return Array.IndexOf(within, true);
    }

    /// <summary>Scalar comparison of two densities.</summary>
    private bool IsHigher(T candidate, T reference) => NumOps.GreaterThan(candidate, reference);

    // Predict override is below (after the attractor computation methods)

    // Climbs from the start rows on the kernel density of the data. With no steps the densities are those of the start rows.
    private Matrix<T> HillClimb(Matrix<T> start, Matrix<T> data, int steps, out Vector<T> densities)
    {
        double[] ends = Climb(
            HostDoubles.Of(start), HostDoubles.Of(data), data.Columns, _bandwidth, _options.ConvergenceThreshold * _bandwidth, steps, out var weights);
        densities = Densities(weights, data.Rows, data.Columns);
        return HostDoubles.ToMatrix<T>(ends, start.Rows, start.Columns);
    }

    /// <summary>
    /// Gets the kernel density estimate of the training rows at a given point.
    /// </summary>
    /// <param name="point">The point to evaluate.</param>
    /// <returns>The estimated density.</returns>
    public T GetDensity(Vector<T> point)
    {
        point = SelectedColumns(point);
        ValidateIsTrained();

        if (point.Length != NumFeatures)
        {
            throw new ArgumentException(
                $"Point has {point.Length} dimensions, but the model was fitted with {NumFeatures} features.",
                nameof(point));
        }

        var rows = _densityRows ?? throw new InvalidOperationException("The model has no training rows. Train it first.");
        HillClimb(ClusteringTensorOps.TileRow(point, 1).ToMatrix(), rows, 0, out var densities);
        return densities[0];
    }

    /// <inheritdoc />
    /// <remarks>
    /// The DENCLUE assignment rule (Hinneburg &amp; Keim 1998): every row hill-climbs the trained kernel density
    /// estimate to its density attractor. A row whose attractor density is below <c>MinDensity</c> is noise (-1);
    /// otherwise it joins the cluster whose attractor lies within <c>AttractorMergeThreshold</c> of the row's
    /// attractor (the nearest attractor when none does). On the training rows this reproduces <c>Labels</c>.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        if (x.Rows == 0)
        {
            return new Vector<T>(0);
        }

        if (_densityRows is null) return PredictByCenters(x, _featureMeans, _featureStds);
        if (_attractors is not { Length: > 0 })
        {
            // No attractors: every point is unassigned
            return Engine.Fill(x.Rows, NumOps.FromDouble(-1));
        }

        // Climb the training density from every new row, exactly as Train climbs the training rows.
        var attractors = Matrix<T>.FromRows(_attractors.Cast<IEnumerable<T>>().ToArray());
        var climbed = HillClimb(x, _densityRows, _options.MaxIterations, out var densities);
        var isNoise = ClusteringTensorOps.LessThanFlags(densities, NumOps.FromDouble(_minDensity));
        return ClusteringTensorOps.FromIntArray<T>(AssignToAttractors(climbed, isNoise, attractors));
    }

    /// <summary>
    /// The DENCLUE assignment of climbed rows: -1 for noise, else the first attractor within
    /// <c>AttractorMergeThreshold</c>, else the nearest attractor. Shared by Train and Predict.
    /// </summary>
    private int[] AssignToAttractors(Matrix<T> climbed, bool[] isNoise, Matrix<T> attractors)
    {
        var nearest = ClusteringTensorOps.NearestCenters(new EuclideanDistance<T>(), climbed, attractors);
        var distances = ClusteringTensorOps.Distances(climbed, attractors);
        var within = ClusteringTensorOps.LessThanFlags(
            ClusteringTensorOps.Flatten(distances), NumOps.FromDouble(_mergeDistance));

        var labels = new int[climbed.Rows];
        int k = attractors.Rows;
        for (int i = 0; i < labels.Length; i++)
        {
            if (isNoise[i])
            {
                labels[i] = -1;
                continue;
            }

            int first = Array.IndexOf(within, true, i * k, k);
            labels[i] = _attractorClusters[first >= 0 ? first - i * k : nearest[i]];
        }

        return labels;
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? throw new InvalidOperationException("Training failed to produce cluster labels.");
    }
}
