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
    /// The training rows: the kernel density estimate that Predict climbs. A file without them is from a version that
    /// standardized the rows.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    [AiDotNet.Attributes.RequiredState]
    private Matrix<T>? _densityRows;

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
    /// Gets the density values at each attractor.
    /// </summary>
    public T[]? AttractorDensities => _attractorDensities;

    /// <inheritdoc />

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

        T minDensity = NumOps.FromDouble(_options.MinDensity);
        T mergeThreshold = NumOps.FromDouble(_options.AttractorMergeThreshold);

        // Find attractors for each point via hill climbing (all points climb together)
        var pointAttractors = HillClimb(x, out var pointDensities);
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
        if (!(_options.Bandwidth > 0) || double.IsInfinity(_options.Bandwidth))
        {
            throw new ArgumentException($"Bandwidth must be a finite number above zero, not {_options.Bandwidth}.");
        }

        if (!(_options.MinDensity >= 0)) throw new ArgumentException($"MinDensity must be zero or more, not {_options.MinDensity}.");
        if (!(_options.ConvergenceThreshold >= 0))
        {
            throw new ArgumentException($"ConvergenceThreshold must be zero or more, not {_options.ConvergenceThreshold}.");
        }

        if (!(_options.AttractorMergeThreshold >= 0))
        {
            throw new ArgumentException($"AttractorMergeThreshold must be zero or more, not {_options.AttractorMergeThreshold}.");
        }

        if (_options.MaxIterations < 1) throw new ArgumentException($"MaxIterations must be at least 1, not {_options.MaxIterations}.");
    }

    // The paper joins two attractors when a path between them has at least MinDensity everywhere. The paths tried here go in
    // straight lines between the attractors and the training rows of that density, and the density is checked every quarter of a
    // bandwidth. Two points can only be joined directly if no point between them is too far from both. Clusters are numbered by their first attractor.
    private int[] ConnectedAttractors(Matrix<T> attractors, Matrix<T> data)
    {
        int k = attractors.Rows, d = data.Columns;
        KernelPass(data, data, out var densities);
        var tooLow = ClusteringTensorOps.LessThanFlags(densities, NumOps.FromDouble(_options.MinDensity));
        var dense = Enumerable.Range(0, data.Rows).Where(row => !tooLow[row]).ToArray();
        var points = HostDoubles.Of(attractors).Concat(HostDoubles.Of(ClusteringTensorOps.SelectRows(data, dense))).ToArray();
        int count = points.Length / d;
        double[] rows = HostDoubles.Of(data);
        var distance = RowDistances.Between<T>(null, d);
        double step = _options.Bandwidth / 4;
        double twoH2 = 2 * _options.Bandwidth * _options.Bandwidth;
        double least = _options.MinDensity * data.Rows * Math.Pow(Math.PI * twoH2, d / 2.0);

        // Beyond this distance, all rows together at one place do not give the density.
        double reach = 2 * _options.Bandwidth * Math.Sqrt(2 * Math.Max(0, Math.Log(data.Rows / least)));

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

    private Matrix<T> HillClimb(Matrix<T> data, out Vector<T> densities) => HillClimb(data, data, out densities);

    /// <summary>
    /// Mean-shift hill climbing of <paramref name="start"/> on the kernel density estimate of <paramref name="data"/>.
    /// </summary>
    private Matrix<T> HillClimb(Matrix<T> start, Matrix<T> data, out Vector<T> densities)
    {
        // Every point climbs until its mean-shift step is shorter than the threshold; converged points stay put
        T convergenceThreshold = NumOps.FromDouble(_options.ConvergenceThreshold);
        var current = start;
        var next = KernelPass(current, data, out densities);
        var active = Engine.Fill(start.Rows, NumOps.One).AsTensor();

        for (int iter = 0; iter < _options.MaxIterations; iter++)
        {
            var step = Engine.TensorWhere(
                Engine.TensorBroadcastTo(Engine.Reshape(active, new[] { start.Rows, 1 }), new[] { start.Rows, start.Columns }),
                Tensor<T>.FromMatrix(next),
                Tensor<T>.FromMatrix(current)).ToMatrix();

            var following = KernelPass(step, data, out densities);
            var movement = ClusteringTensorOps.RowEuclidean(Tensor<T>.FromMatrix(current), Tensor<T>.FromMatrix(step));

            current = step;
            next = following;
            active = Engine.TensorMultiply(active, Engine.ScalarMinusTensor(NumOps.One, Engine.TensorLessThan(movement, convergenceThreshold)));
            if (!HasActive(active))
            {
                break;
            }
        }

        return current;
    }

    /// <summary>True while some point is still climbing.</summary>
    private bool HasActive(Tensor<T> active) => NumOps.GreaterThan(Engine.TensorSum(active), NumOps.Zero);

    /// <summary>
    /// One Gaussian-kernel pass: the density at every point, (2 pi h^2)^(-d/2) / n * sum_j exp(-|p - x_j|^2 / 2h^2),
    /// and its mean-shift update sum_j w_j x_j / sum_j w_j (the point itself when the weights vanish).
    /// </summary>
    private Matrix<T> KernelPass(Matrix<T> points, Matrix<T> data, out Vector<T> densities)
    {
        int m = points.Rows;
        int n = data.Rows;
        int d = data.Columns;
        T twoH2 = NumOps.FromDouble(2.0 * _options.Bandwidth * _options.Bandwidth);
        T scale = NumOps.FromDouble(Math.Pow(2 * Math.PI * _options.Bandwidth * _options.Bandwidth, -d / 2.0) / n);
        var dataT = Tensor<T>.FromMatrix(data);

        var shifted = new Matrix<T>(m, d);
        var densityParts = new List<Vector<T>>();
        int block = Math.Max(1, (1 << 22) / Math.Max(1, n));
        for (int start = 0; start < m; start += block)
        {
            int rows = Math.Min(block, m - start);
            var chunk = points.GetSubMatrix(start, 0, rows, d);
            var weights = Engine.TensorExp(Engine.TensorDivideScalar(
                Engine.TensorNegate(Tensor<T>.FromMatrix(ClusteringTensorOps.SquaredDistances(chunk, data))), twoH2));
            var weightSums = Engine.ReduceSum(weights, new[] { 1 }, true);
            var numerator = Engine.TensorMatMul(weights, dataT);

            var positive = Engine.TensorBroadcastTo(Engine.TensorGreaterThan(weightSums, NumOps.Zero), new[] { rows, d });
            var safeSums = Engine.TensorWhere(
                Engine.TensorGreaterThan(weightSums, NumOps.Zero), weightSums, Engine.TensorOnesLike(weightSums));
            var update = Engine.TensorDivide(numerator, Engine.TensorBroadcastTo(safeSums, new[] { rows, d }));
            shifted.SetSubMatrix(start, 0, Engine.TensorWhere(positive, update, Tensor<T>.FromMatrix(chunk)).ToMatrix());
            densityParts.Add(Engine.TensorMultiplyScalar(Engine.Reshape(weightSums, new[] { rows }), scale).ToVector());
        }

        densities = densityParts.Count == 0 ? new Vector<T>(0) : Vector<T>.Concatenate(densityParts.ToArray());
        return shifted;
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
        KernelPass(ClusteringTensorOps.TileRow(point, 1).ToMatrix(), rows, out var densities);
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

        if (_attractors is not { Length: > 0 } || _densityRows is null)
        {
            // No attractors: every point is unassigned
            return Engine.Fill(x.Rows, NumOps.FromDouble(-1));
        }

        // Climb the training density from every new row, exactly as Train climbs the training rows.
        var attractors = Matrix<T>.FromRows(_attractors.Cast<IEnumerable<T>>().ToArray());
        var climbed = HillClimb(x, _densityRows, out var densities);
        var isNoise = ClusteringTensorOps.LessThanFlags(densities, NumOps.FromDouble(_options.MinDensity));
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
            ClusteringTensorOps.Flatten(distances), NumOps.FromDouble(_options.AttractorMergeThreshold));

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
