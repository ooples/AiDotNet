using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.SpatialIndex;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Density;

/// <summary>
/// DBSCAN (Density-Based Spatial Clustering of Applications with Noise) implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DBSCAN is a density-based clustering algorithm that groups together points that are
/// closely packed together, marking points in low-density regions as outliers.
/// </para>
/// <para>
/// Algorithm steps:
/// 1. For each point, find all neighbors within epsilon distance
/// 2. If a point has at least MinPoints neighbors, it's a core point
/// 3. Core points form cluster seeds
/// 4. Expand clusters by adding density-reachable points
/// 5. Mark remaining points as noise (-1)
/// </para>
/// <para><b>For Beginners:</b> DBSCAN finds clusters by looking for dense regions.
///
/// Imagine you're at a party:
/// - Dense groups of people talking are clusters
/// - People standing alone are noise/outliers
/// - DBSCAN finds these groups automatically
///
/// Key advantages:
/// - Discovers clusters of any shape (not just circles)
/// - Doesn't require knowing the number of clusters
/// - Identifies outliers as noise
/// - Handles clusters of different sizes and densities
///
/// Limitations:
/// - Sensitive to epsilon and MinPoints parameters
/// - May struggle with clusters of varying density
/// - O(n²) complexity without spatial indexing
/// </para>
/// <para><b>Privacy:</b> a saved file contains the core points, because the rule for new rows compares with them, and in
/// dense data most rows are core points. Do not share the file if the data is private. The other rows, which are border
/// points and noise, are left out unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set. A border
/// point within reach of two clusters belongs to the one that the fit expanded first, while a new row joins the one with the
/// nearest core point. Of a border point where the two differ, the file has a hash, which tells whether a guessed row was a
/// training row.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new DBSCAN&lt;double&gt;(new DBSCANOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise", "https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf", Year = 1996, Authors = "Martin Ester, Hans-Peter Kriegel, Jorg Sander, Xiaowei Xu")]
public partial class DBSCAN<T> : ClusteringBase<T>
{
    private readonly DBSCANOptions<T> _options;

    private T _fittedEpsilon;


    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private bool[]? _corePointMask;

    // The core points (in the space Epsilon is measured in) and their clusters: a new point joins the cluster of the
    // nearest core point within Epsilon, otherwise it is noise (issue #2822)
    private Matrix<T>? _corePoints;
    private int[]? _coreLabels;

    // Feature normalization state for scale-invariant distance computation
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _featureMeans;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _featureStds;

    // Cluster centers in normalized space for Predict comparison
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _normalizedClusterCenters;

    /// <summary>
    /// Noise label (points not assigned to any cluster).
    /// </summary>
    public const int NoiseLabel = -1;

    /// <summary>
    /// Undefined label (not yet processed).
    /// </summary>
    private const int UndefinedLabel = -2;

    /// <summary>
    /// Initializes a new DBSCAN instance with the specified options.
    /// </summary>
    /// <param name="options">The DBSCAN configuration options.</param>
    public DBSCAN(DBSCANOptions<T>? options = null)
        : this(CloneOptions(options), cloned: true)
    {
    }

    private DBSCAN(DBSCANOptions<T> clonedOptions, bool cloned)
        : base(clonedOptions)
    {
        _ = cloned;
        _fittedEpsilon = NumOps.Zero;
        _options = clonedOptions;
    }

    private static DBSCANOptions<T> CloneOptions(DBSCANOptions<T>? options)
    {
        var copy = options is null
            ? new DBSCANOptions<T>()
            : new DBSCANOptions<T>
            {
                Seed = options.Seed,
                MaxIterations = options.MaxIterations,
                Tolerance = options.Tolerance,
                NumInitializations = options.NumInitializations,
                DistanceMetric = options.DistanceMetric,
                SaveTrainingRows = options.SaveTrainingRows,
                Epsilon = options.Epsilon,
                AutoEpsilon = options.AutoEpsilon,
                MinPoints = options.MinPoints,
                Algorithm = options.Algorithm,
                LeafSize = options.LeafSize,
                P = options.P,
            };

        if (copy.DistanceMetric is null)
        {
            copy.DistanceMetric = Math.Abs(copy.P - 2.0) > 1e-12
                ? new MinkowskiDistance<T>(copy.P)
                : new EuclideanDistance<T>();
        }

        return copy;
    }

    /// <summary>
    /// Gets the epsilon neighborhood radius.
    /// </summary>
    public double Epsilon => _options.Epsilon;

    /// <summary>
    /// Gets the minimum points for core point classification.
    /// </summary>
    public int MinPoints => _options.MinPoints;

    /// <summary>
    /// Gets the mask indicating which points are core points.
    /// </summary>
    public bool[]? CorePointMask => _corePointMask;

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (DBSCAN<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        ValidateInputData(x);

        int n = x.Rows;
        int d = x.Columns;
        BuildCancellation.ThrowIfRequested();
        IsTrained = false;
        NumFeatures = d;
        RetainLabelledTrainingRows(x);

        // Epsilon is a distance between the caller's rows (DBSCAN as Ester et al. 1996 and scikit-learn define it).
        // Only AutoEpsilon, which picks the radius itself, works on standardized features, so its radius does not
        // depend on the scale of each feature.
        if (_options.AutoEpsilon)
        {
            x = ClusteringTensorOps.StandardizeColumns(x, out var featureMeans, out var featureStds);
            _featureMeans = featureMeans;
            _featureStds = featureStds;
        }
        else
        {
            _featureMeans = null;
            _featureStds = null;
        }

        _normalizedClusterCenters = null;

        var labels = new int[n];
        _corePointMask = new bool[n];

        // Initialize all points as undefined
        for (int i = 0; i < n; i++)
        {
            labels[i] = (int)UndefinedLabel;
        }

        // Build spatial index for efficient neighbor queries
        var neighborFinder = CreateNeighborFinder(x);

        // AutoEpsilon estimates the radius from the k-distances of the standardized rows; otherwise Epsilon is used
        var metric = _options.DistanceMetric ?? new AiDotNet.Clustering.DistanceMetrics.EuclideanDistance<T>();
        T epsilonT = _options.AutoEpsilon && TryEstimateEpsilon(x, metric, out T estimated)
            ? estimated
            : NumOps.FromDouble(_options.Epsilon);
        _fittedEpsilon = epsilonT;

        // Find neighbors for each point and identify core points
        var neighbors = new List<int>[n];

        if (neighborFinder is KDTree<T> kdTreeFinder)
        {
            for (int i = 0; i < n; i++)
            {
                BuildCancellation.ThrowIfRequested();
                neighbors[i] = kdTreeFinder.QueryRadiusIndicesUnordered(x.GetRowReadOnlySpan(i), epsilonT);
                _corePointMask[i] = neighbors[i].Count >= _options.MinPoints;
            }
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                BuildCancellation.ThrowIfRequested();
                var query = GetRow(x, i);
                neighbors[i] = FindNeighbors(neighborFinder, x, query, epsilonT);
                _corePointMask[i] = neighbors[i].Count >= _options.MinPoints;
            }
        }

        // Cluster expansion
        int currentCluster = 0;

        for (int i = 0; i < n; i++)
        {
            BuildCancellation.ThrowIfRequested();
            if (labels[i] != UndefinedLabel)
            {
                continue; // Already processed
            }

            if (!_corePointMask[i])
            {
                labels[i] = NoiseLabel; // Mark as noise for now
                continue;
            }

            // Start a new cluster
            ExpandCluster(x, i, neighbors, labels, currentCluster, epsilonT, neighborFinder);
            currentCluster++;
        }

        // Convert to Vector<T>
        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        int coreCount = 0;
        for (int i = 0; i < n; i++)
        {
            if (_corePointMask[i]) coreCount++;
        }
        var coreIndices = new int[coreCount];
        var coreLabels = new int[coreCount];
        int corePos = 0;
        for (int i = 0; i < n; i++)
        {
            if (_corePointMask[i])
            {
                coreIndices[corePos] = i;
                coreLabels[corePos] = labels[i];
                corePos++;
            }
        }
        _corePoints = ClusteringTensorOps.SelectRows(x, coreIndices);
        _coreLabels = coreLabels;

        NumClusters = currentCluster;

        // Compute cluster centers for clusters with at least one point
        if (currentCluster > 0)
        {
            ComputeClusterCenters(x, labels, currentCluster);

            // Save normalized centers for Predict (where input is also normalized)
            if (_featureMeans is not null && _featureStds is not null && ClusterCenters is not null)
            {
                _normalizedClusterCenters = ClusterCenters.Clone();

                // De-normalize cluster centers back to original space so users get
                // meaningful values (not normalized values that only make sense internally).
                ClusterCenters = ClusteringTensorOps.Destandardize(ClusterCenters, _featureMeans, _featureStds);
            }
        }

        IsTrained = true;
    }

    /// <summary>
    /// 2.5 times the mean distance from (up to) the first 200 points to their MinPoints-th nearest other point;
    /// false when there are fewer than MinPoints other points.
    /// </summary>
    private bool TryEstimateEpsilon(Matrix<T> x, IDistanceMetric<T> metric, out T epsilon)
    {
        epsilon = NumOps.Zero;
        int n = x.Rows;
        int k = _options.MinPoints;
        if (n - 1 < k)
        {
            return false;
        }

        // Distances from the sampled points to every point, with the self-distance pushed past every other one
        int sampled = Math.Min(n, 200);
        var sample = x.Rows == sampled ? x : x.GetSubMatrix(0, 0, sampled, x.Columns);
        var distances = Tensor<T>.FromMatrix(metric.ComputePairwise(sample, x));
        var self = ClusteringTensorOps.OneHotMask(Engine.TensorArange<T>(0, sampled, 1).ToVector(), n);
        distances = Engine.TensorWhere(self, Engine.TensorFullLike(distances, NumOps.MaxValue), distances);

        // k-th smallest distance of every sampled point (msort orders along the first axis)
        var sorted = Engine.TensorMsort(Engine.TensorTranspose(distances)).ToMatrix();
        T meanKDistance = Engine.TensorMean(sorted.GetRow(k - 1).AsTensor());

        // Factor of 2.5 provides margin to include all same-cluster neighbors.
        epsilon = NumOps.Multiply(meanKDistance, NumOps.FromDouble(2.5));
        return true;
    }

    private void ExpandCluster(
        Matrix<T> x,
        int seedIndex,
        List<int>[] neighbors,
        int[] labels,
        int clusterId,
        T epsilon,
        object neighborFinder)
    {
        // Use a queue for BFS expansion
        var queue = new Queue<int>();
        queue.Enqueue(seedIndex);
        labels[seedIndex] = clusterId;

        while (queue.Count > 0)
        {
            int current = queue.Dequeue();

            // If current is a core point, expand to its neighbors
            if ((_corePointMask ?? throw new InvalidOperationException("_corePointMask has not been initialized."))[current])
            {
                foreach (int neighborIdx in neighbors[current])
                {
                    if (labels[neighborIdx] == UndefinedLabel || labels[neighborIdx] == NoiseLabel)
                    {
                        if (labels[neighborIdx] == UndefinedLabel)
                        {
                            queue.Enqueue(neighborIdx);
                        }
                        labels[neighborIdx] = clusterId;
                    }
                }
            }
        }
    }

    private void ComputeClusterCenters(Matrix<T> x, int[] labels, int numClusters)
    {
        // Mean of each cluster's members (noise is ignored; empty clusters stay at zero)
        ClusterCenters = ClusteringTensorOps.ClusterMeans(x, ClusteringTensorOps.FromIntArray<T>(labels), numClusters, out _);
    }

    private object CreateNeighborFinder(Matrix<T> x)
    {
        var algorithm = _options.Algorithm;

        // Auto-select algorithm based on data characteristics
        if (algorithm == NeighborAlgorithm.Auto)
        {
            if (x.Columns > 20)
            {
                algorithm = NeighborAlgorithm.BallTree;
            }
            else if (x.Rows < 50)
            {
                algorithm = NeighborAlgorithm.BruteForce;
            }
            else
            {
                algorithm = NeighborAlgorithm.KDTree;
            }
        }

        switch (algorithm)
        {
            case NeighborAlgorithm.KDTree:
                var kdTree = new KDTree<T>(_options.DistanceMetric, _options.LeafSize);
                kdTree.Build(x);
                return kdTree;

            case NeighborAlgorithm.BallTree:
                var ballTree = new BallTree<T>(_options.DistanceMetric, _options.LeafSize);
                ballTree.Build(x);
                return ballTree;

            case NeighborAlgorithm.BruteForce:
            default:
                return x; // Just return the data for brute force
        }
    }

    private List<int> FindNeighbors(object neighborFinder, Matrix<T> data, Vector<T> query, T epsilon)
    {
        if (neighborFinder is KDTree<T> kdTree)
        {
            var results = kdTree.QueryRadius(query, epsilon);
            return results.Select(r => r.Index).ToList();
        }
        else if (neighborFinder is BallTree<T> ballTree)
        {
            var results = ballTree.QueryRadius(query, epsilon);
            return results.Select(r => r.Index).ToList();
        }
        else
        {
            // Brute force
            return FindNeighborsBruteForce(data, query, epsilon);
        }
    }

    private List<int> FindNeighborsBruteForce(Matrix<T> data, Vector<T> query, T epsilon)
    {
        var distanceMetric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var within = ClusteringTensorOps.LessOrEqualFlags(
            ClusteringTensorOps.DistancesToPoint(distanceMetric, data, query), epsilon);

        var neighbors = new List<int>();
        for (int i = 0; i < within.Length; i++)
        {
            if (within[i])
            {
                neighbors.Add(i);
            }
        }

        return neighbors;
    }

    /// <inheritdoc/>
    private protected override Func<Matrix<T>, int[]>? RuleForNewRows => AssignByCorePoints;

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();
        ValidatePredictInput(x);

        if (_featureMeans is not null && x.Columns != _featureMeans.Length)
        {
            throw new ArgumentException(
                $"Input columns ({x.Columns}) must match training data columns ({_featureMeans.Length}).");
        }

        // A training row keeps its fitted label (a border point reached by two clusters belongs to the one that
        // expanded first); any other row joins the cluster of the nearest core point within Epsilon, or is noise
        return PredictKeepingTrainingLabels(x, AssignByCorePoints);
    }

    /// <summary>
    /// DBSCAN's rule for a new point (Ester et al. 1996): it is directly density-reachable from a core point within
    /// Epsilon and joins that core point's cluster (the nearest such core point); with none it is noise.
    /// </summary>
    private int[] AssignByCorePoints(Matrix<T> x)
    {
        var assigned = new int[x.Rows];
        for (int i = 0; i < assigned.Length; i++) assigned[i] = NoiseLabel;
        if (_corePoints is null || _coreLabels is null || _corePoints.Rows == 0 || x.Rows == 0)
        {
            return assigned;
        }

        // Rows are compared in the space Epsilon was applied in: standardized only under AutoEpsilon
        var rows = _featureMeans is not null && _featureStds is not null
            ? ClusteringTensorOps.Standardize(x, _featureMeans, _featureStds)
            : x;
        var distanceMetric = _options.DistanceMetric ?? new EuclideanDistance<T>();
#if NET7_0_OR_GREATER
        if (typeof(T) == typeof(double) && distanceMetric.GetType() == typeof(EuclideanDistance<T>) && NumOps.ToDouble(_fittedEpsilon) < Math.Sqrt(double.MaxValue))
        {
            double eps = NumOps.ToDouble(_fittedEpsilon);
            double epsSq = eps * eps;
            int numCore = _corePoints.Rows;
            int cols = rows.Columns;
            int vecWidth = System.Numerics.Vector<double>.Count;
            for (int i = 0; i < rows.Rows; i++)
            {
                var qSpan = rows.GetRowReadOnlySpan(i);
                var qRow = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(qSpan)),
                    qSpan.Length);
                double bestDistSq = double.PositiveInfinity;
                int bestCore = -1;
                for (int c = 0; c < numCore; c++)
                {
                    var cSpan = _corePoints.GetRowReadOnlySpan(c);
                    var cRow = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                        ref System.Runtime.CompilerServices.Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(cSpan)),
                        cSpan.Length);
                    double sq = 0.0;
                    int j = 0;
                    if (cols >= vecWidth)
                    {
                        var acc = System.Numerics.Vector<double>.Zero;
                        for (; j <= cols - vecWidth; j += vecWidth)
                        {
                            var diff = new System.Numerics.Vector<double>(qRow.Slice(j, vecWidth))
                                     - new System.Numerics.Vector<double>(cRow.Slice(j, vecWidth));
                            acc += diff * diff;
                        }
                        sq = System.Numerics.Vector.Sum(acc);
                    }
                    for (; j < cols; j++)
                    {
                        double d = qRow[j] - cRow[j];
                        sq += d * d;
                    }

                    if (sq < bestDistSq)
                    {
                        bestDistSq = sq;
                        bestCore = c;
                    }
                }

                if (bestCore >= 0 && Math.Sqrt(bestDistSq) <= eps)
                {
                    assigned[i] = _coreLabels[bestCore];
                }
            }

            return assigned;
        }
#endif

        var distances = distanceMetric.ComputePairwise(rows, _corePoints);
        var nearest = ClusteringTensorOps.ArgMinRows(distances);
        var reached = ClusteringTensorOps.LessOrEqualFlags(ClusteringTensorOps.MinRows(distances), _fittedEpsilon);
        for (int i = 0; i < assigned.Length; i++)
        {
            if (reached[i]) assigned[i] = _coreLabels[nearest[i]];
        }

        return assigned;
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        if (Labels is null)
        {
            throw new InvalidOperationException("Train did not produce labels. This indicates a bug in the training implementation.");
        }
        return Labels;
    }

    /// <inheritdoc />
    public override Matrix<T> Transform(Matrix<T> x)
    {
        ValidateIsTrained();

        if (ClusterCenters is null || NumClusters == 0)
        {
            // No clusters found, return single column of zeros
            return new Matrix<T>(x.Rows, 1);
        }

        return base.Transform(x);
    }

    /// <summary>
    /// Gets the indices of core samples.
    /// </summary>
    /// <returns>Array of indices that are core points.</returns>
    public int[] GetCoreSampleIndices()
    {
        if (_corePointMask is null)
        {
            return Array.Empty<int>();
        }

        var indices = new List<int>();
        for (int i = 0; i < _corePointMask.Length; i++)
        {
            if (_corePointMask[i])
            {
                indices.Add(i);
            }
        }

        return indices.ToArray();
    }

    /// <summary>
    /// Gets the number of noise points (outliers).
    /// </summary>
    /// <returns>Count of points labeled as noise.</returns>
    public int GetNoiseCount()
    {
        if (Labels is null)
        {
            return 0;
        }

        int count = 0;
        var labelsIds = ClusteringTensorOps.ToIntArray(Labels);
        for (int i = 0; i < Labels.Length; i++)
        {
            if (labelsIds[i] == NoiseLabel)
            {
                count++;
            }
        }

        return count;
    }

    private void ValidateInputData(Matrix<T> x)
    {
        if (x.Rows < 1)
        {
            throw new ArgumentException("Data must have at least one sample.");
        }

        if (_options.Epsilon <= 0)
        {
            throw new ArgumentException("Epsilon must be positive.");
        }

        if (_options.MinPoints < 1)
        {
            throw new ArgumentException("MinPoints must be at least 1.");
        }
    }

    private void ValidatePredictInput(Matrix<T> x)
    {
        if (ClusterCenters is not null && x.Columns != ClusterCenters.Columns)
        {
            throw new ArgumentException(
                $"Input columns ({x.Columns}) must match training data columns ({ClusterCenters.Columns}).");
        }
    }
}
