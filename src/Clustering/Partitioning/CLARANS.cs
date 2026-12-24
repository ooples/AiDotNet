using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.Partitioning;

/// <summary>
/// CLARANS (Clustering Large Applications based on Randomized Search) implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CLARANS is a partitioning algorithm that uses medoids (actual data points)
/// as cluster centers. It improves on PAM by using randomized search to
/// explore the solution space more efficiently.
/// </para>
/// <para>
/// The algorithm:
/// 1. Start with random medoids
/// 2. For each iteration, consider swapping a medoid with a non-medoid
/// 3. Accept swaps that reduce total cost
/// 4. Repeat from different starting points, keep best result
/// </para>
/// <para><b>For Beginners:</b> CLARANS is like K-Means but uses actual data points.
///
/// Key differences from K-Means:
/// - Cluster centers (medoids) are real data points
/// - More robust: outliers don't pull centers as much
/// - Any distance metric works (not just Euclidean)
///
/// The "randomized" part:
/// - Instead of checking ALL possible swaps (slow!)
/// - Randomly sample potential swaps
/// - Still finds good solutions, just faster
///
/// Think of finding the best meeting spot for friends:
/// - Must be at someone's house (medoid = actual point)
/// - Try swapping whose house, keep improvements
/// </para>
/// <para><b>Privacy:</b> the cluster centers are rows of the training data, and a saved file contains them.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new CLARANS&lt;double&gt;(new CLARANSOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // one cluster index per row
/// var assignments = result.Predict(dataMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("CLARANS: A Method for Clustering Objects for Spatial Data Mining", "https://doi.org/10.1109/69.971187", Year = 2002, Authors = "Raymond T. Ng, Jiawei Han")]
public partial class CLARANS<T> : ClusteringBase<T>
{
    private readonly CLARANSOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private int[]? _medoidIndices;
    private T _bestCost = MathHelper.GetNumericOperations<T>().Zero;

    /// <summary>
    /// Initializes a new CLARANS instance.
    /// </summary>
    /// <param name="options">The CLARANS options.</param>
    public CLARANS(CLARANSOptions<T>? options = null)
        : base(options ?? new CLARANSOptions<T>())
    {
        // Use the options passed to base constructor to avoid double instantiation
        _options = (CLARANSOptions<T>)Options;
    }

    /// <summary>
    /// Gets the indices of medoid points.
    /// </summary>
    public int[]? MedoidIndices => _medoidIndices;

    /// <summary>
    /// Gets the best cost found.
    /// </summary>
    public T BestCost => _bestCost;

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (CLARANS<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <summary>
    /// Trains the CLARANS clustering model on the given data.
    /// </summary>
    /// <param name="x">The input data matrix.</param>
    public override void Train(Matrix<T> x)
    {
        // CLARANS is unsupervised, so we can ignore labels
        Train(x, new Vector<T>(x.Rows));
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows, d = x.Columns, k = _options.NumClusters;
        if (k < 1 || k >= n) throw new ArgumentException($"NumClusters must be at least 1 and below the number of rows ({n}), not {k}.");
        if (_options.NumLocal < 1) throw new ArgumentException($"NumLocal must be at least 1, not {_options.NumLocal}.");
        if (_options.MaxNeighbor is < 1) throw new ArgumentException($"MaxNeighbor must be at least 1, not {_options.MaxNeighbor}.");
        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "Input data contains NaN or Infinity values.");
        NumFeatures = d;
        NumClusters = k;
        var random = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        // Distances are calculated when they are needed, so the memory grows with the rows and not with their square.
        var between = ClusterRowDistances.Between(_options.DistanceMetric, d);
        var distancesOf = ClusterRowDistances.Of(x, rows, _options.DistanceMetric);
        long most = _options.MaxNeighbor ?? Math.Max(250, (long)(0.0125 * k * (n - k)));
        var candidate = new double[n];
        MedoidSwaps? best = null;
        for (int local = 0; local < _options.NumLocal; local++)
        {
            var swaps = new MedoidSwaps(KMedoids<T>.Sample(n, k, random), n, (i, j) => between(rows, i * d, rows, j * d));
            for (long tried = 0; tried < most;)
            {
                int medoid = random.Next(k);
                int row;
                do
                {
                    row = random.Next(n);
                }
                while (swaps.IsMedoid(row));

                distancesOf(row, candidate);
                double loss = swaps.Loss;
                if (swaps.ChangeOf(medoid, candidate, 0) < 0) swaps.Swap(medoid, row, candidate, 0);
                tried = swaps.Loss < loss ? 0 : tried + 1;
            }

            if (best is null || swaps.Loss < best.Loss) best = swaps;
        }

        if (best is null) throw new InvalidOperationException("No local search was run.");
        _bestCost = NumOps.FromDouble(best.Loss);
        Inertia = _bestCost;
        _medoidIndices = best.Medoids;
        ClusterCenters = ClusteringTensorOps.SelectRows(x, best.Medoids);
        Labels = ClusteringTensorOps.FromIntArray<T>(best.Nearest);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        IsTrained = true;
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        if (ClusterCenters is null || NumClusters == 0)
        {
            return new Vector<T>(x.Rows);
        }

        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var centers = ClusterCenters.Rows == NumClusters
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, ClusterCenters.Columns);
        return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.NearestCenters(metric, x, centers));
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets the medoid points as a matrix.
    /// </summary>
    /// <param name="originalData">The original training data.</param>
    /// <returns>Matrix containing medoid points.</returns>
    public Matrix<T> GetMedoids(Matrix<T> originalData)
    {
        ValidateIsTrained();

        if (_medoidIndices is null || _medoidIndices.Length == 0)
        {
            return new Matrix<T>(0, originalData.Columns);
        }

        return ClusteringTensorOps.SelectRows(originalData, _medoidIndices);
    }
}
