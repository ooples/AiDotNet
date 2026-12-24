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
/// Fuzzy C-Means (FCM) soft clustering implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Fuzzy C-Means assigns each point a membership degree to each cluster,
/// rather than a hard assignment. The memberships sum to 1 for each point.
/// </para>
/// <para>
/// Algorithm:
/// 1. Initialize membership matrix randomly
/// 2. Compute cluster centers from weighted memberships
/// 3. Update memberships based on distances to centers
/// 4. Repeat until convergence
/// </para>
/// <para><b>For Beginners:</b> FCM creates "soft" or "fuzzy" clusters.
///
/// Instead of saying "Point X belongs to Cluster 1", FCM says:
/// "Point X is 60% Cluster 1, 30% Cluster 2, 10% Cluster 3"
///
/// This captures uncertainty and allows for overlapping clusters.
/// The fuzziness parameter controls how much overlap is allowed.
///
/// Use FCM when:
/// - Clusters have unclear boundaries
/// - Points naturally fit multiple categories
/// - You need confidence/probability information
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for fuzzy clustering
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new FuzzyCMeans&lt;double&gt;(new FuzzyCMeansOptions&lt;double&gt;()));
///
/// var result = builder.Build(dataMatrix, labels);
/// var predictions = result.Predict(newData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("FCM: The Fuzzy c-Means Clustering Algorithm", "https://doi.org/10.1016/0098-3004(84)90020-7", Year = 1984, Authors = "James C. Bezdek, Robert Ehrlich, William Full")]
public partial class FuzzyCMeans<T> : ClusteringBase<T>, ITrainingNoticeSource
{
    private readonly FuzzyCMeansOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.FittedParameter]
    [AiDotNet.Attributes.TrainingRows]
    private Matrix<T> _membershipMatrix = new Matrix<T>(0, 0);
    private int _numIterations;
    private bool _notConverged;
    private double _partitionCoefficient;

    /// <summary>
    /// Initializes a new FuzzyCMeans instance.
    /// </summary>
    /// <param name="options">The FCM options.</param>
    public FuzzyCMeans(FuzzyCMeansOptions<T>? options = null)
        : base(options ?? new FuzzyCMeansOptions<T>())
    {
        _options = (FuzzyCMeansOptions<T>)Options;
        OptionsGiven = options is not null;
    }

    /// <inheritdoc/>
    private protected override string OptionsNeededAfterLoading => "Fuzziness";

    /// <summary>
    /// Gets the membership matrix (n_samples x n_clusters).
    /// </summary>
    /// <remarks>
    /// Each row sums to 1. membershipMatrix[i, k] is the degree to which
    /// point i belongs to cluster k. Reading it after loading from a file throws unless
    /// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> was set, because rows can be worked out from their memberships and
    /// the centers; <see cref="PredictMembership"/> computes it again from the rows.
    /// </remarks>
    /// <exception cref="InvalidOperationException">The model was loaded from a file that leaves the memberships out.</exception>
    public Matrix<T> MembershipMatrix => IsTrained && _membershipMatrix.Rows == 0
        ? throw new InvalidOperationException(
            "The model has no memberships. Saved files leave them out unless SaveTrainingRows in the model's options, or " +
            "ModelSaveOptions.IncludeTrainingData for a saved result, was set. PredictMembership computes them for given rows.")
        : _membershipMatrix.Clone();

    /// <summary>
    /// Gets how often the kept start updated the centers.
    /// </summary>
    public int NumIterations => _numIterations;

    /// <summary>
    /// Gets the mean over the training rows of their squared memberships, added up over the clusters. It is 1 for clusters
    /// without overlap and 1/k if every row belongs equally to all k clusters.
    /// </summary>
    public double PartitionCoefficient => _partitionCoefficient;

    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices => _notConverged
        ? new[] { $"FuzzyCMeans did not converge in {_numIterations} iterations. Increase MaxIterations or Tolerance." }
        : Array.Empty<string>();

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (FuzzyCMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows, d = x.Columns, k = _options.NumClusters;
        ValidateFit(n, d);
        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "Input data contains NaN or Infinity values.");
        NumFeatures = d;
        NumClusters = k;
        var random = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        // The objective sum_i sum_c u_ic^m d(x_i, c_c)^2 has several minima, and the random initial memberships decide which
        // one is found. The start with the lowest objective is kept (issue #2884).
        int starts = _options.InitialMemberships is null ? _options.NumInitializations ?? 10 : 1;
        double least = double.PositiveInfinity;
        double[]? memberships = null, centers = null;
        for (int start = 0; start < starts; start++)
        {
            var fit = Fit(rows, InitialMemberships(n, k, random), n, d);
            if (memberships is not null && !(fit.Objective < least)) continue;
            (memberships, centers, least) = (fit.Memberships, fit.Centers, fit.Objective);
            _numIterations = fit.Iterations;
            _notConverged = !fit.Converged;
        }

        if (memberships is null || centers is null) throw new InvalidOperationException("No start was run.");
        _membershipMatrix = HostDoubles.ToMatrix<T>(memberships, n, k);
        _partitionCoefficient = memberships.Sum(membership => membership * membership) / n;
        ClusterCenters = HostDoubles.ToMatrix<T>(centers, k, d);

        // Assign hard labels based on maximum membership (first one on ties)
        var labels = new int[n];
        for (int i = 0; i < n; i++)
        {
            for (int c = 1; c < k; c++)
            {
                if (memberships[i * k + c] > memberships[i * k + labels[i]]) labels[i] = c;
            }
        }

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        IsTrained = true;
    }

    private const double MachineEpsilon = 2.220446049250313e-16;

    private void ValidateFit(int n, int d)
    {
        int k = _options.NumClusters;
        if (n == 0 || d == 0) throw new ArgumentException("Fuzzy c-means needs at least one row and one column.");
        if (k < 1 || k > n) throw new ArgumentException($"NumClusters must be between 1 and the number of rows ({n}), not {k}.");
        if (_options.MaxIterations < 1) throw new ArgumentException($"MaxIterations must be at least 1, not {_options.MaxIterations}.");
        if (!(_options.Tolerance >= 0)) throw new ArgumentException($"Tolerance must be zero or more, not {_options.Tolerance}.");
        if (_options.NumInitializations is < 1)
        {
            throw new ArgumentException($"NumInitializations must be at least 1, not {_options.NumInitializations}.");
        }

        if (_options.InitialMemberships is { } given && (given.Rows != n || given.Columns != k))
        {
            throw new ArgumentException($"InitialMemberships must have {n} rows and {k} columns, not {given.Rows}x{given.Columns}.");
        }
    }

    private double[] InitialMemberships(int n, int k, Random random)
    {
        if (_options.InitialMemberships is { } given)
        {
            var values = HostDoubles.Of(given);
            HostDoubles.RequireFinite(values, "InitialMemberships contains NaN or Infinity values.");
            if (values.Any(value => value < 0)) throw new ArgumentException("InitialMemberships must not be negative.");
            return values;
        }

        var memberships = new double[n * k];
        for (int i = 0; i < memberships.Length; i++) memberships[i] = random.NextDouble();
        return memberships;
    }

    // The steps are those of scikit-fuzzy's cmeans, which keeps every membership and distance above zero.
    private (double[] Memberships, double[] Centers, double Objective, int Iterations, bool Converged) Fit(
        double[] rows, double[] memberships, int n, int d)
    {
        int k = _options.NumClusters;
        double m = _options.Fuzziness;
        var distance = ClusterRowDistances.Between(_options.DistanceMetric, d);
        var centers = new double[k * d];
        var weights = new double[n * k];
        var distances = new double[n * k];
        for (int iteration = 1; ; iteration++)
        {
            for (int i = 0; i < n; i++)
            {
                double sum = 0;
                for (int c = 0; c < k; c++) sum += memberships[i * k + c] = Math.Max(memberships[i * k + c], MachineEpsilon);
                for (int c = 0; c < k; c++)
                {
                    double membership = memberships[i * k + c] = Math.Max(memberships[i * k + c] / sum, MachineEpsilon);
                    weights[i * k + c] = m == 2 ? membership * membership : Math.Pow(membership, m);
                }
            }

            Array.Clear(centers, 0, centers.Length);
            Parallel.For(0, k, c =>
            {
                double total = 0;
                var center = new double[d];
                for (int i = 0; i < n; i++)
                {
                    double weight = weights[i * k + c];
                    total += weight;
                    for (int f = 0; f < d; f++) center[f] += weight * rows[i * d + f];
                }

                for (int f = 0; f < d; f++) centers[c * d + f] = center[f] / total;
            });

            var updated = new double[n * k];
            Parallel.For(0, n, i =>
            {
                for (int c = 0; c < k; c++) distances[i * k + c] = Math.Max(distance(rows, i * d, centers, c * d), MachineEpsilon);
                Memberships(distances, updated, i * k, k, m);
            });

            double objective = 0, change = 0;
            for (int i = 0; i < updated.Length; i++)
            {
                objective += weights[i] * distances[i] * distances[i];
                double difference = updated[i] - memberships[i];
                change += difference * difference;
            }

            memberships = updated;
            bool converged = Math.Sqrt(change) < _options.Tolerance;
            if (converged || iteration == _options.MaxIterations) return (memberships, centers, objective, iteration, converged);
        }
    }

    // u_c = d_c^(-2 / (m - 1)), scaled to a sum of 1 for the row.
    private static void Memberships(double[] distances, double[] memberships, int start, int k, double m)
    {
        double least = double.PositiveInfinity, sum = 0;
        for (int c = 0; c < k; c++) least = Math.Min(least, distances[start + c]);
        for (int c = 0; c < k; c++)
        {
            double ratio = least / distances[start + c];
            sum += memberships[start + c] = m == 2 ? ratio * ratio : Math.Pow(ratio, 2 / (m - 1));
        }

        for (int c = 0; c < k; c++) memberships[start + c] /= sum;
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

    /// <summary>
    /// Predicts soft cluster memberships for new data.
    /// </summary>
    /// <param name="x">The data matrix.</param>
    /// <returns>Membership matrix (n_samples x n_clusters).</returns>
    public Matrix<T> PredictMembership(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        if (ClusterCenters is null) throw new InvalidOperationException("The model has no cluster centers. Train it first.");
        int n = x.Rows, d = x.Columns, k = ClusterCenters.Rows;
        double[] rows = HostDoubles.Of(x), centers = HostDoubles.Of(ClusterCenters);
        var distance = ClusterRowDistances.Between(_options.DistanceMetric, d);
        var distances = new double[n * k];
        var memberships = new double[n * k];
        Parallel.For(0, n, i =>
        {
            for (int c = 0; c < k; c++) distances[i * k + c] = Math.Max(distance(rows, i * d, centers, c * d), MachineEpsilon);
            Memberships(distances, memberships, i * k, k, _options.Fuzziness);
        });
        return HostDoubles.ToMatrix<T>(memberships, n, k);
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
}
