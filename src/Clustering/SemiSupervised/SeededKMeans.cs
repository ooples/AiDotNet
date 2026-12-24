using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.SemiSupervised;

/// <summary>
/// Seeded K-Means implementation with labeled initialization points.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Seeded K-Means uses pre-labeled data points to initialize cluster centers.
/// Instead of random initialization, it computes initial centers from known
/// cluster assignments, then proceeds with standard K-Means iterations.
/// </para>
/// <para>
/// Algorithm:
/// 1. Group seed points by their labels
/// 2. Compute initial centers as mean of each seed group
/// 3. Run standard K-Means from these initial centers
/// 4. Optionally constrain seed points to stay in original clusters
/// </para>
/// <para><b>For Beginners:</b> This is K-Means with a "head start."
///
/// Instead of guessing where clusters might be:
/// - You provide example points with known labels
/// - The algorithm learns where each cluster should be
/// - Then it clusters the rest of the data
///
/// Example: Classifying news articles
/// - Manually label 20 articles as "sports", "politics", "tech"
/// - Seeded K-Means learns what each category looks like
/// - Then automatically categorizes 10,000 more articles
///
/// Benefits:
/// - Better initialization = better results
/// - Incorporates domain knowledge
/// - Helps when random init gives poor results
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for seeded K-Means clustering
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SeededKMeans&lt;double&gt;(new SeededKMeansOptions&lt;double&gt;()));
///
/// var result = builder.Build(dataMatrix, labels);
/// var predictions = result.Predict(newData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Seeded Region Growing", "https://doi.org/10.1109/34.295913", Year = 2000, Authors = "Sugato Basu, Arindam Banerjee, Raymond Mooney")]
public partial class SeededKMeans<T> : ClusteringBase<T>
{
    private readonly SeededKMeansOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Initializes a new Seeded K-Means instance.
    /// </summary>
    /// <param name="options">The Seeded K-Means options.</param>
    public SeededKMeans(SeededKMeansOptions<T>? options = null)
        : base(options ??= new SeededKMeansOptions<T>())
    {
        _options = options;
    }

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (SeededKMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows, d = x.Columns;
        var seeds = _options.Seeds ?? new Dictionary<int, int>();
        int k = _options.NumClusters > 0 ? _options.NumClusters : seeds.Count > 0 ? seeds.Values.Max() + 1 : 3;
        ValidateFit(seeds, n, k);
        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "Input data contains NaN or Infinity values.");
        NumFeatures = d;
        NumClusters = k;
        var random = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        // k-means' stopping rule: the centers moved less than the tolerance times the mean variance of the columns.
        double tolerance = _options.Tolerance * MeanVariance(rows, n, d);
        bool everyClusterHasASeed = Enumerable.Range(0, k).All(seeds.ContainsValue);
        int starts = everyClusterHasASeed ? 1 : _options.NumInitializations ?? 1;
        double least = double.PositiveInfinity;
        for (int start = 0; start < starts; start++)
        {
            var (centers, labels, inertia) = Fit(x, rows, seeds, InitialCenters(rows, seeds, n, d, k, random), tolerance);
            if (start > 0 && !(inertia < least)) continue;
            least = inertia;
            ClusterCenters = centers;
            Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        }

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        Inertia = NumOps.FromDouble(least);
        IsTrained = true;
    }

    private void ValidateFit(Dictionary<int, int> seeds, int n, int k)
    {
        if (k > n) throw new ArgumentException($"There are {k} clusters but only {n} rows.");
        if (_options.MaxIterations < 1) throw new ArgumentException($"MaxIterations must be at least 1, not {_options.MaxIterations}.");
        if (!(_options.Tolerance >= 0)) throw new ArgumentException($"Tolerance must be zero or more, not {_options.Tolerance}.");
        if (_options.NumInitializations is < 1)
        {
            throw new ArgumentException($"NumInitializations must be at least 1, not {_options.NumInitializations}.");
        }

        foreach (var seed in seeds)
        {
            if (seed.Key < 0 || seed.Key >= n) throw new ArgumentException($"Seeds has row {seed.Key}, but the rows go from 0 to {n - 1}.");
            if (seed.Value < 0 || seed.Value >= k)
            {
                throw new ArgumentException($"Seeds puts row {seed.Key} in cluster {seed.Value}, but the clusters go from 0 to {k - 1}.");
            }
        }
    }

    private static double MeanVariance(double[] rows, int n, int d)
    {
        double total = 0;
        for (int c = 0; c < d; c++)
        {
            double mean = 0, squares = 0;
            for (int i = 0; i < n; i++) mean += rows[i * d + c];
            mean /= n;
            for (int i = 0; i < n; i++) squares += (rows[i * d + c] - mean) * (rows[i * d + c] - mean);
            total += squares / n;
        }

        return total / d;
    }

    // The mean of each cluster's seeds, and a random row without a seed for the clusters that have none.
    private static double[] InitialCenters(double[] rows, Dictionary<int, int> seeds, int n, int d, int k, Random random)
    {
        var labels = Enumerable.Range(0, n).Select(row => seeds.TryGetValue(row, out int cluster) ? cluster : -1).ToArray();
        var centers = Means(rows, labels, new double[k * d], d, k, out var counts);
        var free = Enumerable.Range(0, n).Where(row => labels[row] < 0).ToList();
        for (int cluster = 0; cluster < k; cluster++)
        {
            if (counts[cluster] > 0) continue;
            int row;
            if (free.Count == 0)
            {
                row = random.Next(n);
            }
            else
            {
                int position = random.Next(free.Count);
                row = free[position];
                free.RemoveAt(position);
            }

            Array.Copy(rows, row * d, centers, cluster * d, d);
        }

        return centers;
    }

    // The mean of each cluster's rows. An empty cluster keeps its center.
    private static double[] Means(double[] rows, int[] labels, double[] centers, int d, int k, out int[] counts)
    {
        var means = new double[k * d];
        counts = new int[k];
        for (int i = 0; i < labels.Length; i++)
        {
            if (labels[i] < 0) continue;
            counts[labels[i]]++;
            for (int c = 0; c < d; c++) means[labels[i] * d + c] += rows[i * d + c];
        }

        for (int cluster = 0; cluster < k; cluster++)
        {
            for (int c = 0; c < d; c++)
            {
                means[cluster * d + c] = counts[cluster] > 0 ? means[cluster * d + c] / counts[cluster] : centers[cluster * d + c];
            }
        }

        return means;
    }

    private (Matrix<T> Centers, int[] Labels, double Inertia) Fit(
        Matrix<T> x, double[] rows, Dictionary<int, int> seeds, double[] centers, double tolerance)
    {
        int n = x.Rows, d = x.Columns, k = NumClusters;
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        int[] Assign(double[] to)
        {
            var nearest = ClusteringTensorOps.NearestCenters(metric, x, HostDoubles.ToMatrix<T>(to, k, d));
            if (_options.ConstrainSeeds)
            {
                foreach (var seed in seeds) nearest[seed.Key] = seed.Value;
            }

            return nearest;
        }

        int[]? labels = null;
        for (int iteration = 0; iteration < _options.MaxIterations; iteration++)
        {
            var assigned = Assign(centers);
            var updated = Means(rows, assigned, centers, d, k, out _);
            double moved = 0;
            for (int i = 0; i < updated.Length; i++) moved += (updated[i] - centers[i]) * (updated[i] - centers[i]);
            bool same = labels is not null && labels.SequenceEqual(assigned);
            (centers, labels) = (updated, assigned);
            if (same || moved <= tolerance) break;
        }

        // The labels fit the final centers, so Predict returns them for the training rows (except for constrained seeds).
        labels = Assign(centers);
        var between = ClusterRowDistances.Between(_options.DistanceMetric, d);
        double inertia = Enumerable.Range(0, n).Sum(i => Math.Pow(between(rows, i * d, centers, labels[i] * d), 2));
        return (HostDoubles.ToMatrix<T>(centers, k, d), labels, inertia);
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
}
