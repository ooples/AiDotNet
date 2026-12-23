using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.AutoK;

/// <summary>
/// G-Means clustering with automatic K determination using Gaussian tests.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// G-Means tests whether data in each cluster comes from a Gaussian distribution.
/// If not, the cluster is split.
/// </para>
/// <para>
/// Algorithm (Hamerly and Elkan 2003):
/// 1. Start with <see cref="GMeansOptions{T}.MinClusters"/> clusters, by default one with all rows
/// 2. Run k-means with two centers on each cluster, starting on both sides of its mean along the first principal component
/// 3. Project the rows on the line between the two centers and test them with the Anderson-Darling test
/// 4. Keep both centers if the projection is not Gaussian
/// 5. Run k-means on all rows from the new centers, and repeat until no cluster is split
/// </para>
/// <para>
/// Clusters with fewer than 8 rows are not split, because the critical values of the test do not hold for them.
/// </para>
/// <para><b>For Beginners:</b> G-Means assumes good clusters are Gaussian.
///
/// A Gaussian distribution is the famous "bell curve":
/// - Most points near the center
/// - Fewer points as you go farther out
/// - Symmetric left and right
///
/// If a cluster doesn't look like a bell curve:
/// - It might contain multiple groups
/// - Split it into two and check again
///
/// This works well when true clusters are roughly Gaussian.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GMeans&lt;double&gt;(new GMeansOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Learning the k in k-means", "https://proceedings.neurips.cc/paper/2003/hash/234833147b97bb6aed53a8f4f1c7a7d8-Abstract.html", Year = 2004, Authors = "Greg Hamerly, Charles Elkan")]
public partial class GMeans<T> : ClusteringBase<T>
{
    private readonly GMeansOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <inheritdoc/>
    private protected override bool UsesDistanceMetric => false;

    /// <summary>
    /// Initializes a new GMeans instance.
    /// </summary>
    /// <param name="options">The GMeans options.</param>
    public GMeans(GMeansOptions<T>? options = null)
        : base(options ??= new GMeansOptions<T>())
    {
        _options = options;
    }

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (GMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows, d = x.Columns;
        ValidateFit(n);
        var values = HostDoubles.Of(x);
        HostDoubles.RequireFinite(values, "Input data contains NaN or Infinity values.");
        NumFeatures = d;
        FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        var rows = HostDoubles.ToMatrix<double>(values, n, d);
        var all = Cluster(rows, _options.MinClusters, null, seed);
        while (true)
        {
            var (centers, labels) = (Centers(all), ClusteringTensorOps.ToIntArray(all.Labels ?? new Vector<double>(n)));
            var next = new List<Vector<double>>();
            for (int cluster = 0; cluster < centers.Rows; cluster++)
            {
                var members = Enumerable.Range(0, n).Where(row => labels[row] == cluster).ToArray();
                var parts = next.Count + centers.Rows - cluster < _options.MaxClusters
                    ? Split(ClusteringTensorOps.SelectRows(rows, members), seed)
                    : null;
                if (parts is null) next.Add(centers.GetRow(cluster));
                else next.AddRange(new[] { parts.GetRow(0), parts.GetRow(1) });
            }

            if (next.Count == centers.Rows) break;
            all = Cluster(rows, next.Count, Matrix<double>.FromRows(next.Cast<IEnumerable<double>>().ToArray()), seed);
        }

        NumClusters = Centers(all).Rows;
        ClusterCenters = HostDoubles.ToMatrix<T>(HostDoubles.Of(Centers(all)), NumClusters, d);
        Labels = ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.ToIntArray(all.Labels ?? new Vector<double>(n)));
        Inertia = NumOps.FromDouble(all.Inertia);
        IsTrained = true;
    }

    private void ValidateFit(int n)
    {
        if (_options.MinClusters < 1 || _options.MinClusters > n)
        {
            throw new ArgumentException($"MinClusters must be between 1 and the number of rows ({n}), not {_options.MinClusters}.");
        }

        if (_options.MaxClusters < _options.MinClusters)
        {
            throw new ArgumentException($"MaxClusters ({_options.MaxClusters}) must not be below MinClusters ({_options.MinClusters}).");
        }

        if (!(_options.SignificanceLevel > 0 && _options.SignificanceLevel < 1))
        {
            throw new ArgumentException($"SignificanceLevel must be above 0 and below 1, not {_options.SignificanceLevel}.");
        }
    }

    private KMeans<double> Cluster(Matrix<double> rows, int clusters, Matrix<double>? centers, int seed)
    {
        var model = new KMeans<double>(new KMeansOptions<double>
        {
            NumClusters = clusters, InitialCenters = centers, NumInitializations = _options.NumInitializations ?? 10,
            MaxIterations = _options.MaxIterations, Tolerance = _options.Tolerance, Seed = seed
        });
        model.Train(rows);
        return model;
    }

    private static Matrix<double> Centers(KMeans<double> model)
        => model.ClusterCenters ?? throw new InvalidOperationException("k-means returned no centers.");

    // The two centers that replace a cluster, or null if its rows look Gaussian.
    private Matrix<double>? Split(Matrix<double> rows, int seed)
    {
        const int FewestRows = 8;
        int n = rows.Rows, d = rows.Columns;
        if (n < FewestRows) return null;

        var mean = ClusteringTensorOps.ColumnMeans(rows);
        var centered = Tensor<double>.FromMatrix(ClusteringTensorOps.SubtractRow(rows, mean).ToMatrix());
        var (_, singular, directions) = LinalgDispatch<double>.Svd(centered, fullMatrices: false);
        double variance = singular[0] * singular[0] / n;
        if (!(variance > 0)) return null; // all rows are equal

        // The start of the paper: the mean plus and minus the first principal component times sqrt(2 * variance / pi). The
        // component points to the side where its largest entry is positive, so the numbers of the clusters do not vary.
        int largest = 0;
        for (int c = 1; c < d; c++)
        {
            if (Math.Abs(directions[0, c]) > Math.Abs(directions[0, largest])) largest = c;
        }

        double offset = Math.Sqrt(2 * variance / Math.PI) * (directions[0, largest] < 0 ? -1 : 1);
        var start = new Matrix<double>(2, d);
        for (int c = 0; c < d; c++)
        {
            start[0, c] = mean[c] - offset * directions[0, c];
            start[1, c] = mean[c] + offset * directions[0, c];
        }

        var centers = Centers(Cluster(rows, 2, start, seed));
        var projected = new double[n];
        for (int row = 0; row < n; row++)
        {
            for (int c = 0; c < d; c++) projected[row] += rows[row, c] * (centers[0, c] - centers[1, c]);
        }

        return AndersonDarling(projected) > CriticalValue(_options.SignificanceLevel) ? centers : null;
    }

    /// <summary>
    /// The Anderson-Darling statistic of values against a normal distribution with their mean and standard deviation, with the
    /// correction for the number of values that the paper uses.
    /// </summary>
    internal static double AndersonDarling(double[] values)
    {
        int n = values.Length;
        double mean = values.Average();
        double deviation = Math.Sqrt(values.Sum(value => (value - mean) * (value - mean)) / (n - 1));
        if (!(deviation > 0)) return 0;
        var sorted = values.Select(value => (value - mean) / deviation).OrderBy(value => value).ToArray();
        double sum = 0;
        for (int i = 0; i < n; i++)
        {
            // 1 - F(z) is calculated as F(-z), which does not lose its digits for large z.
            sum += (2 * i + 1) * (Math.Log(StatisticalSpecialFunctions.NormalCdf(sorted[i]))
                + Math.Log(StatisticalSpecialFunctions.NormalCdf(-sorted[n - 1 - i])));
        }

        return (-n - sum / n) * (1 + 4.0 / n - 25.0 / ((double)n * n));
    }

    /// <summary>
    /// The critical value of the statistic: Stephens' table, and 1.8692 for 0.0001 from the paper. Values in between are
    /// interpolated in the logarithm of the level, in which the table is almost a straight line.
    /// </summary>
    internal static double CriticalValue(double level)
    {
        double[] levels = { 0.15, 0.10, 0.05, 0.025, 0.01, 0.0001 };
        double[] critical = { 0.576, 0.656, 0.787, 0.918, 1.092, 1.8692 };
        int upper = 1;
        while (upper < levels.Length - 1 && level < levels[upper]) upper++;
        double position = Math.Log(level / levels[upper - 1]) / Math.Log(levels[upper] / levels[upper - 1]);
        return Math.Max(0, critical[upper - 1] + position * (critical[upper] - critical[upper - 1]));
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();
        if (ClusterCenters is null) throw new InvalidOperationException("The model has no cluster centers. Train it first.");
        if (x.Columns != ClusterCenters.Columns)
        {
            throw new ArgumentException(
                $"Input has {x.Columns} features but model was trained with {ClusterCenters.Columns} features.");
        }

        return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.NearestCenters(new EuclideanDistance<T>(), x, ClusterCenters));
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }
}
