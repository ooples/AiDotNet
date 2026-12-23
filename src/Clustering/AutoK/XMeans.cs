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
/// X-Means clustering with automatic K determination using BIC.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// X-Means iteratively applies K-Means and decides whether to split clusters
/// based on the Bayesian Information Criterion (BIC). It automatically
/// determines the optimal number of clusters.
/// </para>
/// <para>
/// Algorithm:
/// 1. Run K-Means with initial K
/// 2. For each cluster, try splitting into two
/// 3. Compare BIC of parent vs children
/// 4. Accept split if BIC improves
/// 5. Repeat until no splits improve or max K reached
/// </para>
/// <para><b>For Beginners:</b> X-Means is K-Means that chooses K for you.
///
/// Instead of guessing the right number of clusters:
/// - Start small (e.g., K=2)
/// - Try splitting each cluster
/// - Keep splits that make statistical sense
/// - Stop when splitting doesn't help
///
/// BIC tells us when a split is worthwhile:
/// - Lower BIC = better model
/// - Splitting adds complexity (penalized)
/// - Only split if the fit improvement outweighs the penalty
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new XMeans&lt;double&gt;(new XMeansOptions&lt;double&gt;()))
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
[ResearchPaper("X-means: Extending K-means with Efficient Estimation of the Number of Clusters", "https://www.cs.cmu.edu/~dpelleg/download/xmeans.pdf", Year = 2000, Authors = "Dan Pelleg, Andrew Moore")]
public partial class XMeans<T> : ClusteringBase<T>
{
    private readonly XMeansOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <inheritdoc/>
    private protected override bool UsesDistanceMetric => false;

    private T _bic;


    /// <summary>
    /// Initializes a new XMeans instance.
    /// </summary>
    /// <param name="options">The XMeans options.</param>
    public XMeans(XMeansOptions<T>? options = null)
        : base(options ??= new XMeansOptions<T>())
    {
        _bic = NumOps.Zero;
        _options = options;
    }

    /// <summary>
    /// Gets the final model's information-criterion score in Pelleg and Moore's form (a log-likelihood minus the
    /// penalty; higher is better).
    /// </summary>
    public T BIC => _bic;

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (XMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows;
        int d = x.Columns;
        NumFeatures = d;
        if (_options.MinClusters < 1 || _options.MinClusters > n)
        {
            throw new ArgumentException($"MinClusters must be between 1 and the number of rows ({n}), not {_options.MinClusters}.");
        }

        int maxClusters = _options.MaxClusters;
        if (maxClusters < _options.MinClusters)
        {
            throw new ArgumentException($"MaxClusters ({maxClusters}) must not be below MinClusters ({_options.MinClusters}).");
        }

        var rand = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        // X-means (Pelleg and Moore 2000, as pyclustering runs it): k-means on all the data from the current centers
        // (Improve-Params), then each cluster is split in two by a local 2-means and keeps the split when the children
        // score better than the parent (Improve-Structure); repeated until no cluster splits or MaxClusters is reached,
        // and the centers are refined by k-means once more
        var start = new KMeans<T>(new KMeansOptions<T>
        {
            NumClusters = _options.MinClusters,
            NumInitializations = _options.NumInitializations ?? 1,
            MaxIterations = _options.MaxIterations,
            Seed = rand.Next()
        });
        start.Train(x);
        var centers = start.ClusterCenters ?? new Matrix<T>(0, d);
        int[] labels;
        while (true)
        {
            (labels, centers) = RefineCenters(x, centers);
            int k = centers.Rows;
            if (k > maxClusters) break;

            var allocated = new List<Vector<T>>();
            int free = maxClusters - k;
            for (int c = 0; c < k; c++)
            {
                var members = Enumerable.Range(0, n).Where(i => labels[i] == c).ToArray();
                var parent = centers.GetRow(c);
                if (members.Length < 2)
                {
                    allocated.Add(parent);
                    continue;
                }

                var local = ClusteringTensorOps.SelectRows(x, members);
                var split = new KMeans<T>(new KMeansOptions<T>
                {
                    NumClusters = 2,
                    NumInitializations = _options.NumInitializations ?? 1,
                    MaxIterations = _options.MaxIterations,
                    Seed = rand.Next()
                });
                split.Train(local);
                var childCenters = split.ClusterCenters ?? new Matrix<T>(0, d);
                var childLabels = ClusteringTensorOps.ToIntArray(split.Labels ?? new Vector<T>(members.Length));
                if (childCenters.Rows < 2 || childLabels.Distinct().Count() < 2)
                {
                    allocated.Add(parent);
                    continue;
                }

                double parentScore = Score(local, new int[members.Length], Tensor<T>.FromVector(parent, new[] { 1, d }).ToMatrix());
                double childScore = Score(local, childLabels, childCenters);
                if (parentScore < childScore && free > 0)
                {
                    allocated.Add(childCenters.GetRow(0));
                    allocated.Add(childCenters.GetRow(1));
                    free--;
                }
                else
                {
                    allocated.Add(parent);
                }
            }

            if (allocated.Count == k) break;
            centers = Matrix<T>.FromRows(allocated.Cast<IEnumerable<T>>().ToArray());
        }

        (labels, centers) = RefineCenters(x, centers);
        NumClusters = centers.Rows;
        ClusterCenters = centers;
        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        _bic = NumOps.FromDouble(Score(x, labels, centers));
        IsTrained = true;
    }

    /// <summary>Lloyd's k-means on all the data from the given centers; empty clusters are dropped.</summary>
    private (int[] Labels, Matrix<T> Centers) RefineCenters(Matrix<T> x, Matrix<T> centers)
    {
        int n = x.Rows, k = centers.Rows;
        var labels = ClusteringTensorOps.ArgMinRows(ClusteringTensorOps.SquaredDistances(x, centers));
        double tolerance = _options.Tolerance;
        for (int iter = 0; iter < _options.MaxIterations; iter++)
        {
            var means = ClusteringTensorOps.ClusterMeans(Tensor<T>.FromMatrix(x), labels, k, out var counts);
            var updated = ClusteringTensorOps.RowsWherePositive(counts, means, centers);
            double shift = NumOps.ToDouble(ClusteringTensorOps.MaxOrZero(
                ClusteringTensorOps.RowSquaredEuclidean(Tensor<T>.FromMatrix(updated), Tensor<T>.FromMatrix(centers)).ToVector()));
            centers = updated;
            labels = ClusteringTensorOps.ArgMinRows(ClusteringTensorOps.SquaredDistances(x, centers));
            if (shift < tolerance) break;
        }

        // Drop clusters that ended empty, renumbering the rest in order
        var used = labels.Distinct().OrderBy(c => c).ToArray();
        if (used.Length < k)
        {
            var renumber = new Dictionary<int, int>();
            for (int i = 0; i < used.Length; i++) renumber[used[i]] = i;
            labels = labels.Select(c => renumber[c]).ToArray();
            centers = ClusteringTensorOps.SelectRows(centers, used);
        }

        return (labels, centers);
    }

    /// <summary>
    /// The splitting score of a set of clusters (higher is better), as pyclustering computes it: with the pooled
    /// spherical variance s = sum of squared distances to the centers / (N - K) and p = (K - 1) + d K + 1 free
    /// parameters, the sum over clusters of n ln n - n ln N - n/2 ln 2 pi - n d/2 ln s - (n - K)/2 minus a penalty of
    /// p/2 ln N (BIC, Pelleg and Moore 2000) or p (AIC) per cluster.
    /// </summary>
    private double Score(Matrix<T> data, int[] labels, Matrix<T> centers)
    {
        int k = centers.Rows, total = labels.Length, d = data.Columns;
        if (total - k <= 0) return double.NegativeInfinity;

        double variance = NumOps.ToDouble(ClusteringTensorOps.Inertia(data, labels, centers)) / (total - k);
        double varianceTerm = variance <= 0 ? double.NegativeInfinity : d * 0.5 * Math.Log(variance);
        int parameters = (k - 1) + d * k + 1;
        double penalty = _options.Criterion == InformationCriterion.BIC ? parameters * 0.5 * Math.Log(total) : parameters;
        var sizes = ClusteringTensorOps.CountIds(labels, k);
        double score = 0;
        foreach (int size in sizes)
        {
            if (size == 0) continue;
            score += size * Math.Log(size) - size * Math.Log(total) - size * 0.5 * Math.Log(2.0 * Math.PI)
                - size * varianceTerm - (size - k) * 0.5 - penalty;
        }

        return score;
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        int k = ClusterCenters is null ? 0 : Math.Min(NumClusters, ClusterCenters.Rows);
        if (ClusterCenters is null || k <= 0)
        {
            return new Vector<T>(x.Rows);
        }

        var metric = new EuclideanDistance<T>();
        var centers = ClusterCenters.Rows == k ? ClusterCenters : ClusterCenters.GetSubMatrix(0, 0, k, ClusterCenters.Columns);
        return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.NearestCenters(metric, x, centers));
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }
}
