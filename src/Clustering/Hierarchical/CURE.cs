using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.Hierarchical;

/// <summary>
/// CURE (Clustering Using REpresentatives) hierarchical clustering algorithm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CURE is an agglomerative hierarchical clustering algorithm that uses multiple
/// representative points per cluster to better capture non-spherical cluster shapes.
/// Representatives are shrunk toward the cluster center to reduce sensitivity to outliers.
/// </para>
/// <para>
/// Algorithm steps:
/// 1. Start with each point as its own cluster
/// 2. Select representative points for each cluster (well-scattered)
/// 3. Shrink representatives toward cluster center
/// 4. Find and merge the two clusters with closest representatives
/// 5. Repeat until desired number of clusters is reached
/// 6. On the way, leave out rows that stay alone or in very small groups (<see cref="CUREOptions{T}.RemoveOutliers"/>)
/// </para>
/// <para><b>For Beginners:</b> CURE finds clusters that aren't round:
///
/// Traditional clustering (like K-Means) assumes round clusters.
/// But real data often has:
/// - Banana-shaped clusters
/// - Spiral clusters
/// - Elongated clusters
///
/// CURE solves this by:
/// 1. Using multiple "marker" points per cluster, not just one center
/// 2. Placing these markers throughout the cluster
/// 3. Measuring cluster similarity by comparing markers
///
/// This way, two banana-shaped clusters can be recognized as separate,
/// even if their centers are close together!
/// </para>
/// <para><b>Privacy:</b> a saved file leaves the training rows out unless
/// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set. The points that
/// <see cref="ClusteringOptions{T}.PredictionRule"/> assigns rows by are saved, and one can be equal to a training row. For
/// sensitive data use <see cref="ClusterPredictionRule.NearestCenter"/>, which saves only the centers. With
/// the default rule the file also has the representatives, and the rows they came from can be computed from them.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new CURE&lt;double&gt;(new CUREOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // one cluster index per row
/// var assignments = result.Predict(dataMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("CURE: An Efficient Clustering Algorithm for Large Databases", "https://doi.org/10.1145/276304.276312", Year = 1998, Authors = "Sudipto Guha, Rajeev Rastogi, Kyuseok Shim")]
public partial class CURE<T> : ClusteringBase<T>, ITrainingNoticeSource
{
    private readonly CUREOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private Matrix<T>? _representatives;
    private int[]? _owners; // the cluster of each representative
    private int _removedRows;

    // Only in files of releases up to 0.236; loading takes the representatives out of it.
    private List<CureCluster>? _clusters;

    private class CureCluster
    {
        public List<int> Points { get; set; } = new List<int>();
        public Vector<T> Center { get; set; } = new Vector<T>(0);
        public Matrix<T> Representatives { get; set; } = new Matrix<T>(0, 0);
    }

    /// <summary>
    /// Initializes a new CURE instance.
    /// </summary>
    /// <param name="options">The CURE configuration options.</param>
    public CURE(CUREOptions<T>? options = null)
        : base(options ??= new CUREOptions<T>())
    {
        _options = options;
        NumClusters = _options.NumClusters;
    }

    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices => _removedRows == 0
        ? Array.Empty<string>()
        : new[]
        {
            $"CURE removed {_removedRows} {(_removedRows == 1 ? "row" : "rows")} as outliers while merging. They have the label of " +
            "the nearest cluster. Set RemoveOutliers to false to keep every row in the merging."
        };

    /// <inheritdoc />
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc />
    private protected override void RegisterOlderFiles(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        ClearInOlderFiles(state, "CURE._representatives", () => (_representatives, _owners) = (null, null));
        state.ResetWhenAbsent("CURE._clusters", () => _clusters = null);
        state.DeclareLayoutVersion("CURE.Layout", 1, _ => TakeRepresentatives());
    }

    private void TakeRepresentatives()
    {
        if (_clusters is not { Count: > 0 } clusters) return;
        _clusters = null;
        _owners = clusters.SelectMany((cluster, index) => Enumerable.Repeat(index, cluster.Representatives.Rows)).ToArray();
        _representatives = Matrix<T>.FromRows(clusters.SelectMany(cluster => Enumerable.Range(0, cluster.Representatives.Rows)
            .Select(row => (IEnumerable<T>)cluster.Representatives.GetRow(row))).ToArray());
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (CURE<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows, d = x.Columns;
        ValidateFit(n, d);
        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "Input data contains NaN or Infinity values.");
        NumFeatures = d;
        RetainLabelledTrainingRows(x);

        var random = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;
        var merger = new CureMerger(rows, d, _options.NumRepresentatives, _options.ShrinkFactor, ClusterRowDistances.Between(_options.DistanceMetric, d));
        var sample = Sample(n, random);
        var clusters = Cluster(merger, sample);
        _removedRows = sample.Length - clusters.Sum(cluster => cluster.Rows.Length);

        // Clusters are numbered by their first row.
        clusters = clusters.OrderBy(cluster => cluster.Rows.Min()).ToList();
        NumClusters = clusters.Count;
        _owners = clusters.SelectMany((cluster, index) => Enumerable.Repeat(index, cluster.Representatives.Length / d)).ToArray();
        _representatives = HostDoubles.ToMatrix<T>(
            clusters.SelectMany(cluster => cluster.Representatives).ToArray(), _owners.Length, d);

        var labels = Enumerable.Repeat(-1, n).ToArray();
        for (int cluster = 0; cluster < clusters.Count; cluster++)
        {
            foreach (int row in clusters[cluster].Rows) labels[row] = cluster;
        }

        // Rows outside the sample, and removed outliers, join the cluster of their nearest representative.
        var rest = Enumerable.Range(0, n).Where(row => labels[row] < 0).ToArray();
        if (rest.Length > 0)
        {
            var nearest = NearestClusters(ClusteringTensorOps.SelectRows(x, rest));
            for (int i = 0; i < rest.Length; i++) labels[rest[i]] = nearest[i];
        }

        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        ClusterCenters = ClusteringTensorOps.ClusterMeans(x, Labels, NumClusters, out _);
        // The paper's rule is the nearest representative. The points added to them only serve training rows it would move.
        if (Options.PredictionRule is null) FitPredictionRule(x, _representatives, _owners);
        else if (Options.PredictionRule == ClusterPredictionRule.ModelPoints) FitPredictionRule(x);
        else
        {
            // Another rule does not need the representatives, and the rows they came from could be computed from them.
            FitPredictionRule(x);
            (_representatives, _owners) = (null, null);
        }
        IsTrained = true;
    }

    private void ValidateFit(int n, int d)
    {
        if (n == 0 || d == 0) throw new ArgumentException("CURE needs at least one row and one column.");
        if (_options.NumClusters < 1 || _options.NumClusters > n)
        {
            throw new ArgumentException(
                $"NumClusters must be between 1 and the number of rows ({n}), not {_options.NumClusters}.");
        }

        if (_options.NumRepresentatives < 1)
        {
            throw new ArgumentException($"NumRepresentatives must be at least 1, not {_options.NumRepresentatives}.");
        }

        if (!(_options.ShrinkFactor >= 0 && _options.ShrinkFactor <= 1))
        {
            throw new ArgumentException($"ShrinkFactor must be between 0 and 1, not {_options.ShrinkFactor}.");
        }

        if (!(_options.SampleFraction > 0 && _options.SampleFraction <= 1))
        {
            throw new ArgumentException($"SampleFraction must be above 0 and at most 1, not {_options.SampleFraction}.");
        }

        if (_options.UsePartitioning && _options.NumPartitions < 1)
        {
            throw new ArgumentException($"NumPartitions must be at least 1, not {_options.NumPartitions}.");
        }

        if (!(_options.PartitionReduction > 1))
        {
            throw new ArgumentException($"PartitionReduction must be above 1, not {_options.PartitionReduction}.");
        }

        if (_options.RemoveOutliers && _options.MaxOutlierGroupSize < 1)
        {
            throw new ArgumentException($"MaxOutlierGroupSize must be at least 1, not {_options.MaxOutlierGroupSize}.");
        }
    }

    // The rows to cluster, in random order if there is something to draw or to divide.
    private int[] Sample(int n, Random random)
    {
        var rows = Enumerable.Range(0, n).ToArray();
        if (_options.SampleFraction >= 1 && !_options.UsePartitioning) return rows;
        for (int i = n - 1; i > 0; i--)
        {
            int other = random.Next(i + 1);
            (rows[i], rows[other]) = (rows[other], rows[i]);
        }

        int size = Math.Min(n, Math.Max(_options.NumClusters, (int)Math.Round(n * _options.SampleFraction)));
        return rows.Take(size).ToArray();
    }

    // Sections 4.2, 4.4 and 5 of the paper: each part of the sample is clustered down to a fraction of its rows, then all
    // the partial clusters together. Outliers are single rows after the first step and small groups close to the end.
    private List<CureMerger.Cluster> Cluster(CureMerger merger, int[] sample)
    {
        int wanted = _options.NumClusters;
        int parts = _options.UsePartitioning ? Math.Min(_options.NumPartitions, sample.Length) : 1;
        bool partial = parts > 1 || _options.RemoveOutliers;
        var found = new List<CureMerger.Cluster>[parts];
        Parallel.For(0, parts, part =>
        {
            int from = (int)((long)part * sample.Length / parts), to = (int)((long)(part + 1) * sample.Length / parts);
            var clusters = merger.Singles(sample.Skip(from).Take(to - from));
            if (partial)
            {
                // The parts together must keep at least as many clusters as wanted.
                int least = (wanted + parts - 1) / parts;
                merger.Merge(clusters, Math.Max(least, (int)Math.Ceiling((to - from) / _options.PartitionReduction)));
                if (_options.RemoveOutliers) merger.RemoveSmall(clusters, 1, least);
            }

            found[part] = clusters;
        });

        var all = found.SelectMany(clusters => clusters).ToList();
        if (_options.RemoveOutliers)
        {
            merger.Merge(all, 2 * wanted);
            merger.RemoveSmall(all, _options.MaxOutlierGroupSize, wanted);
        }

        merger.Merge(all, wanted);
        return all;
    }

    /// <inheritdoc />
    private protected override ClusterPredictionRule? DefaultPredictionRule => ClusterPredictionRule.RepresentativePoints;

    /// <inheritdoc/>
    private protected override bool HasModelPoints => true;

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();
        if (x.Columns != NumFeatures)
        {
            throw new ArgumentException($"Expected {NumFeatures} features, got {x.Columns}.");
        }

        return AssignByPredictionRule(x, NearestClusters);
    }

    private int[] NearestClusters(Matrix<T> points)
    {
        if (_representatives is not { } representatives || _owners is not { } owners)
        {
            throw new InvalidOperationException("The model has no representative points. Train it first.");
        }

        var nearest = ClusteringTensorOps.NearestCenters(
            _options.DistanceMetric ?? new EuclideanDistance<T>(), points, representatives);
        return nearest.Select(representative => owners[representative]).ToArray();
    }
}
