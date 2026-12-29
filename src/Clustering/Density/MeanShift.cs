using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Density;

/// <summary>
/// Mean Shift clustering implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Mean Shift is a mode-seeking algorithm that iteratively shifts points toward
/// the mean of the points within a bandwidth radius (a flat kernel, as scikit-learn uses). Points that converge
/// to the same mode form a cluster.
/// </para>
/// <para>
/// Algorithm:
/// 1. Start with each point as a potential mode
/// 2. For each point, compute weighted mean of neighbors within bandwidth
/// 3. Shift point toward this mean
/// 4. Repeat until convergence
/// 5. Merge nearby modes to get final cluster centers
/// </para>
/// <para><b>For Beginners:</b> Mean Shift finds the centers of data "clumps".
///
/// Think of it like:
/// 1. Drop a ball at each data point
/// 2. Each ball rolls uphill (toward denser areas)
/// 3. Balls that end up at the same peak belong to the same cluster
///
/// Benefits:
/// - Doesn't need to know number of clusters
/// - Finds natural cluster shapes
/// - Robust to outliers
///
/// Limitations:
/// - Bandwidth selection is important
/// - Can be slow for large datasets
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new MeanShift&lt;double&gt;(new MeanShiftOptions&lt;double&gt;()))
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
[ResearchPaper("Mean Shift: A Robust Approach toward Feature Space Analysis", "https://doi.org/10.1109/34.1000236", Year = 2002, Authors = "Dorin Comaniciu, Peter Meer")]
public partial class MeanShift<T> : ClusteringBase<T>
{
    private readonly MeanShiftOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private T _bandwidth = MathHelper.GetNumericOperations<T>().Zero;

    /// <summary>
    /// Initializes a new MeanShift instance.
    /// </summary>
    /// <param name="options">The MeanShift options.</param>
    public MeanShift(MeanShiftOptions<T>? options = null)
        : base(options ??= new MeanShiftOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the bandwidth used for clustering.
    /// </summary>
    public T Bandwidth => _bandwidth;

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (MeanShift<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        int n = x.Rows;
        int d = x.Columns;
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();

        // Estimate bandwidth if not provided
        var candidateBandwidth = _options.Bandwidth.HasValue ? NumOps.FromDouble(_options.Bandwidth.Value) : EstimateBandwidth(x, metric);
        double bandwidth = NumOps.ToDouble(candidateBandwidth);
        if (!(bandwidth > 0))
        {
            throw new InvalidOperationException($"Mean shift needs a positive bandwidth; got {bandwidth}.");
        }

        // Seeds: the occupied bins of a grid of bandwidth-sized cells, or every point
        var seeds = _options.BinSeeding ? GetBinnedSeeds(x, n, d, bandwidth) : x.Clone();

        // Flat-kernel mean shift (Comaniciu and Meer 2002, as scikit-learn runs it): each seed moves to the mean of
        // the points within one bandwidth until it moves less than Tolerance * bandwidth
        double stop = Options.Tolerance * bandwidth;
        var modes = new List<(double[] Center, int Intensity)>();
        for (int s = 0; s < seeds.Rows; s++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var mean = seeds.GetRow(s);
            int within = 0;
            for (int iter = 0; ; iter++)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                var inside = ClusteringTensorOps.LessOrEqualFlags(ClusteringTensorOps.DistancesToPoint(metric, x, mean), candidateBandwidth);
                var members = Enumerable.Range(0, n).Where(i => inside[i]).ToArray();
                within = members.Length;
                if (within == 0) break;

                var previous = mean;
                mean = ClusteringTensorOps.ColumnMeans(ClusteringTensorOps.SelectRows(x, members));
                double moved = NumOps.ToDouble(metric.Compute(mean, previous));
                if (moved <= stop || iter + 1 >= Options.MaxIterations) break;
            }

            if (within > 0)
            {
                modes.Add((mean.AsTensor().Contiguous().Cast<double>().ToArray(), within));
            }
        }

        // One entry per distinct mode (the last seed's intensity wins), the most populated first, ties by the mode
        // itself, highest first; then every mode within the merge radius of a kept one is dropped
        var distinct = new Dictionary<string, int>();
        var unique = new List<(double[] Center, int Intensity)>();
        foreach (var mode in modes)
        {
            string key = string.Join(",", mode.Center.Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
            if (distinct.TryGetValue(key, out int at)) unique[at] = mode;
            else
            {
                distinct[key] = unique.Count;
                unique.Add(mode);
            }
        }

        var sorted = unique
            .OrderByDescending(m => m.Intensity)
            .ThenByDescending(m => m.Center, Comparer<double[]>.Create(CompareLexicographic))
            .ToList();
        var sortedCenters = new Tensor<double>(sorted.SelectMany(m => m.Center).ToArray(), new[] { sorted.Count, d })
            .Cast<T>().ToMatrix();

        T mergeRadius = _options.ClusterMergeThreshold.HasValue
            ? NumOps.FromDouble(_options.ClusterMergeThreshold.Value)
            : candidateBandwidth;
        var keep = Enumerable.Repeat(true, sorted.Count).ToArray();
        for (int i = 0; i < sorted.Count; i++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            if (!keep[i]) continue;
            var close = ClusteringTensorOps.LessOrEqualFlags(
                ClusteringTensorOps.DistancesToPoint(metric, sortedCenters, sortedCenters.GetRow(i)), mergeRadius);
            for (int j = 0; j < sorted.Count; j++)
            {
                if (close[j]) keep[j] = false;
            }

            keep[i] = true;
        }

        var centersForFit = ClusteringTensorOps.SelectRows(sortedCenters, Enumerable.Range(0, sorted.Count).Where(i => keep[i]).ToArray());
        Vector<T> labelsForFit;

        // Each point joins its nearest mode; with ClusterAll off, a point farther than the bandwidth from every mode is
        // noise (-1)
        if (centersForFit.Rows == 0)
        {
            labelsForFit = new Vector<T>(n);
        }
        else
        {
            var distances = metric.ComputePairwise(x, centersForFit);
            var nearest = ClusteringTensorOps.ArgMinRows(distances);
            if (!_options.ClusterAll)
            {
                var closest = ClusteringTensorOps.MinRows(distances).AsTensor().Contiguous().Cast<double>().ToArray();
                for (int i = 0; i < n; i++)
                {
                    if (closest[i] > bandwidth) nearest[i] = -1;
                }
            }

            labelsForFit = ClusteringTensorOps.FromIntArray<T>(nearest);
        }

        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        // Publish a complete fit only after validation and all distance calculations succeed.
        _bandwidth = candidateBandwidth;
        ClusterCenters = centersForFit;
        NumClusters = centersForFit.Rows;
        Labels = labelsForFit;
        NumFeatures = d;
        IsTrained = true;
    }

    private static int CompareLexicographic(double[] a, double[] b)
    {
        for (int i = 0; i < Math.Min(a.Length, b.Length); i++)
        {
            int c = a[i].CompareTo(b[i]);
            if (c != 0) return c;
        }

        return a.Length.CompareTo(b.Length);
    }

    /// <summary>
    /// The mean, over all points, of the distance to the point's k-th nearest point counting itself, k = n *
    /// BandwidthQuantile (at least 1); scikit-learn's <c>estimate_bandwidth</c>.
    /// </summary>
    private T EstimateBandwidth(Matrix<T> x, IDistanceMetric<T> metric)
    {
        int n = x.Rows;
        if (n == 0) return NumOps.Zero;

        int k = Math.Min(n, Math.Max(1, (int)(n * _options.BandwidthQuantile)));
        double total = 0;
        int block = Math.Max(1, (1 << 20) / n);
        for (int start = 0; start < n; start += block)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            int rows = Math.Min(block, n - start);
            var distances = metric.ComputePairwise(x.GetSubMatrix(start, 0, rows, x.Columns), x);
            var sorted = Engine.TensorMsort(Engine.TensorTranspose(Tensor<T>.FromMatrix(distances))).ToMatrix();
            total += NumOps.ToDouble(Engine.TensorSum(sorted.GetRow(k - 1).AsTensor()));
        }

        return NumOps.FromDouble(total / n);
    }

    /// <summary>
    /// Seeds at the occupied cells of a grid with cell size bandwidth (each point rounded to the nearest grid node),
    /// in order of first occupation, keeping cells with at least MinBinFrequency points; every point when no two
    /// points share a cell (scikit-learn's <c>get_bin_seeds</c>).
    /// </summary>
    private Matrix<T> GetBinnedSeeds(Matrix<T> data, int n, int d, double binSize)
    {
        var values = Tensor<T>.FromMatrix(data).Contiguous().Cast<double>().ToArray();
        var counts = new Dictionary<string, int>();
        var order = new List<(string Key, double[] Node)>();
        for (int i = 0; i < n; i++)
        {
            if ((i & 255) == 0) AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var node = new double[d];
            for (int j = 0; j < d; j++) node[j] = Math.Round(values[i * d + j] / binSize, MidpointRounding.ToEven);
            string key = string.Join(",", node.Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
            if (counts.TryGetValue(key, out int count)) counts[key] = count + 1;
            else
            {
                counts[key] = 1;
                order.Add((key, node));
            }
        }

        var kept = order.Where(o => counts[o.Key] >= _options.MinBinFrequency).ToList();
        if (kept.Count == n)
        {
            return data.Clone();
        }

        return new Tensor<double>(kept.SelectMany(o => o.Node.Select(v => v * binSize)).ToArray(), new[] { kept.Count, d })
            .Cast<T>().ToMatrix();
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();
        ValidateFeatureCount(x);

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
