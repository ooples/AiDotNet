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
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (MeanShift<T>)CreateNewInstance();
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

        var index = RowIndex.Create(x, _options.DistanceMetric, _options.Algorithm, _options.LeafSize);
        var threads = new ParallelOptions { MaxDegreeOfParallelism = index.Threads(_options.NumJobs) };
        double bandwidth = _options.Bandwidth ?? EstimateBandwidth(index, rows, d, threads);
        if (!(bandwidth > 0))
        {
            throw new ArgumentException(
                "The estimated bandwidth is zero, because too many rows are equal. Set Bandwidth or a higher BandwidthQuantile.");
        }

        _bandwidth = NumOps.FromDouble(bandwidth);
        var seeds = StartingPoints(rows, d, bandwidth);
        var modes = new (double[] Center, int Rows)[seeds.Length / d];
        Parallel.For(0, modes.Length, threads, () => new List<int>(), (seed, _, near) =>
        {
            modes[seed] = Climb(index, rows, seeds, seed * d, d, bandwidth, near);
            return near;
        }, _ => { });

        var centers = Merge(modes, d, _options.ClusterMergeThreshold ?? bandwidth);
        if (centers.Count == 0)
        {
            throw new InvalidOperationException(
                $"No row is within the bandwidth ({bandwidth}) of a starting point. Increase Bandwidth or choose other Seeds.");
        }

        NumClusters = centers.Count;
        ClusterCenters = HostDoubles.ToMatrix<T>(centers.SelectMany(center => center).ToArray(), NumClusters, d);

        // Each row joins its nearest center. With ClusterAll off, a row farther than the bandwidth from all of them is
        // noise (-1).
        var labels = ClusteringTensorOps.NearestCenters(Metric, x, ClusterCenters);
        if (!_options.ClusterAll)
        {
            var distance = ClusterRowDistances.Between(_options.DistanceMetric, d);
            for (int row = 0; row < n; row++)
            {
                if (distance(rows, row * d, centers[labels[row]], 0) > bandwidth) labels[row] = -1;
            }
        }

        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        IsTrained = true;
    }

    private IDistanceMetric<T> Metric => _options.DistanceMetric ?? new EuclideanDistance<T>();

    private void ValidateFit(int n, int d)
    {
        if (n == 0 || d == 0) throw new ArgumentException("Mean shift needs at least one row and one column.");
        if (_options.Bandwidth is { } bandwidth && !(bandwidth > 0))
        {
            throw new ArgumentException($"Bandwidth must be above zero, not {bandwidth}.");
        }

        if (!(_options.BandwidthQuantile >= 0 && _options.BandwidthQuantile <= 1))
        {
            throw new ArgumentException($"BandwidthQuantile must be between 0 and 1, not {_options.BandwidthQuantile}.");
        }

        if (_options.ClusterMergeThreshold is { } merge && !(merge >= 0))
        {
            throw new ArgumentException($"ClusterMergeThreshold must be zero or more, not {merge}.");
        }

        if (_options.MinBinFrequency < 1)
        {
            throw new ArgumentException($"MinBinFrequency must be at least 1, not {_options.MinBinFrequency}.");
        }

        if (!(_options.Tolerance >= 0)) throw new ArgumentException($"Tolerance must be zero or more, not {_options.Tolerance}.");
        if (_options.MaxIterations < 0) throw new ArgumentException($"MaxIterations must be zero or more, not {_options.MaxIterations}.");
        if (_options.Seeds is { } seeds && (seeds.Rows == 0 || SelectedColumns(seeds).Columns != d))
        {
            throw new ArgumentException($"Seeds must have at least one row and the {d} columns of the data.");
        }
    }

    // Moves a point to the mean of the rows within the bandwidth until it moves less than Tolerance * bandwidth
    // (Comaniciu and Meer 2002, with a flat kernel). Like scikit-learn, it computes up to MaxIterations + 1 means.
    private (double[] Center, int Rows) Climb(
        RowIndex index, double[] rows, double[] seeds, int start, int d, double bandwidth, List<int> near)
    {
        var distance = ClusterRowDistances.Between(_options.DistanceMetric, d);
        var center = new ArraySegment<double>(seeds, start, d).ToArray();
        for (int iteration = 0; ; iteration++)
        {
            near.Clear();
            index.WithinRadius(center, 0, bandwidth, near);
            if (near.Count == 0) return (center, 0);

            var mean = new double[d];
            foreach (int row in near)
            {
                for (int c = 0; c < d; c++) mean[c] += rows[row * d + c];
            }

            for (int c = 0; c < d; c++) mean[c] /= near.Count;
            double moved = distance(mean, 0, center, 0);
            center = mean;
            if (moved <= _options.Tolerance * bandwidth || iteration == _options.MaxIterations) return (center, near.Count);
        }
    }

    // The centers with the most rows around them first; a center within the radius of a better one is dropped.
    private List<double[]> Merge((double[] Center, int Rows)[] modes, int d, double radius)
    {
        var byCenter = Comparer<double[]>.Create(CompareLexicographic);
        var distance = ClusterRowDistances.Between(_options.DistanceMetric, d);
        var kept = new List<double[]>();
        foreach (var (center, _) in modes.Where(mode => mode.Rows > 0)
            .OrderByDescending(mode => mode.Rows).ThenByDescending(mode => mode.Center, byCenter))
        {
            if (kept.All(better => distance(better, 0, center, 0) > radius)) kept.Add(center);
        }

        return kept;
    }

    private static int CompareLexicographic(double[] a, double[] b)
    {
        for (int i = 0; i < a.Length; i++)
        {
            int order = a[i].CompareTo(b[i]);
            if (order != 0) return order;
        }

        return 0;
    }

    // The mean distance from each row to its k-th nearest row, counting itself, with k = n * BandwidthQuantile
    // (scikit-learn's estimate_bandwidth).
    private double EstimateBandwidth(RowIndex index, double[] rows, int d, ParallelOptions threads)
    {
        int n = rows.Length / d;
        int k = Math.Max(1, (int)(n * _options.BandwidthQuantile));
        var farthest = new double[n];
        Parallel.For(0, n, threads, row =>
        {
            var nearest = index.NearestSorted(new ArraySegment<double>(rows, row * d, d).ToArray(), k);
            farthest[row] = nearest[nearest.Length - 1].Distance;
        });
        return farthest.Sum() / n;
    }

    private double[] StartingPoints(double[] rows, int d, double bandwidth)
    {
        if (_options.Seeds is { } seeds)
        {
            var given = HostDoubles.Of(SelectedColumns(seeds));
            HostDoubles.RequireFinite(given, "Seeds contains NaN or Infinity values.");
            return given;
        }

        if (!_options.BinSeeding) return rows;

        // The occupied cells of a grid with the bandwidth as cell size, in the order the rows reach them. Without two rows
        // in one cell the grid saves nothing, and the rows themselves are used.
        var cells = new Dictionary<string, (double[] Cell, int Count)>();
        var order = new List<string>();
        for (int start = 0; start < rows.Length; start += d)
        {
            var cell = new double[d];
            for (int c = 0; c < d; c++) cell[c] = Math.Round(rows[start + c] / bandwidth, MidpointRounding.ToEven) + 0.0;
            string key = string.Join(",", cell.Select(value => value.ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
            if (cells.TryGetValue(key, out var found)) cells[key] = (found.Cell, found.Count + 1);
            else
            {
                cells[key] = (cell, 1);
                order.Add(key);
            }
        }

        var kept = order.Where(key => cells[key].Count >= _options.MinBinFrequency).ToList();
        return kept.Count * d == rows.Length
            ? rows
            : kept.SelectMany(key => cells[key].Cell.Select(value => value * bandwidth)).ToArray();
    }

    /// <summary>Labels each row by its nearest center, also with ClusterAll off (as scikit-learn does).</summary>
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();
        if (ClusterCenters is null) throw new InvalidOperationException("The model has no cluster centers. Train it first.");
        return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.NearestCenters(Metric, x, ClusterCenters));
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }
}
