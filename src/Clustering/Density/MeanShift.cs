using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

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

        double mergeRadiusForDispatch = _options.ClusterMergeThreshold ?? bandwidth;
        double stopForDispatch = Options.Tolerance * bandwidth;
        if (CanUseDirectEuclideanHostPath(metric)
            && !double.IsInfinity(bandwidth * bandwidth)
            && !double.IsInfinity(mergeRadiusForDispatch * mergeRadiusForDispatch)
            && !double.IsInfinity(stopForDispatch * stopForDispatch))
        {
            TrainDirectEuclidean(x, n, d, candidateBandwidth, bandwidth);
            return;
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
        if (CanUseDirectEuclideanHostPath(metric))
        {
            if (x.Columns != ClusterCenters.Columns)
            {
                throw new ArgumentException(
                    $"Input has {x.Columns} features, but the cluster centers have {ClusterCenters.Columns} features.",
                    nameof(x));
            }

            return PredictDirectEuclidean(x, ClusterCenters, NumClusters);
        }

        var centers = ClusterCenters.Rows == NumClusters
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, ClusterCenters.Columns);
        return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.NearestCenters(metric, x, centers));
    }

    private static bool CanUseDirectEuclideanHostPath(IDistanceMetric<T> metric)
        => (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && metric.GetType() == typeof(EuclideanDistance<T>)
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private void TrainDirectEuclidean(Matrix<T> x, int n, int d, T candidateBandwidth, double bandwidth)
    {
        var data = new double[n * d];
        if (data.Length > 0)
        {
            if (typeof(T) == typeof(double))
            {
                Unsafe.CopyBlockUnaligned(
                    ref Unsafe.As<double, byte>(ref MemoryMarshal.GetReference(data.AsSpan())),
                    ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(x.AsSpan())),
                    (uint)(data.Length * sizeof(double)));
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dRef = ref MemoryMarshal.GetReference(data.AsSpan());
                for (int i = 0; i < data.Length; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i);
            }
        }

        double[] seedData;
        int seedCount;
        if (_options.BinSeeding)
        {
            (seedData, seedCount) = GetBinnedSeedsDirect(data, n, d, bandwidth);
        }
        else
        {
            seedData = data;
            seedCount = n;
        }

        double bandwidthSq = bandwidth * bandwidth;
        double stop = Options.Tolerance * bandwidth;
        double stopSq = stop * stop;
        int maxIter = Options.MaxIterations;

        var modes = new List<(double[] Center, int Intensity)>(seedCount);
        var mean = new double[d];
        var nextMean = new double[d];
        ref double dataRef = ref MemoryMarshal.GetReference(data.AsSpan());
        ref double meanRef = ref MemoryMarshal.GetReference(mean.AsSpan());
        ref double nextMeanRef = ref MemoryMarshal.GetReference(nextMean.AsSpan());

        for (int s = 0; s < seedCount; s++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            Array.Copy(seedData, s * d, mean, 0, d);
            int within = 0;
            for (int iter = 0; ; iter++)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                Array.Clear(nextMean, 0, d);
                within = 0;
                for (int i = 0; i < n; i++)
                {
                    ref double xi = ref Unsafe.Add(ref dataRef, i * d);
                    double distSq = SquaredDistanceDoubleRef(ref xi, ref meanRef, d);
                    if (distSq <= bandwidthSq)
                    {
                        within++;
                        AddRowDoubleRef(ref nextMeanRef, ref xi, d);
                    }
                }

                if (within == 0) break;

                double invWithin = 1.0 / within;
                ScaleRowDoubleRef(ref nextMeanRef, invWithin, d);
                double movedSq = SquaredDistanceDoubleRef(ref nextMeanRef, ref meanRef, d);
                Array.Copy(nextMean, 0, mean, 0, d);
                if (movedSq <= stopSq || iter + 1 >= maxIter) break;
            }

            if (within > 0)
            {
                var centerCopy = new double[d];
                Array.Copy(mean, 0, centerCopy, 0, d);
                modes.Add((centerCopy, within));
            }
        }

        // Deduplicate exact modes (last seed's intensity wins)
        var distinct = new Dictionary<double[], int>(DoubleArrayKeyComparer.Instance);
        var unique = new List<(double[] Center, int Intensity)>(modes.Count);
        for (int i = 0; i < modes.Count; i++)
        {
            var mode = modes[i];
            if (distinct.TryGetValue(mode.Center, out int at)) unique[at] = mode;
            else
            {
                distinct[mode.Center] = unique.Count;
                unique.Add(mode);
            }
        }

        unique.Sort((a, b) =>
        {
            int cmp = b.Intensity.CompareTo(a.Intensity);
            if (cmp != 0) return cmp;
            return CompareLexicographic(b.Center, a.Center);
        });

        double mergeRadius = _options.ClusterMergeThreshold ?? bandwidth;
        double mergeRadiusSq = mergeRadius * mergeRadius;
        int uCount = unique.Count;
        if (typeof(T) == typeof(float))
        {
            for (int i = 0; i < uCount; i++)
            {
                var center = unique[i].Center;
                for (int j = 0; j < d; j++)
                {
                    center[j] = (float)center[j];
                }
            }
        }
        var keep = new bool[uCount];
        for (int i = 0; i < uCount; i++) keep[i] = true;

        int keptCount = 0;
        for (int i = 0; i < uCount; i++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            if (!keep[i]) continue;
            keptCount++;
            ref double ci = ref MemoryMarshal.GetReference(unique[i].Center.AsSpan());
            for (int j = i + 1; j < uCount; j++)
            {
                if (!keep[j]) continue;
                ref double cj = ref MemoryMarshal.GetReference(unique[j].Center.AsSpan());
                if (SquaredDistanceDoubleRef(ref ci, ref cj, d) <= mergeRadiusSq)
                {
                    keep[j] = false;
                }
            }
        }

        var centersForFit = new Matrix<T>(keptCount, d);
        var centersDouble = new double[keptCount * d];
        int outIdx = 0;
        for (int i = 0; i < uCount; i++)
        {
            if (!keep[i]) continue;
            Array.Copy(unique[i].Center, 0, centersDouble, outIdx * d, d);
            outIdx++;
        }

        if (keptCount > 0 && d > 0)
        {
            if (typeof(T) == typeof(double))
            {
                Unsafe.CopyBlockUnaligned(
                    ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(centersForFit.AsWritableSpan())),
                    ref Unsafe.As<double, byte>(ref MemoryMarshal.GetReference(centersDouble.AsSpan())),
                    (uint)(centersDouble.Length * sizeof(double)));
            }
            else
            {
                ref double sRef = ref MemoryMarshal.GetReference(centersDouble.AsSpan());
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(centersForFit.AsWritableSpan()));
                for (int i = 0; i < centersDouble.Length; i++) Unsafe.Add(ref dRef, i) = (float)Unsafe.Add(ref sRef, i);
            }
        }

        var labelsForFit = new Vector<T>(n);
        if (keptCount > 0 && n > 0)
        {
            ref double cRef = ref MemoryMarshal.GetReference(centersDouble.AsSpan());
            bool clusterAll = _options.ClusterAll;
            if (typeof(T) == typeof(double))
            {
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(labelsForFit.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    ref double xi = ref Unsafe.Add(ref dataRef, i * d);
                    int best = 0;
                    double bestDistSq = double.PositiveInfinity;
                    for (int c = 0; c < keptCount; c++)
                    {
                        double distSq = SquaredDistanceDoubleRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                        if (distSq < bestDistSq)
                        {
                            bestDistSq = distSq;
                            best = c;
                        }
                    }
                    Unsafe.Add(ref rRef, i) = (!clusterAll && bestDistSq > bandwidthSq) ? -1.0 : best;
                }
            }
            else
            {
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(labelsForFit.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    ref double xi = ref Unsafe.Add(ref dataRef, i * d);
                    int best = 0;
                    double bestDistSq = double.PositiveInfinity;
                    for (int c = 0; c < keptCount; c++)
                    {
                        double distSq = SquaredDistanceDoubleRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                        if (distSq < bestDistSq)
                        {
                            bestDistSq = distSq;
                            best = c;
                        }
                    }
                    Unsafe.Add(ref rRef, i) = (!clusterAll && bestDistSq > bandwidthSq) ? -1.0f : best;
                }
            }
        }

        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        _bandwidth = candidateBandwidth;
        ClusterCenters = centersForFit;
        NumClusters = keptCount;
        Labels = labelsForFit;
        NumFeatures = d;
        IsTrained = true;
    }

    private (double[] Seeds, int Count) GetBinnedSeedsDirect(double[] values, int n, int d, double binSize)
    {
        var counts = new Dictionary<double[], int>(DoubleArrayKeyComparer.Instance);
        var order = new List<double[]>();
        for (int i = 0; i < n; i++)
        {
            if ((i & 255) == 0) AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var node = new double[d];
            int off = i * d;
            for (int j = 0; j < d; j++)
            {
                node[j] = Math.Round(values[off + j] / binSize, MidpointRounding.ToEven);
            }

            if (counts.TryGetValue(node, out int count))
            {
                counts[node] = count + 1;
            }
            else
            {
                counts[node] = 1;
                order.Add(node);
            }
        }

        int minFreq = _options.MinBinFrequency;
        int keptCount = 0;
        for (int i = 0; i < order.Count; i++)
        {
            if (counts[order[i]] >= minFreq) keptCount++;
        }

        if (keptCount == n)
        {
            return (values, n);
        }

        var seeds = new double[keptCount * d];
        int dst = 0;
        for (int i = 0; i < order.Count; i++)
        {
            var node = order[i];
            if (counts[node] < minFreq) continue;
            for (int j = 0; j < d; j++) seeds[dst++] = node[j] * binSize;
        }
        return (seeds, keptCount);
    }

    private static Vector<T> PredictDirectEuclidean(Matrix<T> x, Matrix<T> centers, int k)
    {
        int n = x.Rows;
        int d = x.Columns;
        var result = new Vector<T>(n);
        if (n == 0 || k == 0) return result;

        if (typeof(T) == typeof(double))
        {
            ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(centers.AsSpan()));
            ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < n; i++)
            {
                ref double xi = ref Unsafe.Add(ref xRef, i * d);
                int best = 0;
                double bestDist = double.PositiveInfinity;
                for (int c = 0; c < k; c++)
                {
                    double dist = SquaredDistanceDoubleRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                    if (dist < bestDist)
                    {
                        bestDist = dist;
                        best = c;
                    }
                }
                if (double.IsInfinity(bestDist))
                {
                    for (int c = 0; c < k; c++)
                    {
                        double dist = ScaledEuclideanDoubleRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                        if (dist < bestDist)
                        {
                            bestDist = dist;
                            best = c;
                        }
                    }
                }
                Unsafe.Add(ref rRef, i) = best;
            }
            return result;
        }
        else
        {
            ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(centers.AsSpan()));
            ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < n; i++)
            {
                ref float xi = ref Unsafe.Add(ref xRef, i * d);
                int best = 0;
                float bestDist = float.PositiveInfinity;
                for (int c = 0; c < k; c++)
                {
                    float dist = SquaredDistanceFloatRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                    if (dist < bestDist)
                    {
                        bestDist = dist;
                        best = c;
                    }
                }
                if (float.IsInfinity(bestDist))
                {
                    for (int c = 0; c < k; c++)
                    {
                        float dist = ScaledEuclideanFloatRef(ref xi, ref Unsafe.Add(ref cRef, c * d), d);
                        if (dist < bestDist)
                        {
                            bestDist = dist;
                            best = c;
                        }
                    }
                }
                Unsafe.Add(ref rRef, i) = best;
            }
            return result;
        }
    }

    private static double ScaledEuclideanDoubleRef(ref double aRef, ref double bRef, int len)
    {
        double scale = 0.0;
        for (int j = 0; j < len; j++)
        {
            double diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            if (double.IsNaN(diff)) return double.NaN;
            double ad = Math.Abs(diff);
            if (ad > scale) scale = ad;
        }
        if (scale == 0.0) return 0.0;
        if (double.IsInfinity(scale)) return double.PositiveInfinity;
        double sum = 0.0;
        for (int j = 0; j < len; j++)
        {
            double u = (Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j)) / scale;
            sum += u * u;
        }
        return scale * Math.Sqrt(sum);
    }

    private static float ScaledEuclideanFloatRef(ref float aRef, ref float bRef, int len)
    {
        float scale = 0.0f;
        for (int j = 0; j < len; j++)
        {
            float diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            if (float.IsNaN(diff)) return float.NaN;
            float ad = Math.Abs(diff);
            if (ad > scale) scale = ad;
        }
        if (scale == 0.0f) return 0.0f;
        if (float.IsInfinity(scale)) return float.PositiveInfinity;
        double sum = 0.0;
        for (int j = 0; j < len; j++)
        {
            float u = (Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j)) / scale;
            sum += u * u;
        }
        return scale * (float)Math.Sqrt(sum);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SquaredDistanceDoubleRef(ref double aRef, ref double bRef, int len)
    {
        int j = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var acc = System.Numerics.Vector<double>.Zero;
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRef, j)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, j)));
                var diff = va - vb;
                acc += diff * diff;
            }
            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
        }
        for (; j < len; j++)
        {
            double diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            sum += diff * diff;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SquaredDistanceFloatRef(ref float aRef, ref float bRef, int len)
    {
        int j = 0;
        float sum = 0.0f;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var acc = System.Numerics.Vector<float>.Zero;
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref aRef, j)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, j)));
                var diff = va - vb;
                acc += diff * diff;
            }
            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        }
        for (; j < len; j++)
        {
            float diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            sum += diff * diff;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddRowDoubleRef(ref double dstRef, ref double srcRef, int len)
    {
        int j = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, j)));
                var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref srcRef, j)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, j)), vd + vs);
            }
        }
        for (; j < len; j++)
        {
            Unsafe.Add(ref dstRef, j) += Unsafe.Add(ref srcRef, j);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleRowDoubleRef(ref double dstRef, double scale, int len)
    {
        int j = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var vScale = new System.Numerics.Vector<double>(scale);
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, j)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, j)), vd * vScale);
            }
        }
        for (; j < len; j++)
        {
            Unsafe.Add(ref dstRef, j) *= scale;
        }
    }

    private sealed class DoubleArrayKeyComparer : IEqualityComparer<double[]>
    {
        public static readonly DoubleArrayKeyComparer Instance = new();

        public bool Equals(double[]? x, double[]? y)
        {
            if (ReferenceEquals(x, y)) return true;
            if (x is null || y is null || x.Length != y.Length) return false;
            for (int i = 0; i < x.Length; i++)
            {
                if (x[i] != y[i]) return false;
            }
            return true;
        }

        public int GetHashCode(double[] obj)
        {
            unchecked
            {
                int hash = 17;
                for (int i = 0; i < obj.Length; i++)
                {
                    double v = obj[i] == 0.0 ? 0.0 : obj[i];
                    long bits = BitConverter.DoubleToInt64Bits(v);
                    hash = hash * 31 + (int)(bits ^ (bits >> 32));
                }
                return hash;
            }
        }
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }
}
