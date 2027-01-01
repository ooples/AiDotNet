using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Hierarchical;

/// <summary>
/// Agglomerative Hierarchical Clustering implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Agglomerative clustering builds a hierarchy of clusters bottom-up. Starting with
/// each sample as its own cluster, it iteratively merges the closest pair of clusters
/// until the desired number of clusters is reached.
/// </para>
/// <para>
/// Time complexity: O(n³) for naive implementation, O(n² log n) with efficient data structures.
/// Space complexity: O(n²) for distance matrix.
/// </para>
/// <para><b>For Beginners:</b> Hierarchical clustering builds a "family tree" of your data.
///
/// Imagine sorting photos of animals:
/// 1. Start with each photo as its own group
/// 2. Find the two most similar photos and group them
/// 3. Keep grouping until you have the number of groups you want
///
/// The result can be shown as a dendrogram (tree diagram) where:
/// - Bottom: Each individual item
/// - Top: All items merged into one group
/// - Height: Shows how different merged groups are
///
/// Use Ward linkage for most cases - it creates nice, balanced clusters.
/// </para>
/// <para><b>Privacy:</b> a saved file leaves the training rows out unless
/// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set. Of a row that the rule for
/// new rows would move to another cluster, the file has a hash, which tells whether a guessed row was a training row. The center of a cluster with one row is that row. The dendrogram
/// is left out too, since its distances can reveal rows.</para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for agglomerative clustering
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new AgglomerativeClustering&lt;double&gt;(
///         new HierarchicalOptions&lt;double&gt;()));
///
/// var result = builder.Build(dataMatrix, labels);
/// var predictions = result.Predict(newData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Hierarchical Grouping to Optimize an Objective Function", "https://doi.org/10.1080/01621459.1963.10500845")]
public partial class AgglomerativeClustering<T> : ClusteringBase<T>
{
    private readonly HierarchicalOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.TrainingRows]
    private List<(int Cluster1, int Cluster2, T Distance, int Size)>? _dendrogram;

    /// <summary>
    /// Initializes a new AgglomerativeClustering instance.
    /// </summary>
    /// <param name="options">The clustering options.</param>
    public AgglomerativeClustering(HierarchicalOptions<T>? options = null)
        : base(options ??= new HierarchicalOptions<T>())
    {
        _options = options;

        if (_options.DistanceMetric is null)
        {
            _options.DistanceMetric = new EuclideanDistance<T>();
        }

        NumClusters = _options.NumClusters;
    }

    /// <summary>
    /// Gets the dendrogram (merge history).
    /// It is null after loading from a file, unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> was set.
    /// </summary>
    public List<(int Cluster1, int Cluster2, T Distance, int Size)>? Dendrogram => _dendrogram;

    /// <summary>
    /// Gets the linkage method used.
    /// </summary>
    public LinkageMethod Linkage => _options.Linkage;

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (AgglomerativeClustering<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        RetainLabelledTrainingRows(x);
        int n = x.Rows;

        if (n < 2)
        {
            Labels = new Vector<T>(n);
            if (n == 1)
            {
                Labels[0] = NumOps.Zero;
            }
            NumClusters = Math.Min(n, _options.NumClusters);
            IsTrained = true;
            return;
        }

        // Compute initial pairwise distance matrix as a flat n x n double array (squared for Ward)
        var dist = ComputeFlatDistanceMatrix(x);

        // Reuse the n slots for active clusters: slot s holds dendrogram id clusterIds[s]
        var clusterIds = new int[n];
        var slotSizes = new int[n];
        var activeSlots = new int[n];
        for (int i = 0; i < n; i++)
        {
            clusterIds[i] = i;
            slotSizes[i] = 1;
            activeSlots[i] = i;
        }
        int activeCount = n;

        // Track each active slot's nearest neighbor for O(N^2) total merge time with zero per-step allocations
        var nearestSlot = new int[n];
        var nearestDist = new double[n];
        for (int a = 0; a < n; a++)
        {
            RecomputeNearest(dist, n, activeSlots, activeCount, a, nearestSlot, nearestDist);
        }

        // Dendrogram storage (commit to _dendrogram only after merge loop completes so cancellation cannot expose partial state)
        var rawMerges = new List<(int IdA, int IdB, double Dist, int Size)>(Math.Max(0, n - 1));

        int nextClusterId = n;
        int targetClusters = _options.DistanceThreshold.HasValue ? 1 : _options.NumClusters;
        double threshold = _options.DistanceThreshold ?? double.PositiveInfinity;
        var linkage = _options.Linkage;

        while (activeCount > targetClusters)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();

            // O(activeCount) scan for global closest pair
            int bestSlotA = -1;
            int bestSlotB = -1;
            double minDist = double.PositiveInfinity;
            for (int idx = 0; idx < activeCount; idx++)
            {
                int s = activeSlots[idx];
                double d = nearestDist[s];
                if (d < minDist)
                {
                    minDist = d;
                    bestSlotA = s;
                    bestSlotB = nearestSlot[s];
                }
            }

            if (bestSlotA < 0 || bestSlotB < 0 || double.IsPositiveInfinity(minDist))
            {
                break;
            }

            if (_options.DistanceThreshold.HasValue && minDist > threshold)
            {
                break;
            }

            // Canonical order: keep smaller slot id as survivor
            if (clusterIds[bestSlotA] > clusterIds[bestSlotB])
            {
                (bestSlotA, bestSlotB) = (bestSlotB, bestSlotA);
            }

            int idA = clusterIds[bestSlotA];
            int idB = clusterIds[bestSlotB];
            int sizeA = slotSizes[bestSlotA];
            int sizeB = slotSizes[bestSlotB];
            int newSize = sizeA + sizeB;
            double dAB = dist[bestSlotA * n + bestSlotB];

            rawMerges.Add((idA, idB, minDist, newSize));

            // Remove bestSlotB from activeSlots
            for (int idx = 0; idx < activeCount; idx++)
            {
                if (activeSlots[idx] == bestSlotB)
                {
                    activeSlots[idx] = activeSlots[--activeCount];
                    break;
                }
            }

            clusterIds[bestSlotA] = nextClusterId++;
            slotSizes[bestSlotA] = newSize;

            // Lance-Williams update against every other active slot k, maintaining nearestSlot/nearestDist
            int rowA = bestSlotA * n;
            int rowB = bestSlotB * n;
            double bestForA = double.PositiveInfinity;
            int bestNeighborForA = -1;
            double sizeAd = sizeA;
            double sizeBd = sizeB;
            double sizeABd = newSize;
            double centroidTerm = linkage == LinkageMethod.Centroid
                ? (sizeAd * sizeBd * dAB) / (sizeABd * sizeABd)
                : 0.0;
            double medianTerm = linkage == LinkageMethod.Median ? dAB * 0.25 : 0.0;

            for (int idx = 0; idx < activeCount; idx++)
            {
                int k = activeSlots[idx];
                if (k == bestSlotA)
                {
                    continue;
                }

                double dAK = dist[rowA + k];
                double dBK = dist[rowB + k];
                double newDist = linkage switch
                {
                    LinkageMethod.Complete => dAK > dBK ? dAK : dBK,
                    LinkageMethod.Average => (sizeAd * dAK + sizeBd * dBK) / sizeABd,
                    LinkageMethod.Weighted => 0.5 * (dAK + dBK),
                    LinkageMethod.Ward => ((sizeAd + slotSizes[k]) * dAK + (sizeBd + slotSizes[k]) * dBK - slotSizes[k] * dAB) / (sizeABd + slotSizes[k]),
                    LinkageMethod.Centroid => (sizeAd * dAK + sizeBd * dBK) / sizeABd - centroidTerm,
                    LinkageMethod.Median => 0.5 * (dAK + dBK) - medianTerm,
                    _ => dAK < dBK ? dAK : dBK
                };

                dist[rowA + k] = newDist;
                dist[k * n + bestSlotA] = newDist;

                if (newDist < bestForA)
                {
                    bestForA = newDist;
                    bestNeighborForA = k;
                }

                int nk = nearestSlot[k];
                if (nk == bestSlotA || nk == bestSlotB)
                {
                    RecomputeNearest(dist, n, activeSlots, activeCount, k, nearestSlot, nearestDist);
                }
                else if (newDist < nearestDist[k])
                {
                    nearestDist[k] = newDist;
                    nearestSlot[k] = bestSlotA;
                }
            }

            nearestSlot[bestSlotA] = bestNeighborForA;
            nearestDist[bestSlotA] = bestForA;
        }

        var active = new HashSet<int>();
        for (int idx = 0; idx < activeCount; idx++)
        {
            active.Add(clusterIds[activeSlots[idx]]);
        }

        var dendrogram = new List<(int, int, T, int)>(rawMerges.Count);
        if (rawMerges.Count > 0)
        {
            var rawDists = new double[rawMerges.Count];
            for (int m = 0; m < rawMerges.Count; m++) rawDists[m] = rawMerges[m].Dist;
            var convertedDists = new Vector<double>(rawDists).AsTensor().Cast<T>().ToArray();
            for (int m = 0; m < rawMerges.Count; m++)
            {
                var (mA, mB, _, mSize) = rawMerges[m];
                dendrogram.Add((mA, mB, convertedDists[m], mSize));
            }
        }

        // Assign final cluster labels
        _dendrogram = dendrogram;
        Labels = AssignLabels(n, active);
        NumClusters = active.Count;

        // Compute cluster centers
        ComputeClusterCenters(x);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).

        IsTrained = true;
    }

    private double[] ComputeFlatDistanceMatrix(Matrix<T> x)
    {
        int n = x.Rows;
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        bool isWard = _options.Linkage == LinkageMethod.Ward;

#if NET7_0_OR_GREATER
        if (typeof(T) == typeof(double) && metric.GetType() == typeof(EuclideanDistance<T>))
        {
            int d = x.Columns;
            var fastDist = new double[n * n];
            int vecWidth = System.Numerics.Vector<double>.Count;
            for (int i = 0; i < n; i++)
            {
                int rowI = i * n;
                fastDist[rowI + i] = double.PositiveInfinity;
                var spanI = ClusteringTensorOps.AsDoubles(x.GetRowReadOnlySpan(i));
                for (int j = i + 1; j < n; j++)
                {
                    var spanJ = ClusteringTensorOps.AsDoubles(x.GetRowReadOnlySpan(j));
                    double sq = 0.0;
                    int k = 0;
                    if (d >= vecWidth)
                    {
                        var acc = System.Numerics.Vector<double>.Zero;
                        for (; k <= d - vecWidth; k += vecWidth)
                        {
                            var diff = new System.Numerics.Vector<double>(spanI.Slice(k, vecWidth))
                                     - new System.Numerics.Vector<double>(spanJ.Slice(k, vecWidth));
                            acc += diff * diff;
                        }
                        sq = System.Numerics.Vector.Sum(acc);
                    }
                    for (; k < d; k++)
                    {
                        double diff = spanI[k] - spanJ[k];
                        sq += diff * diff;
                    }
                    double val;
                    if (isWard)
                    {
                        val = sq;
                    }
                    else if (double.IsInfinity(sq))
                    {
                        double maxAbs = 0.0;
                        for (int m = 0; m < d; m++)
                        {
                            double abs = Math.Abs(spanI[m] - spanJ[m]);
                            if (abs > maxAbs) maxAbs = abs;
                        }
                        if (maxAbs == 0.0 || double.IsInfinity(maxAbs))
                        {
                            val = maxAbs;
                        }
                        else
                        {
                            double scaledSq = 0.0;
                            for (int m = 0; m < d; m++)
                            {
                                double s = (spanI[m] - spanJ[m]) / maxAbs;
                                scaledSq += s * s;
                            }
                            val = maxAbs * Math.Sqrt(scaledSq);
                        }
                    }
                    else
                    {
                        val = Math.Sqrt(sq);
                    }
                    fastDist[rowI + j] = val;
                    fastDist[j * n + i] = val;
                }
            }
            return fastDist;
        }
#endif

        var pairwise = metric.ComputePairwise(x);
        var dist = Tensor<T>.FromMatrix(pairwise).Contiguous().Cast<double>().ToArray();

        for (int i = 0; i < n; i++)
        {
            int row = i * n;
            dist[row + i] = double.PositiveInfinity;
            if (isWard)
            {
                for (int j = i + 1; j < n; j++)
                {
                    double d = dist[row + j];
                    d *= d;
                    dist[row + j] = d;
                    dist[j * n + i] = d;
                }
            }
        }

        return dist;
    }

    private static void RecomputeNearest(
        double[] dist,
        int n,
        int[] activeSlots,
        int activeCount,
        int slot,
        int[] nearestSlot,
        double[] nearestDist)
    {
        int row = slot * n;
        double bestD = double.PositiveInfinity;
        int bestK = -1;
        for (int idx = 0; idx < activeCount; idx++)
        {
            int k = activeSlots[idx];
            if (k == slot) continue;
            double d = dist[row + k];
            if (d < bestD)
            {
                bestD = d;
                bestK = k;
            }
        }
        nearestSlot[slot] = bestK;
        nearestDist[slot] = bestD;
    }

    private Vector<T> AssignLabels(int n, HashSet<int> finalClusters)
    {
        var labels = new int[n];
        for (int i = 0; i < n; i++)
        {
            labels[i] = -1;
        }

        // Build a mapping from original points to their final cluster
        var clusterMap = new int[2 * n - 1];
        for (int i = 0; i < clusterMap.Length; i++)
        {
            clusterMap[i] = -1;
        }

        int clusterIdx = 0;
        foreach (int cluster in finalClusters)
        {
            clusterMap[cluster] = clusterIdx++;
        }

        // Trace each merge to find which final cluster each point belongs to
        var parent = new int[2 * n - 1];
        for (int i = 0; i < parent.Length; i++)
        {
            parent[i] = i;
        }

        int nextId = n;
        foreach (var (c1, c2, dist, size) in (_dendrogram ?? throw new InvalidOperationException("_dendrogram is null where it is required.")))
        {
            parent[c1] = nextId;
            parent[c2] = nextId;
            nextId++;
        }

        // Find root for each original point
        for (int i = 0; i < n; i++)
        {
            int current = i;
            while (parent[current] != current && clusterMap[current] < 0)
            {
                current = parent[current];
            }

            if (clusterMap[current] >= 0)
            {
                labels[i] = clusterMap[current];
            }
            else
            {
                // Point is in its own cluster (no merges)
                labels[i] = clusterMap[i] >= 0 ? clusterMap[i] : 0;
            }
        }

        return ClusteringTensorOps.FromIntArray<T>(labels);
    }

    private void ComputeClusterCenters(Matrix<T> x)
    {
        if (Labels is null || NumClusters <= 0)
        {
            // No clusters: no centers, rather than the previous fit's
            ClusterCenters = null;
            return;
        }

        // Mean of each cluster's members (empty clusters stay at zero)
        ClusterCenters = ClusteringTensorOps.ClusterMeans(x, Labels, NumClusters, out _);
    }

    /// <inheritdoc/>
    private protected override Func<Matrix<T>, int[]>? RuleForNewRows => NearestCenterRule(_options.DistanceMetric);

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();

        return RuleForNewRows is { } rule ? PredictKeepingTrainingLabels(x, rule) : new Vector<T>(x.Rows);
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets labels for a given number of clusters from the dendrogram.
    /// </summary>
    /// <param name="numClusters">The desired number of clusters.</param>
    /// <returns>Cluster labels for the specified number of clusters.</returns>
    public Vector<T> GetLabelsForNClusters(int numClusters)
    {
        ValidateIsTrained();
        if (_dendrogram is null || Labels is null)
        {
            throw new InvalidOperationException(
                "The model has no dendrogram. Saved files leave it out unless SaveTrainingRows in the model's options, or ModelSaveOptions.IncludeTrainingData for a saved result, was set.");
        }

        int n = Labels.Length;
        if (numClusters <= 0 || numClusters > n)
        {
            throw new ArgumentException($"Number of clusters must be between 1 and {n}.");
        }

        // Cut the dendrogram at the appropriate level
        int numMerges = n - numClusters;

        var parent = new int[2 * n - 1];
        for (int i = 0; i < parent.Length; i++)
        {
            parent[i] = i;
        }

        int nextId = n;
        for (int m = 0; m < numMerges && m < _dendrogram.Count; m++)
        {
            var (c1, c2, dist, size) = _dendrogram[m];
            parent[c1] = nextId;
            parent[c2] = nextId;
            nextId++;
        }

        // Find unique clusters
        var rootToCluster = new Dictionary<int, int>();
        var labels = new int[n];

        for (int i = 0; i < n; i++)
        {
            int root = FindRoot(parent, i);
            if (!rootToCluster.ContainsKey(root))
            {
                rootToCluster[root] = rootToCluster.Count;
            }
            labels[i] = rootToCluster[root];
        }

        return ClusteringTensorOps.FromIntArray<T>(labels);
    }

    private int FindRoot(int[] parent, int i)
    {
        while (parent[i] != i)
        {
            parent[i] = parent[parent[i]]; // Path compression
            i = parent[i];
        }
        return i;
    }
}
