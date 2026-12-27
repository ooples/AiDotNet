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

        BuildCancellation.ThrowIfRequested();
        var distances = ComputeDistanceMatrix(x);

        // Every active cluster has a slot, and a merged cluster takes the slot of the later of the two. ids[s] is the
        // cluster in slot s, or -1 when the slot is empty.
        var ids = Enumerable.Range(0, n).ToArray();
        var sizes = Enumerable.Repeat(1, n).ToArray();

        // The closest later slot of every slot, so that a merge looks again only at the slots it affects
        var nearest = new int[n];
        var smallest = new T[n];
        for (int slot = 0; slot < n; slot++)
        {
            if ((slot & 255) == 0) BuildCancellation.ThrowIfRequested();
            FindNearest(distances, ids, slot, nearest, smallest);
        }

        var dendrogram = new List<(int, int, T, int)>();
        int remaining = n;

        // Main loop: merge until desired number of clusters
        int targetClusters = _options.DistanceThreshold.HasValue ? 1 : _options.NumClusters;

        while (remaining > targetClusters)
        {
            BuildCancellation.ThrowIfRequested();

            // Find closest pair
            int first = ClosestSlot(nearest, smallest);
            if (first < 0)
            {
                break; // No more pairs to merge
            }

            // Check distance threshold
            int second = nearest[first];
            if (ExceedsDistanceThreshold(smallest[first]))
            {
                break;
            }

            // Record merge
            dendrogram.Add((ids[first], ids[second], smallest[first], sizes[first] + sizes[second]));
            Merge(distances, ids, sizes, nearest, smallest, first, second, 2 * n - remaining);
            remaining--;
        }

        // Assign final cluster labels
        _dendrogram = dendrogram;
        Labels = AssignLabels(n, ids.Where(id => id >= 0).ToArray());
        NumClusters = remaining;

        // Compute cluster centers
        ComputeClusterCenters(x);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).

        IsTrained = true;
    }

    /// <summary>True when a distance threshold is configured and the merge distance exceeds it.</summary>
    private bool ExceedsDistanceThreshold(T distance)
        => _options.DistanceThreshold.HasValue &&
           NumOps.GreaterThan(distance, NumOps.FromDouble(_options.DistanceThreshold.Value));

    private Matrix<T> ComputeDistanceMatrix(Matrix<T> x)
    {
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var pairwise = metric.ComputePairwise(x);
        if (_options.Linkage != LinkageMethod.Ward)
        {
            // A copy: merging overwrites the distances, and a caller's own metric may hand out a matrix it keeps
            return pairwise.Clone();
        }

        // Ward works on squared distances
        var tensor = Tensor<T>.FromMatrix(pairwise);
        return Engine.TensorMultiply(tensor, tensor).ToMatrix();
    }

    /// <summary>Finds the first later slot with the strictly smallest distance to <paramref name="slot"/>, or -1.</summary>
    [AiDotNet.Attributes.ScalarKernel("An arg-min over the filled slots of one row; copying them out for an engine op costs more than the scan.")]
    private void FindNearest(Matrix<T> distances, int[] ids, int slot, int[] nearest, T[] smallest)
    {
        int n = ids.Length;
        var row = distances.AsSpan().Slice(slot * n, n);
        int best = -1;
        T bestDistance = NumOps.MaxValue;
        for (int other = slot + 1; other < n; other++)
        {
            if (ids[other] < 0 || !NumOps.LessThan(row[other], bestDistance)) continue;
            best = other;
            bestDistance = row[other];
        }

        nearest[slot] = best;
        smallest[slot] = bestDistance;
    }

    /// <summary>The first slot whose nearest later slot is closest, or -1 when no pair has a finite distance.</summary>
    [AiDotNet.Attributes.ScalarKernel("An arg-min that skips slots without a neighbor.")]
    private int ClosestSlot(int[] nearest, T[] smallest)
    {
        int best = -1;
        for (int slot = 0; slot < nearest.Length; slot++)
        {
            if (nearest[slot] >= 0 && (best < 0 || NumOps.LessThan(smallest[slot], smallest[best]))) best = slot;
        }

        return best;
    }

    /// <summary>Joins the clusters of two slots, <paramref name="first"/> before <paramref name="second"/>.</summary>
    [AiDotNet.Attributes.ScalarKernel("Compares one new distance per slot with the slot's smallest; the distances themselves come from engine ops.")]
    private void Merge(
        Matrix<T> distances, int[] ids, int[] sizes, int[] nearest, T[] smallest, int first, int second, int newCluster)
    {
        // Lance-Williams update against every other cluster. The values of the empty slots are never read.
        var joined = ComputeLinkageDistances(
            distances.GetRow(first).AsTensor(),
            distances.GetRow(second).AsTensor(),
            smallest[first],
            NumOps.FromDouble(sizes[first]),
            NumOps.FromDouble(sizes[second]),
            ClusteringTensorOps.FromIntArray<T>(sizes).AsTensor()).ToVector();
        Engine.SetRow(distances, second, joined);
        Engine.SetColumn(distances, second, joined);

        ids[second] = newCluster;
        sizes[second] += sizes[first];
        ids[first] = -1;
        sizes[first] = 0;
        nearest[first] = -1;

        // Only earlier slots compare themselves with the merged cluster's slot
        var toMerged = joined.AsSpan();
        for (int slot = 0; slot < second; slot++)
        {
            if (ids[slot] < 0) continue;
            if (nearest[slot] == first || nearest[slot] == second)
            {
                FindNearest(distances, ids, slot, nearest, smallest);
            }
            else if (NumOps.LessThan(toMerged[slot], smallest[slot])
                || (second < nearest[slot] && NumOps.Equals(toMerged[slot], smallest[slot])))
            {
                nearest[slot] = second;
                smallest[slot] = toMerged[slot];
            }
        }

        FindNearest(distances, ids, second, nearest, smallest);
    }

    private Tensor<T> ComputeLinkageDistances(
        Tensor<T> dIK, Tensor<T> dJK, T dIJ,
        T sizeI, T sizeJ, Tensor<T> sizeK)
    {
        T sizeIJ = NumOps.Add(sizeI, sizeJ);
        Tensor<T> SizeWeighted() => Engine.TensorDivideScalar(
            Engine.TensorAdd(Engine.TensorMultiplyScalar(dIK, sizeI), Engine.TensorMultiplyScalar(dJK, sizeJ)), sizeIJ);
        Tensor<T> HalfSum() => Engine.TensorMultiplyScalar(Engine.TensorAdd(dIK, dJK), NumOps.FromDouble(0.5));

        switch (_options.Linkage)
        {
            case LinkageMethod.Complete:
                return Engine.TensorMax(dIK, dJK);

            case LinkageMethod.Average:
                return SizeWeighted();

            case LinkageMethod.Weighted:
                return HalfSum();

            case LinkageMethod.Ward:
            {
                // ((sI + sK) dIK + (sJ + sK) dJK - sK dIJ) / (sI + sJ + sK)
                var numerator = Engine.TensorSubtract(
                    Engine.TensorAdd(
                        Engine.TensorMultiply(Engine.TensorAddScalar(sizeK, sizeI), dIK),
                        Engine.TensorMultiply(Engine.TensorAddScalar(sizeK, sizeJ), dJK)),
                    Engine.TensorMultiplyScalar(sizeK, dIJ));
                return Engine.TensorDivide(numerator, Engine.TensorAddScalar(sizeK, sizeIJ));
            }

            case LinkageMethod.Centroid:
                return Engine.TensorSubtractScalar(
                    SizeWeighted(),
                    NumOps.Divide(NumOps.Multiply(NumOps.Multiply(sizeI, sizeJ), dIJ), NumOps.Multiply(sizeIJ, sizeIJ)));

            case LinkageMethod.Median:
                return Engine.TensorSubtractScalar(HalfSum(), NumOps.Divide(dIJ, NumOps.FromDouble(4.0)));

            default:
                // Single linkage
                return Engine.TensorMin(dIK, dJK);
        }
    }

    private Vector<T> AssignLabels(int n, int[] finalClusters)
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
