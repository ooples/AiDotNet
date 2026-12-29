using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Clustering.Ensemble;

/// <summary>
/// Consensus (Ensemble) Clustering implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Consensus clustering combines multiple base clusterings to produce a more
/// robust final result. It builds a co-association matrix showing how often
/// pairs of points are clustered together, then clusters this matrix.
/// </para>
/// <para>
/// Algorithm:
/// 1. Generate multiple base clusterings (e.g., K-Means with different k or seeds)
/// 2. Build co-association matrix: C[i,j] = frequency of i and j in same cluster
/// 3. Apply final clustering to the co-association matrix
/// </para>
/// <para><b>For Beginners:</b> Consensus clustering combines multiple opinions.
///
/// Think of it like a jury:
/// - Multiple clusterings give their "verdict"
/// - We count how often they agree
/// - The final answer is based on majority agreement
///
/// The co-association matrix captures:
/// - "Points A and B were in the same cluster in 8 out of 10 runs"
/// - This creates a similarity measure between all pairs
/// - We then cluster based on this similarity
///
/// Benefits:
/// - More stable than single clustering
/// - Less sensitive to initialization
/// - Can combine different algorithms
/// </para>
/// <para><b>Privacy:</b> a saved file leaves the training rows out, unless a result
/// is saved with <see cref="AiDotNet.Models.Options.ModelSaveOptions.IncludeTrainingData"/>. Of a row that the rule for
/// new rows would move to another cluster, the file has a hash, which tells whether a guessed row was a training row. The center of a cluster with one row is that row.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ConsensusClustering&lt;double&gt;(new ConsensusClusteringOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Cluster Ensembles - A Knowledge Reuse Framework for Combining Multiple Partitions", "https://doi.org/10.1162/153244303321897735", Year = 2003, Authors = "Alexander Strehl, Joydeep Ghosh")]
public partial class ConsensusClustering<T> : ClusteringBase<T>
{
    private readonly ConsensusClusteringOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _coAssociationMatrix;
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new ConsensusClustering instance.
    /// </summary>
    /// <param name="options">The consensus clustering options.</param>
    public ConsensusClustering(ConsensusClusteringOptions<T>? options = null)
        : base(new ClusteringOptions<T>())
    {
        _options = options ?? new ConsensusClusteringOptions<T>();
        _numOps = MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Gets the co-association matrix.
    /// </summary>
    public Matrix<T>? CoAssociationMatrix => _coAssociationMatrix;

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (ConsensusClustering<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int d = x.Columns;
        NumFeatures = d;
        RetainLabelledTrainingRows(x);

        var rand = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        int[] finalLabels;
        if (_options.Method == ConsensusMethod.Voting)
        {
            // Voting needs every base clustering to have the target number of clusters
            int k = _options.NumClusters ?? throw new InvalidOperationException(
                "ConsensusMethod.Voting needs NumClusters: every base clustering is relabelled onto the same k labels.");
            var baseClusterings = new List<int[]>();
            for (int b = 0; b < _options.NumBaseClusterings; b++)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                baseClusterings.Add(GenerateBaseClustering(x, n, k, rand));
            }

            _coAssociationMatrix = BuildCoAssociationMatrix(baseClusterings, n);
            finalLabels = Vote(baseClusterings, n, k);
        }
        else
        {
            // Base clusterings with a random k in [2, sqrt(n))
            var baseClusterings = new List<int[]>();
            for (int b = 0; b < _options.NumBaseClusterings; b++)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                int k = rand.Next(2, Math.Max(3, (int)Math.Sqrt(n)));
                baseClusterings.Add(GenerateBaseClustering(x, n, k, rand));
            }

            _coAssociationMatrix = BuildCoAssociationMatrix(baseClusterings, n);
            int targetClusters = _options.NumClusters ?? EstimateNumClusters(_coAssociationMatrix, n);
            finalLabels = ApplyFinalClustering(_coAssociationMatrix, n, targetClusters, rand);
        }

        // Set results
        NumClusters = finalLabels.Distinct().Where(l => l >= 0).Count();
        Labels = ClusteringTensorOps.FromIntArray<T>(finalLabels);

        // Compute cluster centers
        ComputeClusterCenters(x, finalLabels, n, d);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        IsTrained = true;
    }

    private int[] GenerateBaseClustering(Matrix<T> x, int n, int k, Random rand)
    {
        // One k-means run from a random seed
        var kmeans = new KMeans<T>(new KMeansOptions<T>
        {
            NumClusters = k,
            MaxIterations = 100,
            NumInitializations = 1,
            Seed = rand.Next()
        });

        kmeans.Train(x);
        return ClusteringTensorOps.ToIntArray(kmeans.Labels ?? new Vector<T>(n));
    }

    private Matrix<T> BuildCoAssociationMatrix(List<int[]> clusterings, int n)
    {
        // Fraction of clusterings that put each pair together: sum_b M_b M_b^T / B (M_b one-hot memberships)
        var together = Tensor<T>.CreateZeros(new[] { n, n });
        foreach (var clustering in clusterings)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            if (n == 0) break;

            var members = ClusteringTensorOps.OneHotMask(ClusteringTensorOps.FromIntArray<T>(clustering), clustering.Max() + 1);
            together = Engine.TensorAdd(together, Engine.TensorMatMul(members, Engine.TensorTranspose(members)));
        }

        return Engine.TensorDivideScalar(together, _numOps.FromDouble(clusterings.Count)).ToMatrix();
    }

    private const int CancellationCheckInterval = 32;

    private int EstimateNumClusters(Matrix<T> coAssoc, int n)
    {
        // Simple heuristic based on the matrix structure:
        // count distinct "strong" groups (high co-association)
        var visited = new bool[n];
        int numClusters = 0;
        var strong = ClusteringTensorOps.ToBoolArray(
            Engine.TensorGreaterThan(Tensor<T>.FromMatrix(coAssoc), _numOps.FromDouble(0.5)).ToVector());

        for (int i = 0; i < n; i++)
        {
            if (i % CancellationCheckInterval == 0) AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            if (visited[i]) continue;

            visited[i] = true;
            numClusters++;

            // Mark all strongly connected points
            for (int j = i + 1; j < n; j++)
            {
                if (!visited[j] && strong[i * n + j])
                {
                    visited[j] = true;
                }
            }
        }

        return Math.Max(2, numClusters);
    }

    /// <summary>
    /// The final partition of the co-association matrix C. Spectral: spectral clustering with C as the precomputed
    /// affinity. Hierarchical: agglomerative clustering of the distances 1 - C, with average linkage for
    /// CoAssociation and single linkage for EvidenceAccumulation (Fred and Jain 2005, EAC-SL).
    /// </summary>
    private int[] ApplyFinalClustering(Matrix<T> coAssoc, int n, int numClusters, Random rand)
    {
        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        if (_options.FinalAlgorithm == FinalClusteringAlgorithm.Spectral)
        {
            var spectral = new SpectralClustering<T>(new SpectralOptions<T>
            {
                NumClusters = Math.Max(1, Math.Min(numClusters, n)),
                Affinity = AffinityType.Precomputed,
                AssignLabels = SpectralAssignment.KMeans,
                Seed = rand.Next()
            });
            spectral.Train(coAssoc);
            return ClusteringTensorOps.ToIntArray(spectral.Labels ?? new Vector<T>(n));
        }

        var distMatrix = Engine.ScalarMinusTensor(_numOps.One, Tensor<T>.FromMatrix(coAssoc));
        return AgglomerativeCluster(distMatrix, n, numClusters, _options.Method == ConsensusMethod.EvidenceAccumulation);
    }

    /// <summary>
    /// Cumulative voting (Dudoit and Fridlyand 2003): the first clustering casts one vote per point for its label;
    /// each later one is relabelled by the permutation that agrees most with the votes so far (Hungarian matching)
    /// and then votes. A point's label is its most-voted label (the lowest on ties), renumbered by first appearance.
    /// </summary>
    private static int[] Vote(List<int[]> clusterings, int n, int k)
    {
        var votes = new double[n, k];
        for (int b = 0; b < clusterings.Count; b++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var labels = clusterings[b];
            var relabel = Enumerable.Range(0, k).ToArray();
            if (b > 0)
            {
                var overlap = new double[k, k];
                for (int i = 0; i < n; i++)
                    for (int c = 0; c < k; c++)
                        overlap[labels[i], c] += votes[i, c];
                relabel = MaximumAssignment(overlap, k);
            }

            for (int i = 0; i < n; i++) votes[i, relabel[labels[i]]]++;
        }

        var result = new int[n];
        var renumber = new Dictionary<int, int>();
        for (int i = 0; i < n; i++)
        {
            int best = 0;
            for (int c = 1; c < k; c++)
                if (votes[i, c] > votes[i, best]) best = c;
            if (!renumber.TryGetValue(best, out int id))
            {
                id = renumber.Count;
                renumber[best] = id;
            }

            result[i] = id;
        }

        return result;
    }

    /// <summary>The permutation p maximizing sum_a weights[a, p[a]] (Hungarian algorithm on the negated weights).</summary>
    private static int[] MaximumAssignment(double[,] weights, int k)
    {
        // Kuhn-Munkres with potentials, 1-based rows and columns; column 0 is the virtual start
        var u = new double[k + 1];
        var v = new double[k + 1];
        var match = new int[k + 1];
        var way = new int[k + 1];
        for (int row = 1; row <= k; row++)
        {
            match[0] = row;
            int column = 0;
            var minimum = Enumerable.Repeat(double.PositiveInfinity, k + 1).ToArray();
            var used = new bool[k + 1];
            do
            {
                used[column] = true;
                int current = match[column], next = 0;
                double delta = double.PositiveInfinity;
                for (int j = 1; j <= k; j++)
                {
                    if (used[j]) continue;
                    double reduced = -weights[current - 1, j - 1] - u[current] - v[j];
                    if (reduced < minimum[j])
                    {
                        minimum[j] = reduced;
                        way[j] = column;
                    }

                    if (minimum[j] < delta)
                    {
                        delta = minimum[j];
                        next = j;
                    }
                }

                for (int j = 0; j <= k; j++)
                {
                    if (used[j])
                    {
                        u[match[j]] += delta;
                        v[j] -= delta;
                    }
                    else
                    {
                        minimum[j] -= delta;
                    }
                }

                column = next;
            }
            while (match[column] != 0);

            do
            {
                int previous = way[column];
                match[column] = match[previous];
                column = previous;
            }
            while (column != 0);
        }

        var assignment = new int[k];
        for (int j = 1; j <= k; j++) assignment[match[j] - 1] = j - 1;
        return assignment;
    }

    private int[] AgglomerativeCluster(Tensor<T> distMatrix, int n, int numClusters, bool singleLinkage)
    {
        // Initialize: each point is its own cluster
        var clusterAssignments = new int[n];
        for (int i = 0; i < n; i++)
        {
            clusterAssignments[i] = i;
        }

        var activeClusters = new HashSet<int>(Enumerable.Range(0, n));
        var clusterDist = distMatrix;
        var active = n == 0 ? new Vector<T>(0) : Engine.Fill(n, _numOps.One);

        // Track merge history: when cluster B merges into A, record mergedInto[B] = A
        var mergedInto = new Dictionary<int, int>();
        var sizes = Enumerable.Repeat(1, n).ToArray();

        // Merge until we have the desired number of clusters
        while (activeClusters.Count > numClusters)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            // Find closest pair
            if (!TryFindClosestPair(clusterDist, active, out int merge1, out int merge2)) break;

            // Track the merge before updating assignments
            mergedInto[merge2] = merge1;

            // Merge cluster2 into cluster1
            for (int i = 0; i < n; i++)
            {
                if (clusterAssignments[i] == merge2)
                {
                    clusterAssignments[i] = merge1;
                }
            }

            // Update distances (average linkage)
            clusterDist = LinkageMerge(clusterDist, merge1, merge2, sizes[merge1], sizes[merge2], singleLinkage);
            sizes[merge1] += sizes[merge2];
            active = Deactivate(active, merge2);

            activeClusters.Remove(merge2);
        }

        // Renumber clusters from 0
        var clusterMap = new Dictionary<int, int>();
        int clusterNum = 0;
        foreach (int c in activeClusters.OrderBy(x => x))
        {
            clusterMap[c] = clusterNum++;
        }

        var result = new int[n];
        for (int i = 0; i < n; i++)
        {
            int cluster = clusterAssignments[i];

            // Follow the merge chain to find the final active cluster
            while (!activeClusters.Contains(cluster) && mergedInto.ContainsKey(cluster))
            {
                cluster = mergedInto[cluster];
            }

            // Fallback if still not in active clusters (should not happen normally)
            if (!activeClusters.Contains(cluster))
            {
                cluster = activeClusters.First();
            }

            result[i] = clusterMap.ContainsKey(cluster) ? clusterMap[cluster] : 0;
        }

        return result;
    }

    /// <summary>
    /// The closest pair of distinct active clusters (first in row-major order on ties, so merge1 &lt; merge2);
    /// false when no pair has a distance below MaxValue.
    /// </summary>
    private bool TryFindClosestPair(Tensor<T> clusterDist, Vector<T> active, out int merge1, out int merge2)
    {
        int n = active.Length;
        merge1 = -1;
        merge2 = -1;
        if (n < 2)
        {
            return false;
        }

        var shape = new[] { n, n };
        var activeRows = Engine.TensorBroadcastTo(Tensor<T>.FromVector(active, new[] { n, 1 }), shape);
        var activeColumns = Engine.TensorBroadcastTo(Tensor<T>.FromVector(active, new[] { 1, n }), shape);
        var offDiagonal = Engine.ScalarMinusTensor(_numOps.One, Engine.TensorEye<T>(n));
        var valid = Engine.TensorMultiply(Engine.TensorMultiply(activeRows, activeColumns), offDiagonal);
        var candidates = Engine.TensorWhere(valid, clusterDist, Engine.TensorFullLike(clusterDist, _numOps.MaxValue));

        var flat = Engine.Reshape(candidates, new[] { n * n }).ToVector();
        int best = ClusteringTensorOps.ArgMin(flat);
        if (!_numOps.LessThan(flat[best], _numOps.MaxValue))
        {
            return false;
        }

        merge1 = best / n;
        merge2 = best % n;
        return true;
    }

    /// <summary>Marks a cluster as merged away.</summary>
    private Vector<T> Deactivate(Vector<T> active, int index)
        => Engine.Scatter(active.AsTensor(), Vector<int>.Wrap(new[] { index }).AsTensor(), Tensor<T>.CreateZeros(new[] { 1 }), 0).ToVector();

    /// <summary>
    /// The distance from the merged cluster to every other cluster c. Average linkage (UPGMA, the mean distance over
    /// all pairs of members), with sizes s1 and s2: (s1 d(merge1, c) + s2 d(merge2, c)) / (s1 + s2). Single linkage
    /// (the closest pair of members): min(d(merge1, c), d(merge2, c)).
    /// </summary>
    private Tensor<T> LinkageMerge(Tensor<T> clusterDist, int merge1, int merge2, int size1, int size2, bool singleLinkage)
    {
        int n = clusterDist.Shape[0];
        var shape = new[] { n, n };
        var distances = clusterDist.ToMatrix();
        double total = size1 + size2;
        var merged = singleLinkage
            ? Engine.Min(distances.GetRow(merge1), distances.GetRow(merge2)).AsTensor()
            : Engine.TensorAdd(
            Engine.TensorMultiplyScalar(distances.GetRow(merge1).AsTensor(), _numOps.FromDouble(size1 / total)),
            Engine.TensorMultiplyScalar(distances.GetRow(merge2).AsTensor(), _numOps.FromDouble(size2 / total)));

        // Keep the merged clusters' own entries (the diagonal and the merge1/merge2 pair) unchanged
        // Indicators of the two merged clusters, built from int ids (a ramp 0..n-1 in T merges neighbouring
        // indices above 2048 in half precision)
        var isMerge1 = Engine.Reshape(ClusteringTensorOps.OneHotRows<T>(new[] { merge1 }, n), new[] { n });
        var isMerge2 = Engine.Reshape(ClusteringTensorOps.OneHotRows<T>(new[] { merge2 }, n), new[] { n });
        var keep = Engine.TensorAdd(isMerge1, isMerge2);
        var update = Engine.TensorWhere(keep, distances.GetRow(merge1).AsTensor(), merged);

        var rowMask = Engine.TensorBroadcastTo(Engine.Reshape(isMerge1, new[] { n, 1 }), shape);
        var columnMask = Engine.TensorBroadcastTo(Engine.Reshape(isMerge1, new[] { 1, n }), shape);
        var withRow = Engine.TensorWhere(rowMask, Engine.TensorBroadcastTo(Engine.Reshape(update, new[] { 1, n }), shape), clusterDist);
        return Engine.TensorWhere(columnMask, Engine.TensorBroadcastTo(Engine.Reshape(update, new[] { n, 1 }), shape), withRow);
    }

    private void ComputeClusterCenters(Matrix<T> x, int[] labels, int n, int d)
    {
        // Mean of each cluster's members (empty clusters stay at zero)
        ClusterCenters = NumClusters == 0
            ? new Matrix<T>(0, d)
            : ClusteringTensorOps.ClusterMeans(x, ClusteringTensorOps.FromIntArray<T>(labels), NumClusters, out _);
    }

    /// <inheritdoc/>
    private protected override Func<Matrix<T>, int[]>? RuleForNewRows => NearestCenterRule(null);

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();

        // Training rows keep the consensus labels (the co-association votes, not a nearest-center rule, put them
        // there); any other row joins the nearest center (first on ties)
        return RuleForNewRows is { } rule ? PredictKeepingTrainingLabels(x, rule) : new Vector<T>(x.Rows);
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }
}
