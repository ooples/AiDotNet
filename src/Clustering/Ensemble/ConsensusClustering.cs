using AiDotNet.Clustering.Hierarchical;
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
/// is saved with <see cref="AiDotNet.Models.Options.ModelSaveOptions.IncludeTrainingData"/>. The points that
/// <see cref="ClusteringOptions{T}.PredictionRule"/> assigns rows by are saved, and one can be equal to a training row. For
/// sensitive data use <see cref="ClusterPredictionRule.NearestCenter"/>, which saves only the centers. The center of a cluster with one row is that row.</para>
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

    private protected override bool UsesDistanceMetric => false;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _coAssociationMatrix;
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new ConsensusClustering instance.
    /// </summary>
    /// <param name="options">The consensus clustering options.</param>
    public ConsensusClustering(ConsensusClusteringOptions<T>? options = null)
        : base(options ??= new ConsensusClusteringOptions<T>())
    {
        _options = options;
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
        x = TrainingColumns(x);
        int n = x.Rows;
        int d = x.Columns;
        NumFeatures = d;
        if (n == 0 || d == 0) throw new ArgumentException("Input data cannot be empty.");
        HostDoubles.RequireFinite(HostDoubles.Of(x), "Input data contains NaN or Infinity values.");
        if (_options.NumBaseClusterings < 1)
        {
            throw new ArgumentException($"NumBaseClusterings must be at least 1, not {_options.NumBaseClusterings}.");
        }

        if (_options.NumClusters is { } wanted && (wanted < 1 || wanted > n))
        {
            throw new ArgumentException($"NumClusters must be between 1 and the number of rows ({n}), not {wanted}.");
        }

        RetainLabelledTrainingRows(x);

        var rand = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        int[] finalLabels;
        if (_options.Method == ConsensusMethod.Voting)
        {
            // Voting needs every base clustering to have the target number of clusters
            int k = _options.NumClusters ?? throw new InvalidOperationException(
                "ConsensusMethod.Voting needs NumClusters: every base clustering is relabelled onto the same k labels.");
            var baseClusterings = new List<int[]>();
            for (int b = 0; b < _options.NumBaseClusterings; b++)
            {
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
                int k = Math.Min(n, rand.Next(2, Math.Max(3, (int)Math.Sqrt(n))));
                baseClusterings.Add(GenerateBaseClustering(x, n, k, rand));
            }

            _coAssociationMatrix = BuildCoAssociationMatrix(baseClusterings, n);
            finalLabels = ApplyFinalClustering(_coAssociationMatrix, n, rand);
        }

        // Set results
        NumClusters = finalLabels.Distinct().Where(l => l >= 0).Count();
        Labels = ClusteringTensorOps.FromIntArray<T>(finalLabels);

        // Compute cluster centers
        ComputeClusterCenters(x, finalLabels, n, d);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        FitPredictionRule(x);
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
            if (n == 0) break;

            var members = ClusteringTensorOps.OneHotMask(ClusteringTensorOps.FromIntArray<T>(clustering), clustering.Max() + 1);
            together = Engine.TensorAdd(together, Engine.TensorMatMul(members, Engine.TensorTranspose(members)));
        }

        return Engine.TensorDivideScalar(together, _numOps.FromDouble(clusterings.Count)).ToMatrix();
    }

    // Fred and Jain (2005): the number of clusters that lasts longest while the merge distance grows. One cluster is not
    // considered, because it lasts forever.
    private static int LongestLived(LinkageTree tree)
    {
        int best = 1;
        double longest = double.NegativeInfinity;
        for (int clusters = 2; clusters <= tree.Leaves; clusters++)
        {
            int merges = tree.Leaves - clusters;
            double lifetime = tree.Distances[merges] - (merges > 0 ? tree.Distances[merges - 1] : 0);
            if (lifetime > longest) (best, longest) = (clusters, lifetime);
        }

        return best;
    }

    private int[] ApplyFinalClustering(Matrix<T> coAssoc, int n, Random rand)
    {
        var together = HostDoubles.Of(coAssoc);
        var distances = new double[HierarchicalLinkage.CondensedLength(n)];
        for (int i = 0, at = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++) distances[at++] = 1 - together[i * n + j];
        }

        var tree = HierarchicalLinkage.Build(
            distances, n, _options.Method == ConsensusMethod.EvidenceAccumulation ? LinkageMethod.Single : LinkageMethod.Average);
        int clusters = _options.NumClusters ?? LongestLived(tree);
        if (_options.FinalAlgorithm != FinalClusteringAlgorithm.Spectral) return LinkageTree.Cut(tree.Left, tree.Right, n, clusters);

        var spectral = new SpectralClustering<T>(new SpectralOptions<T>
        {
            NumClusters = clusters,
            Affinity = AffinityType.Precomputed,
            AssignLabels = SpectralAssignment.KMeans,
            PredictionRule = ClusterPredictionRule.NearestCenter, // only its labels are used
            Seed = rand.Next()
        });
        spectral.Train(coAssoc);
        return ClusteringTensorOps.ToIntArray(spectral.Labels ?? throw new InvalidOperationException("Spectral clustering returned no labels."));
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
            var labels = clusterings[b];
            var relabel = Enumerable.Range(0, k).ToArray();
            if (b > 0)
            {
                var overlap = new double[k, k];
                for (int i = 0; i < n; i++)
                    for (int c = 0; c < k; c++)
                        overlap[labels[i], c] += votes[i, c];
                relabel = LabelMatching.MaximumAssignment(overlap, k);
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

    private void ComputeClusterCenters(Matrix<T> x, int[] labels, int n, int d)
    {
        ClusterCenters = NumClusters == 0
            ? new Matrix<T>(0, d)
            : ClusteringTensorOps.ClusterMeans(x, ClusteringTensorOps.FromIntArray<T>(labels), NumClusters, out _);
    }

    /// <inheritdoc />
    private protected override ClusterPredictionRule? DefaultPredictionRule => ClusterPredictionRule.RepresentativePoints;

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        if (ClusterCenters is null || NumClusters == 0)
        {
            return new Vector<T>(x.Rows);
        }

        var centers = ClusterCenters.Rows == NumClusters
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, ClusterCenters.Columns);
        return AssignByPredictionRule(x,
            rows => ClusteringTensorOps.ArgMinRows(ClusteringTensorOps.SquaredDistances(rows, centers)));
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }
}
