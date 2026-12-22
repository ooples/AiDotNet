using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Spectral;

/// <summary>
/// Spectral Clustering implementation using graph Laplacian eigendecomposition.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Spectral clustering works by:
/// 1. Building an affinity (similarity) matrix
/// 2. Computing the graph Laplacian
/// 3. Finding eigenvectors corresponding to smallest eigenvalues
/// 4. Clustering points in the reduced eigenspace
/// </para>
/// <para><b>For Beginners:</b> Spectral clustering is like finding communities in a network.
///
/// The key insight: Similar points should be in the same cluster.
/// Instead of looking at distances directly, we:
/// 1. Build a "friendship network" where similar points are connected
/// 2. Find the natural groups in this network
/// 3. Use these groups as clusters
///
/// This works better than K-Means when:
/// - Clusters aren't round/spherical
/// - Clusters have complex shapes (moons, spirals)
/// - You care about connectivity, not just distance
/// </para>
/// <para><b>Privacy:</b> a saved file leaves the training rows out unless
/// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set. Without them, a loaded model labels a training row by its
/// rule for new rows, which may differ from the row's label in <see cref="ClusteringBase{T}.Labels"/>. The center of a cluster with one row is that row. The affinity
/// matrix and the embedding are left out too, since rows can be worked out from distances.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SpectralClustering&lt;double&gt;(new SpectralOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// Vector&lt;double&gt;? labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("On Spectral Clustering: Analysis and an algorithm", "https://proceedings.neurips.cc/paper/2001/hash/801272ee79cfde7fa5960571fee36b9b-Abstract.html", Year = 2002, Authors = "Andrew Ng, Michael Jordan, Yair Weiss")]
public partial class SpectralClustering<T> : ClusteringBase<T>
{
    private readonly SpectralOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.Scratch] // declared in RegisterState, which leaves it out of shared files
    private Matrix<T>? _embedding;
    [AiDotNet.Attributes.Scratch] // declared in RegisterState, which leaves it out of shared files
    private Matrix<T>? _affinityMatrix;

    /// <summary>
    /// Initializes a new SpectralClustering instance.
    /// </summary>
    /// <param name="options">The spectral clustering options.</param>
    public SpectralClustering(SpectralOptions<T>? options = null)
        : base(options ??= new SpectralOptions<T>())
    {
        _options = options;
        NumClusters = _options.NumClusters;
    }

    /// <summary>
    /// Gets the spectral embedding.
    /// It is null after loading from a file, unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> was set.
    /// </summary>
    public Matrix<T>? Embedding => _embedding;

    /// <summary>
    /// Gets the affinity matrix.
    /// It is null after loading from a file, unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> was set.
    /// </summary>
    public Matrix<T>? AffinityMatrix => _affinityMatrix;

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (SpectralClustering<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    private protected override bool ColumnsAreFeatures => _options.Affinity != AffinityType.Precomputed;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.Declare("SpectralClustering._embedding", () => WritesTrainingRows ? _embedding : null, value => _embedding = value);
        state.Declare("SpectralClustering._affinityMatrix", () => WritesTrainingRows ? _affinityMatrix : null, value => _affinityMatrix = value);
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        RetainLabelledTrainingRows(x);
        int n = x.Rows;
        int d = x.Columns;
        NumFeatures = d;

        if (n < _options.NumClusters)
        {
            throw new ArgumentException($"Need at least {_options.NumClusters} samples for {_options.NumClusters} clusters.");
        }

        // Build affinity matrix
        _affinityMatrix = BuildAffinityMatrix(x);

        // Compute graph Laplacian (self-affinities are ignored, as in scikit-learn / SciPy's csgraph.laplacian)
        var (laplacian, sqrtDegree) = ComputeLaplacian(_affinityMatrix, n);

        // Eigenvectors of the k smallest eigenvalues, with scikit-learn's spectral_embedding conventions:
        // for a normalized Laplacian the eigenvectors of L_sym are mapped back by D^(-1/2) (the eigenvectors
        // of the random-walk Laplacian), and each vector's sign is fixed so its largest-magnitude entry is positive.
        _embedding = ComputeEigenvectors(laplacian, n, _options.NumClusters);
        if (_options.Normalization != LaplacianNormalization.Unnormalized)
        {
            _embedding = Engine.TensorDivide(
                Tensor<T>.FromMatrix(_embedding),
                Engine.TensorBroadcastTo(sqrtDegree, new[] { n, _options.NumClusters })).ToMatrix();
        }

        _embedding = DeterministicSignFlip(_embedding);

        // Cluster the embedding
        Labels = ClusterEmbedding(_embedding, n, _options.NumClusters);

        // Compute cluster centers in original space
        ComputeClusterCenters(x);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        IsTrained = true;
    }

    private Matrix<T> BuildAffinityMatrix(Matrix<T> x)
    {
        int n = x.Rows;

        switch (_options.Affinity)
        {
            case AffinityType.RBF:
                return BuildRBFAffinity(x, n);

            case AffinityType.NearestNeighbors:
                return BuildNearestNeighborsAffinity(x, n);

            case AffinityType.Precomputed:
                // Assume x is the affinity matrix
                return x.GetSubMatrix(0, 0, n, n);

            default:
                return BuildRBFAffinity(x, n);
        }
    }

    private Matrix<T> BuildRBFAffinity(Matrix<T> x, int n)
    {
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();

        // Gamma defaults to 1.0 as in scikit-learn; null asks for the data-scaled "scale" heuristic,
        // 1 / (sum of the per-feature variances), or 1/n_features when every feature is constant.
        T gamma;
        if (_options.Gamma.HasValue)
        {
            gamma = NumOps.FromDouble(_options.Gamma.Value);
        }
        else
        {
            // Sum of the per-feature population variances
            var centered = ClusteringTensorOps.SubtractRow(x, ClusteringTensorOps.ColumnMeans(x));
            T totalVar = Engine.TensorSum(Engine.ReduceMean(Engine.TensorSquare(centered), new[] { 0 }, false));
            gamma = NumOps.GreaterThan(totalVar, NumericTolerance.Of<T>(1e-10))
                ? NumOps.Divide(NumOps.One, totalVar)
                : NumOps.Divide(NumOps.One, NumOps.FromDouble(x.Columns));
        }

        // exp(-gamma * dist^2) off the diagonal, 1 on it
        var distances = Tensor<T>.FromMatrix(metric.ComputePairwise(x));
        var similarity = Engine.TensorExp(Engine.TensorNegate(Engine.TensorMultiplyScalar(Engine.TensorSquare(distances), gamma)));
        return Engine.TensorWhere(Engine.TensorEye<T>(n), Engine.TensorOnesLike(similarity), similarity).ToMatrix();
    }

    private Matrix<T> BuildNearestNeighborsAffinity(Matrix<T> x, int n)
    {
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        int k = Math.Min(_options.NumNeighbors, n - 1);
        if (k <= 0)
        {
            return new Matrix<T>(n, n);
        }

        // Pairwise distances; a point is never its own neighbour
        var shape = new[] { n, n };
        var distances = Tensor<T>.FromMatrix(metric.ComputePairwise(x));
        var offDiagonal = Engine.ScalarMinusTensor(NumOps.One, Engine.TensorEye<T>(n));
        var candidates = Engine.TensorWhere(offDiagonal, distances, Engine.TensorFullLike(distances, NumOps.MaxValue));

        // The k nearest per row, ties broken by lower index (stable ordering):
        // every distance below the k-th smallest, plus the first equal ones needed to reach k
        var (sorted, _) = Engine.TensorSort(candidates, 1, false);
        var kth = Engine.TensorBroadcastTo(Engine.TensorSlice(sorted, new[] { 0, k - 1 }, new[] { n, 1 }), shape);
        var below = Engine.TensorMultiply(Engine.TensorGreaterThan(kth, candidates), offDiagonal);
        var equal = Engine.TensorMultiply(Engine.TensorEquals(candidates, kth), offDiagonal);
        var needed = Engine.TensorBroadcastTo(
            Engine.ScalarMinusTensor(NumOps.FromDouble(k), Engine.ReduceSum(below, new[] { 1 }, true)), shape);
        var withinNeeded = Engine.TensorGreaterThan(
            Engine.TensorSubtract(needed, Engine.TensorCumSum(equal, 1)), NumOps.FromDouble(-0.5));
        var selected = Engine.TensorAdd(below, Engine.TensorMultiply(equal, withinNeeded));

        // Make symmetric
        return Engine.TensorMax(selected, Engine.TensorTranspose(selected)).ToMatrix();
    }

    private (Matrix<T> Laplacian, Tensor<T> SqrtDegree) ComputeLaplacian(Matrix<T> affinity, int n)
    {
        T epsilon = NumericTolerance.Of<T>(1e-10);
        var shape = new[] { n, n };
        var identity = Engine.TensorEye<T>(n);

        // Self-loops are dropped (as SciPy's csgraph.laplacian, used by scikit-learn): they cancel in D - W and
        // must not inflate the degrees that normalize the graph. The matrix is mirrored to be exactly symmetric.
        var raw = Tensor<T>.FromMatrix(affinity);
        var symmetric = Engine.TensorMultiplyScalar(Engine.TensorAdd(raw, Engine.TensorTranspose(raw)), NumOps.FromDouble(0.5));
        var weights = Engine.TensorWhere(identity, Engine.TensorZerosLike(symmetric), symmetric);

        // Degree of each node (sum of each row), as an [n, 1] column; isolated nodes get degree 1
        var degree = Engine.ReduceSum(weights, new[] { 1 }, true);
        var safeDegree = Engine.TensorWhere(
            Engine.TensorLessThan(degree, epsilon), Engine.TensorOnesLike(degree), degree);
        var sqrtDegree = Engine.TensorSqrt(safeDegree);

        if (_options.Normalization == LaplacianNormalization.Unnormalized)
        {
            // L = D - W
            var unnormalized = Engine.TensorSubtract(
                Engine.TensorMultiply(identity, Engine.TensorBroadcastTo(degree, shape)), weights).ToMatrix();
            return (unnormalized, sqrtDegree);
        }

        // L_sym = I - D^(-1/2) * W * D^(-1/2). The random-walk Laplacian L_rw = I - D^(-1) * W has the same
        // eigenvalues with eigenvectors D^(-1/2) u, so both use this symmetric matrix and map the vectors back.
        var scale = Engine.TensorMatMul(sqrtDegree, Engine.TensorTranspose(sqrtDegree));
        var normalized = Engine.TensorSubtract(identity, Engine.TensorDivide(weights, scale)).ToMatrix();
        return (normalized, sqrtDegree);
    }

    private Matrix<T> ComputeEigenvectors(Matrix<T> laplacian, int n, int k)
    {
        if (k == 0)
        {
            return new Matrix<T>(n, 0);
        }

        // Exact symmetric eigendecomposition; take the eigenvectors of the k smallest eigenvalues
        var eigen = new EigenDecomposition<T>(laplacian, EigenAlgorithmType.Jacobi);
        var (_, order) = Engine.TensorSort(eigen.EigenValues.AsTensor(), 0, descending: false);
        var smallest = order.ToArray().Take(k).ToArray();
        return ClusteringTensorOps.SelectColumns(Tensor<T>.FromMatrix(eigen.EigenVectors), smallest).ToMatrix();
    }

    /// <summary>
    /// Flips the sign of each column so that its first largest-magnitude entry is positive (scikit-learn's
    /// <c>_deterministic_vector_sign_flip</c>), making the embedding independent of the solver's sign choice.
    /// </summary>
    internal Matrix<T> DeterministicSignFlip(Matrix<T> embedding)
    {
        if (embedding.Rows == 0 || embedding.Columns == 0)
        {
            return embedding;
        }

        // Multiply each column by the sign of its first largest-magnitude entry. Comparing max + min against
        // zero cannot resolve a column such as [-1, 1], whose largest magnitudes tie with opposite signs.
        var columns = Tensor<T>.FromMatrix(embedding);
        int k = embedding.Columns;
        var firstLargest = Engine.TensorArgMax(Engine.TensorAbs(columns), 0).ToArray();
        var flatIndex = new int[k];
        for (int j = 0; j < k; j++)
        {
            flatIndex[j] = firstLargest[j] * k + j; // row-major position of (firstLargest[j], j)
        }

        var pivotRow = Engine.Reshape(
            Engine.TensorGather(Engine.Reshape(columns, new[] { embedding.Rows * k }), new Tensor<int>(flatIndex, new[] { k }), 0),
            new[] { 1, k });
        var ones = Engine.TensorOnesLike(pivotRow);
        var signs = Engine.TensorWhere(Engine.TensorLessThan(pivotRow, NumOps.Zero), Engine.TensorNegate(ones), ones);
        return Engine.TensorMultiply(columns, Engine.TensorBroadcastTo(signs, new[] { embedding.Rows, embedding.Columns })).ToMatrix();
    }

    private Vector<T> ClusterEmbedding(Matrix<T> embedding, int n, int k)
    {
        if (_options.AssignLabels == SpectralAssignment.KMeans)
        {
            // Use K-Means on the embedding
            var kmeans = new KMeans<T>(new KMeansOptions<T>
            {
                NumClusters = k,
                MaxIterations = _options.MaxIterations,
                NumInitializations = 10,
                Seed = Options.Seed ?? 42
            });
            kmeans.Train(embedding);
            return kmeans.Labels ?? new Vector<T>(0);
        }
        else
        {
            // Discretization method
            return DiscretizeEmbedding(embedding, n, k);
        }
    }

    private Vector<T> DiscretizeEmbedding(Matrix<T> embedding, int n, int k)
    {
        // Simple discretization: assign each point to the cluster
        // corresponding to its largest eigenvector component (first on ties)
        if (k == 0)
        {
            return new Vector<T>(n);
        }

        return ClusteringTensorOps.FromIntArray<T>(
            Engine.TensorArgMax(Engine.TensorAbs(Tensor<T>.FromMatrix(embedding)), 1).ToArray());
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

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        if (ClusterCenters is null || NumClusters == 0)
        {
            return new Vector<T>(x.Rows);
        }

        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var centers = ClusterCenters.Rows == NumClusters
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, ClusterCenters.Columns);
        return PredictKeepingTrainingLabels(x, metric, centers);
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets the spectral embedding of the data.
    /// </summary>
    /// <returns>Matrix of embedded points [n_samples x n_clusters].</returns>
    public Matrix<T> GetSpectralEmbedding()
    {
        ValidateIsTrained();

        return (_embedding ?? throw new InvalidOperationException(
            "The model has no embedding. Saved files leave it out unless SaveTrainingRows is set in the options before saving.")).Clone();
    }
}
