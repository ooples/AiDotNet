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
/// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set. The points that
/// <see cref="ClusteringOptions{T}.PredictionRule"/> assigns rows by are saved, and one can be equal to a training row. For
/// sensitive data use <see cref="ClusterPredictionRule.NearestCenter"/>, which saves only the centers. The center of a cluster with one row is that row. The affinity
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
    [AiDotNet.Attributes.TrainingRows]
    private Matrix<T>? _embedding;
    [AiDotNet.Attributes.Scratch] // declared in RegisterState, which leaves it out of shared files
    private Matrix<T>? _affinityMatrix;
    [AiDotNet.Attributes.Scratch] // becomes _affinityMatrix when that is asked for or saved
    private SpectralGraph? _graph;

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
    /// Gets the affinity matrix, with a row and a column for each training row.
    /// It is null after loading from a file, unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> was set.
    /// </summary>
    public Matrix<T>? AffinityMatrix => _affinityMatrix ??= _graph?.ToMatrix<T>();

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (SpectralClustering<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    private protected override bool ColumnsAreFeatures => _options.Affinity is not (AffinityType.Precomputed or AffinityType.PrecomputedNearestNeighbors);

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.Declare("SpectralClustering._affinityMatrix", () => WritesTrainingRows ? AffinityMatrix : null, value => _affinityMatrix = value);
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows, components = _options.NumComponents ?? _options.NumClusters;
        ValidateFit(x, components);
        RetainLabelledTrainingRows(x);
        NumFeatures = x.Columns;
        NumClusters = _options.NumClusters;

        var rows = HostDoubles.Of(x);
        HostDoubles.RequireFinite(rows, "Input data contains NaN or Infinity values.");
        var random = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;
        _graph = BuildGraph(x, rows);
        _affinityMatrix = null;

        var laplacian = _graph.ToLaplacian(_options.Normalization != LaplacianNormalization.Unnormalized, out var scale);
        var vectors = SmallestEigenvectors.Find(laplacian, components, _options.EigenSolver, _options.EigenTolerance, random, scale);
        var embedding = new double[n * components];
        for (int j = 0; j < components; j++)
        {
            for (int i = 0; i < n; i++) embedding[i * components + j] = vectors[j][i];
        }

        ScaleRows(embedding, n, components, scale);

        FlipSigns(embedding, n, components);
        _embedding = HostDoubles.ToMatrix<T>(embedding, n, components);
        Labels = ClusteringTensorOps.FromIntArray<T>(_options.AssignLabels switch
        {
            SpectralAssignment.Discretize => EmbeddingAssignment.Discretize(embedding, n, components, random),
            SpectralAssignment.ClusterQR => EmbeddingAssignment.ClusterQR(embedding, n, components),
            _ => AssignByKMeans(embedding, n, components, random)
        });

        ComputeClusterCenters(x);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        FitPredictionRule(x);
        IsTrained = true;
    }

    // Shi and Malik (2000) divide by the square roots of the degrees, which gives the eigenvectors of the random walk on
    // the graph; scikit-learn does the same. Ng, Jordan and Weiss (2002) instead give each row the length 1.
    private void ScaleRows(double[] embedding, int n, int components, double[] scale)
    {
        for (int i = 0; i < n; i++)
        {
            double divisor = scale[i];
            if (_options.Normalization == LaplacianNormalization.Normalized)
            {
                double squares = 0;
                for (int j = 0; j < components; j++) squares += embedding[i * components + j] * embedding[i * components + j];
                divisor = squares > 0 ? Math.Sqrt(squares) : 1;
            }

            for (int j = 0; j < components; j++) embedding[i * components + j] /= divisor;
        }
    }

    private void ValidateFit(Matrix<T> x, int components)
    {
        int n = x.Rows;
        if (_options.NumClusters < 1 || _options.NumClusters > n)
        {
            throw new ArgumentException($"NumClusters must be between 1 and the number of rows ({n}), not {_options.NumClusters}.");
        }

        if (components < 1 || components > n)
        {
            throw new ArgumentException($"NumComponents must be between 1 and the number of rows ({n}), not {components}.");
        }

        if (components != _options.NumClusters && _options.AssignLabels != SpectralAssignment.KMeans)
        {
            throw new ArgumentException(
                $"{_options.AssignLabels} makes one cluster per component, so NumComponents must be NumClusters or null.");
        }

        if (!ColumnsAreFeatures && x.Columns != n)
        {
            throw new ArgumentException($"{_options.Affinity} needs a square matrix, not {n} x {x.Columns}.");
        }

        if (_options.Affinity is AffinityType.NearestNeighbors or AffinityType.PrecomputedNearestNeighbors
            && (_options.NumNeighbors < 1 || _options.NumNeighbors > n))
        {
            throw new ArgumentException(
                $"NumNeighbors must be between 1 and the number of rows ({n}), not {_options.NumNeighbors}.");
        }

        if (_options.Gamma is { } gamma && !(gamma >= 0)) throw new ArgumentException($"Gamma must be zero or more, not {gamma}.");
        if (_options.EigenTolerance is { } tolerance && !(tolerance >= 0))
        {
            throw new ArgumentException($"EigenTolerance must be zero or more, not {tolerance}.");
        }
    }

    private SpectralGraph BuildGraph(Matrix<T> x, double[] rows)
    {
        int n = x.Rows, columns = x.Columns;
        switch (_options.Affinity)
        {
            case AffinityType.Precomputed:
                return SpectralGraph.Full((double[])rows.Clone(), n);

            // A row counts as its own first neighbor, as in scikit-learn.
            case AffinityType.PrecomputedNearestNeighbors:
                return SpectralGraph.FromNeighbors(ClusterRowDistances.Nearest(
                    (row, target) => Array.Copy(rows, row * n, target, 0, n), n, _options.NumNeighbors - 1));
            case AffinityType.NearestNeighbors:
                return SpectralGraph.FromNeighbors(ClusterRowDistances.Nearest(
                    ClusterRowDistances.Of(x, rows, _options.DistanceMetric), n, _options.NumNeighbors - 1));
        }

        var weights = new double[n * n];
        double gamma = _options.Gamma ?? ScaledGamma(rows, n, columns);
        if (_options.Affinity == AffinityType.RBF)
        {
            var distances = ClusterRowDistances.Of(x, rows, _options.DistanceMetric);
            Parallel.For(0, n, () => new double[n], (i, _, row) =>
            {
                distances(i, row);
                for (int j = 0; j < n; j++) weights[i * n + j] = i == j ? 1 : Math.Exp(-gamma * row[j] * row[j]);
                return row;
            }, _ => { });
            return SpectralGraph.Full(weights, n);
        }

        Parallel.For(0, n, i =>
        {
            for (int j = 0; j < n; j++)
            {
                double product = 0;
                for (int c = 0; c < columns; c++) product += rows[i * columns + c] * rows[j * columns + c];
                double value = gamma * product + _options.Coef0;
                weights[i * n + j] = _options.Affinity == AffinityType.Sigmoid ? Math.Tanh(value) : Math.Pow(value, _options.Degree);
            }
        });
        return SpectralGraph.Full(weights, n);
    }

    // One over the sum of the variances of the columns, or over the number of columns when all are constant.
    private static double ScaledGamma(double[] rows, int n, int columns)
    {
        double total = 0;
        for (int c = 0; c < columns; c++)
        {
            double mean = 0, squares = 0;
            for (int i = 0; i < n; i++) mean += rows[i * columns + c] / n;
            for (int i = 0; i < n; i++) squares += (rows[i * columns + c] - mean) * (rows[i * columns + c] - mean);
            total += squares / n;
        }

        return total > 1e-10 ? 1 / total : 1.0 / columns;
    }

    private int[] AssignByKMeans(double[] embedding, int n, int components, Random random)
    {
        var kmeans = new KMeans<double>(new KMeansOptions<double>
        {
            NumClusters = _options.NumClusters,
            MaxIterations = _options.MaxIterations,
            Tolerance = _options.Tolerance,
            NumInitializations = _options.NumInitializations ?? 10,
            Seed = random.Next()
        });
        kmeans.Train(HostDoubles.ToMatrix<double>(embedding, n, components));
        return ClusteringTensorOps.ToIntArray(kmeans.Labels ?? throw new InvalidOperationException("K-means gave no labels."));
    }

    /// <summary>
    /// Flips the sign of each column so that its first largest-magnitude entry is positive (scikit-learn's
    /// <c>_deterministic_vector_sign_flip</c>), making the embedding independent of the solver's sign choice.
    /// </summary>
    internal static void FlipSigns(double[] embedding, int n, int columns)
    {
        for (int c = 0; c < columns; c++)
        {
            double largest = 0;
            for (int i = 0; i < n; i++)
            {
                double value = embedding[i * columns + c];
                if (Math.Abs(value) > Math.Abs(largest)) largest = value;
            }

            if (largest >= 0) continue;
            for (int i = 0; i < n; i++) embedding[i * columns + c] = -embedding[i * columns + c];
        }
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

        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var centers = ClusterCenters.Rows == NumClusters
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, ClusterCenters.Columns);
        return AssignByPredictionRule(x, rows => ClusteringTensorOps.NearestCenters(metric, rows, centers));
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
            "The model has no embedding. Saved files leave it out unless SaveTrainingRows in the model's options, or ModelSaveOptions.IncludeTrainingData for a saved result, was set.")).Clone();
    }
}
