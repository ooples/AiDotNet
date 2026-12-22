using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Clustering.Partitioning;

/// <summary>
/// Affinity Propagation clustering implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Affinity Propagation identifies exemplars (cluster centers) by passing messages
/// between data points. It doesn't require specifying the number of clusters.
/// </para>
/// <para>
/// The algorithm maintains two types of messages:
/// - Responsibility r(i,k): How well-suited point k is to serve as exemplar for i
/// - Availability a(i,k): How appropriate it would be for i to choose k as its exemplar
/// </para>
/// <para><b>For Beginners:</b> Affinity Propagation works like a democratic election.
///
/// Each point sends two types of messages:
/// 1. "I think you should be my representative" (responsibility)
/// 2. "I'm available to be your representative" (availability)
///
/// The algorithm iterates until consensus:
/// - Some points emerge as exemplars (elected representatives)
/// - Other points choose their nearest exemplar
/// - Each exemplar defines a cluster
///
/// Benefits:
/// - Automatically finds the number of clusters
/// - Exemplars are actual data points
/// - Works well with any similarity measure
/// </para>
/// <para><b>Privacy:</b> a saved file leaves the training rows out unless
/// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set. Without them, a loaded model labels a training row by its
/// rule for new rows, which may differ from the row's label in <see cref="ClusteringBase{T}.Labels"/>. The
/// exemplars, which are training rows, stay in the file. The similarity matrix is left out.</para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new AffinityPropagation&lt;double&gt;(new AffinityPropagationOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Clustering by Passing Messages Between Data Points", "https://doi.org/10.1126/science.1136800", Year = 2007, Authors = "Brendan J. Frey, Delbert Dueck")]
public partial class AffinityPropagation<T> : ClusteringBase<T>
{
    private readonly AffinityPropagationOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private int[]? _exemplarIndices;
    [AiDotNet.Attributes.Scratch] // declared in RegisterState, which leaves it out of shared files
    private Matrix<T>? _similarityMatrix;

    // The standardization the similarities were computed under and the exemplars in that space: a new point joins
    // its most similar exemplar (issue #2825)
    private Vector<T>? _featureMeans;
    private Vector<T>? _featureStds;
    private Matrix<T>? _standardizedExemplars;

    /// <summary>
    /// Initializes a new AffinityPropagation instance.
    /// </summary>
    /// <param name="options">The affinity propagation options.</param>
    public AffinityPropagation(AffinityPropagationOptions<T>? options = null)
        : base(options ??= new AffinityPropagationOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the indices of exemplar points.
    /// </summary>
    public int[]? ExemplarIndices => _exemplarIndices;

    /// <summary>
    /// Gets the similarity matrix.
    /// It is null after loading from a file, unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> was set.
    /// </summary>
    public Matrix<T>? SimilarityMatrix => _similarityMatrix;

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (AffinityPropagation<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    private protected override bool ColumnsAreFeatures => _options.AffinityType != AffinityPropagationAffinityType.Precomputed;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.Declare("AffinityPropagation._similarityMatrix", () => WritesTrainingRows ? _similarityMatrix : null, value => _similarityMatrix = value);
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows;
        NumFeatures = x.Columns;

        if (n < 2)
        {
            throw new ArgumentException("Need at least 2 samples.");
        }

        RetainLabelledTrainingRows(x);

        // Skip normalization for precomputed similarity matrices — the input IS the similarity matrix
        _featureMeans = null;
        _featureStds = null;
        Matrix<T> xForSimilarity = x;
        if (_options.AffinityType != AffinityPropagationAffinityType.Precomputed)
        {
            xForSimilarity = ClusteringTensorOps.StandardizeColumns(x, out var means, out var stds);
            _featureMeans = means;
            _featureStds = stds;
        }

        // Compute similarity matrix
        var similarity = ComputeSimilarityMatrix(xForSimilarity, n);

        // Set preferences (diagonal of similarity matrix)
        T preference = _options.Preference.HasValue
            ? NumOps.FromDouble(_options.Preference.Value)
            : ComputeMedianSimilarity(similarity, n);
        var eye = Engine.TensorEye<T>(n);
        similarity = Engine.TensorWhere(eye, Engine.TensorFullLike(similarity, preference), similarity);
        _similarityMatrix = similarity.ToMatrix();

        // Initialize messages
        var responsibility = Tensor<T>.CreateZeros(new[] { n, n });
        var availability = Tensor<T>.CreateZeros(new[] { n, n });

        // Message passing
        T damping = NumOps.FromDouble(_options.Damping);
        T oneMinusDamping = NumOps.Subtract(NumOps.One, damping);
        int convergenceIterations = Math.Max(1, _options.ConvergenceIterations);
        var history = new bool[convergenceIterations][];
        bool[] isExemplar = new bool[n];
        for (int iter = 0; iter < _options.MaxIterations; iter++)
        {
            // Update responsibilities
            responsibility = UpdateResponsibilities(similarity, availability, responsibility, damping, oneMinusDamping);

            // Update availabilities
            availability = UpdateAvailabilities(eye, responsibility, availability, damping, oneMinusDamping);

            // Exemplars: points whose self-responsibility plus self-availability is positive. Converged once every
            // point has kept (or kept not having) that status for ConvergenceIterations iterations and at least one
            // exemplar exists (Frey and Dueck 2007, as their reference code and scikit-learn decide it).
            isExemplar = SelfEvidencePositive(eye, responsibility, availability);
            history[iter % convergenceIterations] = isExemplar;
            if (iter >= convergenceIterations && isExemplar.Any(e => e))
            {
                bool stable = true;
                for (int i = 0; i < n && stable; i++)
                {
                    int count = history.Count(h => h[i]);
                    stable = count == 0 || count == convergenceIterations;
                }

                if (stable) break;
            }
        }

        // Each point joins the exemplar it is most similar to; each cluster's exemplar is then the member with the
        // largest total similarity to the other members, and the points are assigned once more
        var exemplars = Enumerable.Range(0, n).Where(i => isExemplar[i]).ToArray();
        var clusterIds = Enumerable.Repeat(-1, n).ToArray();
        if (exemplars.Length > 0)
        {
            clusterIds = AssignToExemplars(similarity, exemplars);
            for (int k = 0; k < exemplars.Length; k++)
            {
                var members = Enumerable.Range(0, n).Where(i => clusterIds[i] == k).ToArray();
                var within = ClusteringTensorOps.SelectColumns(
                    Tensor<T>.FromMatrix(ClusteringTensorOps.SelectRows(similarity.ToMatrix(), members)), members);
                exemplars[k] = members[ClusteringTensorOps.ArgMax(Engine.ReduceSum(within, new[] { 0 }, false).ToVector())];
            }

            clusterIds = AssignToExemplars(similarity, exemplars);

            // Clusters numbered by exemplar index
            var order = exemplars.Select((e, k) => (e, k)).OrderBy(p => p.e).ToArray();
            var renumber = new int[exemplars.Length];
            for (int r = 0; r < order.Length; r++) renumber[order[r].k] = r;
            clusterIds = clusterIds.Select(c => renumber[c]).ToArray();
            exemplars = order.Select(p => p.e).ToArray();
        }

        _exemplarIndices = exemplars;
        NumClusters = exemplars.Length;

        Labels = ClusteringTensorOps.FromIntArray<T>(clusterIds);

        // Set cluster centers as exemplar points. The exemplars are the clusters: affinity propagation chooses their
        // number through the preference (Frey and Dueck 2007), so no merge follows (issue #2823).
        ClusterCenters = ClusteringTensorOps.SelectRows(x, _exemplarIndices);
        _standardizedExemplars = ClusteringTensorOps.SelectRows(xForSimilarity, _exemplarIndices);

        IsTrained = true;
    }

    private Tensor<T> ComputeSimilarityMatrix(Matrix<T> x, int n)
    {
        if (_options.AffinityType == AffinityPropagationAffinityType.Precomputed)
        {
            // X is already the similarity matrix
            var precomputed = x.Columns == n ? x : x.GetSubMatrix(0, 0, n, n);
            return Tensor<T>.FromMatrix(precomputed);
        }

        // Negative squared distance with a zero diagonal
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var distances = Tensor<T>.FromMatrix(metric.ComputePairwise(x));
        return Engine.TensorNegate(Engine.TensorMultiply(distances, distances));
    }

    private T ComputeMedianSimilarity(Tensor<T> similarity, int n)
    {
        // Median of the whole similarity matrix, diagonal included, as the Preference documentation and scikit-learn
        // define it (mean of the two middle values for an even count)
        var values = Engine.TensorMsort(Engine.Reshape(similarity, new[] { n * n })).ToVector();
        int mid = values.Length / 2;
        return values.Length % 2 == 0
            ? NumOps.Divide(NumOps.Add(values[mid - 1], values[mid]), NumOps.FromDouble(2.0))
            : values[mid];
    }

    internal Tensor<T> UpdateResponsibilities(Tensor<T> similarity, Tensor<T> availability,
        Tensor<T> responsibility, T damping, T oneMinusDamping)
    {
        int n = similarity.Shape[0];
        var shape = new[] { n, n };

        // Largest and second largest (with multiplicity) of a(i,k') + s(i,k') per row
        var sums = Engine.TensorAdd(availability, similarity);
        var max1 = Engine.TensorBroadcastTo(Engine.ReduceMax(sums, new[] { 1 }, true), shape);
        var first = Engine.TensorOneHot<T>(Engine.TensorArgMax(sums, 1), n);
        var withoutFirst = Engine.TensorWhere(first, Engine.TensorFullLike(sums, NumOps.MinValue), sums);
        var max2 = Engine.TensorBroadcastTo(Engine.ReduceMax(withoutFirst, new[] { 1 }, true), shape);

        // Max over k' != k: the runner-up at the argmax position, the maximum everywhere else (with tied maxima
        // the runner-up equals the maximum, so this is the exact exclusion of k the per-entry loop made)
        var maxOther = Engine.TensorWhere(first, max2, max1);
        var newResponsibility = Engine.TensorSubtract(similarity, maxOther);

        // Apply damping
        return Engine.TensorAdd(
            Engine.TensorMultiplyScalar(responsibility, damping),
            Engine.TensorMultiplyScalar(newResponsibility, oneMinusDamping));
    }

    private Tensor<T> UpdateAvailabilities(Tensor<T> eye, Tensor<T> responsibility, Tensor<T> availability, T damping, T oneMinusDamping)
    {
        int n = responsibility.Shape[0];
        var shape = new[] { n, n };
        var offDiagonal = Engine.ScalarMinusTensor(NumOps.One, eye);

        // Positive responsibilities r(i',k) for i' != k, and their column sums
        var positive = Engine.TensorMultiply(Engine.TensorReLU(responsibility), offDiagonal);
        var columnSums = Engine.TensorBroadcastTo(Engine.ReduceSum(positive, new[] { 0 }, true), shape);

        // a(k,k) = sum_{i' != k} max(0, r(i',k))
        // a(i,k) = min(0, r(k,k) + sum_{i' != i,k} max(0, r(i',k)))
        var selfResponsibility = Engine.TensorBroadcastTo(
            Engine.ReduceSum(Engine.TensorMultiply(responsibility, eye), new[] { 0 }, true), shape);
        var others = Engine.TensorMin(
            Engine.TensorSubtract(Engine.TensorAdd(selfResponsibility, columnSums), positive), NumOps.Zero);
        var newAvailability = Engine.TensorWhere(eye, columnSums, others);

        // Apply damping
        return Engine.TensorAdd(
            Engine.TensorMultiplyScalar(availability, damping),
            Engine.TensorMultiplyScalar(newAvailability, oneMinusDamping));
    }

    /// <summary>Whether r(k,k) + a(k,k) is positive for each point k.</summary>
    private bool[] SelfEvidencePositive(Tensor<T> eye, Tensor<T> responsibility, Tensor<T> availability)
    {
        var diagonal = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorAdd(responsibility, availability), eye), new[] { 0 }, false);
        return ClusteringTensorOps.ToBoolArray(Engine.TensorGreaterThan(diagonal, NumOps.Zero).ToVector());
    }

    /// <summary>The most similar exemplar of every point; an exemplar is its own.</summary>
    private int[] AssignToExemplars(Tensor<T> similarity, int[] exemplars)
    {
        var assigned = Engine.TensorArgMax(ClusteringTensorOps.SelectColumns(similarity, exemplars), 1).ToArray();
        for (int k = 0; k < exemplars.Length; k++) assigned[exemplars[k]] = k;
        return assigned;
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        if (_exemplarIndices is null || _exemplarIndices.Length == 0)
        {
            return new Vector<T>(x.Rows);
        }

        // Training rows keep their labels; any other row joins its most similar exemplar
        return PredictKeepingTrainingLabels(x, AssignToNearestExemplar);
    }

    /// <summary>
    /// A new point joins the exemplar it is most similar to (scikit-learn's AffinityPropagation.predict): the nearest
    /// exemplar in the standardized space the similarities were computed in, or, for a precomputed affinity, the
    /// exemplar column of largest similarity.
    /// </summary>
    private int[] AssignToNearestExemplar(Matrix<T> x)
    {
        var exemplars = _exemplarIndices ?? Array.Empty<int>();
        if (_options.AffinityType == AffinityPropagationAffinityType.Precomputed)
        {
            return Engine.TensorArgMax(ClusteringTensorOps.SelectColumns(Tensor<T>.FromMatrix(x), exemplars), 1).ToArray();
        }

        var rows = _featureMeans is not null && _featureStds is not null
            ? ClusteringTensorOps.Standardize(x, _featureMeans, _featureStds)
            : x;
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var standardizedExemplars = _standardizedExemplars
            ?? throw new InvalidOperationException("The model has no exemplars; train it first.");
        return ClusteringTensorOps.NearestCenters(metric, rows, standardizedExemplars);
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Gets the exemplar points as a matrix.
    /// </summary>
    /// <param name="originalData">The original training data.</param>
    /// <returns>Matrix containing exemplar points.</returns>
    public Matrix<T> GetExemplars(Matrix<T> originalData)
    {
        ValidateIsTrained();

        if (_exemplarIndices is null || _exemplarIndices.Length == 0)
        {
            return new Matrix<T>(0, originalData.Columns);
        }

        return ClusteringTensorOps.SelectRows(originalData, _exemplarIndices);
    }
}
