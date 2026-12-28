using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using K-Nearest Neighbors distance.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> KNN anomaly detection identifies outliers based on their distance
/// to their k-nearest neighbors. Points that are far from their nearest neighbors are
/// considered anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. For each point, find the k nearest neighbors
/// 2. Turn the k distances into a score: the largest (default), the mean or the median
/// 3. Points with large scores are anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When anomalies are expected to be isolated from normal clusters
/// - Works well with low-to-medium dimensional data
/// - No assumption about data distribution
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - K (neighbors): 5 (typical range 3-20)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Efficient Algorithms for Mining Outliers from Large Data Sets", "https://doi.org/10.1145/335191.335437", Year = 2000, Authors = "Sridhar Ramaswamy, Rajeev Rastogi, Kyuseok Shim")]
public partial class KNNDetector<T> : AnomalyDetectorBase<T>
{
    // Not readonly: an ensemble builds this detector in Fit, so a fresh instance must learn its configuration from the saved state.
    private int _k;
    private KNNScoreMethod _method;
    private DistanceMetricType _metric;
    [Buffer]
    private Matrix<T>? _trainingData;

    // Version 1: the default score became the k-th distance, so thresholds of the mean distance do not apply.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The score was the mean Euclidean distance to the k nearest rows, which is still one of the methods.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        _method = KNNScoreMethod.Mean;
        _metric = DistanceMetricType.Euclidean;
        AllowForRounding();
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // The generated state includes k and the training data, but omits the two enums.
        // Both affect the score against which the saved threshold was calibrated.
        state.DeclareInt32("KNNDetector.$method", () => (int)_method, value =>
            _method = Enum.IsDefined(typeof(KNNScoreMethod), value) ? (KNNScoreMethod)value
                : throw new System.IO.InvalidDataException("Unknown saved KNN scoring method."));
        state.DeclareInt32("KNNDetector.$metric", () => (int)_metric, value =>
            _metric = Enum.IsDefined(typeof(DistanceMetricType), value) ? (DistanceMetricType)value
                : throw new System.IO.InvalidDataException("Unknown saved KNN distance metric."));
    }

    private int _nFeatures;

    /// <summary>
    /// Gets the number of neighbors used for detection.
    /// </summary>
    public int K => _k;

    /// <summary>Gets how the k distances become one score.</summary>
    public KNNScoreMethod Method => _method;

    /// <summary>Gets the distance between rows.</summary>
    public DistanceMetricType Metric => _metric;

    /// <summary>
    /// Creates a new KNN anomaly detector.
    /// </summary>
    /// <param name="k">Number of nearest neighbors to consider. Default is 5.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="method">
    /// The score made from the k distances. Default is the distance to the k-th neighbour, as in PyOD.
    /// </param>
    /// <param name="metric">
    /// The distance between rows. Default is Euclidean. Mahalanobis uses the covariance of the training rows.
    /// </param>
    public KNNDetector(int k = 5, double contamination = 0.1, int randomSeed = 42,
        KNNScoreMethod method = KNNScoreMethod.Largest, DistanceMetricType metric = DistanceMetricType.Euclidean)
        : base(contamination, randomSeed)
    {
        if (k < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                "K must be at least 1. Recommended range is 3-20.");
        }

        if (!Enum.IsDefined(typeof(KNNScoreMethod), method))
        {
            throw new ArgumentOutOfRangeException(nameof(method), "Unknown KNN score method.");
        }

        if (!Enum.IsDefined(typeof(DistanceMetricType), metric))
        {
            throw new ArgumentOutOfRangeException(nameof(metric), "Unknown distance metric.");
        }

        _k = k;
        _method = method;
        _metric = metric;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        BuildCancellation.ThrowIfRequested();

        if (X.Rows <= _k)
        {
            throw new ArgumentException(
                $"Number of samples ({X.Rows}) must be greater than k ({_k}).",
                nameof(X));
        }

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _isFitted = false;
        _trainingData = X.Clone();
        _nFeatures = X.Columns;

        // The threshold is calibrated on leave-one-out training scores: each training point's
        // neighbourhood excludes the point itself (PyOD's decision_scores_).
        var trainingScores = ScoreAnomaliesInternal(X, excludeSelf: true);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Every row is scored against the whole training set, as PyOD's decision_function does: a row equal to a
    /// training point has that point as a zero-distance neighbour. The result depends only on the values. It used
    /// to exclude self only when handed the very matrix instance Fit saw, so an equal copy - or a clone of the
    /// detector - scored the same data differently.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X, excludeSelf: false);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X, bool excludeSelf)
    {
        ValidateInput(X);
        BuildCancellation.ThrowIfRequested();

        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        var trainingData = _trainingData ?? throw new InvalidOperationException("_trainingData is null where it is required.");
        var nearest = AnomalyTensorOps.NearestNeighbors(X, trainingData, _k, excludeSelf, _metric, out _);
        return AnomalyTensorOps.NeighborScores(nearest, _method);
    }
}
