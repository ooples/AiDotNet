using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.AngleBased;

/// <summary>
/// Detects anomalies using Fast Angle-Based Outlier Detection (FastABOD).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> FastABOD is an optimized version of ABOD that uses only
/// k-nearest neighbors instead of all points. This makes it much faster while
/// maintaining good detection quality.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. For each point p, find k nearest neighbors
/// 2. For each pair of neighbors (a, b), compute &lt;a - p, b - p&gt; / (|a - p|^2 |b - p|^2)
/// 3. The angle-based outlier factor (ABOF) is the unweighted variance of these values, as in PyOD's
///    ABOD(method="fast"); the anomaly score is -ABOF, so higher scores are more anomalous
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Large datasets where full ABOD is too slow
/// - High-dimensional data
/// - When you need faster runtime with slight accuracy trade-off
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - K (neighbors): 10
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Kriegel, H., et al. (2008). "Angle-Based Outlier Detection in High-dimensional Data." KDD.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Angle-Based Outlier Detection in High-dimensional Data", "https://doi.org/10.1145/1401890.1401946", Year = 2008, Authors = "Hans-Peter Kriegel, Matthias Schubert, Arthur Zimek")]
public partial class FastABODDetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _k;
    [Buffer]
    private Matrix<T>? _trainingData;

    /// <summary>
    /// Gets the number of neighbors used for detection.
    /// </summary>
    public int K => _k;

    /// <summary>
    /// Creates a new FastABOD anomaly detector.
    /// </summary>
    /// <param name="k">Number of nearest neighbors to consider. Default is 10.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public FastABODDetector(int k = 10, double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (k < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                "K must be at least 2 for angle computation. Recommended is 10.");
        }

        _k = k;
    }

    /// <inheritdoc/>
    private protected override void CheckSettingsOfOldFile()
    {
        if (_trainingData is not { } rows) return;
        if (rows.Rows <= _k) throw OtherSettings("k");
        RequireThresholdOf(ScoreAnomaliesInternal(rows, excludeSelf: true), "k");
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Rows <= _k)
        {
            throw new ArgumentException(
                $"Number of samples ({X.Rows}) must be greater than k ({_k}).",
                nameof(X));
        }

        _trainingData = X;

        // The threshold is calibrated on leave-one-out training scores (PyOD's decision_scores_).
        var trainingScores = ScoreAnomaliesInternal(X, excludeSelf: true);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Every row is scored against its k nearest training rows, as PyOD's decision_function does: a training row
    /// finds itself among them, and it forms no angle, so it is scored on its other k - 1 neighbors. The result
    /// depends only on the values, not on whether X is the matrix instance Fit saw.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X, excludeSelf: false);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X, bool excludeSelf)
    {
        ValidateInput(X);

        var trainingData = _trainingData;
        if (trainingData == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        var engine = Engine;
        int m = X.Rows;
        int nTraining = trainingData.Rows;
        int d = X.Columns;
        int k = Math.Min(_k, nTraining);
        var training = AnomalyTensorOps.ToTensor(trainingData);
        var queries = AnomalyTensorOps.ToTensor(X);

        // k nearest training points, nearest first, by index on ties (sklearn's NearestNeighbors / KDTree.query).
        // For the training scores the point itself is not its own neighbour (kneighbors without a query).
        var distances = AnomalyTensorOps.PairwiseDistances(queries, training);
        if (excludeSelf)
        {
            distances = engine.TensorMaskedFill(distances,
                engine.TensorEqScalar(engine.TensorEye<T>(m), NumOps.One), NumOps.MaxValue);
        }

        var (_, order) = AnomalyTensorOps.StableSortRows(distances, descending: false);
        var neighborIndex = engine.TensorSlice(order, new[] { 0, 0 }, new[] { m, k });
        var neighborRows = engine.Reshape(
            engine.TensorGather(training, engine.Reshape(neighborIndex, new[] { m * k }), 0), new[] { m, k, d });
        var pa = engine.TensorSubtract(neighborRows,
            engine.TensorBroadcastTo(engine.Reshape(queries, new[] { m, 1, d }), new[] { m, k, d }));

        // |PA|^2 from the exact differences; a neighbour equal to the point forms no angle and is skipped
        // (PyOD's np.array_equal check), as is the point itself when a query is a training row
        var normSq = engine.ReduceSum(engine.TensorSquare(pa), new[] { 2 }, false);
        var valid = engine.TensorGreaterThan(normSq, NumOps.Zero);
        var safeNormSq = engine.TensorWhere(valid, normSq, Tensor<T>.CreateOnes(new[] { m, k }));

        // ABOF over the neighbour pairs (A, B), A before B: the variance of <PA, PB> / (|PA|^2 |PB|^2)
        // (Kriegel et al. 2008, with the unweighted variance of PyOD's abod.py)
        var dots = engine.TensorBatchMatMul(pa, engine.TensorSwapAxes(pa, 1, 2));
        var normA = engine.TensorBroadcastTo(engine.Reshape(safeNormSq, new[] { m, k, 1 }), new[] { m, k, k });
        var normB = engine.TensorBroadcastTo(engine.Reshape(safeNormSq, new[] { m, 1, k }), new[] { m, k, k });
        var validA = engine.TensorBroadcastTo(engine.Reshape(valid, new[] { m, k, 1 }), new[] { m, k, k });
        var validB = engine.TensorBroadcastTo(engine.Reshape(valid, new[] { m, 1, k }), new[] { m, k, k });
        var upper = engine.TensorBroadcastTo(engine.Reshape(
            engine.TensorTranspose(engine.TensorTril(Tensor<T>.CreateOnes(new[] { k, k }), -1)), new[] { 1, k, k }), new[] { m, k, k });
        var mask = engine.TensorMultiply(upper, engine.TensorMultiply(validA, validB));
        var zeros = Tensor<T>.CreateZeros(new[] { m, k, k });
        var values = engine.TensorWhere(mask, engine.TensorDivide(dots, engine.TensorMultiply(normA, normB)), zeros);

        // Population variance (two-pass); 0, the variance of an empty set, when no pair is left
        var pairCount = engine.ReduceSum(mask, new[] { 1, 2 }, false);
        var hasPairs = engine.TensorGreaterThan(pairCount, NumOps.Zero);
        var safeCount = engine.TensorWhere(hasPairs, pairCount, Tensor<T>.CreateOnes(new[] { m }));
        var mean = engine.TensorDivide(engine.ReduceSum(values, new[] { 1, 2 }, false), safeCount);
        var diff = engine.TensorSubtract(values,
            engine.TensorBroadcastTo(engine.Reshape(mean, new[] { m, 1, 1 }), new[] { m, k, k }));
        var variance = engine.TensorDivide(engine.ReduceSum(
            engine.TensorWhere(mask, engine.TensorSquare(diff), zeros), new[] { 1, 2 }, false), safeCount);
        var abof = engine.TensorWhere(hasPairs, variance, Tensor<T>.CreateZeros(new[] { m }));

        // A low ABOF marks an outlier; the score is -ABOF, as PyOD's, so higher scores are more anomalous
        return engine.TensorNegate(abof).ToVector();
    }
}
