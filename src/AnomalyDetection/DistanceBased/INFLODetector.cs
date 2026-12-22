using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using Influenced Outlierness (INFLO).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> INFLO combines the concepts of k-nearest neighbors and reverse
/// nearest neighbors. It considers not only which points are close to a given point,
/// but also which points consider the given point as their neighbor.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Find k-nearest neighbors (kNN) for each point
/// 2. Find reverse k-nearest neighbors (RkNN) - points that have this point as a neighbor
/// 3. Compute influence space = kNN union RkNN
/// 4. Compare point's density (1 / k-distance) to its influence space's average density
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When boundary between clusters have outliers
/// - When LOF fails at cluster boundaries
/// - Similar scenarios to LOF but with better boundary handling
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - K (neighbors): 10
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Jin, W., et al. (2006). "Mining Top-n Local Outliers in Large Databases." KDD.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Mining Top-n Local Outliers in Large Databases", "https://doi.org/10.1145/1150402.1150438", Year = 2006, Authors = "Wen Jin, Anthony K. H. Tung, Jiawei Han, Wei Wang")]
public partial class INFLODetector<T> : AnomalyDetectorBase<T>
{
    // Version 1: scores of duplicated rows changed.
    private protected override int ScoringVersion => 1;

    private readonly int _k;
    [Buffer]
    private Matrix<T>? _trainingData;
    // k-distance of every training point (itself excluded): den(o) = 1 / k-distance(o), and o is in the
    // reverse neighbourhood RkNN(q) of a query q when d(o, q) <= k-distance(o)
    [Buffer]
    private Vector<T>? _kDistances;
    private int _nFeatures;

    /// <summary>
    /// Gets the number of neighbors used for detection.
    /// </summary>
    public int K => _k;

    /// <summary>
    /// Creates a new INFLO anomaly detector.
    /// </summary>
    /// <param name="k">Number of nearest neighbors to consider. Default is 10.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public INFLODetector(int k = 10, double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (k < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                "K must be at least 1. Recommended value is 10.");
        }

        _k = k;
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

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _trainingData = X.Clone();
        _nFeatures = X.Columns;

        // k-distance of every training point, itself excluded by index
        var engine = Engine;
        var data = AnomalyTensorOps.ToTensor(X);
        var distances = AnomalyTensorOps.NearestNeighbors(data, data, _k, true, out _);
        _kDistances = engine.ReduceMax(distances, new[] { 1 }, false).ToVector();

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        var kDistances = _kDistances;
        var trainingData = _trainingData;
        if (kDistances == null || trainingData == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        // Query rows are scored in bounded blocks (only [block, nTraining] tensors are live)
        var training = AnomalyTensorOps.ToTensor(trainingData);
        var trainingKDistances = kDistances.AsTensor();
        var densities = Densities(trainingKDistances);
        return AnomalyTensorOps.MapRowBlocks(AnomalyTensorOps.ToTensor(X), trainingData.Rows,
            query => ScoreBlock(query, training, trainingKDistances, densities)).ToVector();
    }

    // INFLO (Jin et al. 2006) of one block of query rows against the training points:
    // den(p) = 1 / k-distance(p), IS(q) = kNN(q) union RkNN(q), INFLO(q) = mean of den over IS(q) / den(q).
    // kNN(q) holds the training points within k-distance(q) (ties included, as the paper's N_k), RkNN(q) the
    // training points o with d(o, q) <= k-distance(o). The first training row equal to q is left out, so a
    // training row passed back in gets exactly its fit-time influence space and score.
    private Tensor<T> ScoreBlock(Tensor<T> query, Tensor<T> training, Tensor<T> trainingKDistances, Tensor<T> densities)
    {
        var engine = Engine;
        int m = query.Shape[0];
        int nTraining = training.Shape[0];

        var distances = AnomalyTensorOps.PairwiseDistances(query, training);
        var equal = engine.TensorEquals(distances, Tensor<T>.CreateZeros(new[] { m, nTraining }));
        var leftOut = engine.TensorMultiply(equal,
            engine.TensorEquals(engine.TensorCumSum(equal, 1), Tensor<T>.CreateOnes(new[] { m, nTraining })));
        distances = engine.TensorWhere(leftOut, engine.Reshape(engine.Fill(m * nTraining, NumOps.MaxValue).AsTensor(), new[] { m, nTraining }), distances);

        // k-distance of each query: its k-th smallest distance
        var (sorted, _) = AnomalyTensorOps.StableSortRows(distances, descending: false);
        var kDistance = engine.Reshape(engine.TensorSlice(sorted, new[] { 0, _k - 1 }, new[] { m, 1 }), new[] { m });

        // Influence space kNN(q) union RkNN(q)
        var inKnn = engine.ScalarMinusTensor(NumOps.One,
            engine.TensorGreaterThan(distances, AnomalyTensorOps.BroadcastColumn(kDistance, nTraining)));
        var inReverse = engine.ScalarMinusTensor(NumOps.One,
            engine.TensorGreaterThan(distances, AnomalyTensorOps.BroadcastRow(trainingKDistances, m)));
        var membership = engine.TensorClamp(engine.TensorAdd(inKnn, inReverse), NumOps.Zero, NumOps.One);
        var influenceCount = engine.ReduceSum(membership, new[] { 1 }, false);
        var influenceSum = engine.Reshape(
            engine.TensorMatMul(membership, engine.Reshape(densities, new[] { nTraining, 1 })), new[] { m });
        var average = engine.TensorDivide(influenceSum, influenceCount);

        // INFLO = average influence density / den(q)
        return engine.TensorDivide(average, Densities(kDistance));
    }

    // den(o) = 1 / k-distance(o). A point with k duplicates has k-distance 0; the floor of 1e-10 (the constant
    // scikit-learn's LOF uses) keeps its density finite, so a point next to duplicates scores very high, not infinite.
    private Tensor<T> Densities(Tensor<T> kDistances)
        => Engine.TensorReciprocal(Engine.TensorMax(kDistances, NumOps.FromDouble(1e-10)));
}
