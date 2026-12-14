using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.AngleBased;

/// <summary>
/// Detects anomalies using Angle-Based Outlier Detection (ABOD).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> ABOD detects outliers by analyzing the angles formed between
/// a point and all pairs of other points. Outliers tend to have angles that point in
/// similar directions (low variance), while inliers have diverse angle patterns.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. For each point p and each pair of other points (a, b), compute
///    &lt;a - p, b - p&gt; / (|a - p|^2 |b - p|^2), the cosine of the angle scaled down by the distances
/// 2. The angle-based outlier factor (ABOF) is the variance of these values (unweighted, as PyOD computes it)
/// 3. Low variance indicates the point is an outlier; the anomaly score is -ABOF, as in PyOD
/// </para>
/// <para>
/// <b>When to use:</b>
/// - High-dimensional data (works better than distance-based methods)
/// - When the "curse of dimensionality" affects other methods
/// - Data has complex structure
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Contamination: 0.1 (10%)
/// - For large datasets, use FastABOD variant
/// </para>
/// <para>
/// Reference: Kriegel, H., et al. (2008). "Angle-Based Outlier Detection in High-dimensional Data." KDD.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Angle-Based Outlier Detection in High-dimensional Data", "https://doi.org/10.1145/1401890.1401946", Year = 2008, Authors = "Hans-Peter Kriegel, Matthias Schubert, Arthur Zimek")]
public partial class ABODDetector<T> : AnomalyDetectorBase<T>
{
    [Buffer]
    private Matrix<T>? _trainingData;

    /// <summary>
    /// Creates a new ABOD anomaly detector.
    /// </summary>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public ABODDetector(double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Rows < 3)
        {
            throw new ArgumentException(
                "ABOD requires at least 3 samples.",
                nameof(X));
        }

        _trainingData = X;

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

        var trainingData = _trainingData;
        if (trainingData == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        var engine = Engine;
        int n = trainingData.Rows;
        var training = AnomalyTensorOps.ToTensor(trainingData);
        var queries = AnomalyTensorOps.ToTensor(X);

        // Pairs (A, B) of training points with A before B
        var ones = Tensor<T>.CreateOnes(new[] { n, n });
        var pairs = engine.TensorTranspose(engine.TensorTril(ones, -1));

        // Constant tensors shared by every query
        var constants = new AbofConstants
        {
            Pairs = pairs,
            PairZeros = Tensor<T>.CreateZeros(new[] { n, n }),
            PointOnes = Tensor<T>.CreateOnes(new[] { n })
        };

        // ABOF (Angle-Based Outlier Factor) of every query point
        var abofs = new Tensor<T>[X.Rows];
        for (int p = 0; p < X.Rows; p++)
        {
            abofs[p] = ComputeABOF(
                AnomalyTensorOps.SubtractRow(training, engine.TensorSliceAxis(queries, 0, p)), constants);
        }

        // A low ABOF marks an outlier; the score is -ABOF, as PyOD's decision_scores_ and decision_function,
        // so higher scores are more anomalous
        return engine.TensorNegate(engine.TensorConcatenate(abofs, 0)).ToVector();
    }

    // ABOF of a point P from the difference vectors PA = A - P to every training point A ([n, d]), over the
    // pairs (A, B) marked in pairs ([n, n] 0/1): the variance of <PA, PB> / (|PA|^2 |PB|^2) (Kriegel et al.
    // 2008, eq. 1, with the plain unweighted variance PyOD's abod.py takes). Training points equal to P form
    // no angle and are skipped (PyOD's np.array_equal check), so a training row is scored leave-one-out.
    // Returns a [1] tensor; 0 (the variance of an empty set) when no pair is left.
    private Tensor<T> ComputeABOF(Tensor<T> differences, AbofConstants constants)
    {
        var engine = Engine;
        int n = differences.Shape[0];
        var zeros = constants.PairZeros;

        // |PA|^2; points equal to P (|PA|^2 = 0) do not take part
        var normSq = engine.ReduceSum(engine.TensorSquare(differences), new[] { 1 }, false);
        var valid = engine.TensorGreaterThan(normSq, NumOps.Zero);
        var safeNormSq = engine.TensorWhere(valid, normSq, constants.PointOnes);
        var mask = engine.TensorMultiply(constants.Pairs, engine.TensorMultiply(
            AnomalyTensorOps.BroadcastColumn(valid, n), AnomalyTensorOps.BroadcastRow(valid, n)));

        // value(A, B) = <PA, PB> / (|PA|^2 |PB|^2)
        var dots = engine.TensorMatMul(differences, engine.TensorTranspose(differences));
        var values = engine.TensorWhere(mask, engine.TensorDivide(dots,
            AnomalyTensorOps.MultiplyRow(AnomalyTensorOps.BroadcastColumn(safeNormSq, n), safeNormSq)), zeros);

        // Population variance of the values over the pairs (two-pass)
        var pairCount = SumAll(mask);
        var hasPairs = engine.TensorGreaterThan(pairCount, NumOps.Zero);
        var safeCount = engine.TensorWhere(hasPairs, pairCount, Tensor<T>.CreateOnes(new[] { 1 }));
        var mean = engine.TensorDivide(SumAll(values), safeCount);
        var diff = engine.TensorSubtract(values, engine.TensorBroadcastTo(engine.Reshape(mean, new[] { 1, 1 }), new[] { n, n }));
        var variance = engine.TensorDivide(SumAll(engine.TensorWhere(mask, engine.TensorSquare(diff), zeros)), safeCount);
        return engine.TensorWhere(hasPairs, variance, Tensor<T>.CreateZeros(new[] { 1 }));
    }

    // Tensors and scalars that do not change between the queries of one scoring call.
    private sealed class AbofConstants
    {
        public required Tensor<T> Pairs { get; init; }
        public required Tensor<T> PairZeros { get; init; }
        public required Tensor<T> PointOnes { get; init; }
    }

    // Sum of all entries of a [n, n] tensor as a [1] tensor.
    private Tensor<T> SumAll(Tensor<T> values)
    {
        var engine = Engine;
        return engine.ReduceSum(engine.ReduceSum(values, new[] { 1 }, false), new[] { 0 }, true);
    }
}
