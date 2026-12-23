using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Linear;

/// <summary>
/// Detects anomalies using Robust PCA (Principal Component Pursuit).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Robust PCA decomposes data into a low-rank component (normal patterns)
/// and a sparse component (anomalies). Unlike standard PCA, it's robust to outliers because
/// it explicitly models them as sparse corruptions.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Decompose data matrix M = L + S
/// 2. L is low-rank (captures normal patterns)
/// 3. S is sparse (captures anomalies)
/// 4. Solve via convex optimization (ADMM)
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Data corrupted by sparse anomalies
/// - When standard PCA is affected by outliers
/// - Video surveillance (background subtraction)
/// - Network intrusion detection
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Lambda: 1/sqrt(max(n,m))
/// - Max iterations: 1000
/// - Tolerance: 1e-7
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Candès, E.J., et al. (2011). "Robust Principal Component Analysis?" JACM.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Robust Principal Component Analysis?", "https://doi.org/10.1145/1970392.1970395", Year = 2011, Authors = "Emmanuel J. Candes, Xiaodong Li, Yi Ma, John Wright")]
public partial class RobustPCADetector<T> : AnomalyDetectorBase<T>
{
    private readonly double _lambda;
    private readonly int _maxIterations;
    private readonly double _tolerance;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _lowRank;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _sparse;
    // Orthonormal basis (rows, [rank, features]) of the row space of the low-rank component L.
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _components;
    [Buffer]
    private Vector<T>? _mean;
    private int _nSamples;
    private int _nFeatures;

    /// <inheritdoc/>
    /// <remarks>Version 1: the residual off the low-rank subspace of L (was the distance to a shifted mean).</remarks>
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "The score was the distance to a shifted mean, not the part the low-rank model leaves unexplained.";

    /// <summary>
    /// Gets the lambda parameter (sparsity penalty).
    /// </summary>
    public double Lambda => _lambda;

    /// <summary>
    /// Gets the maximum iterations.
    /// </summary>
    public int MaxIterations => _maxIterations;

    /// <summary>
    /// Creates a new Robust PCA anomaly detector.
    /// </summary>
    /// <param name="lambda">
    /// Sparsity penalty. -1 means auto (1/sqrt(max(n,m))). Default is -1.
    /// </param>
    /// <param name="maxIterations">Maximum iterations for ADMM. Default is 1000.</param>
    /// <param name="tolerance">Convergence tolerance. Default is 1e-7.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public RobustPCADetector(double lambda = -1, int maxIterations = 1000, double tolerance = 1e-7,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (maxIterations < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxIterations),
                "MaxIterations must be at least 1. Recommended is 1000.");
        }

        if (tolerance <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(tolerance),
                "Tolerance must be positive. Recommended is 1e-7.");
        }

        if (lambda != -1 && lambda <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(lambda),
                "Lambda must be -1 (auto) or a positive value.");
        }

        _lambda = lambda;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        _nSamples = X.Rows;
        _nFeatures = X.Columns;

        // Center on the mean of the rows without a gross outlier in any column. The plain mean moves toward a
        // large outlier, which shifts every inlier by the same vector along the outlier's direction; that shift is
        // itself a rank-1 component, so L absorbed the outlier's direction and its residual vanished.
        var values = AnomalyTensorOps.ToTensor(X);
        var mean = OutlierSkippedMean(values);
        _mean = mean.ToVector();
        var data = AnomalyTensorOps.SubtractRow(values, mean);

        // Set lambda if auto
        T effectiveLambda = _lambda > 0
            ? NumOps.FromDouble(_lambda)
            : NumOps.Divide(NumOps.One, NumOps.Sqrt(NumOps.FromDouble(Math.Max(_nSamples, _nFeatures))));

        // Run Robust PCA via ADMM
        SolveADMM(data, effectiveLambda);

        // Score the training rows with the same rule ScoreAnomalies uses (the residual off the
        // low-rank subspace), so Threshold and ScoreAnomalies are on one scale.
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    // Hampel's skipped mean: the mean over the rows whose every value is within 3.5 robust standard deviations (1.4826 MAD)
    // of its column's median; a column with zero MAD excludes nothing. Whole rows are skipped: a mean of rows stays in
    // any plane those rows span, while columns averaged over different rows can leave it. Equal to the plain mean when no
    // value is that far out, and used as that when every row has one.
    private Tensor<T> OutlierSkippedMean(Tensor<T> values)
    {
        const double cutoff = 3.5 * 1.4826;
        var engine = Engine;
        var zeros = Tensor<T>.CreateZeros(new[] { _nSamples, _nFeatures });
        var ones = engine.TensorAddScalar(zeros, NumOps.One);
        var deviations = engine.TensorAbs(AnomalyTensorOps.SubtractRow(values, AnomalyTensorOps.ColumnMedians(values)));
        var mad = AnomalyTensorOps.ColumnMedians(deviations);
        var beyond = engine.TensorGreaterThan(
            AnomalyTensorOps.SubtractRow(deviations, engine.TensorMultiplyScalar(mad, NumOps.FromDouble(cutoff))), NumOps.Zero);
        var hasSpread = engine.TensorGreaterThan(AnomalyTensorOps.BroadcastRow(mad, _nSamples), NumOps.Zero);
        var outlying = engine.ReduceSum(
            engine.TensorMultiply(engine.TensorWhere(beyond, ones, zeros), engine.TensorWhere(hasSpread, ones, zeros)),
            new[] { 1 }, true);
        var none = Tensor<T>.CreateZeros(new[] { _nSamples, 1 });
        var kept = engine.TensorWhere(engine.TensorGreaterThan(outlying, NumOps.Zero), none, engine.TensorAddScalar(none, NumOps.One));
        T rows = engine.TensorSum(kept);
        if (!NumOps.GreaterThan(rows, NumOps.Zero))
            return engine.TensorDivideScalar(engine.ReduceSum(values, new[] { 0 }, false), NumOps.FromDouble(_nSamples));
        return engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(values, engine.TensorBroadcastTo(kept, new[] { _nSamples, _nFeatures })), new[] { 0 }, false),
            rows);
    }

    private void SolveADMM(Tensor<T> M, T lambda)
    {
        var engine = Engine;
        int n = _nSamples;
        int m = _nFeatures;

        // Initialize
        var lowRank = Tensor<T>.CreateZeros(new[] { n, m });
        var sparse = Tensor<T>.CreateZeros(new[] { n, m });
        var Y = Tensor<T>.CreateZeros(new[] { n, m }); // Dual variable
        _lowRank = lowRank.ToMatrix();
        _sparse = sparse.ToMatrix();
        _components = null;

        // Guard against zero-norm inputs to avoid NaN/Inf
        T normL1 = engine.TensorSum(engine.TensorAbs(M));
        T eps = NumOps.FromDouble(1e-10);
        if (NumOps.LessThan(normL1, eps))
            return;

        T mu = NumOps.Divide(NumOps.FromDouble(n * m), NumOps.Multiply(NumOps.FromDouble(4), normL1));
        T muInv = NumOps.Divide(NumOps.One, mu);
        T lambdaMuInv = NumOps.Multiply(lambda, muInv);
        T toleranceT = NumOps.FromDouble(_tolerance);
        T nm = NumOps.FromDouble(n * m);
        var components = Tensor<T>.CreateZeros(new[] { 0, m });

        for (int iter = 0; iter < _maxIterations; iter++)
        {
            // Update L: singular value thresholding of M - S + Y / mu
            var scaledDual = engine.TensorMultiplyScalar(Y, muInv);
            lowRank = SingularValueThreshold(engine.TensorAdd(engine.TensorSubtract(M, sparse), scaledDual), muInv,
                out components);

            // Update S: soft thresholding of M - L + Y / mu
            sparse = SoftThreshold(engine.TensorAdd(engine.TensorSubtract(M, lowRank), scaledDual), lambdaMuInv);

            // Update Y: Y = Y + mu(M - L - S)
            var residual = engine.TensorSubtract(engine.TensorSubtract(M, lowRank), sparse);
            Y = engine.TensorAdd(Y, engine.TensorMultiplyScalar(residual, mu));
            // Converged when sqrt(||M - L - S||_F^2) / (n m) < tolerance
            var primalResidual = engine.ReduceSum(engine.Reshape(engine.TensorSquare(residual), new[] { n * m }),
                new[] { 0 }, true);
            var converged = engine.TensorLessThan(engine.TensorDivideScalar(engine.TensorSqrt(primalResidual), nm), toleranceT);
            if (converged.Cast<int>().ToArray()[0] != 0)
                break;
        }

        _lowRank = lowRank.ToMatrix();
        _sparse = sparse.ToMatrix();
        // Rank 0 (everything went to S): the projection is zero, so the score is ||x - mean||.
        _components = components.Shape[0] > 0 ? components.ToMatrix() : null;
    }

    // Singular value thresholding: U diag(max(s - tau, 0)) V^T from the (exact) thin SVD of M.
    // `components` receives the right singular vectors whose thresholded singular value is
    // positive: an orthonormal basis of the row space of the returned low-rank matrix.
    private Tensor<T> SingularValueThreshold(Tensor<T> M, T tau, out Tensor<T> components)
    {
        var engine = Engine;
        var (U, S, Vh) = LinalgDispatch<T>.Svd(M, false);
        var thresholded = engine.TensorMax(engine.TensorSubtractScalar(S, tau), NumOps.Zero);
        var kept = AnomalyTensorOps.NonzeroIndices(thresholded);
        components = AnomalyTensorOps.SelectRows(Vh, kept);
        return engine.TensorMatMul(AnomalyTensorOps.MultiplyRow(U, thresholded), Vh);
    }

    // x - t where x > t, x + t where x < -t, else 0.
    private Tensor<T> SoftThreshold(Tensor<T> x, T threshold)
    {
        var engine = Engine;
        var zeros = Tensor<T>.CreateZeros(new[] { x.Shape[0], x.Shape[1] });
        return engine.TensorWhere(engine.TensorGreaterThan(x, threshold), engine.TensorSubtractScalar(x, threshold),
            engine.TensorWhere(engine.TensorLessThan(x, NumOps.Negate(threshold)), engine.TensorAddScalar(x, threshold), zeros));
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    // Robust PCA residual score (Candes et al. 2011): the norm of the centered row's component
    // orthogonal to the low-rank subspace recovered by Principal Component Pursuit,
    // || (x - mean) - P_L (x - mean) ||, where P_L projects onto the row space of L.
    // Training rows and new rows use the same rule, so Fit's Threshold matches ScoreAnomalies.
    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);

        var mean = _mean;
        if (mean == null)
        {
            throw new InvalidOperationException("Model has not been fitted. Call Fit() first.");
        }

        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        var engine = Engine;
        var centered = AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(X), mean.AsTensor());
        var residual = centered;
        var components = _components;
        if (components != null && components.Rows > 0)
        {
            var basis = AnomalyTensorOps.ToTensor(components);
            var coordinates = engine.TensorMatMul(centered, engine.TensorTranspose(basis));
            residual = engine.TensorSubtract(centered, engine.TensorMatMul(coordinates, basis));
        }

        var score = engine.ReduceSum(engine.TensorSquare(residual), new[] { 1 }, false);
        return engine.TensorSqrt(score).ToVector();
    }
}
