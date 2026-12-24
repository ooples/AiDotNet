using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Linear;

/// <summary>
/// Implements One-Class SVM for novelty/outlier detection using the RBF kernel.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> One-Class SVM learns a "boundary" around your normal data points.
/// New points that fall outside this boundary are considered outliers. It's like drawing
/// a flexible shape around your data - anything outside the shape is unusual.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Mapping data to a high-dimensional space using the RBF (Radial Basis Function) kernel
/// 2. Finding a hyperplane that separates most data points from the origin
/// 3. Points far from this hyperplane (on the wrong side) are outliers
/// </para>
/// <para>
/// <b>When to use:</b> One-Class SVM is particularly effective for:
/// - Novelty detection (training only on "normal" data)
/// - When you have a clear notion of what "normal" looks like
/// - Data with complex, non-linear boundaries
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Nu: 0.1 (upper bound on outlier fraction)
/// - Gamma: Auto-detect (1/n_features)
/// - Max iterations: 1000
/// - Tolerance: 1e-3
/// </para>
/// <para>
/// A saved file contains the support vectors, which are training rows, because predictions compare new rows with them.
/// </para>
/// <para>
/// Reference: Schölkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., and Williamson, R. C. (2001).
/// "Estimating the Support of a High-Dimensional Distribution." Neural Computation.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.SVM)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Estimating the Support of a High-Dimensional Distribution", "https://doi.org/10.1162/089976601750264965", Year = 2001, Authors = "Bernhard Scholkopf, John C. Platt, John Shawe-Taylor, Alex J. Smola, Robert C. Williamson")]
public partial class OneClassSVM<T> : AnomalyDetectorBase<T>
{
    private readonly double _nu;
    private readonly double _gamma;
    private readonly int _maxIterations;
    private readonly double _tolerance;

    [Buffer]
    private Matrix<T>? _supportVectors;
    private Vector<T>? _alphas;
    private T _rho;

    // The gamma of the last fit; it saves with the model
    private double _fittedGamma;

    /// <summary>
    /// Gets the nu parameter (upper bound on outlier fraction).
    /// </summary>
    public double Nu => _nu;

    /// <summary>
    /// Gets the gamma parameter for the RBF kernel.
    /// </summary>
    public double Gamma => _gamma;

    // The fitted support vectors, their dual coefficients (summing to 1) and rho, for tests against LIBSVM.
    internal Matrix<T>? SupportVectorsInternal => _supportVectors;

    internal Vector<T>? DualCoefficientsInternal => _alphas;

    internal T RhoInternal => _rho;

    /// <summary>
    /// Gets the number of support vectors after fitting.
    /// </summary>
    public int NumSupportVectors => _supportVectors?.Rows ?? 0;

    /// <summary>
    /// Creates a new One-Class SVM anomaly detector.
    /// </summary>
    /// <param name="nu">
    /// An upper bound on the fraction of training errors and a lower bound on the fraction
    /// of support vectors. Should be in (0, 1]. Default is 0.1.
    /// Roughly corresponds to the expected proportion of outliers.
    /// </param>
    /// <param name="gamma">
    /// Kernel coefficient for RBF. Default is 0 which uses 1/(n_features) auto-detection.
    /// Larger values mean each point has a smaller "influence radius".
    /// </param>
    /// <param name="maxIterations">
    /// Bound on the solver's work: at most <c>maxIterations × n</c> pair updates for n training rows. Default is 1000.
    /// </param>
    /// <param name="tolerance">
    /// Stopping tolerance on the maximal KKT violation of the dual, in LIBSVM's scale (scikit-learn's <c>tol</c>). Default is 1e-3.
    /// </param>
    /// <param name="contamination">
    /// The expected proportion of anomalies in the data. Default is 0.1 (10%).
    /// </param>
    /// <param name="randomSeed">
    /// Random seed for reproducibility. Default is 42.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The most important parameter is nu:
    /// - nu controls how "tight" the boundary is around your data
    /// - Lower nu = tighter boundary, fewer outliers
    /// - Higher nu = looser boundary, more outliers
    ///
    /// Start with nu equal to your expected outlier proportion (e.g., 0.1 for 10%).
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when nu is not in (0, 1] or maxIterations is less than 1.
    /// </exception>
    public OneClassSVM(
        double nu = 0.1,
        double gamma = 0,
        int maxIterations = 1000,
        double tolerance = 1e-3,
        double contamination = 0.1,
        int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (nu <= 0 || nu > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nu),
                "Nu must be in the range (0, 1]. " +
                "It roughly represents the expected proportion of outliers.");
        }

        if (gamma < 0 || double.IsNaN(gamma) || double.IsInfinity(gamma))
        {
            throw new ArgumentOutOfRangeException(nameof(gamma),
                "Gamma must be a non-negative, finite number. Use 0 for auto-detection.");
        }

        if (maxIterations < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxIterations),
                "Max iterations must be at least 1.");
        }

        if (tolerance <= 0 || double.IsNaN(tolerance) || double.IsInfinity(tolerance))
        {
            throw new ArgumentOutOfRangeException(nameof(tolerance),
                "Tolerance must be a positive, finite value.");
        }

        _nu = nu;
        _gamma = gamma;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
        _rho = NumOps.Zero;
    }

    /// <inheritdoc/>
    private protected override void CheckSettingsOfOldFile()
    {
        if (_supportVectors is { } supportVectors && _alphas is { } alphas)
        {
            _fittedGamma = OneClassSvmGamma.Recover(supportVectors, alphas, _rho, _gamma > 0 ? _gamma : null);
        }
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int numFeatures = X.Columns;

        // One-class SVM requires at least 2 samples for meaningful optimization
        if (n < 2)
        {
            throw new ArgumentException(
                $"One-class SVM requires at least 2 samples, but got {n}.",
                nameof(X));
        }

        // Auto-detect gamma if not specified
        double effectiveGamma = _gamma > 0 ? _gamma : 1.0 / numFeatures;
        _fittedGamma = effectiveGamma;

        // Solve the one-class dual exactly as LIBSVM (and so scikit-learn's OneClassSVM) does. The solver works
        // in LIBSVM's scale (0 <= alpha_i <= 1, sum(alpha) = nu*n); dividing alpha and rho by nu*n gives the
        // dual of Scholkopf et al. (0 <= alpha_i <= 1/(nu*n), sum(alpha) = 1).
        double[] kernel = ComputeKernelMatrix(X, X, effectiveGamma).Contiguous().Cast<double>().ToArray();
        var (alphaScaled, rhoScaled) = OneClassSvmDualSolver.Solve(
            kernel, n, _nu, _tolerance, (long)_maxIterations * n);
        double scale = _nu * n;

        // Support vectors are the points with a nonzero multiplier
        var svIndexList = new List<int>();
        var svAlphaList = new List<double>();
        for (int i = 0; i < n; i++)
        {
            if (alphaScaled[i] > 0)
            {
                svIndexList.Add(i);
                svAlphaList.Add(alphaScaled[i] / scale);
            }
        }

        var svIndices = svIndexList.ToArray();
        _supportVectors = AnomalyTensorOps.SelectRows(AnomalyTensorOps.ToTensor(X), svIndices).ToMatrix();
        _alphas = new Tensor<double>(svAlphaList.ToArray(), new[] { svIndices.Length }).Cast<T>().ToVector();
        _rho = NumOps.FromDouble(rhoScaled / scale);

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X, effectiveGamma);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();

        var supportVectors = _supportVectors;
        if (supportVectors == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        return ScoreAnomaliesInternal(X, _fittedGamma);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X, double gamma)
    {
        ValidateInput(X);

        var supportVectors = _supportVectors;
        var alphas = _alphas;
        if (supportVectors == null || alphas == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (X.Columns != supportVectors.Columns)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {supportVectors.Columns} features.",
                nameof(X));
        }

        // Decision function: sign(sum(alpha_i * K(x, x_i)) - rho)
        // We return the signed distance, not just the sign
        // Negate so higher values = more anomalous (consistent with other detectors)
        // Query rows are scored in bounded blocks: only a [block, nSupport] kernel is held at a time
        var engine = Engine;
        var support = AnomalyTensorOps.ToTensor(supportVectors);
        var alphaColumn = engine.Reshape(alphas.AsTensor(), new[] { alphas.Length, 1 });
        T negGamma = NumOps.FromDouble(-gamma);
        var decision = AnomalyTensorOps.MapRowBlocks(AnomalyTensorOps.ToTensor(X), supportVectors.Rows,
            block => engine.Reshape(engine.TensorMatMul(engine.TensorExp(engine.TensorMultiplyScalar(
                AnomalyTensorOps.PairwiseSquaredDistances(block, support), negGamma)), alphaColumn),
                new[] { block.Shape[0] }));
        return engine.TensorNegate(engine.TensorSubtractScalar(decision, _rho)).ToVector();
    }

    // RBF kernel exp(-gamma * ||x1_i - x2_j||^2) between the rows of X1 and X2.
    private Tensor<T> ComputeKernelMatrix(Matrix<T> X1, Matrix<T> X2, double gamma)
    {
        var engine = Engine;
        var squared = AnomalyTensorOps.PairwiseSquaredDistances(AnomalyTensorOps.ToTensor(X1), AnomalyTensorOps.ToTensor(X2));
        return engine.TensorExp(engine.TensorNegate(engine.TensorMultiplyScalar(squared, NumOps.FromDouble(gamma))));
    }
}
