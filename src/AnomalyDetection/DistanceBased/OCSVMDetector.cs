using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using One-Class SVM, trained with LIBSVM's one-class dual solver (as scikit-learn's OneClassSVM).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> One-Class SVM finds a boundary that encompasses the normal data.
/// It learns the shape of normal data in a high-dimensional kernel space and flags points
/// outside this region as anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Map data to kernel space using RBF kernel
/// 2. Find hyperplane that separates data from origin with maximum margin
/// 3. Points on the negative side of the hyperplane are anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you have only normal examples
/// - High-dimensional data
/// - When you need a decision boundary
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Nu: 0.1 (roughly proportion of outliers)
/// - Gamma: auto (1/n_features)
/// - Kernel: RBF
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// A saved file contains the support vectors, which are training rows, because predictions compare new rows with them.
/// </para>
/// <para>
/// Reference: Schölkopf, B., et al. (2001). "Estimating the Support of a High-Dimensional Distribution."
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.SVM)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Estimating the Support of a High-Dimensional Distribution", "https://doi.org/10.1162/089976601750264965", Year = 2001, Authors = "Bernhard Scholkopf, John C. Platt, John Shawe-Taylor, Alex J. Smola, Robert C. Williamson")]
public partial class OCSVMDetector<T> : AnomalyDetectorBase<T>
{
    private readonly double _nu;
    private readonly double _gamma;
    private readonly int _maxIterations;

    // LIBSVM's and scikit-learn's default stopping tolerance on the maximal KKT violation.
    private const double SolverTolerance = 1e-3;

    [Buffer]
    private Matrix<T>? _supportVectors;
    private Vector<T>? _alphas;

    private T _rho;

    // The gamma of the last fit; it saves with the model
    private double _fittedGamma;


    /// <summary>
    /// Gets the nu parameter.
    /// </summary>
    public double Nu => _nu;

    /// <summary>
    /// Gets the gamma parameter.
    /// </summary>
    public double Gamma => _gamma;

    // The fitted support vectors, their dual coefficients (summing to 1) and rho, for tests against LIBSVM.
    internal Matrix<T>? SupportVectorsInternal => _supportVectors;

    internal Vector<T>? DualCoefficientsInternal => _alphas;

    internal T RhoInternal => _rho;

    /// <summary>
    /// Creates a new OCSVM anomaly detector.
    /// </summary>
    /// <param name="nu">Upper bound on outlier fraction. Default is 0.1.</param>
    /// <param name="gamma">RBF kernel parameter. -1 means auto (1/n_features). Default is -1.</param>
    /// <param name="maxIterations">Bound on the solver's work: at most <c>maxIterations × n</c> pair updates for n training rows. Default is 1000.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public OCSVMDetector(double nu = 0.1, double gamma = -1, int maxIterations = 1000,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        _rho = NumOps.Zero;
        if (nu <= 0 || nu > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nu),
                "Nu must be between 0 (exclusive) and 1 (inclusive). Recommended is 0.1.");
        }

        if (maxIterations < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxIterations),
                "MaxIterations must be at least 1.");
        }

        _nu = nu;
        _gamma = gamma;
        _maxIterations = maxIterations;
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

        int d = X.Columns;
        _fittedGamma = _gamma > 0 ? _gamma : 1.0 / d;

        // Solve the one-class dual as LIBSVM does
        TrainOCSVM(X, NumOps.FromDouble(_fittedGamma));

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    private void TrainOCSVM(Matrix<T> data, T gamma)
    {
        int n = data.Rows;

        // The one-class dual (Scholkopf et al., 2001) is
        //     minimize  ½·alphaᵀK·alpha    subject to  sum(alpha) = 1,  0 <= alpha_i <= 1/(nu·n).
        // It is solved by the dedicated port of LIBSVM's one-class solver (the solver scikit-learn's
        // OneClassSVM runs: LIBSVM's starting point, WSS3 pair selection, shrinking, stopping tolerance 1e-3
        // and LIBSVM's rho), in LIBSVM's scale 0 <= alpha_i <= 1, sum(alpha) = nu·n; dividing alpha and rho
        // by nu·n gives the formulation above. The shared SMO solver used before stopped short of this
        // optimum (issue #2829).
        var points = AnomalyTensorOps.ToTensor(data);
        double[] kernel = RBFKernel(points, points, gamma).Contiguous().Cast<double>().ToArray();
        var (alphaScaled, rhoScaled) = OneClassSvmDualSolver.Solve(
            kernel, n, _nu, SolverTolerance, (long)_maxIterations * Math.Max(1, n));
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
        _alphas = new Tensor<double>(svAlphaList.ToArray(), new[] { svIndices.Length }).Cast<T>().ToVector();
        _supportVectors = AnomalyTensorOps.SelectRows(points, svIndices).ToMatrix();
        _rho = NumOps.FromDouble(rhoScaled / scale);
    }

    // RBF kernel exp(-gamma * ||a_i - b_j||^2) between the rows of a and b.
    private Tensor<T> RBFKernel(Tensor<T> a, Tensor<T> b, T gamma)
    {
        var engine = Engine;
        return engine.TensorExp(engine.TensorNegate(
            engine.TensorMultiplyScalar(AnomalyTensorOps.PairwiseSquaredDistances(a, b), gamma)));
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

        var supportVectors = _supportVectors;
        var alphas = _alphas;

        if (supportVectors == null || alphas == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        T effectiveGamma = NumOps.FromDouble(_fittedGamma);
        var engine = Engine;
        int svCount = supportVectors.Rows;

        // Decision function: sum(alpha_k * K(sv_k, x)) - rho; higher (more positive) = more normal, so
        // it is negated to make higher = more anomalous
        var kernel = RBFKernel(AnomalyTensorOps.ToTensor(X), AnomalyTensorOps.ToTensor(supportVectors), effectiveGamma);
        var decision = engine.Reshape(
            engine.TensorMatMul(kernel, engine.Reshape(alphas.AsTensor(), new[] { svCount, 1 })), new[] { X.Rows });
        return engine.TensorNegate(engine.TensorSubtractScalar(decision, _rho)).ToVector();
    }
}
