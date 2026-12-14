using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Probabilistic;

/// <summary>
/// Detects anomalies using Bayesian probability estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This detector uses Bayesian probability to model normal data distribution.
/// It assumes data follows a multivariate Gaussian distribution with a Normal-Inverse-Wishart prior
/// on its mean and covariance. Points with low posterior predictive density (a multivariate Student-t)
/// are considered anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Estimate mean and covariance with Bayesian priors
/// 2. Score each point by the negative log of the posterior predictive density, a multivariate Student-t
///    with nu_N - d + 1 degrees of freedom (Murphy 2012, eq. 4.214)
/// 3. Low probability points are flagged as anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you have prior knowledge about the data distribution
/// - For probabilistic anomaly scoring
/// - When you want uncertainty estimates
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Prior strength (kappa0): 0.01 (weak prior)
/// - Prior degrees of freedom: n_features + 2
/// - Prior mean: the sample mean; prior scale matrix: 0 (vague)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Murphy, K.P. (2012). "Machine Learning: A Probabilistic Perspective."
/// Chapter on Bayesian inference for MVN.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Bayesian Anomaly Detection Methods for Social Networks", "https://doi.org/10.1214/10-AOAS370", Year = 2010, Authors = "Savage, Coull, Heard")]
public partial class BayesianDetector<T> : AnomalyDetectorBase<T>
{
    private readonly double _priorStrength;
    [Buffer]
    private Vector<T>? _posteriorMean;
    [Buffer]
    private Matrix<T>? _posteriorCovariance;
    [Buffer]
    private Matrix<T>? _posteriorPrecision;
    private int _nFeatures;

    private T _logNormalization;

    // Degrees of freedom of the Student-t posterior predictive, nu_N - d + 1
    private double _degreesOfFreedom;


    /// <summary>
    /// Gets the prior strength parameter.
    /// </summary>
    public double PriorStrength => _priorStrength;

    /// <summary>
    /// Creates a new Bayesian anomaly detector.
    /// </summary>
    /// <param name="priorStrength">
    /// Strength of the prior (kappa_0). Smaller values = weaker prior. Default is 0.01.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public BayesianDetector(double priorStrength = 0.01, double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        _logNormalization = NumOps.Zero;
        if (priorStrength <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(priorStrength),
                "PriorStrength must be positive. Recommended is 0.01.");
        }

        _priorStrength = priorStrength;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int d = X.Columns;
        _nFeatures = d;
        if (n <= d)
        {
            throw new ArgumentException(
                $"Number of samples ({n}) must be greater than number of features ({d}) for the posterior scatter matrix to be invertible.",
                nameof(X));
        }

        // Sample mean and scatter matrix S = sum_i (x_i - mean)(x_i - mean)'
        var engine = Engine;
        var data = AnomalyTensorOps.ToTensor(X);
        var sampleMean = engine.ReduceMean(data, new[] { 0 }, false);
        var scatter = AnomalyTensorOps.Covariance(AnomalyTensorOps.SubtractRow(data, sampleMean), NumOps.One);

        // Normal-Inverse-Wishart prior NIW(m0, kappa0, nu0, S0) (Murphy 2012, section 4.6.3) with the data-centred
        // vague choice m0 = sample mean, kappa0 = PriorStrength, nu0 = d + 2 and S0 = 0. The posterior is
        // m_N = (kappa0 m0 + n mean) / kappa_N = mean, kappa_N = kappa0 + n, nu_N = nu0 + n and
        // S_N = S0 + S + kappa0 n / kappa_N (mean - m0)(mean - m0)' = S.
        double kappaN = _priorStrength + n;
        double nuN = d + 2 + n;
        _posteriorMean = sampleMean.ToVector();

        // Posterior predictive (Murphy 2012, eq. 4.214): multivariate Student-t with nu = nu_N - d + 1 degrees of
        // freedom, location m_N and shape S_N (kappa_N + 1) / (kappa_N nu)
        double nu = nuN - d + 1;
        _degreesOfFreedom = nu;
        var posteriorCovariance = engine.TensorMultiplyScalar(scatter, NumOps.FromDouble((kappaN + 1) / (kappaN * nu)));
        _posteriorCovariance = posteriorCovariance.ToMatrix();

        // Precision: the exact inverse of the shape matrix (throws when it is singular)
        _posteriorPrecision = AnomalyTensorOps.InvertCovariance(posteriorCovariance, nameof(BayesianDetector<T>)).ToMatrix();

        // log of the Student-t normalizing constant:
        // lgamma((nu + d) / 2) - lgamma(nu / 2) - d / 2 log(nu pi) - 1 / 2 log|shape|
        T logGammaRatio = NumOps.FromDouble(LogGamma((nu + d) / 2) - LogGamma(nu / 2));
        T logDet = LogDeterminant(posteriorCovariance);
        _logNormalization = NumOps.Subtract(
            NumOps.Subtract(logGammaRatio, NumOps.FromDouble(0.5 * d * Math.Log(nu * Math.PI))),
            NumOps.Multiply(NumOps.FromDouble(0.5), logDet));

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    // log Gamma(x) for x >= 0.5 by the Lanczos approximation (g = 7, 9 terms), relative error ~1e-15; the
    // engine's lgamma takes log|Gamma(x)|, which overflows for x > 171.
    private static double LogGamma(double x)
    {
        double[] c =
        {
            0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
            1.5056327351493116e-7,
        };
        x -= 1;
        double a = c[0];
        double t = x + 7.5;
        for (int i = 1; i < 9; i++)
        {
            a += c[i] / (x + i);
        }

        return 0.5 * Math.Log(2 * Math.PI) + (x + 0.5) * Math.Log(t) - t + Math.Log(a);
    }

    // log|det| from the LU pivots (partial pivoting); -1e30 (approximately negative infinity) when a pivot
    // is below 1e-10 in magnitude.
    private T LogDeterminant(Tensor<T> matrix)
    {
        var engine = Engine;
        var (_, _, U) = LinalgDispatch<T>.LU(matrix);
        var pivots = engine.TensorAbs(LinalgDispatch<T>.Diagonal(U));
        if (NumOps.LessThan(engine.TensorMinValue(pivots), NumOps.FromDouble(1e-10)))
        {
            return NumOps.FromDouble(-1e30);
        }

        return engine.TensorSum(engine.TensorLog(pivots));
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

        var posteriorMean = _posteriorMean ?? throw new InvalidOperationException("_posteriorMean has not been initialized.");
        var posteriorPrecision = _posteriorPrecision ?? throw new InvalidOperationException("_posteriorPrecision has not been initialized.");

        // Negative log posterior predictive density (higher = more anomalous):
        // -(logNormalization - (nu + d) / 2 log(1 + delta^2 / nu)), delta^2 the squared Mahalanobis distance
        var engine = Engine;
        double nu = _degreesOfFreedom;
        var centered = AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(X), posteriorMean.AsTensor());
        var mahalSq = AnomalyTensorOps.MahalanobisSquared(centered, AnomalyTensorOps.ToTensor(posteriorPrecision));
        var logKernel = engine.TensorLog(engine.TensorAddScalar(
            engine.TensorMultiplyScalar(mahalSq, NumOps.FromDouble(1.0 / nu)), NumOps.One));
        return engine.TensorSubtractScalar(
            engine.TensorMultiplyScalar(logKernel, NumOps.FromDouble(0.5 * (nu + _nFeatures))), _logNormalization).ToVector();
    }
}
