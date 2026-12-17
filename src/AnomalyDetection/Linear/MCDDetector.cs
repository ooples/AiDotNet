using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Linear;

/// <summary>
/// Detects anomalies using Minimum Covariance Determinant (MCD).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> MCD is a robust method for estimating the center and spread of data.
/// Unlike standard mean and covariance, MCD is resistant to outliers by finding the subset
/// of points that minimizes the covariance determinant. Points far from this robust estimate
/// are anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Find the subset of h points with minimum covariance determinant (FastMCD C-steps)
/// 2. Rescale its covariance for consistency and reweight: the final mean and covariance come from the
///    points whose corrected distance is below the chi-square 97.5% quantile, rescaled for consistency again,
///    as scikit-learn's MinCovDet
/// 3. Compute Mahalanobis distances using these robust estimates
/// 4. Points with large distances are anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Data with outliers that corrupt standard statistics
/// - When you need robust location/scatter estimates
/// - Multivariate anomaly detection
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Support fraction: 0.5 (use 50% of data for robust estimate)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Rousseeuw, P.J. (1984). "Least Median of Squares Regression."
/// Rousseeuw, P.J., Driessen, K.V. (1999). "A Fast Algorithm for the Minimum Covariance Determinant Estimator."
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Fast Algorithm for the Minimum Covariance Determinant Estimator",
    "https://doi.org/10.1080/00401706.1999.10485670",
    Year = 1999,
    Authors = "Peter J. Rousseeuw, Katrien Van Driessen")]
public partial class MCDDetector<T> : AnomalyDetectorBase<T>
{
    // scikit-learn's fast_mcd for n <= 500: 30 random starts, of which the best 10 are refined
    internal const int CandidateCount = MinimumCovarianceDeterminant.CandidateCount;

    private readonly double _supportFraction;
    [Buffer]
    private Vector<T>? _robustMean;
    [Buffer]
    private Matrix<T>? _robustPrecision;
    private int _nFeatures;

    /// <summary>
    /// Gets the support fraction.
    /// </summary>
    public double SupportFraction => _supportFraction;

    /// <summary>
    /// Creates a new MCD anomaly detector.
    /// </summary>
    /// <param name="supportFraction">
    /// Fraction of data to use for robust estimate (0.5-1.0). Default is 0.5.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public MCDDetector(double supportFraction = 0.5, double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (supportFraction < 0.5 || supportFraction > 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(supportFraction),
                "SupportFraction must be between 0.5 and 1.0. Recommended is 0.5.");
        }

        _supportFraction = supportFraction;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        _nFeatures = X.Columns;

        // Validate that we have more samples than features for covariance estimation
        if (n <= _nFeatures)
        {
            throw new ArgumentException(
                $"MCD requires more samples ({n}) than features ({_nFeatures}). " +
                "Consider reducing dimensions or adding more samples.",
                nameof(X));
        }

        // FastMCD's random starts: CandidateCount random h-subsets
        int h = MinimumCovarianceDeterminant.SupportSize(n, _nFeatures, _supportFraction);
        FitFromStarts(X, MinimumCovarianceDeterminant.RandomStarts(n, h, _random));
    }

    /// <summary>
    /// Fits from the given FastMCD starting subsets (CandidateCount subsets of the support size) instead of
    /// random ones, so a test can run scikit-learn's MinCovDet from the same starts.
    /// </summary>
    internal void FitFromStarts(Matrix<T> X, int[][] starts)
    {
        _nFeatures = X.Columns;

        // scikit-learn's MinCovDet: raw FastMCD estimate, consistency correction and reweighting
        var (location, covariance) = MinimumCovarianceDeterminant.Estimate(
            AnomalyTensorOps.ToTensor(X), _supportFraction, starts, nameof(MCDDetector<T>));

        _robustMean = location.ToVector();
        _robustPrecision = AnomalyTensorOps.InvertCovariance(covariance, nameof(MCDDetector<T>)).ToMatrix();

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    // sqrt(max(0, (x - mean)' P (x - mean))) for every row.
    private Tensor<T> MahalanobisDistances(Tensor<T> data, Tensor<T> mean, Tensor<T> precision)
    {
        var engine = Engine;
        var squared = AnomalyTensorOps.MahalanobisSquared(AnomalyTensorOps.SubtractRow(data, mean), precision);
        return engine.TensorSqrt(engine.TensorMax(squared, NumOps.Zero));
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

        var robustMean = _robustMean;
        var robustPrecision = _robustPrecision;

        if (robustMean == null || robustPrecision == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        // Mahalanobis distance in T-space
        return MahalanobisDistances(AnomalyTensorOps.ToTensor(X), robustMean.AsTensor(),
            AnomalyTensorOps.ToTensor(robustPrecision)).ToVector();
    }
}
