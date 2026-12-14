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
    internal const int CandidateCount = 30;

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
        int h = SupportSize(n);
        var starts = new int[CandidateCount][];
        for (int trial = 0; trial < CandidateCount; trial++)
        {
            starts[trial] = Enumerable.Range(0, n).OrderBy(_ => _random.NextDouble()).Take(h).ToArray();
        }

        FitFromStarts(X, starts);
    }

    // Support size: scikit-learn's int(support_fraction * n), at least d + 1 for a full-rank covariance.
    private int SupportSize(int n) => Math.Max(_nFeatures + 1, (int)(n * _supportFraction));

    /// <summary>
    /// Fits from the given FastMCD starting subsets (CandidateCount subsets of SupportSize rows) instead of
    /// random ones, so a test can run scikit-learn's MinCovDet from the same starts.
    /// </summary>
    internal void FitFromStarts(Matrix<T> X, int[][] starts)
    {
        int n = X.Rows;
        _nFeatures = X.Columns;
        int h = SupportSize(n);
        var data = AnomalyTensorOps.ToTensor(X);

        // Raw MCD estimate (scikit-learn's fast_mcd): location and maximum-likelihood covariance of the support
        var (rawLocation, rawCovariance) = _nFeatures == 1 ? UnivariateMcd(data, h) : FastMcd(data, h, starts);

        // Consistency correction (MinCovDet.correct_covariance): the raw covariance times c(h / n), so the raw
        // squared distances are divided by it
        var engine = Engine;
        var rawDistances = AnomalyTensorOps.MahalanobisSquared(AnomalyTensorOps.SubtractRow(data, rawLocation),
            AnomalyTensorOps.InvertCovariance(rawCovariance, nameof(MCDDetector<T>)));
        var corrected = engine.TensorDivideScalar(rawDistances, NumOps.FromDouble(ConsistencyFactor((double)h / n)));

        // Reweighting (MinCovDet.reweight_covariance): the rows whose corrected squared distance is below the
        // chi-square(d) 97.5% quantile give the final location and maximum-likelihood covariance, times c(0.975)
        T cutoff = NumOps.FromDouble(StatisticsHelper<double>.CalculateInverseChiSquareCDF(_nFeatures, 0.975));
        int kept = (int)Math.Round(NumOps.ToDouble(engine.TensorSum(engine.TensorLessThan(corrected, cutoff))));
        var keptRows = engine.TensorSlice(AnomalyTensorOps.StableOrder(corrected, descending: false), new[] { 0 }, new[] { kept });
        var (location, reweighted) = ComputeMeanCovariance(data, keptRows);
        var covariance = engine.TensorMultiplyScalar(reweighted, NumOps.FromDouble(ConsistencyFactor(0.975)));

        _robustMean = location.ToVector();
        _robustPrecision = AnomalyTensorOps.InvertCovariance(covariance, nameof(MCDDetector<T>)).ToMatrix();

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    // Consistency factor of an MCD covariance that keeps the fraction alpha of a normal sample (Croux and
    // Haesbroeck 1999, eq. 4.2; Pison et al. 2002, section 3; scikit-learn's _consistency_factor):
    // c(alpha) = alpha / F_{chi2(d + 2)}(F^-1_{chi2(d)}(alpha)); 1 when every point is kept.
    private double ConsistencyFactor(double alpha)
    {
        if (alpha >= 1)
        {
            return 1.0;
        }

        double quantile = StatisticsHelper<double>.CalculateInverseChiSquareCDF(_nFeatures, alpha);
        return alpha / StatisticsHelper<double>.CalculateChiSquareCDF(_nFeatures + 2, quantile);
    }

    // scikit-learn's fast_mcd for n <= 500: 30 random h-subsets refined by two C-steps, the 10 with the smallest
    // covariance determinant refined until the determinant stops decreasing (at most 30 C-steps), and the one
    // with the smallest determinant kept (the first on ties).
    private (Tensor<T> location, Tensor<T> covariance) FastMcd(Tensor<T> data, int h, int[][] starts)
    {
        int trials = starts.Length;
        const int best = 10;
        var locations = new Tensor<T>[trials];
        var covariances = new Tensor<T>[trials];
        var logDets = new double[trials];

        for (int trial = 0; trial < trials; trial++)
        {
            var indices = starts[trial];
            var (location, covariance) = ComputeMeanCovariance(data, Tensor<int>.FromVector(Vector<int>.Wrap(indices), new[] { h }));
            (locations[trial], covariances[trial], logDets[trial]) = CSteps(data, h, location, covariance, LogDeterminant(covariance), 2);
        }

        var ranked = Enumerable.Range(0, trials).OrderBy(i => logDets[i]).Take(best).ToArray();
        Tensor<T>? bestLocation = null;
        Tensor<T>? bestCovariance = null;
        double bestLogDet = double.PositiveInfinity;
        foreach (int candidate in ranked)
        {
            // From initial estimates the first C-step is always taken (scikit-learn's _c_step)
            var (location, covariance) = ComputeMeanCovariance(data, NearestSupport(data, h, locations[candidate], covariances[candidate]));
            var (refinedLocation, refinedCovariance, logDet) = CSteps(data, h, location, covariance, LogDeterminant(covariance), 30);
            if (bestLocation is null || logDet < bestLogDet)
            {
                bestLocation = refinedLocation;
                bestCovariance = refinedCovariance;
                bestLogDet = logDet;
            }
        }

        return (bestLocation!, bestCovariance!);
    }

    // C-steps (Rousseeuw and Van Driessen 1999): move to the h rows nearest the current estimate while that
    // lowers the covariance determinant, at most maxSteps times. A singular covariance (log-determinant
    // -infinity) cannot be lowered and stops the search.
    private (Tensor<T> location, Tensor<T> covariance, double logDet) CSteps(
        Tensor<T> data, int h, Tensor<T> location, Tensor<T> covariance, double logDet, int maxSteps)
    {
        for (int step = 0; step < maxSteps && !double.IsNegativeInfinity(logDet); step++)
        {
            var (nextLocation, nextCovariance) = ComputeMeanCovariance(data, NearestSupport(data, h, location, covariance));
            double nextLogDet = LogDeterminant(nextCovariance);
            if (!(nextLogDet < logDet))
            {
                break;
            }

            (location, covariance, logDet) = (nextLocation, nextCovariance, nextLogDet);
        }

        return (location, covariance, logDet);
    }

    // The h rows with the smallest squared Mahalanobis distance to (location, covariance), by index on ties.
    private Tensor<int> NearestSupport(Tensor<T> data, int h, Tensor<T> location, Tensor<T> covariance)
    {
        var distances = AnomalyTensorOps.MahalanobisSquared(AnomalyTensorOps.SubtractRow(data, location),
            AnomalyTensorOps.InvertCovariance(covariance, nameof(MCDDetector<T>)));
        return Engine.TensorSlice(AnomalyTensorOps.StableOrder(distances, descending: false), new[] { 0 }, new[] { h });
    }

    // scikit-learn's exact univariate MCD: the location is the mean of the midpoints of the shortest windows
    // of h sorted values, the support the h values nearest it, the covariance their (maximum-likelihood) variance.
    private (Tensor<T> location, Tensor<T> covariance) UnivariateMcd(Tensor<T> data, int h)
    {
        var engine = Engine;
        int n = data.Shape[0];
        if (h >= n)
        {
            return ComputeMeanCovariance(data, AnomalyTensorOps.Range(n));
        }

        var (sorted, _) = engine.TensorSort(engine.Reshape(data, new[] { n }), 0, false);
        var upper = engine.TensorSlice(sorted, new[] { h }, new[] { n - h });
        var lower = engine.TensorSlice(sorted, new[] { 0 }, new[] { n - h });
        var widths = engine.TensorSubtract(upper, lower);
        var shortest = engine.TensorEquals(widths, engine.Fill(n - h, engine.TensorMinValue(widths)).AsTensor());
        var midpoints = engine.TensorMultiplyScalar(engine.TensorAdd(upper, lower), NumOps.FromDouble(0.5));
        T location = NumOps.Divide(engine.TensorSum(engine.TensorMultiply(midpoints, shortest)), engine.TensorSum(shortest));

        var locationTensor = engine.Fill(1, location).AsTensor();
        var deviations = engine.TensorAbs(engine.TensorSubtractScalar(engine.Reshape(data, new[] { n }), location));
        var support = engine.TensorSlice(AnomalyTensorOps.StableOrder(deviations, descending: false), new[] { 0 }, new[] { h });
        var (_, covariance) = ComputeMeanCovariance(data, support);
        return (locationTensor, covariance);
    }

    // Mean and maximum-likelihood covariance (divisor = number of rows, scikit-learn's empirical_covariance)
    // of the selected rows. No ridge: a singular covariance is reported by InvertCovariance.
    private (Tensor<T> mean, Tensor<T> covariance) ComputeMeanCovariance(Tensor<T> data, Tensor<int> indices)
    {
        var engine = Engine;
        int count = indices.Length;
        var subset = engine.TensorGather(data, indices, 0);
        var mean = engine.ReduceMean(subset, new[] { 0 }, false);
        return (mean, AnomalyTensorOps.Covariance(AnomalyTensorOps.SubtractRow(subset, mean), NumOps.FromDouble(count)));
    }

    // log det of a covariance from its Cholesky factor, 2 sum(log L_ii); -infinity when it is not positive definite.
    private double LogDeterminant(Tensor<T> covariance)
    {
        var engine = Engine;
        var (factor, info) = LinalgDispatch<T>.CholeskyEx(covariance);
        if (info.ToArray()[0] != 0)
        {
            return double.NegativeInfinity;
        }

        return 2.0 * NumOps.ToDouble(engine.TensorSum(engine.TensorLog(LinalgDispatch<T>.Diagonal(factor))));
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
