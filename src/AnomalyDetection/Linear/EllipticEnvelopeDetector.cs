using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Linear;

/// <summary>
/// Detects anomalies using Elliptic Envelope (robust covariance estimation).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Elliptic Envelope fits an ellipse (in 2D) or ellipsoid (in higher dimensions)
/// around the data using robust estimation. Points far from this envelope are anomalies.
/// It's like drawing the smallest ellipse that contains most of the data.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Estimate robust mean and covariance using Minimum Covariance Determinant (MCD): the same FastMCD
///    estimate (raw, consistency-corrected and reweighted) as scikit-learn's MinCovDet
/// 2. Compute Mahalanobis distance for each point
/// 3. Points whose squared distance exceeds the (1 - contamination) percentile of the training squared
///    distances are anomalies, as scikit-learn's EllipticEnvelope (offset_ = percentile(-d^2, 100 contamination))
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Data is approximately Gaussian/elliptical
/// - You need robustness against outliers in the training data
/// - Multivariate anomaly detection
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Support fraction: 0.5 (use 50% of data for robust estimation)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Rousseeuw, P.J., Van Driessen, K. (1999). "A Fast Algorithm for the Minimum
/// Covariance Determinant Estimator." Technometrics.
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
public partial class EllipticEnvelopeDetector<T> : AnomalyDetectorBase<T>
{
    private readonly double? _supportFraction;
    private readonly bool _assumeCentered;
    private Vector<T>? _location;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _precisionMatrix;

    // Version 1: the FastMCD estimate of scikit-learn's MinCovDet (raw, consistency-corrected, reweighted) and
    // scikit-learn's percentile threshold replaced a single-start C-step estimate.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    /// <remarks>Only the estimates changed after version 0. The saved ones still give the scores its threshold was set on.</remarks>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    private protected override ReplacedDetector? Replaces => new("AiDotNet.AnomalyDetection.Linear.MCDDetector`1",
        ("MCDDetector._robustMean", "EllipticEnvelopeDetector._location", false),
        ("MCDDetector._robustPrecision", "EllipticEnvelopeDetector._precisionMatrix", false));

    /// <inheritdoc/>
    /// <remarks>Its score was the Mahalanobis distance as well, and it labelled by the threshold in the file.</remarks>
    private protected override void AdoptReplacedFile() => AllowForRounding();

    /// <summary>
    /// Gets the support fraction (proportion of data for robust estimation).
    /// </summary>
    public double? SupportFraction => _supportFraction;

    /// <summary>Gets whether the data is taken to be centred on zero already.</summary>
    public bool AssumeCentered => _assumeCentered;

    /// <summary>
    /// Creates a new Elliptic Envelope anomaly detector.
    /// </summary>
    /// <param name="supportFraction">
    /// Proportion of data to use for robust estimation, between 0.5 and 1. Null (the default) uses
    /// ceil((n + p + 1) / 2) rows, the most robust choice and scikit-learn's default.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="assumeCentered">
    /// Whether to take zero as the location instead of estimating it. Default is false.
    /// </param>
    public EllipticEnvelopeDetector(double? supportFraction = null, double contamination = 0.1, int randomSeed = 42,
        bool assumeCentered = false)
        : base(contamination, randomSeed)
    {
        if (supportFraction is double fraction && !(fraction >= 0.5 && fraction <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(supportFraction),
                "SupportFraction must be between 0.5 and 1, or null for ceil((n + p + 1) / 2) rows.");
        }

        _supportFraction = supportFraction;
        _assumeCentered = assumeCentered;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        BuildCancellation.ThrowIfRequested();

        int n = X.Rows;
        int d = X.Columns;

        var values = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));
        var directions = MinimumCovarianceDeterminant.VaryingDirections(
            X, _assumeCentered, out var means, out int rank, out var intercept);
        if (rank == 0)
        {
            throw new ArgumentException("All rows are equal, so there is no spread to fit an envelope to.", nameof(X));
        }

        // More rows than columns that vary; rows on fewer dimensions than that always span them
        int varying = 0;
        for (int j = 0; j < d; j++)
        {
            double firstVal = values[j];
            for (int i = 1; i < n; i++)
            {
                if (values[i * d + j] != firstVal)
                {
                    varying++;
                    break;
                }
            }
        }
        if (n <= varying)
        {
            throw new ArgumentException(
                $"Number of samples ({n}) must be greater than number of features that vary ({varying}).",
                nameof(X));
        }

        // scikit-learn's EllipticEnvelope is MinCovDet: the shared FastMCD estimate
        int h = MinimumCovarianceDeterminant.SupportSize(
            n, intercept is null ? rank : rank + 1, _supportFraction);
        var starts = MinimumCovarianceDeterminant.RandomStarts(n, h, RandomHelper.CreateSeededRandom(_randomSeed));
        if (directions is null)
        {
            FitFromStarts(X, starts);
            return;
        }

        // Estimate among the varying directions z = B'(x - c), then carry the distance back: P = B P_z B'. The location
        // in x is c + S B loc_z, with S the covariance of the data, for which B'S B = I.
        var engine = Engine;
        var data = AnomalyTensorOps.ToTensor(X);
        var centered = AnomalyTensorOps.SubtractRow(data, means.AsTensor());
        var reduced = engine.TensorMatMul(_assumeCentered && intercept is null ? data : centered, directions);
        var (reducedLocation, reducedCovariance) = MinimumCovarianceDeterminant.Estimate(
            reduced, _supportFraction, starts, nameof(EllipticEnvelopeDetector<T>), _assumeCentered, intercept is not null);
        if (intercept is not null)
        {
            // For every training row x'a = 1, hence x'[B - a c'B, a] = [(x - c)'B, 1].
            // This mapping is linear, so the requested zero location remains zero for queries.
            var offset = engine.TensorMatMul(engine.Reshape(means.AsTensor(), new[] { 1, d }), directions);
            directions = engine.TensorConcatenate(
                new[] { engine.TensorSubtract(directions, engine.TensorMatMul(intercept, offset)), intercept }, 1);
        }

        var reducedPrecision = AnomalyTensorOps.PseudoInvertCovariance(reducedCovariance);
        var precision = engine.TensorMatMul(engine.TensorMatMul(directions, reducedPrecision), engine.TensorTranspose(directions));
        var location = Tensor<T>.CreateZeros(new[] { d });
        if (!_assumeCentered)
        {
            var spread = AnomalyTensorOps.Covariance(centered, NumOps.FromDouble(n));
            var shift = engine.TensorMatMul(engine.TensorMatMul(spread, directions), engine.Reshape(reducedLocation, new[] { rank, 1 }));
            location = engine.TensorAdd(means.AsTensor(), engine.Reshape(shift, new[] { d }));
        }

        Commit(data, location, precision);
    }

    /// <summary>
    /// Fits from the given FastMCD starting subsets instead of random ones, so a test can compare against
    /// scikit-learn from the same starts.
    /// </summary>
    internal void FitFromStarts(Matrix<T> X, int[][] starts)
    {
        var data = AnomalyTensorOps.ToTensor(X);
        var (location, covariance) = MinimumCovarianceDeterminant.Estimate(
            data, _supportFraction, starts, nameof(EllipticEnvelopeDetector<T>), _assumeCentered);
        Commit(data, location, AnomalyTensorOps.PseudoInvertCovariance(covariance));
    }

    // Sets the threshold and stores the estimate. Everything that can fail happens before this, so a failed refit
    // leaves the previous fit intact.
    private void Commit(Tensor<T> data, Tensor<T> location, Tensor<T> precision)
    {
        var engine = Engine;
        // Threshold (scikit-learn's EllipticEnvelope.fit): offset_ = percentile(-d^2, 100 contamination) with
        // linear interpolation, and a row is an outlier when -d^2 < offset_, i.e. d > sqrt(-offset_), which is
        // exactly Predict's score > Threshold on the distance scale.
        int n = data.Shape[0];
        var squared = SquaredDistances(data, location, precision);
        var (sortedNegated, _) = engine.TensorSort(engine.TensorNegate(squared), 0, false);
        var offset = AnomalyTensorOps.SortedColumnPercentile(engine.Reshape(sortedNegated, new[] { n, 1 }), 100.0 * _contamination);
        T threshold = NumOps.Subtract(NumOps.Zero, engine.TensorSum(offset));
        _ = UsableThreshold(NumOps.ToDouble(threshold));
        T fittedThreshold = NumOps.Sqrt(NumOps.GreaterThan(threshold, NumOps.Zero) ? threshold : NumOps.Zero);

        _location = location.ToVector();
        _precisionMatrix = precision.ToMatrix();
        _threshold = fittedThreshold;
        SetTrainingScores(engine.TensorSqrt(squared).ToVector());
        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);

        var location = _location ?? throw new InvalidOperationException("_location has not been initialized.");
        var precMat = _precisionMatrix ?? throw new InvalidOperationException("_precisionMatrix has not been initialized.");
        if (X.Columns != location.Length)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {location.Length} features.", nameof(X));
        }

        // Mahalanobis distance: sqrt((x - mu)' * Precision * (x - mu)), scikit-learn's sqrt(mahalanobis(X))
        var direct = AnomalyTensorOps.TryMahalanobisDistances(X, location, precMat);
        if (direct is not null)
        {
            return direct;
        }

        return Engine.TensorSqrt(SquaredDistances(AnomalyTensorOps.ToTensor(X), location.AsTensor(),
            AnomalyTensorOps.ToTensor(precMat))).ToVector();
    }

    // max(0, (x - mu)' P (x - mu)) for every row.
    private Tensor<T> SquaredDistances(Tensor<T> data, Tensor<T> location, Tensor<T> precision)
    {
        var squared = AnomalyTensorOps.MahalanobisSquared(AnomalyTensorOps.SubtractRow(data, location), precision);
        return Engine.TensorMax(squared, NumOps.Zero);
    }
}
