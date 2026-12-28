using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using Local Outlier Probability (LoOP).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> LoOP improves on LOF by providing a probability score between 0 and 1,
/// making results easier to interpret. A score of 0 means the point is definitely not an outlier,
/// while 1 means it's definitely an outlier.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Compute probabilistic set distance (PLOF) using Gaussian error function
/// 2. Normalize using local standard deviation of LOF values
/// 3. Convert to probability using error function
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you need interpretable probability scores
/// - When comparing outlier scores across different datasets
/// - Similar use cases as LOF but with better interpretability
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - K (neighbors): 10
/// - Lambda: 3 (controls sensitivity)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Kriegel, H., et al. (2009). "LoOP: Local Outlier Probabilities." CIKM.
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("LoOP: Local Outlier Probabilities", "https://doi.org/10.1145/1645953.1646195")]
public partial class LoOPDetector<T> : AnomalyDetectorBase<T>
{
    // Version 1: scores of duplicated rows changed. Version 2: the fitted distances are kept in double precision.
    private protected override int ScoringVersion => 2;

    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The formula is the same for rows without duplicates. The distances are computed again from the saved rows, in double precision.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        var trainingData = _trainingData
            ?? throw new System.IO.InvalidDataException("LoOPDetector: the file has no training rows.");
        _metric = DistanceMetricType.Euclidean;
        var rows = RowDistances.Create(trainingData, _metric);
        if (rows.Nearest(rows.Fitted, 1, true, out _).Any(distance => distance <= 0.0))
        {
            _isFitted = false;
            throw new System.IO.InvalidDataException(
                "LoOPDetector: this file was saved by an older version that scored duplicated rows wrongly, and its training rows " +
                "contain duplicates. Refit the detector on the training data and save it again.");
        }

        (_fittedDistances, _normalization) = FitDistances(rows, trainingData.Rows);
        AllowForRounding();
    }

    // Not readonly: a saved detector keeps its settings
    private int _k;
    private double _lambda;
    private DistanceMetricType _metric;
    [Buffer]
    private Matrix<T>? _trainingData;
    private double[]? _fittedDistances;
    // nPLOF: lambda times the root mean square PLOF of the training points
    private double _normalization;

    /// <summary>
    /// Gets the number of neighbors used for detection.
    /// </summary>
    public int K => _k;

    /// <summary>
    /// Gets the lambda parameter (standard deviations for probability).
    /// </summary>
    public double Lambda => _lambda;

    /// <summary>
    /// Gets the distance between rows.
    /// </summary>
    public DistanceMetricType Metric => _metric;

    /// <summary>
    /// Creates a new LoOP anomaly detector.
    /// </summary>
    /// <param name="k">Number of nearest neighbors to consider. Default is 10.</param>
    /// <param name="lambda">
    /// Number of standard deviations for the probability estimate. Default is 3.
    /// Higher values make the detector less sensitive.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="metric">
    /// The distance between rows. Default is Euclidean. Mahalanobis uses the covariance of the training rows.
    /// </param>
    public LoOPDetector(int k = 10, double lambda = 3.0, double contamination = 0.1, int randomSeed = 42,
        DistanceMetricType metric = DistanceMetricType.Euclidean)
        : base(contamination, randomSeed)
    {
        if (k < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                "K must be at least 1. Recommended value is 10.");
        }

        RequirePositive(lambda, nameof(lambda), "Recommended value is 3.");

        _k = k;
        _lambda = lambda;
        _metric = RowDistances.Checked(metric);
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

        // Probabilistic distance of every training point: the root mean square distance to its neighbours
        int n = X.Rows;
        BuildCancellation.ThrowIfRequested();
        var rows = RowDistances.Create(X, _metric);
        // A copy: changing the caller's matrix afterwards must not change the fitted model
        var trainingData = X.Clone();
        var (distances, normalization) = FitDistances(rows, n);
        var scores = Score(rows, rows.Fitted, distances, normalization);
        BuildCancellation.ThrowIfRequested();
        SetThresholdFromContamination(scores);
        _trainingData = trainingData;
        _fittedDistances = distances;
        _normalization = normalization;
        _isFitted = true;
    }

    // The probabilistic distance of every training row and their normalization nPLOF
    private (double[] Distances, double Normalization) FitDistances(RowDistances rows, int n)
    {
        var nearest = rows.Nearest(rows.Fitted, _k, true, out var neighbors);
        var probabilistic = new double[n];
        for (int i = 0; i < n; i++)
        {
            BuildCancellation.ThrowIfRequested();
            double sum = 0.0;
            for (int j = i * _k; j < (i + 1) * _k; j++) sum += nearest[j] * nearest[j];
            probabilistic[i] = Math.Sqrt(sum / _k);
        }

        // nPLOF = lambda * sqrt(E[PLOF^2]) over the whole training set: one normalization for every object (Kriegel et al.
        // 2009). The PLOF of a point whose neighbours are all duplicates is infinite. It would make the normalization
        // infinite and every other score 0, so the expectation is taken over the finite ones.
        int finite = 0;
        double squares = 0.0;
        for (int i = 0; i < n; i++)
        {
            BuildCancellation.ThrowIfRequested();
            double expected = 0.0;
            for (int j = i * _k; j < (i + 1) * _k; j++) expected += probabilistic[neighbors[j]];
            double plof = Plof(probabilistic[i], expected / _k);
            if (!double.IsPositiveInfinity(plof))
            {
                finite++;
                squares += plof * plof;
            }
        }

        return (probabilistic, finite > 0 ? _lambda * Math.Sqrt(squares / finite) : 0.0);
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        var rows = RowDistances.Create(
            _trainingData ?? throw new InvalidOperationException("Model not properly fitted."), _metric);
        return Score(rows, rows.Prepare(X),
            _fittedDistances ?? throw new InvalidOperationException("Model not properly fitted."), _normalization);
    }

    // LoOP = max(0, erf(PLOF / (sqrt(2) nPLOF))) (Kriegel et al. 2009). The first training row equal to a point is left
    // out, so a training row passed back in gets the neighbourhood and score it had in training; further duplicates are
    // neighbours at distance 0.
    private Vector<T> Score(RowDistances rows, RowDistances.Query query, double[] probabilistic, double normalization)
        => RowDistances.ToVector<T>(rows.Score(query, (q, distances) =>
        {
            double squares = 0.0;
            double expected = 0.0;
            foreach (int o in RowDistances.Smallest(distances, rows.Count, _k, rows.FirstEqual(query, q)))
            {
                squares += distances[o] * distances[o];
                expected += probabilistic[o];
            }

            double plof = Plof(Math.Sqrt(squares / _k), expected / _k);
            if (!(plof > 0.0))
            {
                return 0.0;
            }

            return normalization > 0.0 && !double.IsPositiveInfinity(plof)
                ? StatisticalSpecialFunctions.Erf(plof / (Math.Sqrt(2.0) * normalization))
                : 1.0;
        }));

    // PLOF = pdist / E[pdist] - 1. A point at a distance from neighbours that are all duplicates (E[pdist] = 0) has an
    // infinite one and the outlier probability erf(infinity) = 1; a duplicate among them has 0.
    private static double Plof(double distance, double expected)
        => expected > 0.0 ? distance / expected - 1.0 : (distance > 0.0 ? double.PositiveInfinity : 0.0);
}
