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
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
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
    // Version 1: scores of duplicated rows changed. Version 2: the fitted distances are kept in double precision.
    private protected override int ScoringVersion => 2;

    /// <inheritdoc/>
    /// <remarks>
    /// Files of version 0 saved after release 0.237.1 have the present formula, except for rows with k duplicates and their neighbours.
    /// </remarks>
    private protected override bool CanLoad(int savedVersion) => savedVersion == 0 && !LoadedFromRelease;

    /// <inheritdoc/>
    private protected override void AdoptOldFile(int savedVersion)
    {
        // Version 0 knew only this distance
        _metric = DistanceMetricType.Euclidean;
        _scoresDuplicatesAsOne = true;
        FindNeighborCount();
        AllowForRounding();
    }

    /// <inheritdoc/>
    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
        state.ResetWhenAbsent("INFLODetector._scoresDuplicatesAsOne", () => _scoresDuplicatesAsOne = false);

    // A file of version 0 does not say how many neighbours it was trained with. It holds the distance of every row to the last of them.
    private void FindNeighborCount()
    {
        if (_trainingData is { } data && _kDistances is { } saved && saved.Length == data.Rows)
        {
            var rows = RowDistances.Create(data, _metric);
            var distances = new double[rows.Count];
            double rounding = typeof(T) == typeof(double) ? 1e-9 : 1e-5;
            int least = 1;
            int most = rows.Count - 1;
            for (int i = 0; i < rows.Count; i++)
            {
                rows.Fill(rows.Fitted, i, distances);
                int nearer = 0;
                int within = 0;
                for (int j = 0; j < rows.Count; j++)
                {
                    if (j == i) continue;
                    if (distances[j] < saved[i] * (1.0 - rounding)) nearer++;
                    if (distances[j] <= saved[i] * (1.0 + rounding)) within++;
                }

                least = Math.Max(least, nearer + 1);
                most = Math.Min(most, within);
            }

            // Rows at equal distances can leave more than one number; then only the one this detector was created with is sure
            if (least <= _k && _k <= most) return;
            if (least == most)
            {
                _k = least;
                return;
            }
        }

        _isFitted = false;
        throw new System.IO.InvalidDataException(
            $"INFLODetector: this file does not say how many neighbors it was trained with, and its distances do not fit k = {_k}. " +
            "Load it into a detector created with the k it was trained with, or train it again.");
    }

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "Older versions formed the densities and the influence space differently from the paper, or scored duplicated rows wrongly.";

    // Not readonly: a saved detector keeps its settings
    private int _k;
    private DistanceMetricType _metric;
    [Buffer]
    private Matrix<T>? _trainingData;
    // k-distance of every training point (itself excluded): den(o) = 1 / k-distance(o), and o is in the
    // reverse neighbourhood RkNN(q) of a query q when d(o, q) <= k-distance(o)
    private double[]? _kDistances;
    // True for a file of version 0: a row with k duplicates scores 1, and as a neighbour it has the highest number as density
    private bool _scoresDuplicatesAsOne;

    /// <summary>
    /// Gets the number of neighbors used for detection.
    /// </summary>
    public int K => _k;

    /// <summary>
    /// Gets the distance between rows.
    /// </summary>
    public DistanceMetricType Metric => _metric;

    /// <summary>
    /// Creates a new INFLO anomaly detector.
    /// </summary>
    /// <param name="k">Number of nearest neighbors to consider. Default is 10.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="metric">
    /// The distance between rows. Default is Euclidean. Mahalanobis uses the covariance of the training rows.
    /// </param>
    public INFLODetector(int k = 10, double contamination = 0.1, int randomSeed = 42,
        DistanceMetricType metric = DistanceMetricType.Euclidean)
        : base(contamination, randomSeed)
    {
        if (k < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                "K must be at least 1. Recommended value is 10.");
        }

        _k = k;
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

        // k-distance of every training point, itself excluded by index
        int n = X.Rows;
        var rows = RowDistances.Create(X, _metric);
        var nearest = rows.Nearest(rows.Fitted, _k, true, out _);
        var kDistances = new double[n];
        for (int i = 0; i < n; i++)
        {
            BuildCancellation.ThrowIfRequested();
            for (int j = i * _k; j < (i + 1) * _k; j++) kDistances[i] = Math.Max(kDistances[i], nearest[j]);
        }

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _trainingData = X.Clone();
        _kDistances = kDistances;
        _scoresDuplicatesAsOne = false;
        SetThresholdFromContamination(Score(rows, rows.Fitted, kDistances));
        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        var rows = RowDistances.Create(
            _trainingData ?? throw new InvalidOperationException("Model not properly fitted."), _metric);
        return Score(rows, rows.Prepare(X), _kDistances ?? throw new InvalidOperationException("Model not properly fitted."));
    }

    // INFLO (Jin et al. 2006): den(p) = 1 / k-distance(p), IS(q) = kNN(q) union RkNN(q), and
    // INFLO(q) = mean of den over IS(q) / den(q). kNN(q) holds the training points within k-distance(q) (ties included, as
    // the paper's N_k), RkNN(q) the training points o with d(o, q) <= k-distance(o). The first training row equal to q is
    // left out, so a training row passed back in gets exactly its fit-time influence space and score.
    private Vector<T> Score(RowDistances rows, RowDistances.Query query, double[] kDistances)
        => _scoresDuplicatesAsOne ? ScoreVersion0(rows, query, kDistances) : RowDistances.ToVector<T>(rows.Score(query, (q, distances) =>
        {
            int skip = rows.FirstEqual(query, q);
            double kDistance = distances[RowDistances.Smallest(distances, rows.Count, _k, skip)[_k - 1]];
            int count = 0;
            double sum = 0.0;
            for (int o = 0; o < rows.Count; o++)
            {
                if (o != skip && (distances[o] <= kDistance || distances[o] <= kDistances[o]))
                {
                    count++;
                    sum += Density(kDistances[o]);
                }
            }

            return sum / count / Density(kDistance);
        }));

    // The score of version 0. Its k-distances were computed in another order, so a row at that distance is within it up to rounding.
    private Vector<T> ScoreVersion0(RowDistances rows, RowDistances.Query query, double[] kDistances)
    {
        double highest = NumOps.ToDouble(NumOps.MaxValue);
        double rounding = typeof(T) == typeof(double) ? 1.0 + 1e-12 : 1.0 + 1e-6;
        return RowDistances.ToVector<T>(rows.Score(query, (q, distances) =>
        {
            int skip = rows.FirstEqual(query, q);
            double kDistance = distances[RowDistances.Smallest(distances, rows.Count, _k, skip)[_k - 1]];
            if (!(kDistance > 0.0)) return 1.0;
            int count = 0;
            double sum = 0.0;
            for (int o = 0; o < rows.Count; o++)
            {
                if (o != skip && (distances[o] <= kDistance * rounding || distances[o] <= kDistances[o] * rounding))
                {
                    count++;
                    sum += kDistances[o] > 0.0 ? 1.0 / kDistances[o] : highest;
                }
            }

            return (sum > highest ? double.PositiveInfinity : sum) / count * kDistance;
        }));
    }

    // den(o) = 1 / k-distance(o). A point with k duplicates has k-distance 0; the floor of 1e-10 (the constant
    // scikit-learn's LOF uses) keeps its density finite, so a point next to duplicates scores very high, not infinite.
    private static double Density(double kDistance) => 1.0 / Math.Max(kDistance, 1e-10);
}
