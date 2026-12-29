using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.AngleBased;

/// <summary>
/// Detects anomalies using Fast Angle-Based Outlier Detection (FastABOD).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> FastABOD is an optimized version of ABOD that uses only
/// k-nearest neighbors instead of all points. This makes it much faster while
/// maintaining good detection quality.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. For each point p, find k nearest neighbors
/// 2. For each pair of neighbors (a, b), compute &lt;a - p, b - p&gt; / (|a - p|^2 |b - p|^2)
/// 3. The angle-based outlier factor (ABOF) is the variance of these values: unweighted, as in PyOD's
///    ABOD(method="fast"), or with DistanceWeighted the paper's; the anomaly score is -ABOF, so higher scores are more anomalous
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Large datasets where full ABOD is too slow
/// - High-dimensional data
/// - When you need faster runtime with slight accuracy trade-off
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - K (neighbors): 5
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Kriegel, H., et al. (2008). "Angle-Based Outlier Detection in High-dimensional Data." KDD.
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Angle-Based Outlier Detection in High-dimensional Data", "https://doi.org/10.1145/1401890.1401946", Year = 2008, Authors = "Hans-Peter Kriegel, Matthias Schubert, Arthur Zimek")]
public partial class FastABODDetector<T> : AnomalyDetectorBase<T>
{
    // Version 1: a row on a pile of duplicates scores lowest instead of highest.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    /// <remarks>Files saved after release 0.237.1 have the present formula, except for a row with fewer than two usable neighbours.</remarks>
    private protected override bool CanLoad(int savedVersion) => !LoadedFromRelease;

    /// <inheritdoc/>
    private protected override void AdoptOldFile(int savedVersion)
    {
        _distanceWeighted = false;
        _scoresPilesHighest = true;
        FindNeighborCount();
        AllowForRounding();
    }

    /// <inheritdoc/>
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
        state.ResetWhenAbsent("FastABODDetector._scoresPilesHighest", () => _scoresPilesHighest = false);

    // A file of version 0 does not say how many neighbours it was trained with, but only that number gives its threshold: the
    // one this detector was created with, the default of that version (10), or another one up to 100.
    private void FindNeighborCount()
    {
        double saved = NumOps.ToDouble(_threshold);
        double tolerance = typeof(T) == typeof(double) ? 1e-6 : 1e-4;
        if (_trainingData is { } data && saved < 0.0)
        {
            var rows = RowDistances.Create(data);
            int[] order = OrderVersion0(rows, rows.Fitted, true);
            double Difference(int k)
            {
                _k = k;
                var scores = AnomalyTensorOps.ToDoubles(Score(rows, rows.Fitted, true, order).AsTensor());
                Array.Sort(scores);
                return new[] { _contamination, 0.1 }.Min(share => Math.Abs(Percentile(scores, 1.0 - share) / saved - 1.0));
            }

            int most = data.Rows - 1;
            int own = _k;
            foreach (int k in own == 5 ? new[] { 10, own } : new[] { own, 10 })
            {
                if (k <= most && Difference(k) <= tolerance) return;
            }

            var differences = Enumerable.Range(2, Math.Max(0, Math.Min(most, 100) - 1)).Select(k => (K: k, Difference: Difference(k))).ToArray();
            _k = own;
            if (differences.Length > 0)
            {
                var best = differences.OrderBy(pair => pair.Difference).First();
                if (best.Difference <= tolerance)
                {
                    _k = best.K;
                    return;
                }
            }
        }

        _isFitted = false;
        throw new System.IO.InvalidDataException(
            $"FastABODDetector: this file does not say how many neighbors it was trained with, and its threshold fits neither k = {_k} " +
            "nor another k up to 100. Load it into a detector created with the k and the contamination it was trained with, or train it again.");
    }

    // All training rows by distance to every query row, as version 0 ordered them. Among rows at equal distances the last bit
    // decides which one is a neighbour, so this keeps that version's calculation and its precision.
    private int[] OrderVersion0(RowDistances rows, RowDistances.Query query, bool excludeSelf)
    {
        var training = AnomalyTensorOps.FromDoubles<T>(rows.Fitted.Values, rows.Count, rows.Columns);
        var distances = AnomalyTensorOps.PairwiseDistances(
            AnomalyTensorOps.FromDoubles<T>(query.Values, query.Count, rows.Columns), training);
        if (excludeSelf)
        {
            distances = Engine.TensorMaskedFill(distances,
                Engine.TensorEqScalar(Engine.TensorEye<T>(query.Count), NumOps.One), NumOps.MaxValue);
        }

        var (_, order) = AnomalyTensorOps.StableSortRows(distances, descending: false);
        return order.ToArray();
    }

    private static double Percentile(double[] sorted, double share)
    {
        double position = Math.Max(0.0, share * (sorted.Length - 1));
        int lower = (int)position;
        return sorted[lower] + (position - lower) * (sorted[Math.Min(lower + 1, sorted.Length - 1)] - sorted[lower]);
    }

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "Older versions left the squared distances out of the formula, or gave a row on a pile of duplicates the highest score.";

    // Not readonly: a saved detector keeps its settings
    private int _k;
    private bool _distanceWeighted;
    // True for a file of version 0: a row on a pile of duplicates has an angle variance of 0, the highest score
    private bool _scoresPilesHighest;
    [Buffer]
    private Matrix<T>? _trainingData;

    /// <summary>
    /// Gets the number of neighbors used for detection.
    /// </summary>
    public int K => _k;

    /// <summary>
    /// Gets whether pairs of distant points count less, as in the paper.
    /// </summary>
    public bool DistanceWeighted => _distanceWeighted;

    /// <summary>
    /// Creates a new FastABOD anomaly detector.
    /// </summary>
    /// <param name="k">
    /// Number of nearest neighbors to consider. Default is 5. With fewer training rows, all the other rows are used.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="distanceWeighted">
    /// Whether each pair of neighbors weighs 1 over the product of their distances, as in the paper. Default is false:
    /// all pairs weigh the same, as in PyOD.
    /// </param>
    public FastABODDetector(int k = 5, double contamination = 0.1, int randomSeed = 42, bool distanceWeighted = false)
        : base(contamination, randomSeed)
    {
        if (k < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                "K must be at least 2 for angle computation. Recommended is 5.");
        }

        _k = k;
        _distanceWeighted = distanceWeighted;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        if (X.Rows < 3)
        {
            throw new ArgumentException("FastABOD requires at least 3 samples.", nameof(X));
        }

        // The threshold is calibrated on leave-one-out training scores (PyOD's decision_scores_).
        var rows = RowDistances.Create(X);
        var scores = Score(rows, rows.Fitted, true);

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _trainingData = X.Clone();
        _scoresPilesHighest = false;
        SetThresholdFromContamination(scores);
        _isFitted = true;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Every row is scored against its k nearest training rows, as PyOD's decision_function does: a training row
    /// finds itself among them, and it forms no angle, so it is scored on its other k - 1 neighbors. The result
    /// depends only on the values, not on whether X is the matrix instance Fit saw.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        var rows = RowDistances.Create(_trainingData ?? throw new InvalidOperationException("Model not properly fitted."));
        return Score(rows, rows.Prepare(X), false);
    }

    // A low angle variance marks an outlier; the score is minus the variance, as in PyOD, so higher is more anomalous.
    private Vector<T> Score(RowDistances rows, RowDistances.Query query, bool excludeSelf, int[]? order = null)
    {
        int k = Math.Min(_k, rows.Count - 1);
        int d = rows.Columns;
        var training = rows.Fitted.Values;
        int[] neighbors;
        if (_scoresPilesHighest)
        {
            order ??= OrderVersion0(rows, query, excludeSelf);
            neighbors = new int[query.Count * k];
            for (int i = 0; i < query.Count; i++) Array.Copy(order, i * rows.Count, neighbors, i * k, k);
        }
        else
        {
            rows.Nearest(query, k, excludeSelf, out neighbors);
        }

        var scores = new double[query.Count];
        CpuParallelSettings.ParallelForOrSerial(0, scores.Length, (long)scores.Length * k * k * d, i =>
        {
            BuildCancellation.ThrowIfRequested();
            scores[i] = -AngleVariance.Compute(training, neighbors, i * k, k, d, query.Values, i * d, _distanceWeighted);
        });
        if (_scoresPilesHighest) scores = Array.ConvertAll(scores, score => double.IsNegativeInfinity(score) ? 0.0 : score);
        return RowDistances.ToVector<T>(scores);
    }
}
