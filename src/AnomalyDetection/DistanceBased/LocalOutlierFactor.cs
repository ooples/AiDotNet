using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Implements the Local Outlier Factor (LOF) algorithm for density-based anomaly detection.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> LOF detects anomalies by comparing the local density of a point
/// to the local densities of its neighbors. Points in low-density regions (relative to
/// their neighbors) are considered anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Finding the k-nearest neighbors for each point
/// 2. Computing the local reachability density (LRD) for each point
/// 3. Comparing each point's LRD to its neighbors' LRDs to get the LOF score
/// 4. Points with LOF score significantly greater than 1 are anomalies
/// </para>
/// <para>
/// <b>When to use:</b> LOF is particularly effective for:
/// - Detecting local anomalies (points that are anomalies relative to their neighborhood)
/// - Data with varying densities across different regions
/// - When you want interpretable density-based detection
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Number of neighbors (k): 20 (good balance between local and global detection)
/// - Contamination: none, so the method's own cut-off labels the rows
/// </para>
/// <para>
/// Reference: Breunig, M. M., Kriegel, H. P., Ng, R. T., and Sander, J. (2000).
/// "LOF: Identifying Density-Based Local Outliers." ACM SIGMOD Record.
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
[ResearchPaper("LOF: Identifying Density-Based Local Outliers", "https://doi.org/10.1145/335191.335388", Year = 2000, Authors = "Markus M. Breunig, Hans-Peter Kriegel, Raymond T. Ng, Joerg Sander")]
public partial class LocalOutlierFactor<T> : AnomalyDetectorBase<T>
{
    private protected override bool HasOwnThreshold => true;

    // scikit-learn's contamination='auto': offset_ = -1.5.
    private protected override double OwnThreshold => 1.5;

    // Not readonly: an ensemble builds this detector in Fit, so a fresh instance must learn its configuration from the saved state.
    private int _numNeighbors;
    private DistanceMetricType _metric;
    [Buffer]
    private Matrix<T>? _trainingData;
    // Distance from every training row to its k-th nearest other training row
    [Buffer]
    private Vector<T>? _neighborhoodRadii;
    [Buffer]
    private Vector<T>? _lrd;

    // scikit-learn's guard in the reachability density: it keeps the density of a point with k exact duplicates finite.
    private const double DensityGuard = 1e-10;
    // 0 for a file of version 0, which had no guard
    private double _densityGuard = DensityGuard;
    // The distances to the k nearest rows in a file of version 0, null otherwise
    private Vector<T>[]? _kDistances;

    // Version 1: the density guard replaced an unbounded density for duplicated rows, so older thresholds do not apply.
    private protected override int ScoringVersion => 1;

    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The factor is the same but for the guard, which these files are scored without.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        var saved = _kDistances;
        if (saved is not { Length: > 0 } || saved[0] is not { Length: > 0 })
            throw new System.IO.InvalidDataException("LocalOutlierFactor: the file has no neighbour distances.");
        int neighbors = saved[0].Length;
        if (saved.Any(row => row is null || row.Length != neighbors))
            throw new System.IO.InvalidDataException("LocalOutlierFactor: the rows have inconsistent neighbour counts.");
        _numNeighbors = neighbors;
        _neighborhoodRadii = new Vector<T>(saved.Select(row => row.AsSpan()[neighbors - 1]).ToArray());
        _kDistances = null;
        _densityGuard = 0.0;
        _metric = DistanceMetricType.Euclidean;
        AllowForRounding();
    }

    /// <summary>
    /// Gets the number of neighbors used for LOF computation.
    /// </summary>
    public int NumNeighbors => _numNeighbors;

    /// <summary>Gets the distance between rows.</summary>
    public DistanceMetricType Metric => _metric;

    /// <summary>
    /// Creates a new Local Outlier Factor detector.
    /// </summary>
    /// <param name="numNeighbors">
    /// The number of neighbors to use for computing LOF. Default is 20 (industry standard).
    /// Larger values provide more stable results but may miss local anomalies.
    /// Smaller values are more sensitive to local density variations.
    /// Common values: 5-50 depending on use case.
    /// </param>
    /// <param name="contamination">
    /// The share of training rows to flag. Null (the default) flags by LOF above 1.5, scikit-learn's 'auto', instead.
    /// </param>
    /// <param name="randomSeed">
    /// Random seed for reproducibility. Default is 42.
    /// </param>
    /// <param name="metric">
    /// The distance between rows. Default is Euclidean. Mahalanobis uses the covariance of the training rows.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The number of neighbors (k) is the main parameter to tune:
    /// - Use smaller k (5-10) if you expect very localized anomalies
    /// - Use larger k (20-50) for more global anomaly detection
    /// - If unsure, start with k=20 and adjust based on results
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when numNeighbors is less than 1.
    /// </exception>
    public LocalOutlierFactor(
        int numNeighbors = 20,
        double? contamination = null,
        int randomSeed = 42,
        DistanceMetricType metric = DistanceMetricType.Euclidean)
        : base(contamination, randomSeed)
    {
        if (numNeighbors < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(numNeighbors),
                "Number of neighbors must be at least 1. Recommended value is 20.");
        }

        if (!Enum.IsDefined(typeof(DistanceMetricType), metric))
        {
            throw new ArgumentOutOfRangeException(nameof(metric), "Unknown distance metric.");
        }

        _numNeighbors = numNeighbors;
        _metric = metric;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        BuildCancellation.ThrowIfRequested();

        int n = X.Rows;
        if (n < 2)
        {
            throw new ArgumentException(
                "Local Outlier Factor needs at least 2 samples: with one there is no neighbour to compare with.",
                nameof(X));
        }

        _densityGuard = DensityGuard;
        int k = NeighborCount(n);
        var distances = AnomalyTensorOps.NearestNeighbors(X, X, k, true, _metric, out var neighbors);
        var kDistances = Engine.TensorSliceAxis(distances, 1, k - 1);
        var lrd = ReachabilityDensity(distances, neighbors, kDistances);

        // Each training row is scored on its neighbourhood without itself (scikit-learn's negative_outlier_factor_)
        var trainingScores = OutlierFactor(lrd, neighbors, lrd);

        // A copy: changing the caller's matrix afterwards must not change the fitted model
        _trainingData = X.Clone();
        _neighborhoodRadii = kDistances.ToVector();
        _lrd = lrd.ToVector();
        SetThresholdFromContamination(trainingScores);
        _isFitted = true;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Every row is scored as new data, so a training row passed back in counts itself among its neighbours, as in
    /// scikit-learn's <c>score_samples</c> with <c>novelty=True</c>.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        BuildCancellation.ThrowIfRequested();

        var kDistances = _neighborhoodRadii ?? throw new InvalidOperationException("Model not properly fitted.");
        var lrd = _lrd ?? throw new InvalidOperationException("Model not properly fitted.");
        var trainingData = _trainingData ?? throw new InvalidOperationException("Model not properly fitted.");
        if (X.Columns != trainingData.Columns)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {trainingData.Columns} features.",
                nameof(X));
        }

        var distances = AnomalyTensorOps.NearestNeighbors(X, trainingData, NeighborCount(trainingData.Rows), false,
            _metric, out var neighbors);
        return OutlierFactor(ReachabilityDensity(distances, neighbors, kDistances.AsTensor()), neighbors, lrd.AsTensor());
    }

    // scikit-learn: n_neighbors_ = max(1, min(n_neighbors, n_samples - 1))
    private int NeighborCount(int trainingRows) => Math.Max(1, Math.Min(_numNeighbors, trainingRows - 1));

    // LOF: the mean of lrd(neighbour) / lrd(point); about 1 for an inlier, larger for an anomaly.
    private Vector<T> OutlierFactor(Tensor<T> pointDensity, Tensor<int> neighbors, Tensor<T> trainingDensity)
    {
        int m = neighbors.Shape[0];
        int k = neighbors.Shape[1];
        if (m > 0 && k > 0 && AnomalyTensorOps.IsDirectCpu<T>()
            && AnomalyTensorOps.IsDirectTensor(pointDensity)
            && AnomalyTensorOps.IsDirectTensor(neighbors)
            && AnomalyTensorOps.IsDirectTensor(trainingDensity))
        {
            if (typeof(T) == typeof(double))
            {
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pointDensity.AsSpan()));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(trainingDensity.AsSpan()));
                ref int nRef = ref MemoryMarshal.GetReference(neighbors.AsSpan());
                var res = new double[m];
                double invK = 1.0 / k;
                for (int i = 0; i < m; i++)
                {
                    int rowOff = i * k;
                    double pd = Unsafe.Add(ref pRef, i);
                    double sum = 0.0;
                    for (int j = 0; j < k; j++)
                    {
                        sum += Unsafe.Add(ref tRef, Unsafe.Add(ref nRef, rowOff + j)) / pd;
                    }
                    res[i] = sum * invK;
                }
                return Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref res));
            }

            if (typeof(T) == typeof(float))
            {
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pointDensity.AsSpan()));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(trainingDensity.AsSpan()));
                ref int nRef = ref MemoryMarshal.GetReference(neighbors.AsSpan());
                var res = new float[m];
                float invK = 1.0f / k;
                for (int i = 0; i < m; i++)
                {
                    int rowOff = i * k;
                    float pd = Unsafe.Add(ref pRef, i);
                    float sum = 0.0f;
                    for (int j = 0; j < k; j++)
                    {
                        sum += Unsafe.Add(ref tRef, Unsafe.Add(ref nRef, rowOff + j)) / pd;
                    }
                    res[i] = sum * invK;
                }
                return Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref res));
            }
        }

        var engine = Engine;
        var ratios = AnomalyTensorOps.DivideColumn(
            AnomalyTensorOps.GatherByIndex(trainingDensity, neighbors), pointDensity);
        return engine.TensorDivideScalar(
            engine.ReduceSum(ratios, new[] { 1 }, false), NumOps.FromDouble(neighbors.Shape[1])).ToVector();
    }

    // Local reachability density 1 / (mean over the neighbours of max(k-distance(neighbour), distance) + guard).
    private Tensor<T> ReachabilityDensity(Tensor<T> distances, Tensor<int> neighbors, Tensor<T> trainingKDistances)
    {
        int m = distances.Shape[0];
        int k = distances.Shape[1];
        if (m > 0 && k > 0 && AnomalyTensorOps.IsDirectCpu<T>()
            && AnomalyTensorOps.IsDirectTensor(distances)
            && AnomalyTensorOps.IsDirectTensor(neighbors)
            && AnomalyTensorOps.IsDirectTensor(trainingKDistances))
        {
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(distances.AsSpan()));
                ref double kRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(trainingKDistances.AsSpan()));
                ref int nRef = ref MemoryMarshal.GetReference(neighbors.AsSpan());
                var res = new double[m];
                double invK = 1.0 / k;
                double guard = _densityGuard > 0.0 ? NumOps.ToDouble(NumericTolerance.Of<T>(_densityGuard)) : 0.0;
                for (int i = 0; i < m; i++)
                {
                    int rowOff = i * k;
                    double sum = 0.0;
                    for (int j = 0; j < k; j++)
                    {
                        double kd = Unsafe.Add(ref kRef, Unsafe.Add(ref nRef, rowOff + j));
                        double d = Unsafe.Add(ref dRef, rowOff + j);
                        sum += kd > d ? kd : d;
                    }
                    double avg = sum * invK;
                    res[i] = _densityGuard > 0.0
                        ? 1.0 / (avg + guard)
                        : Math.Min(1.0 / avg, double.MaxValue);
                }
                return Tensor<T>.FromVector(Vector<T>.Wrap(Unsafe.As<double[], T[]>(ref res)));
            }

            if (typeof(T) == typeof(float))
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(distances.AsSpan()));
                ref float kRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(trainingKDistances.AsSpan()));
                ref int nRef = ref MemoryMarshal.GetReference(neighbors.AsSpan());
                var res = new float[m];
                float invK = 1.0f / k;
                float guard = _densityGuard > 0.0 ? (float)NumOps.ToDouble(NumericTolerance.Of<T>(_densityGuard)) : 0.0f;
                for (int i = 0; i < m; i++)
                {
                    int rowOff = i * k;
                    float sum = 0.0f;
                    for (int j = 0; j < k; j++)
                    {
                        float kd = Unsafe.Add(ref kRef, Unsafe.Add(ref nRef, rowOff + j));
                        float d = Unsafe.Add(ref dRef, rowOff + j);
                        sum += kd > d ? kd : d;
                    }
                    float avg = sum * invK;
                    res[i] = _densityGuard > 0.0
                        ? 1.0f / (avg + guard)
                        : Math.Min(1.0f / avg, float.MaxValue);
                }
                return Tensor<T>.FromVector(Vector<T>.Wrap(Unsafe.As<float[], T[]>(ref res)));
            }
        }

        var engine = Engine;
        var reach = engine.TensorMax(AnomalyTensorOps.GatherByIndex(trainingKDistances, neighbors), distances);
        var mean = engine.TensorDivideScalar(
            engine.ReduceSum(reach, new[] { 1 }, false), NumOps.FromDouble(distances.Shape[1]));
        return _densityGuard > 0.0
            ? engine.TensorReciprocal(engine.TensorAddScalar(mean, NumericTolerance.Of<T>(_densityGuard)))
            : engine.TensorMin(engine.TensorReciprocal(mean), NumOps.MaxValue);
    }
}
