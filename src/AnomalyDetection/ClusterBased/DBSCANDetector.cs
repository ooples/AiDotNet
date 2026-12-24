using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.ClusterBased;

/// <summary>
/// Detects anomalies using DBSCAN (Density-Based Spatial Clustering of Applications with Noise).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DBSCAN groups together points that are closely packed and
/// marks points in low-density regions as outliers (noise).
/// </para>
/// <para>
/// The algorithm works by:
/// 1. For each point, find all points within epsilon distance, itself included
/// 2. If there are at least minPts of them, it's a core point
/// 3. A cluster is a group of core points that reach each other, with every point within epsilon of one of them
/// 4. Points not belonging to any cluster are noise (anomalies)
/// </para>
/// <para>
/// The score is the distance to the nearest core point divided by epsilon, so a point is noise exactly when it scores
/// above 1. That is the default threshold; <c>contamination</c> replaces it by a share of the training rows. A new row
/// is scored by the same rule. When the training data has no core point at all, every training row is noise and the
/// score uses the distance to the minPts-th nearest training row.
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When anomalies are in low-density regions
/// - When clusters have arbitrary shapes
/// - No need to specify number of clusters in advance
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Epsilon: estimated from data (k-distance method)
/// - MinPts: 2 * dimensions
/// - Threshold: 1, DBSCAN's own noise rule
/// - scikit-learn instead fixes epsilon at 0.5 and minPts at 5
/// </para>
/// <para>
/// Reference: Ester, M., et al. (1996). "A Density-Based Algorithm for Discovering Clusters." KDD.
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Clustering)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise", "https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf", Year = 1996, Authors = "Martin Ester, Hans-Peter Kriegel, Joerg Sander, Xiaowei Xu")]
public partial class DBSCANDetector<T> : AnomalyDetectorBase<T>
{
    private readonly double? _epsilon;
    private readonly int? _minPts;
    private T _fittedEpsilon;
    private int _fittedMinPts;
    // The core rows, or every training row when none is a core row
    [Buffer]
    private Matrix<T>? _trainingData;
    // The neighbour of a new row that its score measures: the first core row, or without core rows the minPts-th row
    private int _scoredNeighbor;
    private bool _hasCoreRows;
    // True for a file of version 0, whose training rows are all of them and whose score counts neighbours
    private bool _countsNeighbors;

    /// <inheritdoc/>
    /// <remarks>Version 1: the score is the distance to the nearest core row over epsilon (was a neighbour count).</remarks>
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>Its scores are computed as they were, because its threshold is one of them.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        _countsNeighbors = true;
    }

    private protected override bool HasOwnThreshold => true;

    private protected override double OwnThreshold => 1.0;

    /// <summary>
    /// Gets the epsilon (neighborhood radius) parameter.
    /// </summary>
    public T Epsilon => _fittedEpsilon;

    /// <summary>
    /// Gets the minimum points parameter.
    /// </summary>
    public int MinPts => _fittedMinPts;

    /// <summary>
    /// Creates a new DBSCAN anomaly detector.
    /// </summary>
    /// <param name="epsilon">Neighborhood radius. If null, the 90th percentile of the distances to the minPts-th nearest other row.</param>
    /// <param name="minPts">Minimum number of points, the point itself included, within epsilon of a core point. If null, uses 2 * dimensions.</param>
    /// <param name="contamination">
    /// Expected proportion of anomalies. Null (default) flags exactly the rows that DBSCAN calls noise. Core points all
    /// score 0, so no share can flag them.
    /// </param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public DBSCANDetector(double? epsilon = null, int? minPts = null, double? contamination = null, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (epsilon.HasValue && (!(epsilon.Value > 0) || double.IsInfinity(epsilon.Value)))
        {
            throw new ArgumentOutOfRangeException(nameof(epsilon),
                "Epsilon must be finite and positive if specified.");
        }

        if (minPts.HasValue && minPts.Value < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(minPts),
                "MinPts must be at least 1 if specified.");
        }

        _epsilon = epsilon;
        _minPts = minPts;
        _fittedEpsilon = NumOps.Zero;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int minPts = _minPts ?? Math.Max(2, 2 * X.Columns);
        if (_epsilon is null && n <= minPts)
        {
            // No point has minPts other points, so there is no such distance to take a percentile of.
            throw new ArgumentOutOfRangeException(nameof(X),
                $"Estimating epsilon needs more than minPts ({minPts}) samples; got {n}.");
        }

        // The distances to the nearest other rows: the (minPts - 1)-th decides whether a row is a core row, because the
        // row itself counts, and the minPts-th is the k-distance of the paper
        var rows = RowDistances.Create(X);
        int k = Math.Min(minPts, n - 1);
        var nearest = k > 0 ? rows.Nearest(rows.Fitted, k, true, out _) : Array.Empty<double>();
        T epsilon = NumOps.FromDouble(_epsilon ?? NinetiethPercentile(nearest, k));
        double radius = NumOps.ToDouble(epsilon);
        var core = Enumerable.Range(0, n)
            .Where(i => minPts == 1 || (minPts <= n && nearest[i * k + minPts - 2] <= radius)).ToArray();

        _countsNeighbors = false;
        _fittedMinPts = minPts;
        _fittedEpsilon = epsilon;
        _trainingData = core.Length == 0 ? X : AnomalyTensorOps.SelectRows(AnomalyTensorOps.ToTensor(X), core).ToMatrix();
        _scoredNeighbor = core.Length == 0 ? Math.Min(minPts, n) : 1;
        _hasCoreRows = core.Length > 0;
        SetThresholdFromContamination(ScoreAnomaliesInternal(X));

        _isFitted = true;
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

        var trainingData = _trainingData ?? throw new InvalidOperationException("Model not properly fitted.");
        if (_countsNeighbors) return NeighborCountScores(X, trainingData);
        double epsilon = NumOps.ToDouble(_fittedEpsilon);
        bool noCore = !_hasCoreRows;
        var rows = RowDistances.Create(trainingData);
        int k = _scoredNeighbor;
        var nearest = rows.Nearest(rows.Prepare(X), k, false, out _);
        var scores = new double[X.Rows];
        for (int i = 0; i < scores.Length; i++)
        {
            double distance = nearest[i * k + k - 1];
            // Identical rows can give an estimated radius of zero. Only exact matches lie in that
            // neighbourhood. Every positive distance has an unbounded ratio, saturated by ToVector.
            if (epsilon == 0)
            {
                scores[i] = !noCore && distance == 0 ? 0.0 : double.PositiveInfinity;
                continue;
            }
            // Rounding must not turn a distance just above epsilon into a score of 1
            scores[i] = distance > epsilon || noCore ? Math.Max(distance / epsilon, JustAboveOne) : distance / epsilon;
        }

        return RowDistances.ToVector<T>(scores);
    }

    private static readonly double JustAboveOne = typeof(T) == typeof(Half) ? 1.0 + 1.0 / 1024.0
        : typeof(T) == typeof(float) ? 1.0000001192092896 : 1.0000000000000002;

    // The paper reads epsilon off the bend of the sorted k-distances; the 90th percentile stands in for that.
    private static double NinetiethPercentile(double[] nearest, int k)
    {
        var distances = Enumerable.Range(0, nearest.Length / k).Select(i => nearest[i * k + k - 1]).ToArray();
        Array.Sort(distances);
        return distances[Math.Min((int)(distances.Length * 0.9), distances.Length - 1)];
    }

    // The score of version 0: 1 / (neighbours + 1) with at least minPts neighbours within epsilon, and 1 - neighbours / minPts
    // with fewer.
    private Vector<T> NeighborCountScores(Matrix<T> X, Matrix<T> trainingData)
    {
        var engine = Engine;
        var training = AnomalyTensorOps.ToTensor(trainingData);
        T epsilon = _fittedEpsilon;
        var outside = AnomalyTensorOps.MapRowBlocks(AnomalyTensorOps.ToTensor(X), trainingData.Rows,
            block => engine.ReduceSum(engine.TensorGreaterThan(AnomalyTensorOps.PairwiseDistances(block, training), epsilon),
                new[] { 1 }, false));
        var neighborCount = engine.ScalarMinusTensor(NumOps.FromDouble(trainingData.Rows), outside);
        T minPts = NumOps.FromDouble(_fittedMinPts);
        var core = engine.TensorReciprocal(engine.TensorAddScalar(neighborCount, NumOps.One));
        var border = engine.ScalarMinusTensor(NumOps.One, engine.TensorDivideScalar(neighborCount, minPts));
        return engine.TensorWhere(engine.TensorLessThan(neighborCount, minPts), border, core).ToVector();
    }
}
