using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.ClusterBased;

/// <summary>
/// Detects anomalies using K-Means clustering distance.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> K-Means clustering groups data into k clusters based on distance
/// to cluster centers (centroids). Points far from their nearest centroid are considered
/// anomalies because they don't fit well into any cluster.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Partition data into k clusters using K-Means, keeping the best of several k-means++ starts
/// 2. For each point, find distance to nearest centroid. A cluster of one training row does not count: that row would
///    score 0 however far away it is
/// 3. Points with large distances are anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When data naturally forms spherical clusters
/// - When you have a rough idea of the number of clusters
/// - Fast and scalable to large datasets
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - K (clusters): 8 (or estimated from data)
/// - Max iterations: 100 per start, 10 starts
/// - Contamination: 0.1 (10%)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Clustering)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Some Methods for Classification and Analysis of Multivariate Observations", "https://doi.org/10.1007/978-3-540-74958-5_28")]
public partial class KMeansDetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _k;
    private readonly int _maxIterations;
    private readonly int _nInit;
    // Centroids of the clusters that score points: every k-means cluster with at least two members.
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _centroids;

    /// <inheritdoc/>
    /// <remarks>Version 1: the score is the distance to the nearest centroid (no unitless size penalty).</remarks>
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "The distance to the nearest centre was multiplied by a made-up penalty for small clusters.";

    /// <summary>
    /// Gets the number of clusters.
    /// </summary>
    public int K => _k;

    /// <summary>
    /// Gets the maximum number of iterations.
    /// </summary>
    public int MaxIterations => _maxIterations;

    /// <summary>
    /// Gets the number of k-means++ starts, of which the one with the smallest sum of squared distances is kept.
    /// </summary>
    public int NInit => _nInit;

    /// <summary>
    /// Creates a new K-Means anomaly detector.
    /// </summary>
    /// <param name="k">Number of clusters. Default is 8.</param>
    /// <param name="maxIterations">Maximum iterations for K-Means. Default is 100.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="nInit">Number of starts, of which the best is kept. Default is 10.</param>
    public KMeansDetector(int k = 8, int maxIterations = 100, double contamination = 0.1, int randomSeed = 42,
        int nInit = 10)
        : base(contamination, randomSeed)
    {
        if (k < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                "K must be at least 1. Recommended value is 8 or use the elbow method.");
        }

        if (maxIterations < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxIterations),
                "MaxIterations must be at least 1.");
        }

        if (nInit < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nInit), "NInit must be at least 1.");
        }

        _k = k;
        _maxIterations = maxIterations;
        _nInit = nInit;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Rows < _k)
        {
            throw new ArgumentException(
                $"Number of samples ({X.Rows}) must be at least k ({_k}).",
                nameof(X));
        }

        // A cluster with a single member is that training row itself, so it would score the row 0 however isolated it is.
        // Only clusters with two or more members score rows (all of them when every cluster has one).
        var rows = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));
        var (centers, _, sizes) = ClusterCenters.Fit(rows, X.Rows, X.Columns, _k, _nInit, _maxIterations,
            RandomHelper.CreateSeededRandom(_randomSeed));
        var patterns = Enumerable.Range(0, _k).Where(c => sizes[c] >= 2).ToArray();
        if (patterns.Length == 0) patterns = Enumerable.Range(0, _k).ToArray();
        _centroids = ClusterCenters.ToMatrix<T>(centers, patterns, X.Columns);

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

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

        var centroids = _centroids;
        if (centroids == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        // The distance is in the units of the data, so rescaling every feature by c rescales every score by c and leaves
        // the ranking and the labels unchanged.
        return ClusterCenters.Score(X, centroids, null, (_, distance) => distance);
    }
}
