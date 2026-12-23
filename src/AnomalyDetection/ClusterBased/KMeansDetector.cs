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
/// 1. Partition data into k clusters using K-Means
/// 2. For each point, find distance to nearest centroid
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
/// - Max iterations: 100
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
    /// Creates a new K-Means anomaly detector.
    /// </summary>
    /// <param name="k">Number of clusters. Default is 8.</param>
    /// <param name="maxIterations">Maximum iterations for K-Means. Default is 100.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public KMeansDetector(int k = 8, int maxIterations = 100, double contamination = 0.1, int randomSeed = 42)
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

        _k = k;
        _maxIterations = maxIterations;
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

        // Run K-Means clustering. A cluster with a single member is that training point itself, so it
        // would score the point 0 however isolated it is; a normal pattern needs at least two members.
        // Only those clusters score points (all of them when every cluster is a singleton).
        var centroids = AnomalyTensorOps.ToTensor(RunKMeans(X));

        // Count members against the centroids actually returned: when maxIterations ends right after an update the
        // last assignment step describes the previous centroids.
        var nearest = AnomalyTensorOps.FirstArgMinRows(
            AnomalyTensorOps.PairwiseDistances(AnomalyTensorOps.ToTensor(X), centroids)).ToArray();
        var clusterSizes = new int[centroids.Shape[0]];
        foreach (int c in nearest)
        {
            clusterSizes[c]++;
        }

        var patterns = new List<int>(clusterSizes.Length);
        for (int c = 0; c < clusterSizes.Length; c++)
        {
            if (clusterSizes[c] >= 2)
            {
                patterns.Add(c);
            }
        }

        _centroids = patterns.Count > 0 && patterns.Count < clusterSizes.Length
            ? AnomalyTensorOps.SelectRows(centroids, patterns.ToArray()).ToMatrix()
            : centroids.ToMatrix();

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

        // Distance to the nearest centroid. It is in the units of the data, so rescaling every feature
        // by c rescales every score by c and leaves the ranking and the labels unchanged.
        var distances = AnomalyTensorOps.PairwiseDistances(AnomalyTensorOps.ToTensor(X), AnomalyTensorOps.ToTensor(centroids));
        return Engine.TensorAmin(distances, new[] { 1 }, false).ToVector();
    }

    private Matrix<T> RunKMeans(Matrix<T> X)
    {
        var random = RandomHelper.CreateSeededRandom(_randomSeed);
        int n = X.Rows;
        int k = _k;
        var engine = Engine;
        var points = AnomalyTensorOps.ToTensor(X);

        // Initialize centroids using K-Means++
        var centroids = AnomalyTensorOps.ToTensor(InitializeCentroids(X, random));

        // Assignment array
        var assignments = new int[n];

        for (int iter = 0; iter < _maxIterations; iter++)
        {
            // Assignment step: assign each point to nearest centroid (first on ties)
            var nearest = AnomalyTensorOps.FirstArgMinRows(AnomalyTensorOps.PairwiseDistances(points, centroids)).ToArray();
            bool changed = false;
            for (int i = 0; i < n; i++)
            {
                if (assignments[i] != nearest[i])
                {
                    assignments[i] = nearest[i];
                    changed = true;
                }
            }

            if (!changed) break;

            // Update step: recalculate centroids, re-initializing empty clusters from a random point
            centroids = AnomalyTensorOps.KMeansUpdate(points, assignments, k, random);
        }

        return centroids.ToMatrix();
    }

    private Matrix<T> InitializeCentroids(Matrix<T> X, Random random)
    {
        // K-Means++ initialization
        int n = X.Rows;
        int d = X.Columns;
        var centroids = new Matrix<T>(_k, d);

        // Choose first centroid randomly
        int firstIdx = random.Next(n);
        for (int j = 0; j < d; j++)
        {
            centroids[0, j] = X[firstIdx, j];
        }

        // Choose remaining centroids
        for (int c = 1; c < _k; c++)
        {
            // Calculate distance to nearest centroid for each point
            // K-Means++ distance calculation — compute in T, convert to double only for sampling
            var distances = new double[n];
            double totalDist = 0;

            for (int i = 0; i < n; i++)
            {
                T minDist = NumOps.MaxValue;
                var point = new Vector<T>(X.GetRowReadOnlySpan(i).ToArray());

                for (int prevC = 0; prevC < c; prevC++)
                {
                    var centroid = new Vector<T>(centroids.GetRowReadOnlySpan(prevC).ToArray());
                    // Vectorized distance via Engine
                    var diff = Engine.Subtract(point, centroid);
                    T dist = NumOps.Sqrt(Engine.DotProduct(diff, diff));
                    if (NumOps.LessThan(dist, minDist))
                    {
                        minDist = dist;
                    }
                }

                // Convert to double only at sampling boundary (random.NextDouble is double)
                double minDistDouble = NumOps.ToDouble(minDist);
                distances[i] = minDistDouble * minDistDouble;
                totalDist += distances[i];
            }

            // Choose next centroid with probability proportional to distance squared
            double threshold = random.NextDouble() * totalDist;
            double cumulative = 0;
            int selectedIdx = 0;

            for (int i = 0; i < n; i++)
            {
                cumulative += distances[i];
                if (cumulative >= threshold)
                {
                    selectedIdx = i;
                    break;
                }
            }

            for (int j = 0; j < d; j++)
            {
                centroids[c, j] = X[selectedIdx, j];
            }
        }

        return centroids;
    }
}
