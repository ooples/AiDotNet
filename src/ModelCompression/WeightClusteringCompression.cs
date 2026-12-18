using System;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ModelCompression;

/// <summary>
/// Implements weight clustering compression using K-means clustering to group similar weights.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Weight clustering reduces model size by identifying groups of similar weight values and replacing
/// them with their cluster representatives. This technique can achieve significant compression ratios
/// (10-50x) while maintaining model accuracy.
/// </para>
/// <para><b>For Beginners:</b> Weight clustering is like organizing a messy toolbox.
///
/// Imagine you have thousands of screws that are almost the same size:
/// - Some are 2.01mm, some 2.02mm, some 2.03mm, etc.
/// - Instead of keeping track of each exact size, you group similar sizes together
/// - You replace all sizes in a group with one representative size (like 2.0mm)
///
/// For neural networks:
/// - Instead of storing millions of slightly different weight values
/// - We group similar weights into clusters (like 256 or 512 groups)
/// - Each weight is replaced with its cluster center
/// - Instead of storing millions of unique values, we store which cluster each weight belongs to
///
/// This dramatically reduces storage because:
/// - Cluster IDs are much smaller than full weight values (8 bits vs 32 bits)
/// - We only need to store the cluster centers once
///
/// The result is a much smaller model that performs almost the same as the original!
/// </para>
/// </remarks>
public class WeightClusteringCompression<T> : ModelCompressionBase<T>
{
    private readonly int _numClusters;
    private readonly int _maxIterations;
    private readonly double _tolerance;
    private readonly Random _random;

    /// <summary>
    /// Initializes a new instance of the WeightClusteringCompression class.
    /// </summary>
    /// <param name="numClusters">The number of clusters to use (default: 256 for 8-bit quantization).</param>
    /// <param name="maxIterations">The maximum number of K-means iterations (default: 100).</param>
    /// <param name="tolerance">The convergence tolerance for K-means (default: 1e-6).</param>
    /// <param name="randomSeed">Random seed for reproducibility (default: null for random).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> These parameters control the compression behavior:
    ///
    /// - numClusters: How many groups to create
    ///   * 256 clusters = 8-bit compression (very common, good balance)
    ///   * 128 clusters = 7-bit compression (more aggressive)
    ///   * 512 clusters = 9-bit compression (less aggressive, higher quality)
    ///
    /// - maxIterations: How hard to try finding the best clusters
    ///   * Higher = better clusters but slower compression
    ///   * 100 is usually plenty
    ///
    /// - tolerance: When to stop improving clusters
    ///   * Smaller = more precise but takes longer
    ///   * 1e-6 is a good default
    ///
    /// - randomSeed: For getting the same results each time (useful for testing)
    /// </para>
    /// </remarks>
    public WeightClusteringCompression(
        int numClusters = 256,
        int maxIterations = 100,
        double tolerance = 1e-6,
        int? randomSeed = null)
    {
        if (numClusters <= 0)
        {
            throw new ArgumentException("Number of clusters must be positive.", nameof(numClusters));
        }

        if (maxIterations <= 0)
        {
            throw new ArgumentException("Max iterations must be positive.", nameof(maxIterations));
        }

        if (tolerance <= 0)
        {
            throw new ArgumentException("Tolerance must be positive.", nameof(tolerance));
        }

        _numClusters = numClusters;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
        _random = randomSeed.HasValue
            ? RandomHelper.CreateSeededRandom(randomSeed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Compresses weights using K-means clustering.
    /// </summary>
    /// <param name="weights">The original model weights.</param>
    /// <returns>Compressed weights and metadata containing cluster centers and assignments.</returns>
    public override (Vector<T> compressedWeights, ICompressionMetadata<T> metadata) Compress(Vector<T> weights)
    {
        if (weights == null)
        {
            throw new ArgumentNullException(nameof(weights));
        }

        if (weights.Length == 0)
        {
            throw new ArgumentException("Weights cannot be empty.", nameof(weights));
        }

        // Adjust number of clusters if we have fewer weights
        int effectiveClusters = Math.Min(_numClusters, weights.Length);

        // Run K-means clustering
        var (clusterCenters, assignments) = PerformKMeansClustering(weights, effectiveClusters);

        // Create metadata
        var metadata = new WeightClusteringMetadata<T>(
            clusterCenters: clusterCenters,
            numClusters: effectiveClusters,
            originalLength: weights.Length);

        // Compressed weights are the cluster assignments (as indices)
        var assignmentValues = new double[assignments.Length];
        for (int i = 0; i < assignments.Length; i++)
        {
            assignmentValues[i] = assignments[i];
        }

        var compressedArray = ConversionsHelper.FromDoubles<T>(assignmentValues);

        return (new Vector<T>(compressedArray), metadata);
    }

    /// <summary>
    /// Decompresses weights by mapping cluster assignments back to cluster centers.
    /// </summary>
    /// <param name="compressedWeights">The compressed weights (cluster assignments).</param>
    /// <param name="metadata">The metadata containing cluster centers.</param>
    /// <returns>The decompressed weights.</returns>
    public override Vector<T> Decompress(Vector<T> compressedWeights, ICompressionMetadata<T> metadata)
    {
        if (compressedWeights == null) throw new ArgumentNullException(nameof(compressedWeights));
        if (metadata == null) throw new ArgumentNullException(nameof(metadata));

        if (metadata is not WeightClusteringMetadata<T> clusterMetadata)
        {
            throw new ArgumentException(
                $"Expected {nameof(WeightClusteringMetadata<T>)} but received {metadata.GetType().Name}.",
                nameof(metadata));
        }

        var decompressedArray = new T[compressedWeights.Length];
        var indices = ConversionsHelper.ToDoubles<T>(compressedWeights.AsSpan());
        for (int i = 0; i < indices.Length; i++)
        {
            int clusterIndex = (int)indices[i];
            if ((uint)clusterIndex >= (uint)clusterMetadata.ClusterCenters.Length)
            {
                throw new ArgumentOutOfRangeException(nameof(compressedWeights),
                    $"Invalid cluster index {clusterIndex} at position {i}. Valid range is 0-{clusterMetadata.ClusterCenters.Length - 1}.");
            }
            decompressedArray[i] = clusterMetadata.ClusterCenters[clusterIndex];
        }

        return new Vector<T>(decompressedArray);
    }

    /// <summary>
    /// Gets the compressed size including cluster centers and assignments.
    /// </summary>
    /// <param name="compressedWeights">The compressed weights.</param>
    /// <param name="metadata">The compression metadata.</param>
    /// <returns>The total size in bytes.</returns>
    public override long GetCompressedSize(Vector<T> compressedWeights, ICompressionMetadata<T> metadata)
    {
        if (compressedWeights == null) throw new ArgumentNullException(nameof(compressedWeights));
        if (metadata == null) throw new ArgumentNullException(nameof(metadata));

        if (metadata is not WeightClusteringMetadata<T> clusterMetadata)
        {
            throw new ArgumentException(
                $"Expected {nameof(WeightClusteringMetadata<T>)} but received {metadata.GetType().Name}.",
                nameof(metadata));
        }

        // Size of cluster assignments - semantically stored as indices (not full T values)
        // While compressedWeights is a Vector<T> for computation convenience, the semantic
        // representation stores cluster indices. With 256 clusters, each assignment needs
        // only 8 bits (1 byte), but we use sizeof(int) as a practical serialization format.
        // Note: Using GetElementSize() here would incorrectly report T-sized storage when
        // the actual compressed format stores integer indices, not full-precision values.
        // An optimized implementation could use ceil(log2(NumClusters)) bits per assignment.
        long assignmentsSize = compressedWeights.Length * sizeof(int);

        // Metadata size includes cluster centers + two int fields (numClusters, originalLength)
        long metadataSize = clusterMetadata.GetMetadataSize();

        return assignmentsSize + metadataSize;
    }

    /// <summary>
    /// Performs K-means clustering on the weights.
    /// </summary>
    /// <param name="weights">The weights to cluster.</param>
    /// <param name="k">The number of clusters.</param>
    /// <returns>Cluster centers and assignments for each weight.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> K-means clustering finds groups of similar values.
    ///
    /// The algorithm works like this:
    /// 1. Start with random cluster centers
    /// 2. Assign each weight to its nearest cluster center
    /// 3. Update cluster centers to be the average of their assigned weights
    /// 4. Repeat steps 2-3 until centers stop moving
    ///
    /// It's like organizing students into groups by height:
    /// - First, pick some random heights as group centers
    /// - Assign each student to the nearest height
    /// - Calculate the average height of each group (new centers)
    /// - Repeat until groups stabilize
    /// </para>
    /// </remarks>
    private (T[] clusterCenters, int[] assignments) PerformKMeansClustering(Vector<T> weights, int k)
    {
        // Lloyd iterations on one double image of the weights; the centres are kept in T between iterations.
        var weightValues = ConversionsHelper.ToDoubles<T>(weights.AsSpan());
        var clusterCenters = InitializeClusterCentersKMeansPlusPlus(weights, weightValues, k);
        var assignments = new int[weights.Length];
        var clusterSums = new double[k];
        var clusterCounts = new int[k];

        double previousInertia = double.MaxValue;

        for (int iteration = 0; iteration < _maxIterations; iteration++)
        {
            Array.Clear(clusterSums, 0, k);
            Array.Clear(clusterCounts, 0, k);

            // Assign each weight to its nearest centre
            var centerValues = ConversionsHelper.ToDoubles<T>(clusterCenters);
            for (int i = 0; i < weightValues.Length; i++)
            {
                double weightValue = weightValues[i];
                int nearestCluster = FindNearestCluster(weightValue, centerValues);
                assignments[i] = nearestCluster;
                clusterSums[nearestCluster] += weightValue;
                clusterCounts[nearestCluster]++;
            }

            // Move each non-empty centre to its cluster mean
            var means = ConversionsHelper.ToDoubles<T>(clusterCenters);
            for (int j = 0; j < k; j++)
            {
                if (clusterCounts[j] > 0)
                {
                    means[j] = clusterSums[j] / clusterCounts[j];
                }
            }

            var updated = ConversionsHelper.FromDoubles<T>(means);
            for (int j = 0; j < k; j++)
            {
                if (clusterCounts[j] > 0)
                {
                    clusterCenters[j] = updated[j];
                }
            }

            double inertia = CalculateInertia(weightValues, ConversionsHelper.ToDoubles<T>(clusterCenters), assignments);
            if (Math.Abs(previousInertia - inertia) < _tolerance)
            {
                break;
            }

            previousInertia = inertia;
        }

        return (clusterCenters, assignments);
    }

    /// <summary>
    /// Initializes cluster centers using the K-means++ algorithm for better initial placement.
    /// </summary>
    private T[] InitializeClusterCentersKMeansPlusPlus(Vector<T> weights, double[] weightValues, int k)
    {
        var centers = new T[k];
        var centerValues = new double[k];
        var distances = new double[weightValues.Length];
        var source = weights.AsSpan();

        // First center: random
        int first = _random.Next(weightValues.Length);
        centers[0] = source[first];
        centerValues[0] = weightValues[first];

        for (int i = 1; i < k; i++)
        {
            // Squared distance from each weight to its nearest chosen center
            double totalDistance = 0;
            for (int j = 0; j < weightValues.Length; j++)
            {
                double minDist = double.MaxValue;
                for (int c = 0; c < i; c++)
                {
                    double dist = Math.Abs(weightValues[j] - centerValues[c]);
                    minDist = Math.Min(minDist, dist);
                }

                distances[j] = minDist * minDist;
                totalDistance += distances[j];
            }

            // Next center with probability proportional to that distance
            double randomValue = _random.NextDouble() * totalDistance;
            double cumulative = 0;
            for (int j = 0; j < weightValues.Length; j++)
            {
                cumulative += distances[j];
                if (cumulative >= randomValue)
                {
                    centers[i] = source[j];
                    centerValues[i] = weightValues[j];
                    break;
                }
            }
        }

        return centers;
    }

    /// <summary>
    /// Finds the nearest cluster center for a given weight value.
    /// </summary>
    private static int FindNearestCluster(double weight, double[] clusterCenters)
    {
        int nearestCluster = 0;
        double minDistance = double.MaxValue;

        for (int i = 0; i < clusterCenters.Length; i++)
        {
            double distance = Math.Abs(weight - clusterCenters[i]);
            if (distance < minDistance)
            {
                minDistance = distance;
                nearestCluster = i;
            }
        }

        return nearestCluster;
    }

    /// <summary>
    /// Calculates the total inertia (sum of squared distances to cluster centers).
    /// </summary>
    private static double CalculateInertia(double[] weights, double[] clusterCenters, int[] assignments)
    {
        double inertia = 0;
        for (int i = 0; i < weights.Length; i++)
        {
            double diff = weights[i] - clusterCenters[assignments[i]];
            inertia += diff * diff;
        }

        return inertia;
    }
}

/// <summary>
/// Metadata for weight clustering compression.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This metadata stores the information needed to decompress clustered weights:
/// - The cluster centers (the actual weight values each cluster represents)
/// - The number of clusters used
/// - The original number of weights
///
/// When decompressing, each cluster index is replaced with its corresponding cluster center value.
/// </para>
/// </remarks>
public class WeightClusteringMetadata<T> : ICompressionMetadata<T>
{
    /// <summary>
    /// Initializes a new instance of the WeightClusteringMetadata class.
    /// </summary>
    /// <param name="clusterCenters">The cluster centers.</param>
    /// <param name="numClusters">The number of clusters.</param>
    /// <param name="originalLength">The original length of the weights array.</param>
    public WeightClusteringMetadata(T[] clusterCenters, int numClusters, int originalLength)
    {
        if (clusterCenters == null)
        {
            throw new ArgumentNullException(nameof(clusterCenters));
        }

        if (numClusters <= 0)
        {
            throw new ArgumentException("Number of clusters must be positive.", nameof(numClusters));
        }

        if (originalLength < 0)
        {
            throw new ArgumentException("Original length cannot be negative.", nameof(originalLength));
        }

        ClusterCenters = clusterCenters;
        NumClusters = numClusters;
        OriginalLength = originalLength;
    }

    /// <summary>
    /// Gets the compression type.
    /// </summary>
    public CompressionType Type => CompressionType.WeightClustering;

    /// <summary>
    /// Gets the cluster centers.
    /// </summary>
    public T[] ClusterCenters { get; private set; }

    /// <summary>
    /// Gets the number of clusters.
    /// </summary>
    public int NumClusters { get; private set; }

    /// <summary>
    /// Gets the original length of the weights array.
    /// </summary>
    public int OriginalLength { get; private set; }

    /// <summary>
    /// Gets the size in bytes of this metadata structure.
    /// </summary>
    public long GetMetadataSize()
    {
        // Size = cluster centers + numClusters (int) + originalLength (int)
        int elementSize = typeof(T) == typeof(float) ? 4 :
                          typeof(T) == typeof(double) ? 8 :
                          System.Runtime.InteropServices.Marshal.SizeOf(typeof(T));
        return (ClusterCenters.Length * elementSize) + sizeof(int) + sizeof(int);
    }
}
