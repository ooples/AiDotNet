using AiDotNet.Attributes;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;

namespace AiDotNet.Clustering.SpatialIndex;

/// <summary>
/// K-dimensional tree for efficient nearest neighbor queries.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// KD-Tree is a space-partitioning data structure for organizing points in k-dimensional
/// space. It enables efficient nearest neighbor searches in O(log n) average case,
/// compared to O(n) for brute-force search.
/// </para>
/// <para><b>For Beginners:</b> A KD-Tree is like a special way of organizing data points
/// so you can quickly find nearby points.
///
/// Imagine organizing a phone book not just by last name, but alternating between
/// first name and last name at each level. This lets you narrow down your search
/// very quickly.
///
/// KD-Trees are used in:
/// - DBSCAN clustering (to find points within epsilon radius)
/// - K-Nearest Neighbors (KNN) classification
/// - Range searches (find all points in a region)
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class KDTree<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly IDistanceMetric<T> _distanceMetric;
    private readonly int _leafSize;
    private RowIndex? _index;
    private int _dimensions;

    /// <summary>
    /// Initializes a new KD-Tree instance.
    /// </summary>
    /// <param name="distanceMetric">The distance metric (defaults to Euclidean): Euclidean, Manhattan, Chebyshev or Minkowski. Any other metric makes
    /// <see cref="Build"/> throw, because a k-d tree would miss neighbors with it.</param>
    /// <param name="leafSize">Maximum points in a leaf node before splitting. At least 1.</param>
    public KDTree(IDistanceMetric<T>? distanceMetric = null, int leafSize = 10)
    {
        if (leafSize < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(leafSize), leafSize, "The leaf size must be at least 1.");
        }

        _numOps = MathHelper.GetNumericOperations<T>();
        _distanceMetric = distanceMetric ?? new EuclideanDistance<T>();
        _leafSize = leafSize;
    }

    /// <summary>
    /// Gets the number of points in the tree.
    /// </summary>
    public int Count => _index?.Count ?? 0;

    /// <summary>
    /// Gets the number of dimensions.
    /// </summary>
    public int Dimensions => _dimensions;

    /// <summary>
    /// Builds the tree from the given data.
    /// </summary>
    /// <param name="data">Matrix where each row is a point. NaN and infinity are rejected.</param>
    /// <exception cref="ArgumentException">
    /// The data is empty or not finite, or this kind of tree cannot search by the configured distance metric.
    /// </exception>
    public void Build(Matrix<T> data)
    {
        if (data.Rows == 0)
        {
            throw new ArgumentException("Data cannot be empty.", nameof(data));
        }

        _index = RowIndex.Create(data, _distanceMetric, NeighborAlgorithm.KDTree, _leafSize);
        _dimensions = data.Columns;
    }

    /// <summary>
    /// Finds the k nearest neighbors to the query point.
    /// </summary>
    /// <param name="query">The query point.</param>
    /// <param name="k">Number of neighbors to find.</param>
    /// <returns>Array of (index, distance) pairs sorted by distance, then by index.</returns>
    public (int Index, T Distance)[] QueryKNearest(Vector<T> query, int k)
        => ToPairs(Index(query, out var point).NearestSorted(point, k));

    /// <summary>
    /// Finds all points within the given radius of the query point.
    /// </summary>
    /// <param name="query">The query point.</param>
    /// <param name="radius">The search radius (inclusive).</param>
    /// <returns>Array of (index, distance) pairs for points within radius, sorted by distance, then by index.</returns>
    public (int Index, T Distance)[] QueryRadius(Vector<T> query, T radius)
        => ToPairs(Index(query, out var point).WithinRadiusSorted(point, _numOps.ToDouble(radius)));

    /// <summary>
    /// Finds all points whose squared distance to the query point is at most the given value.
    /// </summary>
    /// <param name="query">The query point.</param>
    /// <param name="squaredRadius">The squared search radius (inclusive), in the tree's distance metric.</param>
    /// <returns>Array of point indices within the squared radius, nearest first.</returns>
    public int[] QueryRadiusIndices(Vector<T> query, T squaredRadius)
        => Array.ConvertAll(
            Index(query, out var point).WithinSquaredRadiusSorted(point, _numOps.ToDouble(squaredRadius)),
            pair => pair.Index);

    private RowIndex Index(Vector<T> query, out double[] point)
    {
        var index = _index ?? throw new InvalidOperationException("Tree must be built before querying.");
        if (query.Length != _dimensions)
        {
            throw new ArgumentException(
                $"Query dimension ({query.Length}) must match tree dimension ({_dimensions}).");
        }

        point = new double[query.Length];
        for (int i = 0; i < point.Length; i++)
        {
            point[i] = _numOps.ToDouble(query[i]);
            if (double.IsNaN(point[i]) || double.IsInfinity(point[i]))
            {
                throw new ArgumentException("The query contains NaN or Infinity values.", nameof(query));
            }
        }

        return index;
    }

    private (int Index, T Distance)[] ToPairs((int Index, double Distance)[] found)
        => Array.ConvertAll(found, pair => (pair.Index, _numOps.FromDouble(pair.Distance)));
}
