using AiDotNet.Attributes;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;

namespace AiDotNet.Clustering.SpatialIndex;

/// <summary>
/// Ball Tree for efficient nearest neighbor queries with any metric that obeys the triangle inequality.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A Ball Tree partitions space using hyperspheres (balls) rather than hyperplanes.
/// This makes it more effective than KD-Trees for high-dimensional data and
/// for distance metrics that are not measured feature by feature, such as Mahalanobis.
/// </para>
/// <para><b>For Beginners:</b> A Ball Tree groups nearby points into "balls" (spheres).
/// Each ball contains a center point and a radius that encloses all points in that ball.
///
/// When searching for neighbors:
/// - If the query point is far from a ball's center (farther than the ball's radius
///   plus your search radius), you can skip the entire ball.
/// - This saves a lot of computation for large datasets.
///
/// Ball Trees work better than KD-Trees when:
/// - Your data has many dimensions (>20)
/// - You're using a metric a KD-Tree cannot search by (like Mahalanobis)
///
/// Cosine distance is not a true metric (it violates the triangle inequality), so no tree can search by it.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class BallTree<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly IDistanceMetric<T> _distanceMetric;
    private readonly int _leafSize;
    private RowIndex? _index;
    private int _dimensions;

    /// <summary>
    /// Initializes a new Ball Tree instance.
    /// </summary>
    /// <param name="distanceMetric">The distance metric (defaults to Euclidean). It must obey the triangle inequality: cosine distance does not,
    /// and makes <see cref="Build"/> throw.</param>
    /// <param name="leafSize">Maximum points in a leaf node before splitting. At least 1.</param>
    public BallTree(IDistanceMetric<T>? distanceMetric = null, int leafSize = 40)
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

        _index = RowIndex.Create(data, _distanceMetric, NeighborAlgorithm.BallTree, _leafSize);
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
