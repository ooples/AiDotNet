using AiDotNet.Clustering.SpatialIndex;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.DistanceMetrics;

/// <summary>
/// The distances from one row to all rows in double precision, so that an algorithm that visits row after row needs no
/// matrix with every pair. The Euclidean, Manhattan and Chebyshev distances are computed here; others by the metric.
/// </summary>
internal static class ClusterRowDistances
{
    /// <summary>
    /// Whether scikit-learn's search trees support the metric. It takes a different path for the others, with other
    /// conventions for equal distances and scaling.
    /// </summary>
    public static bool IsTreeMetric<T>(IDistanceMetric<T>? metric)
        => metric is null or EuclideanDistance<T> or ManhattanDistance<T> or ChebyshevDistance<T> or MinkowskiDistance<T>
            or MahalanobisDistance<T>;

    /// <summary>Fills its second argument with the distances from the row in its first argument.</summary>
    public static Action<int, double[]> Of<T>(Matrix<T> x, double[] rows, IDistanceMetric<T>? metric)
    {
        int n = x.Rows, columns = x.Columns;
        switch (metric)
        {
            case null:
            case EuclideanDistance<T> when metric.GetType() == typeof(EuclideanDistance<T>):
                return (row, target) =>
                {
                    int origin = row * columns;
                    for (int i = 0, at = 0; i < n; i++)
                    {
                        double distance = 0;
                        for (int c = 0; c < columns; c++, at++)
                        {
                            double difference = rows[at] - rows[origin + c];
                            distance += difference * difference;
                        }

                        target[i] = Math.Sqrt(distance);
                    }
                };
            case ManhattanDistance<T> when metric.GetType() == typeof(ManhattanDistance<T>):
                return (row, target) =>
                {
                    int origin = row * columns;
                    for (int i = 0, at = 0; i < n; i++)
                    {
                        double distance = 0;
                        for (int c = 0; c < columns; c++, at++) distance += Math.Abs(rows[at] - rows[origin + c]);
                        target[i] = distance;
                    }
                };
            case ChebyshevDistance<T> when metric.GetType() == typeof(ChebyshevDistance<T>):
                return (row, target) =>
                {
                    int origin = row * columns;
                    for (int i = 0, at = 0; i < n; i++)
                    {
                        double distance = 0;
                        for (int c = 0; c < columns; c++, at++) distance = Math.Max(distance, Math.Abs(rows[at] - rows[origin + c]));
                        target[i] = distance;
                    }
                };
            // In double also for float rows: one minus a similarity close to one has few correct digits otherwise.
            case CosineDistance<T> when metric.GetType() == typeof(CosineDistance<T>):
                var norms = new double[n];
                for (int i = 0, at = 0; i < n; i++)
                {
                    double square = 0;
                    for (int c = 0; c < columns; c++, at++) square += rows[at] * rows[at];
                    norms[i] = Math.Sqrt(square);
                }

                return (row, target) =>
                {
                    int origin = row * columns;
                    for (int i = 0, at = 0; i < n; i++)
                    {
                        double product = 0;
                        for (int c = 0; c < columns; c++, at++) product += rows[at] * rows[origin + c];
                        double scale = norms[i] * norms[row];
                        target[i] = i == row ? 0 : scale == 0 ? 1 : Math.Min(2, Math.Max(0, 1 - product / scale));
                    }
                };
            // A subclass may override Compute alone, which the whole-matrix operations of these metrics do not call.
            case EuclideanDistance<T> or ManhattanDistance<T> or ChebyshevDistance<T> or CosineDistance<T>:
                return (row, target) =>
                {
                    var from = x.GetRow(row);
                    var single = new T[1];
                    for (int i = 0; i < n; i++)
                    {
                        single[0] = metric.Compute(from, x.GetRow(i));
                        target[i] = HostDoubles.Of(new Vector<T>(single))[0];
                    }
                };
            default:
                return (row, target) => HostDoubles.Of(metric.ComputeToAll(x.GetRow(row), x)).CopyTo(target, 0);
        }
    }

    /// <summary>The distances between all rows, one row after the other.</summary>
    public static double[] AllPairs<T>(Matrix<T> x, double[] rows, IDistanceMetric<T>? metric)
    {
        int n = x.Rows;
        double[] all;
        try
        {
            all = new double[(long)n * n];
        }
        catch (Exception exception) when (exception is OutOfMemoryException or OverflowException)
        {
            throw new InvalidOperationException(
                $"The distances between {n} rows need {8.0 * n * n / (1 << 30):F1} GB of memory. Use fewer rows, or a model that " +
                "does not store them, such as CLARANS or KMeans.", exception);
        }

        var fill = Of(x, rows, metric);
        Parallel.For(0, n, () => new double[n], (row, _, distances) =>
        {
            fill(row, distances);
            Array.Copy(distances, 0, all, (long)row * n, n);
            return distances;
        }, _ => { });
        return all;
    }

    /// <summary>
    /// The distance between two points of <paramref name="columns"/> values, each given by an array and its start there.
    /// </summary>
    public static Func<double[], int, double[], int, double> Between<T>(IDistanceMetric<T>? metric, int columns)
    {
        if (metric is null || metric.GetType() == typeof(EuclideanDistance<T>))
        {
            return (a, i, b, j) =>
            {
                double sum = 0;
                for (int c = 0; c < columns; c++)
                {
                    double difference = a[i + c] - b[j + c];
                    sum += difference * difference;
                }

                return Math.Sqrt(sum);
            };
        }

        // In double also for float rows
        var measure = RowMetric.Of(metric);
        measure.ValidateColumns(columns);
        return (a, i, b, j) => measure.FromReduced(measure.Reduced(a, i, b, j, columns));
    }

    /// <summary>
    /// Finds the nearest other rows of each row, nearest first. Of equal distances, the first row counts as nearer.
    /// </summary>
    /// <param name="distances">Fills its second argument with the distances from the row in its first argument.</param>
    /// <param name="n">The number of rows.</param>
    /// <param name="count">How many rows to find.</param>
    public static int[][] Nearest(Action<int, double[]> distances, int n, int count)
    {
        var nearest = new int[n][];
        Parallel.For(0, n, () => (Row: new double[n], Order: new int[n]), (row, _, buffers) =>
        {
            var (values, order) = buffers;
            distances(row, values);
            for (int i = 0; i < n; i++) order[i] = i;
            Array.Sort(order, (a, b) => a == b ? 0 : a == row ? 1 : b == row ? -1
                : values[a] != values[b] ? values[a].CompareTo(values[b]) : a.CompareTo(b));
            nearest[row] = order.Take(count).ToArray();
            return buffers;
        }, _ => { });
        return nearest;
    }
}
