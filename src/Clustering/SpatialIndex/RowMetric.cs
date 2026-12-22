using AiDotNet.Helpers;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;

namespace AiDotNet.Clustering.SpatialIndex;

/// <summary>
/// A clustering distance evaluated on row-major <c>double</c> rows, together with the facts a spatial index needs about
/// it: whether a difference along one axis bounds it (k-d tree) and whether the triangle inequality holds (ball tree).
/// </summary>
/// <remarks>
/// Distances are compared in the reduced form scikit-learn compares them in: the square for Euclidean and Mahalanobis,
/// the p-th power for Minkowski, the distance itself otherwise. A point exactly on a radius is therefore decided as
/// scikit-learn decides it, and no root is taken for the points that are not returned.
/// </remarks>
internal sealed class RowMetric
{
    private enum Form
    {
        Euclidean,
        Manhattan,
        Chebyshev,
        Minkowski,
        Mahalanobis,
        Cosine,
        Custom
    }

    private readonly Form _form;
    private readonly double _power;
    private readonly double[] _inverseCovariance;
    private readonly int _inverseSize;
    private readonly Func<double[], int, double[], int, int, double>? _custom;

    private RowMetric(
        Form form, string name, double slack, double power = 2.0, double[]? inverseCovariance = null, int inverseSize = 0,
        Func<double[], int, double[], int, int, double>? custom = null)
    {
        _form = form;
        Name = name;
        Slack = slack;
        _power = power;
        _inverseCovariance = inverseCovariance ?? Array.Empty<double>();
        _inverseSize = inverseSize;
        _custom = custom;
    }

    /// <summary>The metric's name, for error messages.</summary>
    public string Name { get; }

    /// <summary>Relative margin added to every pruning bound, so rounding can never prune a point that belongs.</summary>
    public double Slack { get; }

    /// <summary>Whether |a_j - b_j| is at most the distance for every feature j, which a k-d tree relies on.</summary>
    public bool BoundsAxes => _form is Form.Euclidean or Form.Manhattan or Form.Chebyshev or Form.Minkowski;

    /// <summary>
    /// Whether a ball tree may be used: always but for the cosine distance, which violates the triangle inequality. A
    /// caller's own metric is trusted to satisfy it, as scikit-learn trusts a callable metric.
    /// </summary>
    public bool ObeysTriangleInequality => _form != Form.Cosine;

    /// <summary>Whether this is a caller's own metric, which may not be safe to call from several threads.</summary>
    public bool IsCustom => _form == Form.Custom;

    /// <summary>The row form of <paramref name="metric"/> (Euclidean when null).</summary>
    [AiDotNet.Attributes.ScalarKernel("A caller's own metric takes one pair of short rows at a time, too few values for a bulk cast.")]
    public static RowMetric Of<T>(IDistanceMetric<T>? metric)
    {
        const double exact = 1e-9;
        // Exact types only: a subclass may override Compute.
        var type = metric?.GetType();
        if (metric is null || type == typeof(EuclideanDistance<T>)) return new RowMetric(Form.Euclidean, "Euclidean", exact);
        if (type == typeof(ManhattanDistance<T>)) return new RowMetric(Form.Manhattan, metric.Name, exact);
        if (type == typeof(ChebyshevDistance<T>)) return new RowMetric(Form.Chebyshev, metric.Name, exact);
        if (type == typeof(CosineDistance<T>)) return new RowMetric(Form.Cosine, metric.Name, exact);
        if (type == typeof(MinkowskiDistance<T>) && metric is MinkowskiDistance<T> minkowski)
        {
            if (Math.Abs(minkowski.P - 1.0) < 1e-10) return new RowMetric(Form.Manhattan, metric.Name, exact);
            if (Math.Abs(minkowski.P - 2.0) < 1e-10) return new RowMetric(Form.Euclidean, metric.Name, exact);
            return double.IsPositiveInfinity(minkowski.P)
                ? new RowMetric(Form.Chebyshev, metric.Name, exact)
                : new RowMetric(Form.Minkowski, metric.Name, exact, minkowski.P);
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        if (type == typeof(MahalanobisDistance<T>) && metric is MahalanobisDistance<T> mahalanobis)
        {
            if (mahalanobis.InverseCovarianceMatrix is not { } inverse) return new RowMetric(Form.Euclidean, metric.Name, exact);
            if (inverse.Rows != inverse.Columns)
            {
                throw new ArgumentException(
                    $"The inverse covariance matrix must be square, got {inverse.Rows}x{inverse.Columns}.", nameof(metric));
            }

            return new RowMetric(Form.Mahalanobis, metric.Name, exact, inverseCovariance: ToRowMajor(inverse), inverseSize: inverse.Rows);
        }

        // The metric computes in T, so its bounds carry T's rounding error.
        double slack = typeof(T) == typeof(double) || typeof(T) == typeof(decimal) ? exact : typeof(T) == typeof(float) ? 1e-4 : 1e-2;
        return new RowMetric(Form.Custom, metric.Name, slack, custom: (a, i, b, j, d) =>
            numOps.ToDouble(metric.Compute(ToVector(a, i, d), ToVector(b, j, d))));

        Vector<T> ToVector(double[] values, int offset, int length)
        {
            var row = new T[length];
            for (int c = 0; c < length; c++) row[c] = numOps.FromDouble(values[offset + c]);
            return new Vector<T>(row);
        }
    }

    /// <summary>The matrix as row-major doubles.</summary>
    public static double[] ToRowMajor<T>(Matrix<T> matrix) => HostDoubles.Of(matrix);

    /// <summary>Throws when the metric cannot measure rows of <paramref name="columns"/> features.</summary>
    public void ValidateColumns(int columns)
    {
        if (_form == Form.Mahalanobis && _inverseSize != columns)
        {
            throw new ArgumentException(
                $"The inverse covariance matrix is {_inverseSize}x{_inverseSize} but the data has {columns} features.");
        }
    }

    /// <summary>The reduced form of a distance: monotonic in it, and what <see cref="Reduced"/> returns.</summary>
    public double ToReduced(double distance) => _form switch
    {
        Form.Euclidean or Form.Mahalanobis => distance * distance,
        Form.Minkowski => Math.Pow(distance, _power),
        _ => distance
    };

    /// <summary>The reduced form of the distance whose square is <paramref name="squared"/>.</summary>
    public double SquaredToReduced(double squared)
        => _form is Form.Euclidean or Form.Mahalanobis ? squared : ToReduced(Math.Sqrt(squared));

    /// <summary>Whether <see cref="Reduced"/> is the squared distance.</summary>
    public bool ReducedIsSquared => _form is Form.Euclidean or Form.Mahalanobis;

    /// <summary>The distance whose reduced form is <paramref name="reduced"/>.</summary>
    public double FromReduced(double reduced) => _form switch
    {
        Form.Euclidean or Form.Mahalanobis => Math.Sqrt(reduced),
        Form.Minkowski => Math.Pow(reduced, 1.0 / _power),
        _ => reduced
    };

    /// <summary>The reduced distance between two rows of <paramref name="d"/> values at the given offsets.</summary>
    public double Reduced(double[] a, int i, double[] b, int j, int d)
    {
        switch (_form)
        {
            case Form.Euclidean:
                return SquaredEuclidean(a, i, b, j, d);

            case Form.Manhattan:
            {
                double sum = 0.0;
                for (int c = 0; c < d; c++) sum += Math.Abs(a[i + c] - b[j + c]);
                return sum;
            }

            case Form.Chebyshev:
            {
                double max = 0.0;
                for (int c = 0; c < d; c++) max = Math.Max(max, Math.Abs(a[i + c] - b[j + c]));
                return max;
            }

            case Form.Minkowski:
            {
                double sum = 0.0;
                for (int c = 0; c < d; c++) sum += Math.Pow(Math.Abs(a[i + c] - b[j + c]), _power);
                return sum;
            }

            case Form.Mahalanobis:
            {
                double sum = 0.0;
                for (int r = 0; r < d; r++)
                {
                    double projected = 0.0;
                    int row = r * d;
                    for (int c = 0; c < d; c++) projected += _inverseCovariance[row + c] * (a[i + c] - b[j + c]);
                    sum += projected * (a[i + r] - b[j + r]);
                }

                // Non-negative in exact arithmetic (the inverse covariance is positive semi-definite).
                return Math.Max(sum, 0.0);
            }

            case Form.Cosine:
            {
                double dot = 0.0, squaresA = 0.0, squaresB = 0.0;
                for (int c = 0; c < d; c++)
                {
                    double x = a[i + c], y = b[j + c];
                    dot += x * y;
                    squaresA += x * x;
                    squaresB += y * y;
                }

                // A zero row has no direction: similarity 0, distance 1, as in scikit-learn.
                double norms = Math.Sqrt(squaresA) * Math.Sqrt(squaresB);
                return norms > 0.0 ? 1.0 - Math.Max(-1.0, Math.Min(1.0, dot / norms)) : 1.0;
            }

            default:
                return (_custom ?? throw new InvalidOperationException("The metric has no distance function."))(a, i, b, j, d);
        }
    }

    /// <summary>
    /// The smallest and largest reduced distance from a query to the points of an axis-aligned box. Only valid when
    /// <see cref="BoundsAxes"/>.
    /// </summary>
    public void BoxBounds(double[] query, int offset, double[] lower, double[] upper, int box, int d, out double nearest, out double farthest)
    {
        nearest = 0.0;
        farthest = 0.0;
        for (int c = 0; c < d; c++)
        {
            double q = query[offset + c];
            double below = q - lower[box + c];
            double above = upper[box + c] - q;
            double gap = below < 0.0 ? -below : above < 0.0 ? -above : 0.0;
            double reach = Math.Max(Math.Abs(below), Math.Abs(above));
            switch (_form)
            {
                case Form.Euclidean:
                    nearest += gap * gap;
                    farthest += reach * reach;
                    break;
                case Form.Chebyshev:
                    nearest = Math.Max(nearest, gap);
                    farthest = Math.Max(farthest, reach);
                    break;
                case Form.Minkowski:
                    nearest += Math.Pow(gap, _power);
                    farthest += Math.Pow(reach, _power);
                    break;
                default:
                    nearest += gap;
                    farthest += reach;
                    break;
            }
        }
    }

    private static double SquaredEuclidean(double[] a, int i, double[] b, int j, int d)
    {
        int width = System.Numerics.Vector<double>.Count;
        double sum = 0.0;
        int c = 0;
        if (d >= 2 * width)
        {
            var total = System.Numerics.Vector<double>.Zero;
            for (; c <= d - width; c += width)
            {
                var difference = new System.Numerics.Vector<double>(a, i + c) - new System.Numerics.Vector<double>(b, j + c);
                total += difference * difference;
            }

            sum = System.Numerics.Vector.Dot(total, System.Numerics.Vector<double>.One);
        }

        for (; c < d; c++)
        {
            double difference = a[i + c] - b[j + c];
            sum += difference * difference;
        }

        return sum;
    }
}
