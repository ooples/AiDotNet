using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Base;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Clustering.DistanceMetrics;

/// <summary>
/// Abstract base class for distance metrics providing common functionality.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This base class provides default implementations for batch distance computations
/// that can be overridden by derived classes for optimized implementations.
/// </para>
/// <para><b>For Beginners:</b> This is the foundation for all distance metrics.
/// It provides common code so each specific distance metric only needs to
/// define how to compute the distance between two points.
/// </para>
/// </remarks>
public abstract class DistanceMetricBase<T> : IDistanceMetric<T>
{
    /// <summary>
    /// The numeric operations provider for type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Provides hardware-accelerated tensor/vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Initializes a new instance of the distance metric base class.
    /// </summary>
    protected DistanceMetricBase()
    {
        NumOps = MathHelper.GetNumericOperations<T>();
    }

    /// <inheritdoc />
    public abstract string Name { get; }

    /// <inheritdoc />
    public abstract T Compute(Vector<T> a, Vector<T> b);

    /// <inheritdoc />
    /// <remarks>
    /// Wraps the arrays without copying and evaluates <see cref="Compute"/>, so every metric (including custom
    /// ones that only override <see cref="Compute"/>) measures its own distance here.
    /// </remarks>
    public virtual T ComputeInline(T[] a, T[] b, int length)
    {
        if (length < 0 || length > a.Length || length > b.Length)
            throw new ArgumentOutOfRangeException(nameof(length),
                $"Length ({length}) must be non-negative and within bounds of both arrays (a={a.Length}, b={b.Length}).");

        var selfType = GetType();
        var sa = a.AsSpan(0, length);
        var sb = b.AsSpan(0, length);
        if (typeof(T) == typeof(double))
        {
            if (selfType == typeof(EuclideanDistance<T>))
            {
                double dist = Math.Sqrt(EuclideanDistance<T>.ComputeSquaredDouble(sa, sb));
                return Unsafe.As<double, T>(ref dist);
            }
            if (selfType == typeof(CosineDistance<T>))
            {
                double dist = 1.0 - CosineDistance<T>.ComputeSimilarityDouble(sa, sb);
                return Unsafe.As<double, T>(ref dist);
            }
            if (selfType == typeof(ManhattanDistance<T>)
                && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            {
                double dist = ManhattanDistance<T>.ComputeDouble(sa, sb);
                return Unsafe.As<double, T>(ref dist);
            }
            if (selfType == typeof(ChebyshevDistance<T>)
                && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            {
                double dist = ChebyshevDistance<T>.ComputeDouble(sa, sb);
                return Unsafe.As<double, T>(ref dist);
            }
        }
        else if (typeof(T) == typeof(float))
        {
            if (selfType == typeof(EuclideanDistance<T>))
            {
                float dist = (float)Math.Sqrt(EuclideanDistance<T>.ComputeSquaredFloat(sa, sb));
                return Unsafe.As<float, T>(ref dist);
            }
            if (selfType == typeof(CosineDistance<T>))
            {
                float dist = (float)(1.0 - CosineDistance<T>.ComputeSimilarityFloat(sa, sb));
                return Unsafe.As<float, T>(ref dist);
            }
            if (selfType == typeof(ManhattanDistance<T>)
                && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            {
                float dist = (float)ManhattanDistance<T>.ComputeFloat(sa, sb);
                return Unsafe.As<float, T>(ref dist);
            }
            if (selfType == typeof(ChebyshevDistance<T>)
                && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            {
                float dist = ChebyshevDistance<T>.ComputeFloat(sa, sb);
                return Unsafe.As<float, T>(ref dist);
            }
        }

        return Compute(Vector<T>.Wrap(a, 0, length), Vector<T>.Wrap(b, 0, length));
    }

    /// <inheritdoc />
    public virtual Vector<T> ComputeToAll(Vector<T> point, Matrix<T> data)
    {
        if (point.Length != data.Columns)
        {
            throw new ArgumentException(
                $"Point dimension ({point.Length}) must match data columns ({data.Columns}).");
        }

        return ClusteringTensorOps.PointRowReduce(point, data, ComputeRowPairs);
    }

    /// <inheritdoc />
    public virtual Matrix<T> ComputePairwise(Matrix<T> data)
    {
        if (GetType() == typeof(EuclideanDistance<T>) && !OverridesTwoMatrixPairwise())
        {
            return ClusteringTensorOps.PairwiseEuclideanDirect(data, data, squared: false, symmetric: true);
        }

        // Distances above the diagonal mirrored below it, with a zero diagonal. The matrix is symmetrized in
        // place only when it comes from the base two-matrix overload, which always returns a new matrix; an
        // override may return a matrix it keeps (a cache, say), so its result is copied before writing.
        int n = data.Rows;
        var full = OverridesTwoMatrixPairwise()
            ? ComputePairwise(data, data).Clone()
            : ComputePairwiseCore(data, data);
        if (n == 0)
        {
            return full;
        }

        T zero = NumOps.Zero;
        var span = full.AsWritableSpan();
        for (int i = 0; i < n; i++)
        {
            int rowOffset = i * n;
            span[rowOffset + i] = zero;
            for (int j = i + 1; j < n; j++)
            {
                span[j * n + i] = span[rowOffset + j];
            }
        }

        return full;
    }

    /// <inheritdoc />
    public virtual Matrix<T> ComputePairwise(Matrix<T> x, Matrix<T> y) => ComputePairwiseCore(x, y);

    /// <summary>The base two-matrix computation; always returns a newly allocated matrix.</summary>
    private Matrix<T> ComputePairwiseCore(Matrix<T> x, Matrix<T> y)
    {
        if (x.Columns != y.Columns)
        {
            throw new ArgumentException(
                $"Matrix columns must match: x has {x.Columns}, y has {y.Columns}.");
        }

        if (GetType() == typeof(EuclideanDistance<T>))
        {
            return ClusteringTensorOps.PairwiseEuclideanDirect(x, y, squared: false, symmetric: false);
        }

        return ClusteringTensorOps.PairwiseRowReduce(x, y, ComputeRowPairs);
    }

    private bool? _overridesTwoMatrixPairwise;

    /// <summary>True when this metric's type overrides <see cref="ComputePairwise(Matrix{T}, Matrix{T})"/>.</summary>
    private bool OverridesTwoMatrixPairwise()
    {
        if (_overridesTwoMatrixPairwise is bool known)
        {
            return known;
        }

        var method = GetType().GetMethod(nameof(ComputePairwise), new[] { typeof(Matrix<T>), typeof(Matrix<T>) });
        bool overrides = method is not null && method.DeclaringType != typeof(DistanceMetricBase<T>);
        _overridesTwoMatrixPairwise = overrides;
        return overrides;
    }

    /// <summary>
    /// Computes the distance between every pair of corresponding rows of two [p, d] tensors.
    /// </summary>
    /// <param name="a">The first set of points, one per row.</param>
    /// <param name="b">The second set of points, one per row, paired with <paramref name="a"/> by row index.</param>
    /// <returns>A [p] tensor whose entry i is the distance between row i of a and row i of b.</returns>
    /// <remarks>
    /// The built-in metrics override this with whole-tensor engine operations. The default evaluates the
    /// metric's own <see cref="Compute"/> once per row pair, which keeps custom metrics that only implement
    /// <see cref="Compute"/> working with every batched API.
    /// </remarks>
    protected virtual Tensor<T> ComputeRowPairs(Tensor<T> a, Tensor<T> b)
    {
        int rows = a.Shape[0];
        int cols = a.Shape[1];
        if (rows == 0)
        {
            return new Tensor<T>(new[] { 0 });
        }

        var aContig = a.IsContiguous ? a : a.Contiguous();
        var bContig = b.IsContiguous ? b : b.Contiguous();
        var aSpan = aContig.AsSpan();
        var bSpan = bContig.AsSpan();
        var result = new Tensor<T>(new[] { rows });
        var rSpan = result.AsWritableSpan();

        if (GetType() == typeof(CosineDistance<T>))
        {
            if (typeof(T) == typeof(double))
            {
                ref double rDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rSpan));
                for (int r = 0; r < rows; r++)
                {
                    int offset = r * cols;
                    Unsafe.Add(ref rDst, r) = 1.0 - CosineDistance<T>.ComputeSimilarityDouble(
                        aSpan.Slice(offset, cols), bSpan.Slice(offset, cols));
                }
                return result;
            }

            if (typeof(T) == typeof(float))
            {
                ref float rDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rSpan));
                for (int r = 0; r < rows; r++)
                {
                    int offset = r * cols;
                    Unsafe.Add(ref rDst, r) = (float)(1.0 - CosineDistance<T>.ComputeSimilarityFloat(
                        aSpan.Slice(offset, cols), bSpan.Slice(offset, cols)));
                }
                return result;
            }
        }

        // Every Compute call gets its own row vectors: a custom metric may keep a vector it was given, so
        // the rows are never shared scratch that a later row (or the array pool) would overwrite.
        for (int r = 0; r < rows; r++)
        {
            int offset = r * cols;
            var left = aSpan.Slice(offset, cols).ToArray();
            var right = bSpan.Slice(offset, cols).ToArray();
            rSpan[r] = Compute(Vector<T>.Wrap(left, 0, cols), Vector<T>.Wrap(right, 0, cols));
        }

        return result;
    }

    /// <summary>
    /// Gets a row from a matrix as a vector.
    /// </summary>
    /// <param name="matrix">The source matrix.</param>
    /// <param name="rowIndex">The row index to extract.</param>
    /// <returns>A vector containing the row data.</returns>
    protected Vector<T> GetRow(Matrix<T> matrix, int rowIndex) => matrix.GetRow(rowIndex);

    /// <summary>
    /// Computes the sum of elements in a vector.
    /// </summary>
    /// <param name="vector">The vector to sum.</param>
    /// <returns>The sum of all elements.</returns>
    protected T Sum(Vector<T> vector) => Engine.Sum(vector);

    /// <summary>
    /// Computes the square root of a value.
    /// </summary>
    /// <param name="value">The value to compute square root of.</param>
    /// <returns>The square root.</returns>
    protected T Sqrt(T value)
    {
        double doubleValue = NumOps.ToDouble(value);
        return NumOps.FromDouble(Math.Sqrt(doubleValue));
    }

    /// <summary>
    /// Computes the absolute value.
    /// </summary>
    /// <param name="value">The value to compute absolute value of.</param>
    /// <returns>The absolute value.</returns>
    protected T Abs(T value)
    {
        double doubleValue = NumOps.ToDouble(value);
        return NumOps.FromDouble(Math.Abs(doubleValue));
    }

    /// <summary>
    /// Computes the power of a value.
    /// </summary>
    /// <param name="baseValue">The base value.</param>
    /// <param name="exponent">The exponent.</param>
    /// <returns>The result of base raised to exponent.</returns>
    protected T Pow(T baseValue, double exponent)
    {
        double doubleBase = NumOps.ToDouble(baseValue);
        return NumOps.FromDouble(Math.Pow(doubleBase, exponent));
    }

    /// <summary>
    /// Returns the maximum of two values.
    /// </summary>
    /// <param name="a">First value.</param>
    /// <param name="b">Second value.</param>
    /// <returns>The larger of the two values.</returns>
    protected T Max(T a, T b)
    {
        double aDouble = NumOps.ToDouble(a);
        double bDouble = NumOps.ToDouble(b);
        return NumOps.FromDouble(Math.Max(aDouble, bDouble));
    }
}
