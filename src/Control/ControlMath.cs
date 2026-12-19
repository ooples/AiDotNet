using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Control;

/// <summary>
/// Small matrix utilities the control algorithms share.
/// </summary>
/// <remarks>
/// <para>
/// These sit here rather than on <see cref="Matrix{T}"/> because they encode conventions specific to
/// control — symmetrizing a matrix that theory guarantees is symmetric, measuring a residual the way
/// a convergence test needs it — rather than general linear algebra.
/// </para>
/// </remarks>
internal static class ControlMath<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Inverts a square matrix, or returns <c>null</c> when it is singular.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The result is checked for finiteness rather than the factorization merely being allowed to
    /// throw. An LU factorization of a singular matrix divides by a zero pivot, and in floating
    /// point that produces infinities and NaNs instead of an exception — which would then propagate
    /// silently through every subsequent matrix product and turn a detectable "this problem has no
    /// solution" into a returned answer made entirely of NaN.
    /// </para>
    /// </remarks>
    public static Matrix<T>? TryInvert(Matrix<T> matrix)
    {
        if (matrix is null) throw new ArgumentNullException(nameof(matrix));
        if (matrix.Rows != matrix.Columns)
            throw new ArgumentException($"Only a square matrix can be inverted; this one is {matrix.Rows}-by-{matrix.Columns}.", nameof(matrix));

        // One batched engine solve of A X = I with partial pivoting; Info > 0 reports a zero pivot. The
        // LuDecomposition class did the same factorisation column by column through tensor slices, about
        // ten times slower, and the Kalman filter calls this once per observation per EM iteration.
        var (solution, info) = LinalgDispatch<T>.SolveEx(Tensor<T>.FromMatrix(matrix), Engine.TensorEye<T>(matrix.Rows));
        if (Engine.TensorCountNonzero(info) > 0) return null;
        var inverse = solution.ToMatrix();

        foreach (double value in ConversionsHelper.ToDoubles<T>(inverse.AsSpan()))
        {
            if (double.IsNaN(value) || double.IsInfinity(value)) return null;
        }

        return inverse;
    }

    /// <summary>
    /// Averages a matrix with its own transpose.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The solution of a Riccati equation is symmetric as a matter of theory, but rounding makes the
    /// computed one very slightly asymmetric. Left alone that asymmetry compounds across iterations;
    /// projecting it back onto the symmetric matrices each step costs nothing and keeps the iteration
    /// on the surface it is supposed to live on.
    /// </para>
    /// </remarks>
    public static Matrix<T> Symmetrize(Matrix<T> matrix)
    {
        // ½ (A + Aᵀ) entry by entry, as one add and one scale.
        T half = NumOps.FromDouble(0.5);
        return Engine.MatrixMultiplyScalar(Engine.MatrixAdd(matrix, Engine.MatrixTranspose(matrix)), half);
    }

    /// <summary>
    /// Returns the Frobenius norm of a matrix.
    /// </summary>
    public static double FrobeniusNorm(Matrix<T> matrix)
    {
        double total = 0.0;
        foreach (double value in ConversionsHelper.ToDoubles<T>(matrix.AsSpan()))
        {
            total += value * value;
        }

        return Math.Sqrt(total);
    }

    /// <summary>
    /// Returns the Frobenius norm of the difference between two matrices.
    /// </summary>
    public static double Distance(Matrix<T> left, Matrix<T> right)
    {
        double total = 0.0;
        var leftValues = ConversionsHelper.ToDoubles<T>(left.AsSpan());
        var rightValues = ConversionsHelper.ToDoubles<T>(right.AsSpan());
        int columns = right.Columns;
        for (int r = 0; r < left.Rows; r++)
        {
            for (int c = 0; c < left.Columns; c++)
            {
                double difference = leftValues[r * left.Columns + c] - rightValues[r * columns + c];
                total += difference * difference;
            }
        }

        return Math.Sqrt(total);
    }

    /// <summary>
    /// Subtracts one matrix from another.
    /// </summary>
    public static Matrix<T> Subtract(Matrix<T> left, Matrix<T> right)
        => Engine.MatrixSubtract(left, right);

    /// <summary>
    /// Adds two matrices.
    /// </summary>
    public static Matrix<T> Add(Matrix<T> left, Matrix<T> right)
        => Engine.MatrixAdd(left, right);

    /// <summary>
    /// Adds two vectors.
    /// </summary>
    public static Vector<T> Add(Vector<T> left, Vector<T> right)
        => (Vector<T>)Engine.Add(left, right);

    /// <summary>
    /// Subtracts one vector from another.
    /// </summary>
    public static Vector<T> Subtract(Vector<T> left, Vector<T> right)
        => (Vector<T>)Engine.Subtract(left, right);

    /// <summary>
    /// Multiplies two matrices.
    /// </summary>
    public static Matrix<T> Multiply(Matrix<T> left, Matrix<T> right)
        => (Matrix<T>)Engine.MatrixMultiply(left, right);

    /// <summary>
    /// Scales every entry of a matrix.
    /// </summary>
    public static Matrix<T> Scale(Matrix<T> matrix, double factor)
        => Engine.MatrixMultiplyScalar(matrix, NumOps.FromDouble(factor));

    /// <summary>
    /// Scales every entry of a vector.
    /// </summary>
    public static Vector<T> Scale(Vector<T> vector, double factor)
        => vector.Multiply(NumOps.FromDouble(factor));

    /// <summary>
    /// Transposes a matrix.
    /// </summary>
    public static Matrix<T> Transpose(Matrix<T> matrix)
        => Engine.MatrixTranspose(matrix);

    /// <summary>
    /// Multiplies a matrix by a vector.
    /// </summary>
    public static Vector<T> Multiply(Matrix<T> matrix, Vector<T> vector)
        => Engine.MatrixVectorMultiply(matrix, vector);

    /// <summary>
    /// Returns a vector's entries repeated <c>times</c> times, end to end.
    /// </summary>
    internal static T[] Repeat(Vector<T> block, int times)
    {
        var values = new T[block.Length * times];
        var source = block.AsSpan();
        for (int k = 0; k < times; k++) source.CopyTo(values.AsSpan(k * block.Length, block.Length));
        return values;
    }

    /// <summary>
    /// Copies a <c>rows</c>-by-<c>columns</c> block of one matrix into another, row by row.
    /// </summary>
    internal static void CopyBlock(
        Matrix<T> source, int sourceRow, int sourceColumn,
        Matrix<T> destination, int destinationRow, int destinationColumn, int rows, int columns)
    {
        if (rows < 0 || columns < 0
            || sourceRow < 0 || sourceColumn < 0 || sourceRow + rows > source.Rows || sourceColumn + columns > source.Columns
            || destinationRow < 0 || destinationColumn < 0
            || destinationRow + rows > destination.Rows || destinationColumn + columns > destination.Columns)
            throw new ArgumentOutOfRangeException(nameof(rows), "Both blocks must lie inside their matrices.");
        var from = source.AsSpan();
        var to = destination.AsWritableSpan();
        for (int r = 0; r < rows; r++)
        {
            from.Slice((sourceRow + r) * source.Columns + sourceColumn, columns)
                .CopyTo(to.Slice((destinationRow + r) * destination.Columns + destinationColumn, columns));
        }
    }

    /// <summary>
    /// Copies an <c>n</c>-by-<c>n</c> block out of a larger matrix.
    /// </summary>
    public static Matrix<T> Block(Matrix<T> matrix, int rowOffset, int columnOffset, int size)
    {
        if (rowOffset < 0 || columnOffset < 0 || size < 0
            || rowOffset + size > matrix.Rows || columnOffset + size > matrix.Columns)
            throw new ArgumentOutOfRangeException(nameof(size), "The block must lie inside the matrix.");
        var result = new Matrix<T>(size, size);
        var source = matrix.AsSpan();
        var destination = result.AsWritableSpan();
        for (int r = 0; r < size; r++)
        {
            source.Slice((rowOffset + r) * matrix.Columns + columnOffset, size).CopyTo(destination.Slice(r * size, size));
        }

        return result;
    }
}
