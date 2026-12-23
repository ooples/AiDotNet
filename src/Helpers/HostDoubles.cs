namespace AiDotNet.Helpers;

/// <summary>
/// Whole-buffer conversions between <c>T</c> and double, for algorithms that compute on plain double arrays. Each is one
/// bulk cast, not a conversion per element.
/// </summary>
internal static class HostDoubles
{
    /// <summary>The matrix as row-major doubles.</summary>
    public static double[] Of<T>(Matrix<T> matrix)
        => matrix.Rows == 0 || matrix.Columns == 0
            ? Array.Empty<double>()
            : Tensor<T>.FromMatrix(matrix).Contiguous().Cast<double>().ToArray();

    /// <summary>The vector as doubles.</summary>
    public static double[] Of<T>(Vector<T> vector)
        => vector.Length == 0
            ? Array.Empty<double>()
            : Tensor<T>.FromVector(vector).Contiguous().Cast<double>().ToArray();

    /// <summary>A matrix from row-major doubles.</summary>
    public static Matrix<T> ToMatrix<T>(double[] values, int rows, int columns)
        => rows == 0 || columns == 0
            ? new Matrix<T>(rows, columns)
            : new Tensor<double>(values, new[] { rows, columns }).Cast<T>().ToMatrix();

    /// <summary>A vector from doubles.</summary>
    public static Vector<T> ToVector<T>(double[] values)
        => values.Length == 0
            ? new Vector<T>(0)
            : new Tensor<double>(values, new[] { values.Length }).Cast<T>().ToVector();

    /// <summary>Throws an <see cref="ArgumentException"/> with <paramref name="message"/> when a value is NaN or infinite.</summary>
    public static void RequireFinite(double[] values, string message)
    {
        foreach (double value in values)
        {
            if (double.IsNaN(value) || double.IsInfinity(value)) throw new ArgumentException(message);
        }
    }
}
