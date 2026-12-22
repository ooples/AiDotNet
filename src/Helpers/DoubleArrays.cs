namespace AiDotNet.Helpers;

/// <summary>
/// Copies between matrices and vectors of any numeric type and plain double arrays, for solvers that compute in double.
/// </summary>
internal static class DoubleArrays
{
    /// <summary>The entries of a matrix, row by row.</summary>
    internal static double[] From<T>(Matrix<T> matrix)
        => matrix.Rows == 0 || matrix.Columns == 0
            ? Array.Empty<double>()
            : Tensor<T>.FromMatrix(matrix).Contiguous().Cast<double>().ToArray();

    /// <summary>The entries of a vector.</summary>
    internal static double[] From<T>(Vector<T> vector)
        => vector.Length == 0 ? Array.Empty<double>() : vector.AsTensor().Contiguous().Cast<double>().ToArray();

    /// <summary>A matrix from its entries, row by row.</summary>
    internal static Matrix<T> ToMatrix<T>(double[] values, int rows, int columns)
        => rows == 0 || columns == 0
            ? new Matrix<T>(rows, columns)
            : new Vector<double>(values).AsTensor().Cast<T>().Reshape(rows, columns).ToMatrix();

    /// <summary>A vector from its entries.</summary>
    internal static Vector<T> ToVector<T>(double[] values)
        => values.Length == 0 ? new Vector<T>(0) : new Vector<double>(values).AsTensor().Cast<T>().ToVector();
}
