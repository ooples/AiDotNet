namespace AiDotNet.Helpers;

/// <summary>
/// Copies between matrices and vectors of any numeric type and plain double arrays, for solvers that compute in double.
/// </summary>
internal static class DoubleArrays
{
    /// <summary>The entries of a matrix, row by row.</summary>
    internal static double[] From<T>(Matrix<T> matrix) => From(matrix, 0, matrix.Rows);

    /// <summary>The entries of some rows of a matrix, row by row.</summary>
    internal static double[] From<T>(Matrix<T> matrix, int start, int rows)
    {
        if (rows == 0 || matrix.Columns == 0) return Array.Empty<double>();
        int columns = matrix.Columns;
        var values = new double[rows * columns];
        if (values is T[] same)
        {
            InBlocks(rows, columns, (first, count) =>
            {
                for (int i = first; i < first + count; i++) matrix.GetRowReadOnlySpan(start + i).CopyTo(same.AsSpan(i * columns, columns));
            });
            return values;
        }

        var single = new float[columns];
        if (single is T[] row)
        {
            for (int i = 0; i < rows; i++)
            {
                matrix.GetRowReadOnlySpan(start + i).CopyTo(row);
                for (int j = 0; j < columns; j++) values[i * columns + j] = single[j];
            }

            return values;
        }

        var part = start == 0 && rows == matrix.Rows ? matrix : matrix.GetSubMatrix(start, 0, rows, columns);
        return Tensor<T>.FromMatrix(part).Contiguous().Cast<double>().ToArray();
    }

    /// <summary>
    /// Runs an action on blocks of rows, in parallel when there are many entries. The blocks do not depend on the number of
    /// processors. An exception comes out as it was thrown.
    /// </summary>
    internal static void InBlocks(int rows, int columns, Action<int, int> action)
    {
        int size = Math.Max(1, (1 << 17) / Math.Max(1, columns)), blocks = (rows + size - 1) / size;
        if (blocks <= 1)
        {
            if (rows > 0) action(0, rows);
            return;
        }

        try
        {
            Parallel.For(0, blocks, block => action(block * size, Math.Min(size, rows - block * size)));
        }
        catch (AggregateException error)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(error.InnerExceptions[0]).Throw();
        }
    }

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
