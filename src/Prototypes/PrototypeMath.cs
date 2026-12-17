namespace AiDotNet.Prototypes;

/// <summary>
/// Engine-backed reductions and products shared by the prototype models, which keep matrices as flat row-major
/// <see cref="PrototypeVector{T}"/> buffers.
/// </summary>
internal static class PrototypeMath
{
    /// <summary>Wraps a flat row-major buffer as a <paramref name="rows"/> x <paramref name="cols"/> matrix.</summary>
    internal static Matrix<T> AsMatrix<T>(PrototypeVector<T> flat, int rows, int cols)
    {
        var matrix = new Matrix<T>(rows, cols);
        flat.ToVector().AsSpan().Slice(0, rows * cols).CopyTo(matrix.AsWritableSpan());
        return matrix;
    }

    /// <summary>matrix * vector for a flat row-major matrix.</summary>
    internal static PrototypeVector<T> MatVec<T>(PrototypeVector<T> matrix, PrototypeVector<T> vector, int rows, int cols)
        => new(AiDotNetEngine.Current.MatrixVectorMultiply(AsMatrix(matrix, rows, cols), vector.ToVector()));

    /// <summary>transpose(matrix) * vector for a flat row-major matrix.</summary>
    internal static PrototypeVector<T> MatTVec<T>(PrototypeVector<T> matrix, PrototypeVector<T> vector, int rows, int cols)
    {
        var engine = AiDotNetEngine.Current;
        return new(engine.MatrixVectorMultiply(engine.MatrixTranspose(AsMatrix(matrix, rows, cols)), vector.ToVector()));
    }

    /// <summary>Sum of all elements.</summary>
    internal static T Sum<T>(PrototypeVector<T> vector) => AiDotNetEngine.Current.Sum(vector.ToVector());

    /// <summary>Flat row-major outer product a * transpose(b).</summary>
    internal static PrototypeVector<T> OuterProduct<T>(PrototypeVector<T> a, PrototypeVector<T> b)
    {
        var column = Tensor<T>.FromVector(a.ToVector()).Reshape([a.Length, 1]);
        var row = Tensor<T>.FromVector(b.ToVector()).Reshape([1, b.Length]);
        return new PrototypeVector<T>(AiDotNetEngine.Current.TensorMatMul(column, row).ToArray());
    }
}
