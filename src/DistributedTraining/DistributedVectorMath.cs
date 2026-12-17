namespace AiDotNet.DistributedTraining;

/// <summary>
/// Element-wise helpers the distributed models, optimizers and backends share for combining and copying vectors.
/// </summary>
internal static class DistributedVectorMath
{
    /// <summary>
    /// Reduces the vectors element by element, folding them in list order with one engine op per vector:
    /// sum, product, min or max; Average sums and then divides by the count.
    /// </summary>
    /// <remarks>
    /// Each element sees the same sequence of operations as a per-element loop over the vectors, so Sum, Product and
    /// Average give the same values. For Min and Max, equal values are interchangeable.
    /// </remarks>
    public static Vector<T> Reduce<T>(IReadOnlyList<Vector<T>> vectors, ReductionOperation operation)
    {
        if (vectors.Count == 0)
            throw new ArgumentException("Cannot reduce empty vector list");

        var engine = AiDotNetEngine.Current;
        var result = new Vector<T>(vectors[0].AsSpan().ToArray());
        for (int j = 1; j < vectors.Count; j++)
        {
            result = operation switch
            {
                ReductionOperation.Sum or ReductionOperation.Average => engine.Add(result, vectors[j]),
                ReductionOperation.Product => engine.Multiply(result, vectors[j]),
                ReductionOperation.Min => engine.Min(result, vectors[j]),
                ReductionOperation.Max => engine.Max(result, vectors[j]),
                _ => throw new NotSupportedException($"Operation {operation} is not supported.")
            };
        }

        if (operation == ReductionOperation.Average)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            result = engine.Divide(result, numOps.FromDouble(vectors.Count));
        }

        return result;
    }

    /// <summary>
    /// Divides every value by <paramref name="count"/> (converted to T) in place, as one engine divide.
    /// </summary>
    public static void DivideInPlace<T>(Span<T> values, int count)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var divided = AiDotNetEngine.Current.Divide(new Vector<T>(values.ToArray()), numOps.FromDouble(count));
        divided.AsSpan().CopyTo(values);
    }

    /// <summary>
    /// Copies the first <c>destination.Length</c> values of <paramref name="source"/> into <paramref name="destination"/>.
    /// </summary>
    /// <remarks>The span write bypasses the vector's write notification, so it is run once afterwards.</remarks>
    public static void CopyInto<T>(Vector<T> destination, Vector<T> source)
    {
        source.AsSpan().Slice(0, destination.Length).CopyTo(destination.AsWritableSpan());
        destination.NotifyWrittenThroughLease();
    }
}
