namespace AiDotNet.Models.Parameters;

/// <summary>Validated flat fallback for models with custom packed parameter contracts.</summary>
internal static class ParameterChunkBuffer
{
    /// <summary>
    /// Writes <paramref name="source"/> into <paramref name="target"/> in logical (row-major) order. A contiguous
    /// tensor takes one span copy; a strided view, whose writable span the tensor library rejects, is written
    /// element by element through its logical indexer.
    /// </summary>
    internal static void WriteLogical<T>(ReadOnlySpan<T> source, Tensor<T> target)
    {
        if (source.Length != target.Length)
            throw new ArgumentException("The source length does not match the tensor length.", nameof(source));
        if (target.IsContiguous)
        {
            source.CopyTo(target.AsWritableSpan());
            return;
        }
        for (int i = 0; i < source.Length; i++) target.SetFlat(i, source[i]);
    }

    internal static Vector<T> ToVector<T>(IEnumerable<Tensor<T>> chunks)
    {
        if (chunks is null) throw new ArgumentNullException(nameof(chunks));

        var buffered = new List<Tensor<T>>();
        long total = 0;
        foreach (var chunk in chunks)
        {
            if (chunk is null)
                throw new ArgumentException("Chunk sequence contains a null tensor.", nameof(chunks));
            buffered.Add(chunk);
            total += chunk.Length;
        }

        var flat = new Vector<T>(checked((int)total));
        int offset = 0;
        var destination = flat.AsWritableSpan();
        foreach (var chunk in buffered)
        {
            var dense = chunk is SparseTensor<T> sparse ? sparse.ToDense() : chunk;
            if (dense.IsContiguous)
                dense.AsSpan().CopyTo(destination.Slice(offset, dense.Length));
            else
                for (int i = 0; i < dense.Length; i++) destination[offset + i] = dense.GetFlat(i);
            offset += chunk.Length;
        }

        return flat;
    }
}
