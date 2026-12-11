using System.IO;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Models.Parameters;

/// <summary>
/// The per-tensor weight block shared by the diffusion, noise-predictor and VAE state formats.
/// </summary>
/// <remarks>
/// <para>
/// Layout: the negative <see cref="Marker"/>, the chunk count, then for each chunk its length followed by its
/// values as 64-bit floats. A payload written before this existed opens with a flat vector LENGTH instead,
/// which is never negative, so one read tells the two apart without a version field.
/// </para>
/// <para>
/// Writing walks the live chunks and emits each value directly, so a save holds no copy of the weights: the
/// flat <c>GetParameters()</c> route these formats used before built the whole model as one vector first,
/// which doubled the resident set and could not exist at all past <see cref="int.MaxValue"/> scalars.
/// </para>
/// </remarks>
internal static class ChunkedParameterPayload<T>
{
    /// <summary>Marks a payload whose weights are streamed per tensor rather than flattened.</summary>
    internal const int Marker = -424242;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Writes the marker and every chunk, in order, without buffering their values.</summary>
    internal static void Write(BinaryWriter writer, IEnumerable<Tensor<T>> chunks)
    {
        if (writer is null) throw new ArgumentNullException(nameof(writer));
        if (chunks is null) throw new ArgumentNullException(nameof(chunks));

        // The count precedes the chunks, so collect the tensor REFERENCES first; no values are copied.
        var ordered = new List<Tensor<T>>(chunks);
        writer.Write(Marker);
        writer.Write(ordered.Count);
        foreach (var chunk in ordered)
        {
            if (chunk is null) throw new InvalidOperationException("The parameter chunk sequence contains a null tensor.");
            writer.Write(chunk.Length);
            var span = chunk.AsSpan();
            for (int i = 0; i < span.Length; i++)
                writer.Write(NumOps.ToDouble(span[i]));
        }
    }

    /// <summary>
    /// Reads the chunks that follow a <see cref="Marker"/> the caller has already consumed.
    /// </summary>
    /// <remarks>
    /// Each chunk becomes its own tensor, so no single allocation is larger than the largest weight tensor. The
    /// chunks are staged in full before any is applied: a truncated or mismatched file then fails before it has
    /// overwritten part of the live model.
    /// </remarks>
    internal static List<Tensor<T>> ReadAfterMarker(BinaryReader reader)
    {
        if (reader is null) throw new ArgumentNullException(nameof(reader));

        int chunkCount = reader.ReadInt32();
        if (chunkCount < 0) throw new InvalidDataException($"The weight block declares {chunkCount} chunks.");
        var restored = new List<Tensor<T>>(chunkCount);
        for (int c = 0; c < chunkCount; c++)
        {
            int length = reader.ReadInt32();
            if (length < 0) throw new InvalidDataException($"Weight chunk {c} declares a negative length {length}.");
            var values = new T[length];
            for (int i = 0; i < length; i++)
                values[i] = NumOps.FromDouble(reader.ReadDouble());
            restored.Add(new Tensor<T>(new[] { length }, new Vector<T>(values)));
        }

        return restored;
    }

    /// <summary>
    /// Reads the body of a flat vector written by <c>SerializationHelper.SerializeVector</c> whose length prefix
    /// the caller already consumed while checking for <see cref="Marker"/>.
    /// </summary>
    /// <remarks>
    /// <c>DeserializeVector(reader, length)</c> reads the prefix itself, so handing it the consumed length made it
    /// take the first weight's bytes as a second length and reject every legacy payload.
    /// </remarks>
    internal static Vector<T> ReadLegacyFlatBody(BinaryReader reader, int length)
    {
        if (reader is null) throw new ArgumentNullException(nameof(reader));
        if (length < 0) throw new InvalidDataException($"The legacy weight vector declares a negative length {length}.");
        var values = new Vector<T>(length);
        for (int i = 0; i < length; i++)
            values[i] = AiDotNet.Helpers.SerializationHelper<T>.ReadValue(reader);
        return values;
    }
}
