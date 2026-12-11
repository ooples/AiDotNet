using System.IO;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Models.Parameters;

/// <summary>
/// The per-tensor weight block shared by the diffusion, noise-predictor and VAE state formats.
/// </summary>
/// <remarks>
/// <para>
/// Layout: the negative <see cref="Marker"/>, the chunk count, then for each chunk its length followed by its
/// values as little-endian 64-bit floats. A payload written before this existed opens with a flat vector LENGTH
/// instead, which is never negative, so one read tells the two apart without a version field.
/// </para>
/// <para>
/// Writing walks the live chunks and emits them in fixed-size blocks, so a save never holds a copy of the weights:
/// the flat <c>GetParameters()</c> route these formats used before built the whole model as one vector first,
/// which doubled the resident set and could not exist at all past <see cref="int.MaxValue"/> scalars. A
/// <c>double</c> model's values go straight from the tensor to the stream; any other element type is converted
/// one block at a time with the engine's cast.
/// </para>
/// </remarks>
internal static class ChunkedParameterPayload<T>
{
    /// <summary>Marks a payload whose weights are streamed per tensor rather than flattened.</summary>
    internal const int Marker = -424242;

    /// <summary>Elements converted per block: bounds the transient buffers at 512 KB regardless of model size.</summary>
    private const int BlockElements = 1 << 16;

    // The zero-copy path reinterprets T as double, which needs MemoryMarshal.CreateSpan (.NET Core 2.1+). Older
    // targets take the block cast for double too; it gives the same bytes.
#if NET
    private static bool IsDouble => typeof(T) == typeof(double);
#else
    private static bool IsDouble => false;
#endif

    /// <summary>Writes the marker and every chunk, in order, without buffering their values.</summary>
    internal static void Write(BinaryWriter writer, IEnumerable<Tensor<T>> chunks)
    {
        if (writer is null) throw new ArgumentNullException(nameof(writer));
        if (chunks is null) throw new ArgumentNullException(nameof(chunks));
        RequireLittleEndian();

        // The count precedes the chunks, so collect the tensor REFERENCES first; no values are copied.
        var ordered = new List<Tensor<T>>(chunks);
        writer.Write(Marker);
        writer.Write(ordered.Count);
        var bytes = new byte[BlockElements * sizeof(double)];
        foreach (var chunk in ordered)
        {
            if (chunk is null) throw new InvalidOperationException("The parameter chunk sequence contains a null tensor.");
            writer.Write(chunk.Length);
            ReadOnlySpan<T> values = chunk.AsSpan();
            for (int start = 0; start < values.Length; start += BlockElements)
            {
                int count = Math.Min(BlockElements, values.Length - start);
                int byteCount = count * sizeof(double);
#if NET
                if (IsDouble)
                {
                    MemoryMarshal.AsBytes(values.Slice(start, count).ToDoubleView()).CopyTo(bytes);
                }
                else
#endif
                {
                    using var block = AiDotNetEngine.Current.TensorCast<T, double>(
                        new Tensor<T>(values.Slice(start, count).ToArray(), new[] { count }));
                    MemoryMarshal.AsBytes(block.AsSpan()).CopyTo(bytes);
                }

                writer.Write(bytes, 0, byteCount);
            }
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
        RequireLittleEndian();

        int chunkCount = reader.ReadInt32();
        if (chunkCount < 0) throw new InvalidDataException($"The weight block declares {chunkCount} chunks.");
        var restored = new List<Tensor<T>>(chunkCount);
        var bytes = new byte[BlockElements * sizeof(double)];
        var doubles = new double[BlockElements];
        for (int c = 0; c < chunkCount; c++)
        {
            int length = reader.ReadInt32();
            if (length < 0) throw new InvalidDataException($"Weight chunk {c} declares a negative length {length}.");
            var values = new T[length];
            for (int start = 0; start < length; start += BlockElements)
            {
                int count = Math.Min(BlockElements, length - start);
                int byteCount = count * sizeof(double);
                ReadExactly(reader, bytes, byteCount, c);
                var source = new ReadOnlySpan<byte>(bytes, 0, byteCount);
#if NET
                if (IsDouble)
                {
                    source.CopyTo(MemoryMarshal.AsBytes(values.AsSpan(start, count).ToWritableDoubleView()));
                }
                else
#endif
                {
                    MemoryMarshal.Cast<byte, double>(source).CopyTo(doubles);
                    using var block = AiDotNetEngine.Current.TensorCast<double, T>(
                        new Tensor<double>(doubles.AsSpan(0, count).ToArray(), new[] { count }));
                    block.AsSpan().CopyTo(values.AsSpan(start, count));
                }
            }

            restored.Add(new Tensor<T>(values, new[] { length }));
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
        var values = new T[length];
        for (int i = 0; i < length; i++)
            values[i] = AiDotNet.Helpers.SerializationHelper<T>.ReadValue(reader);
        return new Vector<T>(values);
    }

    private static void ReadExactly(BinaryReader reader, byte[] buffer, int count, int chunk)
    {
        int read = 0;
        while (read < count)
        {
            int n = reader.Read(buffer, read, count - read);
            if (n == 0) throw new EndOfStreamException($"The weight block ended inside chunk {chunk}.");
            read += n;
        }
    }

    // The block is defined as little-endian doubles, which is what BinaryWriter.Write(double) produced; the
    // block copies above reinterpret memory, so they are only correct on a little-endian host.
    private static void RequireLittleEndian()
    {
        if (!BitConverter.IsLittleEndian)
            throw new PlatformNotSupportedException("The per-tensor weight block is only read and written on little-endian hosts.");
    }
}

#if NET
/// <summary>Reinterprets a span of <c>T</c> as doubles; callers check that <c>T</c> is <see cref="double"/>.</summary>
internal static class DoubleSpanView
{
    internal static ReadOnlySpan<double> ToDoubleView<T>(this ReadOnlySpan<T> values)
        => MemoryMarshal.CreateReadOnlySpan(
            ref System.Runtime.CompilerServices.Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values)), values.Length);

    internal static Span<double> ToWritableDoubleView<T>(this Span<T> values)
        => MemoryMarshal.CreateSpan(
            ref System.Runtime.CompilerServices.Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values)), values.Length);
}
#endif
