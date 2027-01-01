using System.IO;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Models.Parameters;

/// <summary>
/// The per-tensor weight block shared by the diffusion, noise-predictor and VAE state formats.
/// </summary>
/// <remarks>
/// <para>
/// Layout: the negative <see cref="Marker"/>, the scalar width in bytes (4 for <c>float</c> models, 8 for every
/// other element type), the chunk count, then for each chunk its length followed by its values as little-endian
/// IEEE floats of that width. A payload written before this existed opens with a flat vector LENGTH instead, which
/// is never negative, so one read tells the two apart.
/// </para>
/// <para>
/// Writing walks the live chunks and emits them in fixed-size blocks, so a save never holds a copy of the weights:
/// the flat <c>GetParameters()</c> route these formats used before built the whole model as one vector first,
/// which doubled the resident set and could not exist at all past <see cref="int.MaxValue"/> scalars. A
/// <c>float</c> model keeps four bytes per value, so its payload is not twice the size of its weights.
/// </para>
/// <para>
/// Reading from a seekable stream validates the framing (count, every length, and that the values fit in what is
/// left of the payload) without allocating any weight storage, then hands back a lazy sequence that decodes one
/// tensor at a time, so a restore never holds a decoded copy of the whole model.
/// </para>
/// </remarks>
internal static class ChunkedParameterPayload<T>
{
    /// <summary>Marks a payload whose weights are streamed per tensor rather than flattened.</summary>
    internal const int Marker = -424243;

    /// <summary>
    /// The marker of AiDotNet 0.237.0 and earlier, whose block has no scalar width: the chunk count follows it, and every
    /// value is a <c>double</c>.
    /// </summary>
    internal const int ReleasedMarker = -424242;

    /// <summary>Whether <paramref name="value"/> opens a per-tensor block, rather than a flat vector's length.</summary>
    internal static bool IsMarker(int value) => value is Marker or ReleasedMarker;

    /// <summary>Elements converted per block: bounds the transient buffers regardless of model size.</summary>
    private const int BlockElements = 1 << 16;

    /// <summary>The scalar width this element type is written with.</summary>
    internal static int WriteWidth => typeof(T) == typeof(float) ? sizeof(float) : sizeof(double);

    internal static void Write(BinaryWriter writer, IEnumerable<Tensor<T>> chunks)
    {
        if (writer is null) throw new ArgumentNullException(nameof(writer));
        if (chunks is null) throw new ArgumentNullException(nameof(chunks));
        RequireLittleEndian();

        // The count precedes the chunks, so collect the tensor REFERENCES first; no values are copied.
        var ordered = new List<Tensor<T>>(chunks);
        int width = WriteWidth;
        writer.Write(Marker);
        writer.Write(width);
        writer.Write(ordered.Count);
        var bytes = new byte[BlockElements * width];
        foreach (var chunk in ordered)
        {
            if (chunk is null) throw new InvalidOperationException("The parameter chunk sequence contains a null tensor.");
            writer.Write(chunk.Length);
            ReadOnlySpan<T> values = chunk.AsSpan();
            for (int start = 0; start < values.Length; start += BlockElements)
            {
                int count = Math.Min(BlockElements, values.Length - start);
                EncodeBlock(values.Slice(start, count), width, bytes);
                writer.Write(bytes, 0, count * width);
            }
        }
    }

    /// <summary>
    /// Reads a model's weights: a per-tensor block of any release, or the flat vector written before those existed.
    /// </summary>
    /// <exception cref="InvalidOperationException">The weights belong to a network with other sizes.</exception>
    internal static void Restore(BinaryReader reader, Type owner, Action<IEnumerable<Tensor<T>>> setChunks,
        Action<Vector<T>> setFlat, string note = "")
    {
        if (reader is null) throw new ArgumentNullException(nameof(reader));
        int opening = reader.ReadInt32();
        if (opening < 0 && !IsMarker(opening))
            throw new InvalidOperationException($"Unsupported parameter payload marker: {opening}.");
        try
        {
            if (IsMarker(opening)) setChunks(ReadAfterMarker(reader, opening));
            else setFlat(ReadLegacyFlatBody(reader, opening));
        }
        catch (ArgumentException mismatch)
        {
            throw new InvalidOperationException(
                $"The saved weights do not fit this {owner.Name.Split('`')[0]}. Most often it was built with other parts or sizes than "
                + "the saved model, such as without its text encoder: build it with the same ones and load the file again. If they are the same, "
                + $"the network was corrected since the file was written, and only then must the model be trained again.{note} Details: {mismatch.Message}", mismatch);
        }
    }

    /// <summary>
    /// Reads the block that follows <paramref name="marker"/>. From a seekable stream the framing is validated first and
    /// the result decodes lazily, one tensor per step, leaving the stream at the end of the block; enumerate it
    /// before reading anything else from the stream. From a forward-only stream every tensor is decoded now, with
    /// storage grown only as values actually arrive.
    /// </summary>
    internal static IEnumerable<Tensor<T>> ReadAfterMarker(BinaryReader reader, int marker = Marker)
    {
        if (reader is null) throw new ArgumentNullException(nameof(reader));
        if (!IsMarker(marker)) throw new ArgumentOutOfRangeException(nameof(marker), marker, "Not the marker of a weight block.");
        RequireLittleEndian();

        int width = marker == ReleasedMarker ? sizeof(double) : reader.ReadInt32();
        if (width != sizeof(float) && width != sizeof(double))
            throw new InvalidDataException($"The weight block declares an unsupported scalar width of {width} bytes.");
        int chunkCount = reader.ReadInt32();
        if (chunkCount < 0) throw new InvalidDataException($"The weight block declares {chunkCount} chunks.");

        var stream = reader.BaseStream;
        if (stream.CanSeek)
            return StreamedChunks.Validate(reader, width, chunkCount);

        var restored = new List<Tensor<T>>();
        for (int c = 0; c < chunkCount; c++)
        {
            int length = reader.ReadInt32();
            if (length < 0) throw new InvalidDataException($"Weight chunk {c} declares a negative length {length}.");
            restored.Add(DecodeGrowing(reader, width, length, c));
        }

        return restored;
    }

    /// <summary>The validated framing of a block in a seekable stream, decoded one tensor per step.</summary>
    internal sealed class StreamedChunks : IEnumerable<Tensor<T>>
    {
        private readonly BinaryReader _reader;
        private readonly int _width;
        private readonly long[] _offsets;
        private readonly int[] _lengths;
        private readonly long _end;

        private StreamedChunks(BinaryReader reader, int width, long[] offsets, int[] lengths, long end)
        {
            _reader = reader;
            _width = width;
            _offsets = offsets;
            _lengths = lengths;
            _end = end;
        }

        /// <summary>The length of every chunk, in order, known before any value is decoded.</summary>
        internal IReadOnlyList<int> Lengths => _lengths;

        internal static StreamedChunks Validate(BinaryReader reader, int width, int chunkCount)
        {
            var stream = reader.BaseStream;
            long remaining = stream.Length - stream.Position;
            // Every chunk carries at least its four-byte length, so a count the payload cannot hold is refused
            // before the per-chunk arrays below are sized from it.
            if (chunkCount > remaining / sizeof(int))
                throw new InvalidDataException(
                    $"The weight block declares {chunkCount} chunks but only {remaining} bytes remain in the payload.");

            var offsets = new long[chunkCount];
            var lengths = new int[chunkCount];
            for (int c = 0; c < chunkCount; c++)
            {
                int length = reader.ReadInt32();
                if (length < 0) throw new InvalidDataException($"Weight chunk {c} declares a negative length {length}.");
                long bytes = (long)length * width;
                long left = stream.Length - stream.Position;
                if (bytes > left)
                    throw new InvalidDataException(
                        $"Weight chunk {c} declares {length} values ({bytes} bytes) but only {left} bytes remain in the payload.");
                offsets[c] = stream.Position;
                lengths[c] = length;
                stream.Position += bytes;
            }

            return new StreamedChunks(reader, width, offsets, lengths, stream.Position);
        }

        public IEnumerator<Tensor<T>> GetEnumerator()
        {
            var stream = _reader.BaseStream;
            try
            {
                for (int c = 0; c < _lengths.Length; c++)
                {
                    stream.Position = _offsets[c];
                    var values = new T[_lengths[c]];
                    DecodeInto(_reader, _width, values, c);
                    yield return new Tensor<T>(values, new[] { values.Length });
                }
            }
            finally
            {
                stream.Position = _end;
            }
        }

        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }

    private static void EncodeBlock(ReadOnlySpan<T> values, int width, byte[] bytes)
    {
        int count = values.Length;
        if (width == sizeof(float))
        {
#if NET
            if (typeof(T) == typeof(float))
            {
                MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values)),
                    count)).CopyTo(bytes);
                return;
            }
#endif
            using var block = AiDotNetEngine.Current.TensorCast<T, float>(new Tensor<T>(values.ToArray(), new[] { count }));
            MemoryMarshal.AsBytes(block.AsSpan()).CopyTo(bytes);
            return;
        }

#if NET
        if (typeof(T) == typeof(double))
        {
            MemoryMarshal.AsBytes(values.ToDoubleView()).CopyTo(bytes);
            return;
        }
#endif
        using var doubles = AiDotNetEngine.Current.TensorCast<T, double>(new Tensor<T>(values.ToArray(), new[] { count }));
        MemoryMarshal.AsBytes(doubles.AsSpan()).CopyTo(bytes);
    }

    private static void DecodeInto(BinaryReader reader, int width, T[] values, int chunk)
    {
        var bytes = new byte[Math.Min(values.Length, BlockElements) * width];
        for (int start = 0; start < values.Length; start += BlockElements)
        {
            int count = Math.Min(BlockElements, values.Length - start);
            ReadExactly(reader, bytes, count * width, chunk);
            DecodeBlock(new ReadOnlySpan<byte>(bytes, 0, count * width), width, values.AsSpan(start, count));
        }
    }

    private static void DecodeBlock(ReadOnlySpan<byte> source, int width, Span<T> destination)
    {
        int count = destination.Length;
        if (width == sizeof(float))
        {
#if NET
            if (typeof(T) == typeof(float))
            {
                source.CopyTo(MemoryMarshal.AsBytes(MemoryMarshal.CreateSpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, float>(ref MemoryMarshal.GetReference(destination)),
                    count)));
                return;
            }
#endif
            using var block = AiDotNetEngine.Current.TensorCast<float, T>(
                new Tensor<float>(MemoryMarshal.Cast<byte, float>(source).ToArray(), new[] { count }));
            block.AsSpan().CopyTo(destination);
            return;
        }

#if NET
        if (typeof(T) == typeof(double))
        {
            source.CopyTo(MemoryMarshal.AsBytes(destination.ToWritableDoubleView()));
            return;
        }
#endif
        using var doubles = AiDotNetEngine.Current.TensorCast<double, T>(
            new Tensor<double>(MemoryMarshal.Cast<byte, double>(source).ToArray(), new[] { count }));
        doubles.AsSpan().CopyTo(destination);
    }

    // Forward-only input cannot be checked against what remains, so storage grows with the values that actually
    // arrive: a forged length in a truncated payload fails at end of stream instead of allocating it up front.
    private static Tensor<T> DecodeGrowing(BinaryReader reader, int width, int length, int chunk)
    {
        var values = new T[Math.Min(length, BlockElements)];
        var bytes = new byte[Math.Min(length, BlockElements) * width];
        for (int start = 0; start < length; start += BlockElements)
        {
            int count = Math.Min(BlockElements, length - start);
            if (start + count > values.Length)
                Array.Resize(ref values, (int)Math.Min(length, Math.Max((long)start + count, (long)values.Length * 2)));
            ReadExactly(reader, bytes, count * width, chunk);
            DecodeBlock(new ReadOnlySpan<byte>(bytes, 0, count * width), width, values.AsSpan(start, count));
        }

        return new Tensor<T>(values, new[] { length });
    }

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
