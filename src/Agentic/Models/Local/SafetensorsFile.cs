using System.IO;

namespace AiDotNet.Agentic.Models.Local;

/// <summary>
/// A parsed safetensors file: the tensor table of contents plus access to each tensor's raw bytes and a
/// conversion to <see cref="double"/> values. This is the format-level loading primitive; mapping the loaded
/// tensors onto a specific network's layers is architecture-specific.
/// </summary>
/// <remarks>
/// <para>
/// Supports the common float dtypes <c>F64</c>, <c>F32</c>, and <c>F16</c> for value conversion; other dtypes
/// are still listed and their raw bytes are accessible. Values are read little-endian (the safetensors
/// convention).
/// </para>
/// <para>
/// The file may be backed by an in-memory byte array or by a seekable stream
/// (see <see cref="SafetensorsReader.Read(Stream)"/>). When stream-backed, tensor bytes are read on demand —
/// the stream must remain open for the lifetime of this instance, and concurrent reads are serialized
/// internally.
/// </para>
/// <para><b>For Beginners:</b> The opened file. Ask it which tensors it has, get their shapes, and read any
/// one as an array of numbers — the raw material for loading pretrained weights into a model.
/// </para>
/// </remarks>
public sealed class SafetensorsFile : INamedTensorSource
{
    private readonly byte[]? _data;
    private readonly Stream? _stream;
    private readonly object _streamGate = new();
    private readonly long _dataStart;
    private readonly long _payloadLength;
    private readonly Dictionary<string, SafetensorsTensor> _byName;

    internal SafetensorsFile(byte[] data, long dataStart, IReadOnlyList<SafetensorsTensor> tensors)
        : this(tensors)
    {
        _data = data;
        _dataStart = dataStart;
        _payloadLength = data.Length - dataStart;
    }

    internal SafetensorsFile(Stream stream, long dataStart, IReadOnlyList<SafetensorsTensor> tensors)
        : this(tensors)
    {
        _stream = stream;
        _dataStart = dataStart;
        _payloadLength = stream.Length - dataStart;
    }

    private SafetensorsFile(IReadOnlyList<SafetensorsTensor> tensors)
    {
        Tensors = tensors;
        _byName = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        foreach (var tensor in tensors)
        {
            _byName[tensor.Name] = tensor;
        }
    }

    /// <summary>Gets the tensors in the file.</summary>
    public IReadOnlyList<SafetensorsTensor> Tensors { get; }

    /// <summary>Gets the names of all tensors.</summary>
    public IReadOnlyCollection<string> Names => _byName.Keys;

    /// <inheritdoc/>
    public IReadOnlyCollection<string> TensorNames => _byName.Keys;

    /// <summary>Returns the descriptor for a tensor, or <c>null</c> when not present.</summary>
    /// <param name="name">The tensor name.</param>
    public SafetensorsTensor? Get(string name) => _byName.TryGetValue(name, out var tensor) ? tensor : null;

    /// <summary>
    /// Copies a tensor's raw bytes.
    /// </summary>
    /// <param name="name">The tensor name.</param>
    /// <returns>The raw little-endian bytes.</returns>
    /// <exception cref="ArgumentException">Thrown when the tensor is unknown.</exception>
    /// <exception cref="InvalidDataException">Thrown when the tensor's byte range lies outside the payload.</exception>
    public byte[] GetRawBytes(string name) => ReadTensorBytes(Require(name));

    /// <summary>
    /// Reads a tensor's values as <see cref="double"/> (supports F64, F32, F16).
    /// </summary>
    /// <param name="name">The tensor name.</param>
    /// <returns>The tensor values in row-major order.</returns>
    /// <exception cref="ArgumentException">Thrown when the tensor is unknown.</exception>
    /// <exception cref="NotSupportedException">Thrown when the dtype is not a supported float type.</exception>
    /// <exception cref="InvalidDataException">
    /// Thrown when the tensor's byte range lies outside the payload or is not a whole multiple of the dtype's
    /// element size.
    /// </exception>
    public double[] ReadAsDouble(string name)
    {
        var tensor = Require(name);

        switch (tensor.DataType)
        {
            case "F64":
            {
                var bytes = ReadTensorBytes(tensor, elementSize: 8);
                var count = bytes.Length / 8;
                var result = new double[count];
                for (var i = 0; i < count; i++)
                {
                    result[i] = BitConverter.ToDouble(bytes, i * 8);
                }

                return result;
            }

            case "F32":
            {
                var bytes = ReadTensorBytes(tensor, elementSize: 4);
                var count = bytes.Length / 4;
                var result = new double[count];
                for (var i = 0; i < count; i++)
                {
                    result[i] = BitConverter.ToSingle(bytes, i * 4);
                }

                return result;
            }

            case "F16":
            {
                var bytes = ReadTensorBytes(tensor, elementSize: 2);
                var count = bytes.Length / 2;
                var result = new double[count];
                for (var i = 0; i < count; i++)
                {
                    var bits = BitConverter.ToUInt16(bytes, i * 2);
                    result[i] = HalfToFloat(bits);
                }

                return result;
            }

            case "BF16":
            {
                // bfloat16 is the top 16 bits of an IEEE-754 float32; widening to
                // float32 is a left shift by 16 (the low mantissa bits become zero).
                var bytes = ReadTensorBytes(tensor, elementSize: 2);
                var count = bytes.Length / 2;
                var result = new double[count];
                for (var i = 0; i < count; i++)
                {
                    var bits = BitConverter.ToUInt16(bytes, i * 2);
                    result[i] = BFloat16ToFloat(bits);
                }

                return result;
            }

            default:
                throw new NotSupportedException(
                    $"Reading dtype '{tensor.DataType}' as double is not supported; use GetRawBytes for raw access.");
        }
    }

    /// <summary>
    /// Reads elements <c>[elementOffset, elementOffset + count)</c> of a float tensor (F64, F32, F16, BF16, row-major) as
    /// <see cref="double"/>, reading only that window of the payload. A caller that needs one slice of a tensor too large
    /// for a single array (a fused multi-gigabyte expert bank) reads just the slice.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The window lies outside the tensor.</exception>
    /// <exception cref="NotSupportedException">The dtype is not a supported float type.</exception>
    /// <exception cref="InvalidDataException">The tensor's byte range is outside the payload or not whole elements.</exception>
    internal double[] ReadAsDouble(string name, long elementOffset, int count)
    {
        var tensor = Require(name);
        int size = tensor.DataType switch
        {
            "F64" => 8,
            "F32" => 4,
            "F16" => 2,
            "BF16" => 2,
            _ => throw new NotSupportedException(
                $"Reading dtype '{tensor.DataType}' as double is not supported; use GetRawBytes for raw access."),
        };
        if (tensor.EndByte > _payloadLength)
            throw new InvalidDataException($"Tensor '{tensor.Name}' has a byte range outside the file payload.");
        if (tensor.ByteLength % size != 0)
            throw new InvalidDataException(
                $"Tensor '{tensor.Name}' has byte length {tensor.ByteLength}, which is not a whole multiple " +
                $"of the {size}-byte '{tensor.DataType}' element size.");
        long total = tensor.ByteLength / size;
        if (elementOffset < 0 || count < 0 || elementOffset > total - count)
            throw new ArgumentOutOfRangeException(nameof(elementOffset),
                $"Elements [{elementOffset}, {elementOffset + count}) lie outside tensor '{tensor.Name}' of {total} elements.");

        var bytes = ReadPayloadBytes(tensor, _dataStart + tensor.BeginByte + elementOffset * size, checked(count * size));
        var result = new double[count];
        switch (size)
        {
            case 8: for (int i = 0; i < count; i++) result[i] = BitConverter.ToDouble(bytes, i * 8); break;
            case 4: for (int i = 0; i < count; i++) result[i] = BitConverter.ToSingle(bytes, i * 4); break;
            default:
                if (tensor.DataType == "F16")
                    for (int i = 0; i < count; i++) result[i] = HalfToFloat(BitConverter.ToUInt16(bytes, i * 2));
                else
                    for (int i = 0; i < count; i++) result[i] = BFloat16ToFloat(BitConverter.ToUInt16(bytes, i * 2));
                break;
        }
        return result;
    }

    // Reads `length` bytes at absolute position `start` of the backing data (already validated against the payload).
    private byte[] ReadPayloadBytes(SafetensorsTensor tensor, long start, int length)
    {
        var result = new byte[length];
        if (_data is { } data)
        {
            Array.Copy(data, checked((int)start), result, 0, length);
            return result;
        }

        if (_stream is { } stream)
        {
            lock (_streamGate)
            {
                stream.Seek(start, SeekOrigin.Begin);
                var read = 0;
                while (read < length)
                {
                    var n = stream.Read(result, read, length - read);
                    if (n <= 0)
                        throw new InvalidDataException(
                            $"safetensors stream ended before tensor '{tensor.Name}' was fully read.");
                    read += n;
                }
            }
            return result;
        }

        throw new InvalidOperationException("The safetensors file has no backing data source.");
    }

    /// <summary>Receives one decoded run of a tensor's values: the index of the run's first element and the values.</summary>
    internal delegate void DecodedChunk(int offset, ReadOnlySpan<double> values);

    /// <summary>
    /// Decodes a float tensor (F64, F32, F16, BF16) in row-major order through a small reused buffer, handing each run of
    /// values to <paramref name="sink"/>. Unlike <see cref="ReadAsDouble"/>, nothing the size of the tensor is allocated, so
    /// a loader can copy a multi-gigabyte checkpoint straight into its own storage.
    /// </summary>
    internal void Decode(string name, DecodedChunk sink)
    {
        Guard.NotNull(sink);
        var tensor = Require(name);
        int elementSize = tensor.DataType switch
        {
            "F64" => 8,
            "F32" => 4,
            "F16" or "BF16" => 2,
            _ => throw new NotSupportedException($"Decoding dtype '{tensor.DataType}' is not supported; use GetRawBytes for raw access."),
        };
        if (tensor.EndByte > _payloadLength)
            throw new InvalidDataException($"Tensor '{tensor.Name}' has a byte range outside the file payload.");
        if (tensor.ByteLength % elementSize != 0)
            throw new InvalidDataException(
                $"Tensor '{tensor.Name}' has byte length {tensor.ByteLength}, which is not a whole multiple of the {elementSize}-byte '{tensor.DataType}' element size.");

        int kind = tensor.DataType switch { "F64" => 0, "F32" => 1, "F16" => 2, _ => 3 };
        long total = tensor.ByteLength / elementSize;
        const int ChunkElements = 1 << 16;
        var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(ChunkElements * elementSize);
        var values = System.Buffers.ArrayPool<double>.Shared.Rent(ChunkElements);
        try
        {
            lock (_streamGate)
            {
                if (_data is null && _stream is null) throw new InvalidOperationException("The safetensors file has no backing data source.");
                long position = _dataStart + tensor.BeginByte;
                if (_stream is { } stream) stream.Seek(position, SeekOrigin.Begin);
                for (long done = 0; done < total;)
                {
                    int count = (int)Math.Min(ChunkElements, total - done);
                    int byteCount = count * elementSize;
                    if (_data is { } data)
                    {
                        Array.Copy(data, position + done * elementSize, bytes, 0, byteCount);
                    }
                    else
                    {
                        for (int read = 0; read < byteCount;)
                        {
                            int n = _stream!.Read(bytes, read, byteCount - read);
                            if (n <= 0) throw new InvalidDataException($"safetensors stream ended before tensor '{tensor.Name}' was fully read.");
                            read += n;
                        }
                    }
                    switch (kind)
                    {
                        case 0: for (int i = 0; i < count; i++) values[i] = BitConverter.ToDouble(bytes, i * 8); break;
                        case 1: for (int i = 0; i < count; i++) values[i] = BitConverter.ToSingle(bytes, i * 4); break;
                        case 2: for (int i = 0; i < count; i++) values[i] = HalfToFloat(BitConverter.ToUInt16(bytes, i * 2)); break;
                        default: for (int i = 0; i < count; i++) values[i] = BFloat16ToFloat(BitConverter.ToUInt16(bytes, i * 2)); break;
                    }
                    sink(checked((int)done), new ReadOnlySpan<double>(values, 0, count));
                    done += count;
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
            System.Buffers.ArrayPool<double>.Shared.Return(values);
        }
    }

    /// <summary>Receives one decoded run of a tensor's values as float: the index of the run's first element and the values.</summary>
    internal delegate void DecodedFloatChunk(int offset, ReadOnlySpan<float> values);

    /// <summary>
    /// <see cref="Decode"/> straight to float: bf16 widens by a 16-bit shift and F32 is copied, with no per-element
    /// double conversion or allocation (the double path widened each bf16 value through a fresh byte array). Values equal
    /// the double path's narrowed to float, bit for bit, for every finite and infinite input.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Checkpoint decode at load: F64/F16 bit conversions to float; bf16 widening is vectorized on net8+.")]
    internal void DecodeFloat(string name, DecodedFloatChunk sink)
    {
        Guard.NotNull(sink);
        var tensor = Require(name);
        int elementSize = tensor.DataType switch
        {
            "F64" => 8,
            "F32" => 4,
            "F16" or "BF16" => 2,
            _ => throw new NotSupportedException($"Decoding dtype '{tensor.DataType}' is not supported; use GetRawBytes for raw access."),
        };
        if (tensor.EndByte > _payloadLength)
            throw new InvalidDataException($"Tensor '{tensor.Name}' has a byte range outside the file payload.");
        if (tensor.ByteLength % elementSize != 0)
            throw new InvalidDataException(
                $"Tensor '{tensor.Name}' has byte length {tensor.ByteLength}, which is not a whole multiple of the {elementSize}-byte '{tensor.DataType}' element size.");

        int kind = tensor.DataType switch { "F64" => 0, "F32" => 1, "F16" => 2, _ => 3 };
        long total = tensor.ByteLength / elementSize;
        const int ChunkElements = 1 << 16;
        var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(ChunkElements * elementSize);
        var values = System.Buffers.ArrayPool<float>.Shared.Rent(ChunkElements);
        try
        {
            lock (_streamGate)
            {
                if (_data is null && _stream is null) throw new InvalidOperationException("The safetensors file has no backing data source.");
                long position = _dataStart + tensor.BeginByte;
                var stream = _stream;
                if (stream is not null) stream.Seek(position, SeekOrigin.Begin);
                for (long done = 0; done < total;)
                {
                    int count = (int)Math.Min(ChunkElements, total - done);
                    int byteCount = count * elementSize;
                    if (_data is { } data)
                    {
                        Array.Copy(data, position + done * elementSize, bytes, 0, byteCount);
                    }
                    else if (stream is not null)
                    {
                        for (int read = 0; read < byteCount;)
                        {
                            int n = stream.Read(bytes, read, byteCount - read);
                            if (n <= 0) throw new InvalidDataException($"safetensors stream ended before tensor '{tensor.Name}' was fully read.");
                            read += n;
                        }
                    }
                    var src = new ReadOnlySpan<byte>(bytes, 0, byteCount);
                    var dst = new Span<float>(values, 0, count);
                    switch (kind)
                    {
                        case 0:
                            for (int i = 0; i < count; i++) dst[i] = (float)BitConverter.ToDouble(bytes, i * 8);
                            break;
                        case 1:
                            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(src).CopyTo(dst);
                            break;
                        case 2:
                            for (int i = 0; i < count; i++) dst[i] = HalfToFloat(BitConverter.ToUInt16(bytes, i * 2));
                            break;
                        default:
                            WidenBf16(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(src), dst);
                            break;
                    }
                    sink(checked((int)done), dst);
                    done += count;
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
            System.Buffers.ArrayPool<float>.Shared.Return(values);
        }
    }

    /// <summary>Widens bf16 values (the top half of an IEEE-754 float32) to float by a 16-bit left shift each.</summary>
    [AiDotNet.Attributes.ScalarKernel("bf16 to float widening at checkpoint load (a bit shift per value; vectorized on net8+).")]
    internal static void WidenBf16(ReadOnlySpan<ushort> bf16, Span<float> destination)
    {
        if (destination.Length < bf16.Length)
            throw new ArgumentException("Destination is shorter than the source.", nameof(destination));
        var bits = System.Runtime.InteropServices.MemoryMarshal.Cast<float, uint>(destination);
        int i = 0;
#if NET8_0_OR_GREATER
        int lanes = System.Numerics.Vector<ushort>.Count;
        int half = System.Numerics.Vector<uint>.Count;
        for (; i + lanes <= bf16.Length; i += lanes)
        {
            System.Numerics.Vector.Widen(new System.Numerics.Vector<ushort>(bf16.Slice(i, lanes)), out var lo, out var hi);
            System.Numerics.Vector.ShiftLeft(lo, 16).CopyTo(bits.Slice(i));
            System.Numerics.Vector.ShiftLeft(hi, 16).CopyTo(bits.Slice(i + half));
        }
#endif
        for (; i < bf16.Length; i++) bits[i] = (uint)bf16[i] << 16;
    }

    private SafetensorsTensor Require(string name)
    {
        Guard.NotNull(name);
        if (_byName.TryGetValue(name, out var tensor))
        {
            return tensor;
        }

        throw new ArgumentException($"Tensor '{name}' is not present in the safetensors file.", nameof(name));
    }

    /// <summary>
    /// Centralized span validation + read: every raw/decode path goes through here, so no code touches the
    /// backing data with unvalidated metadata-derived offsets.
    /// </summary>
    private byte[] ReadTensorBytes(SafetensorsTensor tensor, int? elementSize = null)
    {
        // Bounds: the descriptor's byte range must lie entirely inside the
        // payload (descriptors guarantee begin >= 0 and end >= begin).
        if (tensor.EndByte > _payloadLength)
        {
            throw new InvalidDataException(
                $"Tensor '{tensor.Name}' has a byte range outside the file payload.");
        }

        // Alignment: a decode caller's element size must evenly divide the
        // byte length, or the trailing partial element would be fabricated.
        if (elementSize is { } size && tensor.ByteLength % size != 0)
        {
            throw new InvalidDataException(
                $"Tensor '{tensor.Name}' has byte length {tensor.ByteLength}, which is not a whole multiple " +
                $"of the {size}-byte '{tensor.DataType}' element size.");
        }

        var length = checked((int)tensor.ByteLength);
        var result = new byte[length];

        if (_data is { } data)
        {
            Array.Copy(data, checked((int)(_dataStart + tensor.BeginByte)), result, 0, length);
            return result;
        }

        // Stream-backed: serialize Seek+Read so concurrent tensor reads do not
        // interleave their positioning.
        if (_stream is { } stream)
        {
            lock (_streamGate)
            {
                stream.Seek(_dataStart + tensor.BeginByte, SeekOrigin.Begin);
                var read = 0;
                while (read < length)
                {
                    var n = stream.Read(result, read, length - read);
                    if (n <= 0)
                    {
                        throw new InvalidDataException(
                            $"safetensors stream ended before tensor '{tensor.Name}' was fully read.");
                    }

                    read += n;
                }
            }

            return result;
        }

        throw new InvalidOperationException("The safetensors file has no backing data source.");
    }

    // IEEE 754 half-precision (binary16) to single-precision.
    private static float HalfToFloat(ushort half)
    {
        var sign = (half >> 15) & 0x1;
        var exponent = (half >> 10) & 0x1F;
        var mantissa = half & 0x3FF;

        double value;
        if (exponent == 0)
        {
            value = mantissa * Math.Pow(2, -24);
        }
        else if (exponent == 0x1F)
        {
            value = mantissa == 0 ? double.PositiveInfinity : double.NaN;
        }
        else
        {
            value = (1 + (mantissa / 1024.0)) * Math.Pow(2, exponent - 15);
        }

        return (float)(sign == 1 ? -value : value);
    }

    // bfloat16 (binary16-with-float32-exponent) to single-precision: the value is
    // the top 16 bits of a float32, so re-widen by shifting the bits left by 16.
    private static float BFloat16ToFloat(ushort bfloat16)
    {
        uint f32Bits = (uint)bfloat16 << 16;
        // BitConverter.Int32BitsToSingle is unavailable on net471; go through bytes.
        return BitConverter.ToSingle(BitConverter.GetBytes(f32Bits), 0);
    }
}
