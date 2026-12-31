namespace AiDotNet.Helpers;

/// <summary>
/// Provides methods for serializing and deserializing AI model components to and from binary formats.
/// </summary>
/// <typeparam name="T">The numeric type used in the AI models (e.g., double, float, int).</typeparam>
/// <remarks>
/// <b>For Beginners:</b> Serialization is the process of converting complex data structures (like AI models) 
/// into a format that can be easily stored or transmitted. Think of it like saving your game progress 
/// so you can continue later. This helper makes it possible to save trained AI models to disk and 
/// load them back when needed.
/// </remarks>
public static class SerializationHelper<T>
{
    /// <summary>
    /// Provides operations specific to the numeric type being used.
    /// </summary>
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Serializes a decision tree node and its children to a binary format.
    /// </summary>
    /// <param name="node">The decision tree node to serialize.</param>
    /// <param name="writer">The binary writer to write the serialized data to.</param>
    /// <remarks>
    /// <b>For Beginners:</b> This method saves a decision tree (a flowchart-like model that makes decisions) 
    /// to a file. Decision trees are used in AI for classification and regression tasks.
    /// </remarks>
    public static void SerializeNode(DecisionTreeNode<T>? node, BinaryWriter writer)
    {
        // The open nodes are kept here and not on the thread's stack, which a tree without a depth limit can outgrow.
        var pending = new Stack<DecisionTreeNode<T>?>();
        pending.Push(node);
        while (pending.Count > 0)
        {
            var current = pending.Pop();
            writer.Write(current is not null);
            if (current is null) continue;
            writer.Write(current.IsLeaf);
            if (current.IsLeaf)
            {
                writer.Write(Convert.ToDouble(current.Prediction));
                continue;
            }

            writer.Write(current.FeatureIndex);
            writer.Write(Convert.ToDouble(current.SplitValue));
            pending.Push(current.Right);
            pending.Push(current.Left);
        }
    }

    /// <summary>
    /// Deserializes a decision tree node and its children from a binary format.
    /// </summary>
    /// <param name="reader">The binary reader to read the serialized data from.</param>
    /// <returns>The deserialized decision tree node.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method loads a previously saved decision tree from a file,
    /// reconstructing its structure so you can use it to make predictions without retraining.
    /// </remarks>
    public static DecisionTreeNode<T>? DeserializeNode(BinaryReader reader)
    {
        var pending = new Stack<(DecisionTreeNode<T> Parent, bool Left)>();
        var root = Next();
        while (pending.Count > 0)
        {
            var (parent, left) = pending.Pop();
            var child = Next();
            if (left) parent.Left = child;
            else parent.Right = child;
        }

        return root;

        DecisionTreeNode<T>? Next()
        {
            if (!reader.ReadBoolean()) return null;
            var node = new DecisionTreeNode<T> { IsLeaf = reader.ReadBoolean() };
            if (node.IsLeaf)
            {
                node.Prediction = (T)Convert.ChangeType(reader.ReadDouble(), typeof(T));
                return node;
            }

            node.FeatureIndex = reader.ReadInt32();
            node.SplitValue = (T)Convert.ChangeType(reader.ReadDouble(), typeof(T));
            pending.Push((node, false));
            pending.Push((node, true));
            return node;
        }
    }

    /// <summary>
    /// Writes a value of type T to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <param name="value">The value to write.</param>
    /// <exception cref="NotSupportedException">Thrown when the type T is not supported for serialization.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> This method handles writing different types of numbers (like integers or decimals)
    /// to a file in a way that preserves their exact values.
    /// </remarks>
    public static void WriteValue(BinaryWriter writer, T value)
    {
        if (typeof(T) == typeof(double))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, double>(ref value));
        }
        else if (typeof(T) == typeof(float))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, float>(ref value));
        }
        else if (typeof(T) == typeof(decimal))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, decimal>(ref value));
        }
        else if (typeof(T) == typeof(long))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, long>(ref value));
        }
        else if (typeof(T) == typeof(ulong))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, ulong>(ref value));
        }
        else if (typeof(T) == typeof(int))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, int>(ref value));
        }
        else if (typeof(T) == typeof(uint))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, uint>(ref value));
        }
        else if (typeof(T) == typeof(short))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, short>(ref value));
        }
        else if (typeof(T) == typeof(ushort))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, ushort>(ref value));
        }
        else if (typeof(T) == typeof(byte))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, byte>(ref value));
        }
        else if (typeof(T) == typeof(sbyte))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, sbyte>(ref value));
        }
        else if (typeof(T) == typeof(bool))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, bool>(ref value));
        }
        else if (typeof(T) == typeof(char))
        {
            writer.Write(System.Runtime.CompilerServices.Unsafe.As<T, char>(ref value));
        }
        else if (value is Half halfValue)
        {
            // Stored as its float widening, which is exact; ReadValue narrows it back to the same Half.
            writer.Write((float)halfValue);
        }
        else
        {
            throw new NotSupportedException($"Serialization of type {typeof(T)} is not supported.");
        }
    }

    /// <summary>
    /// Reads a value of type T from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <returns>The value read from the binary reader.</returns>
    /// <exception cref="NotSupportedException">Thrown when the type T is not supported for deserialization.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> This method reads different types of numbers from a file and converts them
    /// back to their original form so they can be used in calculations.
    /// </remarks>
    public static T ReadValue(BinaryReader reader)
    {
        if (typeof(T) == typeof(double))
        {
            double v = reader.ReadDouble();
            return System.Runtime.CompilerServices.Unsafe.As<double, T>(ref v);
        }
        else if (typeof(T) == typeof(float))
        {
            float v = reader.ReadSingle();
            return System.Runtime.CompilerServices.Unsafe.As<float, T>(ref v);
        }
        else if (typeof(T) == typeof(decimal))
        {
            decimal v = reader.ReadDecimal();
            return System.Runtime.CompilerServices.Unsafe.As<decimal, T>(ref v);
        }
        else if (typeof(T) == typeof(long))
        {
            long v = reader.ReadInt64();
            return System.Runtime.CompilerServices.Unsafe.As<long, T>(ref v);
        }
        else if (typeof(T) == typeof(ulong))
        {
            ulong v = reader.ReadUInt64();
            return System.Runtime.CompilerServices.Unsafe.As<ulong, T>(ref v);
        }
        else if (typeof(T) == typeof(int))
        {
            int v = reader.ReadInt32();
            return System.Runtime.CompilerServices.Unsafe.As<int, T>(ref v);
        }
        else if (typeof(T) == typeof(uint))
        {
            uint v = reader.ReadUInt32();
            return System.Runtime.CompilerServices.Unsafe.As<uint, T>(ref v);
        }
        else if (typeof(T) == typeof(short))
        {
            short v = reader.ReadInt16();
            return System.Runtime.CompilerServices.Unsafe.As<short, T>(ref v);
        }
        else if (typeof(T) == typeof(ushort))
        {
            ushort v = reader.ReadUInt16();
            return System.Runtime.CompilerServices.Unsafe.As<ushort, T>(ref v);
        }
        else if (typeof(T) == typeof(byte))
        {
            byte v = reader.ReadByte();
            return System.Runtime.CompilerServices.Unsafe.As<byte, T>(ref v);
        }
        else if (typeof(T) == typeof(sbyte))
        {
            sbyte v = reader.ReadSByte();
            return System.Runtime.CompilerServices.Unsafe.As<sbyte, T>(ref v);
        }
        else if (typeof(T) == typeof(bool))
        {
            bool v = reader.ReadBoolean();
            return System.Runtime.CompilerServices.Unsafe.As<bool, T>(ref v);
        }
        else if (typeof(T) == typeof(char))
        {
            char v = reader.ReadChar();
            return System.Runtime.CompilerServices.Unsafe.As<char, T>(ref v);
        }
        else if (typeof(T) == typeof(Half))
        {
            Half v = (Half)reader.ReadSingle();
            return System.Runtime.CompilerServices.Unsafe.As<Half, T>(ref v);
        }
        else
        {
            throw new NotSupportedException($"Deserialization of type {typeof(T)} is not supported.");
        }
    }

    private const int BulkBlockElements = 4096;

    private static int GetNativeElementByteWidth()
    {
        if (typeof(T) == typeof(double)) return sizeof(double);
        if (typeof(T) == typeof(float)) return sizeof(float);
        if (typeof(T) == typeof(decimal)) return sizeof(decimal);
        if (typeof(T) == typeof(long) || typeof(T) == typeof(ulong)) return sizeof(long);
        if (typeof(T) == typeof(int) || typeof(T) == typeof(uint)) return sizeof(int);
        if (typeof(T) == typeof(short) || typeof(T) == typeof(ushort)) return sizeof(short);
        if (typeof(T) == typeof(byte) || typeof(T) == typeof(sbyte) || typeof(T) == typeof(bool)) return sizeof(byte);
        if (typeof(T) == typeof(Half)) return sizeof(float);
        return 0;
    }

    private static void WriteSpanNative(BinaryWriter writer, ReadOnlySpan<T> values)
    {
        if (values.IsEmpty) return;

        if (BitConverter.IsLittleEndian)
        {
#if NET5_0_OR_GREATER
            if (typeof(T) == typeof(float))
            {
                var floats = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(values)),
                    values.Length);
                writer.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(floats));
                return;
            }
            if (typeof(T) == typeof(double))
            {
                var doubles = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(values)),
                    values.Length);
                writer.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(doubles));
                return;
            }
#endif
            if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            {
                int width = typeof(T) == typeof(float) ? sizeof(float) : sizeof(double);
                var block = System.Buffers.ArrayPool<T>.Shared.Rent(BulkBlockElements);
                var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(BulkBlockElements * width);
                try
                {
                    for (int offset = 0; offset < values.Length; offset += BulkBlockElements)
                    {
                        int count = Math.Min(BulkBlockElements, values.Length - offset);
                        values.Slice(offset, count).CopyTo(block);
                        int byteCount = count * width;
                        Buffer.BlockCopy(block, 0, bytes, 0, byteCount);
                        writer.Write(bytes, 0, byteCount);
                    }
                }
                finally
                {
                    System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
                    System.Buffers.ArrayPool<T>.Shared.Return(block);
                }
                return;
            }
        }

        for (int i = 0; i < values.Length; i++)
        {
            WriteValue(writer, values[i]);
        }
    }

    private static void ReadSpanNative(BinaryReader reader, Span<T> destination)
    {
        if (destination.IsEmpty) return;

        if (BitConverter.IsLittleEndian)
        {
#if NET5_0_OR_GREATER
            if (typeof(T) == typeof(float))
            {
                var floats = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(destination)),
                    destination.Length);
                var destBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(floats);
                int offset = 0;
                while (offset < destBytes.Length)
                {
                    int got = reader.Read(destBytes.Slice(offset));
                    if (got <= 0) throw new EndOfStreamException("Unexpected end of stream while reading values.");
                    offset += got;
                }
                return;
            }
            if (typeof(T) == typeof(double))
            {
                var doubles = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(destination)),
                    destination.Length);
                var destBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(doubles);
                int offset = 0;
                while (offset < destBytes.Length)
                {
                    int got = reader.Read(destBytes.Slice(offset));
                    if (got <= 0) throw new EndOfStreamException("Unexpected end of stream while reading values.");
                    offset += got;
                }
                return;
            }
#endif
            if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            {
                int width = typeof(T) == typeof(float) ? sizeof(float) : sizeof(double);
                var block = System.Buffers.ArrayPool<T>.Shared.Rent(BulkBlockElements);
                var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(BulkBlockElements * width);
                try
                {
                    for (int offset = 0; offset < destination.Length; offset += BulkBlockElements)
                    {
                        int count = Math.Min(BulkBlockElements, destination.Length - offset);
                        int byteCount = count * width;
                        for (int read = 0; read < byteCount;)
                        {
                            int got = reader.Read(bytes, read, byteCount - read);
                            if (got <= 0) throw new EndOfStreamException("Unexpected end of stream while reading values.");
                            read += got;
                        }
                        Buffer.BlockCopy(bytes, 0, block, 0, byteCount);
                        block.AsSpan(0, count).CopyTo(destination.Slice(offset, count));
                    }
                }
                finally
                {
                    System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
                    System.Buffers.ArrayPool<T>.Shared.Return(block);
                }
                return;
            }
        }

        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = ReadValue(reader);
        }
    }

    private static void WriteSpanAsDoubles(BinaryWriter writer, ReadOnlySpan<T> values)
    {
        if (values.IsEmpty) return;

        if (BitConverter.IsLittleEndian)
        {
#if NET5_0_OR_GREATER
            if (typeof(T) == typeof(double))
            {
                var doubles = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(values)),
                    values.Length);
                writer.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(doubles));
                return;
            }
#endif
            if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            {
                var block = System.Buffers.ArrayPool<T>.Shared.Rent(BulkBlockElements);
                var doubles = System.Buffers.ArrayPool<double>.Shared.Rent(BulkBlockElements);
                var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(BulkBlockElements * sizeof(double));
                try
                {
                    for (int offset = 0; offset < values.Length; offset += BulkBlockElements)
                    {
                        int count = Math.Min(BulkBlockElements, values.Length - offset);
                        values.Slice(offset, count).CopyTo(block);
                        int byteCount = count * sizeof(double);
                        if ((object)block is float[] floats)
                        {
                            for (int i = 0; i < count; i++) doubles[i] = floats[i];
                            Buffer.BlockCopy(doubles, 0, bytes, 0, byteCount);
                        }
                        else
                        {
                            Buffer.BlockCopy(block, 0, bytes, 0, byteCount);
                        }
                        writer.Write(bytes, 0, byteCount);
                    }
                }
                finally
                {
                    System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
                    System.Buffers.ArrayPool<double>.Shared.Return(doubles);
                    System.Buffers.ArrayPool<T>.Shared.Return(block);
                }
                return;
            }
        }

        for (int i = 0; i < values.Length; i++)
        {
            writer.Write(Convert.ToDouble(values[i]));
        }
    }

    [AiDotNet.Attributes.ScalarKernel("Fallback for non-float/double T or big-endian hosts")]
    private static void ReadSpanFromDoubles(BinaryReader reader, Span<T> destination)
    {
        if (destination.IsEmpty) return;

        if (BitConverter.IsLittleEndian)
        {
#if NET5_0_OR_GREATER
            if (typeof(T) == typeof(double))
            {
                var doubles = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(destination)),
                    destination.Length);
                var destBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(doubles);
                int offset = 0;
                while (offset < destBytes.Length)
                {
                    int got = reader.Read(destBytes.Slice(offset));
                    if (got <= 0) throw new EndOfStreamException("Unexpected end of stream while reading values.");
                    offset += got;
                }
                return;
            }
#endif
            if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            {
                var block = System.Buffers.ArrayPool<T>.Shared.Rent(BulkBlockElements);
                var doubles = System.Buffers.ArrayPool<double>.Shared.Rent(BulkBlockElements);
                var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(BulkBlockElements * sizeof(double));
                try
                {
                    for (int offset = 0; offset < destination.Length; offset += BulkBlockElements)
                    {
                        int count = Math.Min(BulkBlockElements, destination.Length - offset);
                        int byteCount = count * sizeof(double);
                        for (int read = 0; read < byteCount;)
                        {
                            int got = reader.Read(bytes, read, byteCount - read);
                            if (got <= 0) throw new EndOfStreamException("Unexpected end of stream while reading values.");
                            read += got;
                        }
                        if ((object)block is float[] floats)
                        {
                            Buffer.BlockCopy(bytes, 0, doubles, 0, byteCount);
                            for (int i = 0; i < count; i++) floats[i] = (float)doubles[i];
                        }
                        else
                        {
                            Buffer.BlockCopy(bytes, 0, block, 0, byteCount);
                        }
                        block.AsSpan(0, count).CopyTo(destination.Slice(offset, count));
                    }
                }
                finally
                {
                    System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
                    System.Buffers.ArrayPool<double>.Shared.Return(doubles);
                    System.Buffers.ArrayPool<T>.Shared.Return(block);
                }
                return;
            }
        }

        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = _numOps.FromDouble(reader.ReadDouble());
        }
    }

    /// <summary>
    /// Serializes a matrix to a binary format.
    /// </summary>
    /// <param name="writer">The binary writer to write the serialized data to.</param>
    /// <param name="matrix">The matrix to serialize.</param>
    /// <remarks>
    /// <b>For Beginners:</b> A matrix is a rectangular grid of numbers used in many AI algorithms.
    /// This method saves that grid to a file so you can use it later.
    /// </remarks>
    public static void SerializeMatrix(BinaryWriter writer, Matrix<T> matrix)
    {
        writer.Write(matrix.Rows);
        writer.Write(matrix.Columns);
        WriteSpanAsDoubles(writer, matrix.AsSpan());
    }

    /// <summary>
    /// Deserializes a matrix from a binary format with expected dimensions.
    /// </summary>
    /// <param name="reader">The binary reader to read the serialized data from.</param>
    /// <param name="rows">The expected number of rows in the matrix.</param>
    /// <param name="columns">The expected number of columns in the matrix.</param>
    /// <returns>The deserialized matrix.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the stored matrix dimensions do not match the expected dimensions.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> This method loads a previously saved matrix from a file, but checks that
    /// it has the size you expect. This is important because AI algorithms need matrices of specific sizes.
    /// </remarks>
    public static Matrix<T> DeserializeMatrix(BinaryReader reader, int rows, int columns)
    {
        int storedRows = reader.ReadInt32();
        int storedColumns = reader.ReadInt32();

        if (storedRows != rows || storedColumns != columns)
        {
            throw new InvalidOperationException("Stored matrix dimensions do not match expected dimensions.");
        }

        Matrix<T> matrix = new Matrix<T>(rows, columns);
        ReadSpanFromDoubles(reader, matrix.AsWritableSpan());

        return matrix;
    }

    /// <summary>
    /// Serializes a matrix to a byte array.
    /// </summary>
    /// <param name="matrix">The matrix to serialize.</param>
    /// <returns>A byte array containing the serialized matrix.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method converts a matrix (grid of numbers) into a compact format
    /// that can be easily stored in memory or in a database.
    /// </remarks>
    public static byte[] SerializeMatrix(Matrix<T> matrix)
    {
        int elemWidth = GetNativeElementByteWidth();
        if (elemWidth > 0)
        {
            long exactBytes = (2L * sizeof(int)) + ((long)matrix.Rows * matrix.Columns * elemWidth);
            if (exactBytes <= int.MaxValue)
            {
                byte[] buffer = new byte[(int)exactBytes];
                using var msExact = new MemoryStream(buffer, writable: true);
                using var writerExact = new BinaryWriter(msExact);
                writerExact.Write(matrix.Rows);
                writerExact.Write(matrix.Columns);
                WriteSpanNative(writerExact, matrix.AsSpan());
                return buffer;
            }
        }

        using MemoryStream ms = new MemoryStream();
        using BinaryWriter writer = new BinaryWriter(ms);

        writer.Write(matrix.Rows);
        writer.Write(matrix.Columns);
        WriteSpanNative(writer, matrix.AsSpan());

        return ms.ToArray();
    }

    /// <summary>
    /// Deserializes a matrix from a binary reader without specifying expected dimensions.
    /// </summary>
    /// <param name="reader">The binary reader to read the serialized data from.</param>
    /// <returns>The deserialized matrix with dimensions read from the binary data.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method loads a matrix (grid of numbers) from a file without needing to know
    /// its size in advance. The size information is stored in the file itself.
    /// </remarks>
    public static Matrix<T> DeserializeMatrix(BinaryReader reader)
    {
        int rows = reader.ReadInt32();
        int columns = reader.ReadInt32();
        Matrix<T> matrix = new Matrix<T>(rows, columns);
        ReadSpanNative(reader, matrix.AsWritableSpan());

        return matrix;
    }

    /// <summary>
    /// Deserializes a matrix from a byte array.
    /// </summary>
    /// <param name="data">The byte array containing the serialized matrix.</param>
    /// <returns>The deserialized matrix.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method converts a compact byte representation (which might have been
    /// stored in a database or received over a network) back into a usable matrix for AI calculations.
    /// </remarks>
    public static Matrix<T> DeserializeMatrix(byte[] data)
    {
        using MemoryStream ms = new MemoryStream(data, writable: false);
        using BinaryReader reader = new BinaryReader(ms);

        int rows = reader.ReadInt32();
        int columns = reader.ReadInt32();
        Matrix<T> matrix = new Matrix<T>(rows, columns);
        ReadSpanNative(reader, matrix.AsWritableSpan());

        return matrix;
    }

    /// <summary>
    /// Serializes a tensor to a binary stream.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <param name="tensor">The tensor to serialize.</param>
    /// <remarks>
    /// <para>
    /// This helper method writes a tensor's shape and values to a binary stream. It first writes the rank (number
    /// of dimensions), then each dimension size, and finally all the tensor values as doubles.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves a tensor's structure and values to a file.
    /// 
    /// When saving a tensor:
    /// - First, it saves how many dimensions the tensor has (its rank)
    /// - Then, it saves the size of each dimension
    /// - Finally, it saves all the actual values
    /// 
    /// This format ensures that when loading, the tensor can be reconstructed
    /// with exactly the same shape and values.
    /// </para>
    /// </remarks>
    public static void SerializeTensor(BinaryWriter writer, Tensor<T> tensor)
    {
        writer.Write(tensor.Shape.Length);
        foreach (var dim in tensor._shape)
        {
            writer.Write(dim);
        }

        WriteSpanAsDoubles(writer, tensor.AsSpan());
    }

    /// <summary>
    /// Serializes a vector to a binary format.
    /// </summary>
    /// <param name="writer">The binary writer to write the serialized data to.</param>
    /// <param name="vector">The vector to serialize.</param>
    /// <remarks>
    /// <b>For Beginners:</b> A vector is a one-dimensional array of numbers, like a single row or column
    /// of data. This method saves that list of numbers to a file so you can use it later.
    /// Vectors are commonly used in AI to represent features or weights.
    /// </remarks>
    public static void SerializeVector(BinaryWriter writer, Vector<T> vector)
    {
        writer.Write(vector.Length);
        // Use the type-specific WriteSpanNative/WriteValue so this writer-based serialize is the
        // exact inverse of DeserializeVector(reader)/(reader, length).
        WriteSpanNative(writer, vector.AsSpan());
    }

    /// <summary>
    /// Deserializes a vector from a binary format with an expected length.
    /// </summary>
    /// <param name="reader">The binary reader to read the serialized data from.</param>
    /// <param name="length">The expected length of the vector.</param>
    /// <returns>The deserialized vector.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the stored vector length does not match the expected length.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> This method loads a previously saved vector (list of numbers) from a file,
    /// but checks that it has the length you expect. This is important because AI algorithms often
    /// need vectors of specific lengths to work correctly.
    /// </remarks>
    public static Vector<T> DeserializeVector(BinaryReader reader, int length)
    {
        int storedLength = reader.ReadInt32();

        if (storedLength != length)
        {
            throw new InvalidOperationException("Stored vector length does not match expected length.");
        }

        Vector<T> vector = new Vector<T>(length);
        ReadSpanNative(reader, vector.AsWritableSpan());

        return vector;
    }

    /// <summary>
    /// Deserializes a tensor from a binary stream.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <returns>The deserialized tensor.</returns>
    /// <remarks>
    /// <para>
    /// This helper method reads a tensor's shape and values from a binary stream. It first reads the rank (number
    /// of dimensions), then each dimension size, creates a tensor with that shape, and finally reads all the values.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads a tensor's structure and values from a file.
    /// 
    /// When loading a tensor:
    /// - First, it reads how many dimensions the tensor has
    /// - Then, it reads the size of each dimension
    /// - It creates a new tensor with that shape
    /// - Finally, it reads all the values and fills the tensor
    /// 
    /// This process reverses the serialization process, reconstructing the tensor
    /// exactly as it was when saved.
    /// </para>
    /// </remarks>
    public static Tensor<T> DeserializeTensor(BinaryReader reader)
    {
        int rank = reader.ReadInt32();
        int[] shape = new int[rank];
        for (int i = 0; i < rank; i++)
        {
            shape[i] = reader.ReadInt32();
        }

        var tensor = new Tensor<T>(shape);
        ReadSpanFromDoubles(reader, tensor.AsWritableSpan());

        return tensor;
    }

    /// <summary>
    /// Deserializes a vector from a binary reader without specifying expected length.
    /// </summary>
    /// <param name="reader">The binary reader to read the serialized data from.</param>
    /// <returns>The deserialized vector with length read from the binary data.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method loads a vector (list of numbers) from a file without needing to know
    /// its length in advance. The length information is stored in the file itself.
    /// </remarks>
    public static Vector<T> DeserializeVector(BinaryReader reader)
    {
        int length = reader.ReadInt32();
        var vector = new Vector<T>(length);
        ReadSpanNative(reader, vector.AsWritableSpan());
        return vector;
    }

    /// <summary>
    /// Serializes a vector to a byte array.
    /// </summary>
    /// <param name="vector">The vector to serialize.</param>
    /// <returns>A byte array containing the serialized vector.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method converts a vector (list of numbers) into a compact format
    /// that can be easily stored in memory or in a database. This is useful when you want to
    /// save trained model parameters for later use without retraining.
    /// </remarks>
    public static byte[] SerializeVector(Vector<T> vector)
    {
        int elemWidth = GetNativeElementByteWidth();
        if (elemWidth > 0)
        {
            long exactBytes = sizeof(int) + ((long)vector.Length * elemWidth);
            if (exactBytes <= int.MaxValue)
            {
                byte[] buffer = new byte[(int)exactBytes];
                using var msExact = new MemoryStream(buffer, writable: true);
                using var writerExact = new BinaryWriter(msExact);
                writerExact.Write(vector.Length);
                WriteSpanNative(writerExact, vector.AsSpan());
                return buffer;
            }
        }

        using MemoryStream ms = new MemoryStream();
        using BinaryWriter writer = new BinaryWriter(ms);

        writer.Write(vector.Length);
        WriteSpanNative(writer, vector.AsSpan());

        return ms.ToArray();
    }

    /// <summary>
    /// Deserializes a vector from a byte array.
    /// </summary>
    /// <param name="data">The byte array containing the serialized vector.</param>
    /// <returns>The deserialized vector.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method converts a compact byte representation (which might have been
    /// stored in a database or received over a network) back into a usable vector for AI calculations.
    /// Vectors are essential in many AI algorithms for representing features, weights, or predictions.
    /// </remarks>
    public static Vector<T> DeserializeVector(byte[] data)
    {
        using MemoryStream ms = new MemoryStream(data, writable: false);
        using BinaryReader reader = new BinaryReader(ms);

        int length = reader.ReadInt32();
        var vector = new Vector<T>(length);
        ReadSpanNative(reader, vector.AsWritableSpan());
        return vector;
    }

    /// <summary>
    /// Serializes an interface instance by writing its type name to a BinaryWriter.
    /// </summary>
    /// <typeparam name="TInterface">The interface type to serialize.</typeparam>
    /// <param name="writer">The BinaryWriter to write the type name to.</param>
    /// <param name="instance">The interface instance to serialize.</param>
    /// <remarks>
    /// <para>
    /// This method writes the full name of the concrete type implementing the interface.
    /// If the instance is null, it writes an empty string.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves information about a specific part of your network.
    /// 
    /// It writes:
    /// - The name of the actual type used (if there is one)
    /// - An empty string if no specific type is used
    /// 
    /// This allows you to recreate the exact same setup when you load the network later.
    /// </para>
    /// </remarks>
    public static void SerializeInterface<TInterface>(BinaryWriter writer, TInterface? instance) where TInterface : class
    {
        writer.Write(instance?.GetType().FullName ?? string.Empty);
    }
}
