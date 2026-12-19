using System.Runtime.InteropServices;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.Interfaces;

namespace AiDotNet.ModelLoading;

/// <summary>
/// Loads model weights from SafeTensors format files.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SafeTensors is a format developed by Hugging Face for storing model tensors safely.
/// It's the standard format for Stable Diffusion and other modern ML models.
/// </para>
/// <para>
/// <b>For Beginners:</b> SafeTensors is like a special container for AI model weights.
///
/// Why SafeTensors instead of pickle files?
/// - Safe: Cannot execute arbitrary code (unlike pickle)
/// - Fast: Memory-mapped loading for quick access
/// - Simple: Just tensors and their metadata
///
/// This loader reads SafeTensors files and converts them to our Tensor format
/// so we can use pretrained weights from HuggingFace and other sources.
///
/// File structure:
/// ```
/// [8 bytes: header length]
/// [JSON header: tensor metadata]
/// [tensor data: raw bytes]
/// ```
/// </para>
/// </remarks>
public class SafeTensorsLoader<T>
{
    /// <summary>
    /// Provides numeric operations for the specific type T.
    /// </summary>
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Loads all tensors from a SafeTensors file.
    /// </summary>
    /// <param name="path">Path to the .safetensors file.</param>
    /// <returns>Dictionary mapping tensor names to loaded tensors.</returns>
    /// <exception cref="FileNotFoundException">Thrown when the file doesn't exist.</exception>
    /// <exception cref="InvalidDataException">Thrown when the file format is invalid.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This loads all the weights from a SafeTensors file.
    ///
    /// Example usage:
    /// ```csharp
    /// var loader = new SafeTensorsLoader&lt;float&gt;();
    /// var weights = loader.Load("model.safetensors");
    /// var vaeWeight = weights["first_stage_model.encoder.conv_in.weight"];
    /// ```
    /// </para>
    /// </remarks>
    public Dictionary<string, Tensor<T>> Load(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
            throw new ArgumentNullException(nameof(path));
        if (!File.Exists(path))
            throw new FileNotFoundException($"SafeTensors file not found: {path}", path);

        // Delegate framing/header parsing to the single shared safetensors reader
        // (bounds- and alignment-validated); this loader only maps dtype -> Tensor<T>.
        using var stream = File.OpenRead(path);
        var file = SafetensorsReader.Read(stream);

        var tensors = new Dictionary<string, Tensor<T>>();
        foreach (var descriptor in file.Tensors)
        {
            var data = file.GetRawBytes(descriptor.Name);
            var shape = ToIntShape(descriptor.Shape);
            tensors[descriptor.Name] = CreateTensor(data, descriptor.DataType, shape);
        }

        return tensors;
    }

    /// <summary>
    /// Converts a safetensors <see cref="long"/> shape to the <see cref="int"/> shape
    /// <see cref="Tensor{T}"/> uses, guarding against dimensions that overflow int.
    /// </summary>
    private static int[] ToIntShape(IReadOnlyList<long> shape)
    {
        var result = new int[shape.Count];
        for (int i = 0; i < shape.Count; i++)
        {
            result[i] = checked((int)shape[i]);
        }

        return result;
    }

    /// <summary>
    /// Loads specific tensors from a SafeTensors file.
    /// </summary>
    /// <param name="path">Path to the .safetensors file.</param>
    /// <param name="tensorNames">Names of tensors to load.</param>
    /// <returns>Dictionary mapping tensor names to loaded tensors.</returns>
    public Dictionary<string, Tensor<T>> Load(string path, IEnumerable<string> tensorNames)
    {
        var requestedNames = new HashSet<string>(tensorNames);
        var allTensors = Load(path);

        return allTensors
            .Where(kvp => requestedNames.Contains(kvp.Key))
            .ToDictionary(kvp => kvp.Key, kvp => kvp.Value);
    }

    /// <summary>
    /// Gets the list of tensor names in a SafeTensors file without loading data.
    /// </summary>
    /// <param name="path">Path to the .safetensors file.</param>
    /// <returns>List of tensor names and their metadata.</returns>
    public List<TensorMetadata> GetTensorInfo(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
            throw new ArgumentNullException(nameof(path));
        if (!File.Exists(path))
            throw new FileNotFoundException($"SafeTensors file not found: {path}", path);

        using var stream = File.OpenRead(path);
        var file = SafetensorsReader.Read(stream);

        var result = new List<TensorMetadata>();
        foreach (var descriptor in file.Tensors)
        {
            result.Add(new TensorMetadata
            {
                Name = descriptor.Name,
                DataType = descriptor.DataType,
                Shape = ToIntShape(descriptor.Shape),
                DataSizeBytes = descriptor.ByteLength
            });
        }

        return result;
    }

    /// <summary>
    /// Creates a Tensor from raw bytes and metadata.
    /// </summary>
    private Tensor<T> CreateTensor(byte[] data, string dtype, int[] shape)
    {
        var tensor = new Tensor<T>(shape);
        var span = tensor.AsWritableSpan();

        switch (dtype.ToUpperInvariant())
        {
            case "F16":
            case "FLOAT16":
                LoadFloat16(data, span);
                break;

            case "F32":
            case "FLOAT32":
                LoadFloat32(data, span);
                break;

            case "BF16":
            case "BFLOAT16":
                LoadBFloat16(data, span);
                break;

            case "F64":
            case "FLOAT64":
                LoadFloat64(data, span);
                break;

            case "I8":
            case "INT8":
                LoadInt8(data, span);
                break;

            case "I16":
            case "INT16":
                LoadInt16(data, span);
                break;

            case "I32":
            case "INT32":
                LoadInt32(data, span);
                break;

            case "I64":
            case "INT64":
                LoadInt64(data, span);
                break;

            default:
                throw new NotSupportedException($"Unsupported dtype: {dtype}");
        }

        return tensor;
    }

    // Each loader widens the stored values to double through a bounded staging buffer (at most
    // ConversionChunkSize elements) and converts each chunk to T in one bulk call, so a large checkpoint tensor
    // needs no tensor-sized workspace (float32 and float64 go straight through without staging).
    private static void LoadFloat16(byte[] data, Span<T> destination)
    {
        var halfSpan = MemoryMarshal.Cast<byte, Half>(data);
        int count = Math.Min(halfSpan.Length, destination.Length);
        var values = new double[Math.Min(count, ConversionsHelper.ConversionChunkSize)];
        for (int offset = 0; offset < count; offset += values.Length)
        {
            int chunk = Math.Min(values.Length, count - offset);
            for (int i = 0; i < chunk; i++)
            {
                values[i] = (double)halfSpan[offset + i];
            }

            ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(values, 0, chunk), destination.Slice(offset, chunk));
        }
    }

    private void LoadFloat32(byte[] data, Span<T> destination)
    {
        var floatSpan = MemoryMarshal.Cast<byte, float>(data);
        int count = Math.Min(floatSpan.Length, destination.Length);
        NumOps.FromFloatSpan(floatSpan.Slice(0, count), destination.Slice(0, count));
    }

    private static void LoadBFloat16(byte[] data, Span<T> destination)
    {
        // BFloat16 is the upper 16 bits of float32
        // Convert by padding with zeros in lower 16 bits
        int count = Math.Min(data.Length / 2, destination.Length);
        var values = new double[Math.Min(count, ConversionsHelper.ConversionChunkSize)];
        for (int offset = 0; offset < count; offset += values.Length)
        {
            int chunk = Math.Min(values.Length, count - offset);
            for (int i = 0; i < chunk; i++)
            {
                int index = offset + i;
                // Read 2 bytes as bfloat16
                ushort bf16 = (ushort)(data[index * 2] | (data[index * 2 + 1] << 8));
                // Convert to float32 by shifting left 16 bits
                uint f32Bits = (uint)bf16 << 16;
                // Use BitConverter.GetBytes + ToSingle for net471 compatibility
                byte[] bytes = BitConverter.GetBytes((int)f32Bits);
                values[i] = BitConverter.ToSingle(bytes, 0);
            }

            ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(values, 0, chunk), destination.Slice(offset, chunk));
        }
    }

    private static void LoadFloat64(byte[] data, Span<T> destination)
    {
        var doubleSpan = MemoryMarshal.Cast<byte, double>(data);
        int count = Math.Min(doubleSpan.Length, destination.Length);
        ConversionsHelper.FromDoubles<T>(doubleSpan.Slice(0, count), destination.Slice(0, count));
    }

    private static void LoadInt8(byte[] data, Span<T> destination)
    {
        int count = Math.Min(data.Length, destination.Length);
        var values = new double[Math.Min(count, ConversionsHelper.ConversionChunkSize)];
        for (int offset = 0; offset < count; offset += values.Length)
        {
            int chunk = Math.Min(values.Length, count - offset);
            for (int i = 0; i < chunk; i++)
            {
                values[i] = (sbyte)data[offset + i];
            }

            ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(values, 0, chunk), destination.Slice(offset, chunk));
        }
    }

    private static void LoadInt16(byte[] data, Span<T> destination)
    {
        var shortSpan = MemoryMarshal.Cast<byte, short>(data);
        int count = Math.Min(shortSpan.Length, destination.Length);
        var values = new double[Math.Min(count, ConversionsHelper.ConversionChunkSize)];
        for (int offset = 0; offset < count; offset += values.Length)
        {
            int chunk = Math.Min(values.Length, count - offset);
            for (int i = 0; i < chunk; i++)
            {
                values[i] = shortSpan[offset + i];
            }

            ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(values, 0, chunk), destination.Slice(offset, chunk));
        }
    }

    private static void LoadInt32(byte[] data, Span<T> destination)
    {
        var intSpan = MemoryMarshal.Cast<byte, int>(data);
        int count = Math.Min(intSpan.Length, destination.Length);
        var values = new double[Math.Min(count, ConversionsHelper.ConversionChunkSize)];
        for (int offset = 0; offset < count; offset += values.Length)
        {
            int chunk = Math.Min(values.Length, count - offset);
            for (int i = 0; i < chunk; i++)
            {
                values[i] = intSpan[offset + i];
            }

            ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(values, 0, chunk), destination.Slice(offset, chunk));
        }
    }

    private static void LoadInt64(byte[] data, Span<T> destination)
    {
        var longSpan = MemoryMarshal.Cast<byte, long>(data);
        int count = Math.Min(longSpan.Length, destination.Length);
        var values = new double[Math.Min(count, ConversionsHelper.ConversionChunkSize)];
        for (int offset = 0; offset < count; offset += values.Length)
        {
            int chunk = Math.Min(values.Length, count - offset);
            for (int i = 0; i < chunk; i++)
            {
                values[i] = longSpan[offset + i];
            }

            ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(values, 0, chunk), destination.Slice(offset, chunk));
        }
    }
}

/// <summary>
/// Metadata about a tensor in a SafeTensors file.
/// </summary>
public class TensorMetadata
{
    /// <summary>
    /// Name of the tensor.
    /// </summary>
    public string Name { get; set; } = string.Empty;

    /// <summary>
    /// Data type (e.g., "F16", "F32", "BF16").
    /// </summary>
    public string DataType { get; set; } = string.Empty;

    /// <summary>
    /// Shape of the tensor.
    /// </summary>
    public int[] Shape { get; set; } = Array.Empty<int>();

    /// <summary>
    /// Size of the tensor data in bytes.
    /// </summary>
    public long DataSizeBytes { get; set; }

    /// <summary>
    /// Gets the total number of elements in the tensor.
    /// </summary>
    public long ElementCount
    {
        get
        {
            if (Shape == null || Shape.Length == 0)
                return 0;
            long count = 1;
            foreach (var dim in Shape)
            {
                count *= dim;
            }
            return count;
        }
    }

    /// <inheritdoc />
    public override string ToString()
    {
        var shapeStr = Shape != null ? string.Join(", ", Shape) : "";
        return $"{Name}: {DataType}[{shapeStr}] ({DataSizeBytes:N0} bytes)";
    }
}
