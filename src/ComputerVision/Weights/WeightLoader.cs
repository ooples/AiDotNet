using System.Text;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors;

namespace AiDotNet.ComputerVision.Weights;

/// <summary>
/// Loads pre-trained model weights from various file formats.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This class reads saved neural network weights from files.
/// Deep learning models are trained on massive datasets, and the learned parameters
/// (weights) can be saved and reloaded. This allows you to use pre-trained models
/// without training from scratch.</para>
///
/// <para>Supported formats:
/// - PyTorch (.pt, .pth) - Python pickle with tensor data
/// - Detectron2 (.pkl) - Python pickle with NumPy arrays
/// - SafeTensors (.safetensors) - Safe tensor format
/// - NumPy (.npy, .npz) - NumPy array format
/// - ONNX (.onnx) - Open Neural Network Exchange format
/// </para>
/// </remarks>
public class WeightLoader
{
    private readonly INumericOperations<float> _numOps;

    /// <summary>
    /// Creates a new weight loader.
    /// </summary>
    public WeightLoader()
    {
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<float>();
    }

    /// <summary>
    /// Loads weights from a file and returns them as a dictionary.
    /// </summary>
    /// <param name="filePath">Path to the weight file.</param>
    /// <returns>Dictionary mapping layer names to weight tensors.</returns>
    public Dictionary<string, Tensor<float>> LoadWeights(string filePath)
    {
        string extension = Path.GetExtension(filePath).ToLowerInvariant();

        return extension switch
        {
            // Lightning and NeMo save .ckpt files with torch.save, the same format.
            ".pt" or ".pth" or ".ckpt" => LoadPyTorchWeights(filePath),
            ".safetensors" => LoadSafeTensors(filePath),
            ".npy" => LoadNumPySingle(filePath),
            ".npz" => LoadNumPyArchive(filePath),
            // An ONNX model's initializers, with the weights PyTorch's exporter left unnamed named after their biases.
            ".onnx" => OnnxWeightReader.Read(filePath).NameMatMulWeights(),
            // Hugging Face's pytorch_model.bin is a torch.save zip archive; other .bin files use the custom binary layout.
            ".bin" => IsZipArchive(filePath) ? LoadPyTorchWeights(filePath) : LoadBinaryWeights(filePath),
            // torch.save writes the same zip archive under any name: Amphion's Vevo saves its content tokenizer as .pkl,
            // fairseq's speech-resynthesis vocoders as g_00500000.
            _ when IsZipArchive(filePath) => LoadPyTorchWeights(filePath),
            // Detectron2 publishes its models as a pickled dictionary of NumPy arrays.
            ".pkl" => LoadNumPyPickle(filePath),
            _ => throw new NotSupportedException($"Unsupported weight file format: {(extension.Length == 0 ? "a file with no extension that is not a torch.save archive" : extension)}")
        };
    }

    /// <summary>Loads selected named tensors without materializing unrelated PyTorch optimizer storages.</summary>
    internal Dictionary<string, Tensor<float>> LoadWeights(string filePath, Func<string, bool> includeTensor)
    {
        if (includeTensor is null) throw new ArgumentNullException(nameof(includeTensor));
        if (IsZipArchive(filePath) && !string.Equals(Path.GetExtension(filePath), ".npz", StringComparison.OrdinalIgnoreCase))
            return LoadPyTorchZipFormat(filePath, includeTensor);
        return LoadWeights(filePath).Where(pair => includeTensor(pair.Key))
            .ToDictionary(pair => pair.Key, pair => pair.Value);
    }

    private static bool IsZipArchive(string filePath)
    {
        using var stream = File.OpenRead(filePath);
        var magic = new byte[4];
        return stream.Read(magic, 0, 4) == 4 && magic[0] == (byte)'P' && magic[1] == (byte)'K' && magic[2] == 3 && magic[3] == 4;
    }

    /// <summary>
    /// Loads weights from a PyTorch .pt or .pth file.
    /// </summary>
    /// <remarks>
    /// PyTorch files use Python's pickle format with a specific structure for tensors.
    /// This implementation handles the most common tensor storage formats.
    /// </remarks>
    internal Dictionary<string, Tensor<float>> LoadPyTorchWeights(string filePath, Func<string, bool>? includeTensor = null)
    {
        using var stream = File.OpenRead(filePath);
        using var reader = new BinaryReader(stream);

        // Check for ZIP archive (modern PyTorch format)
        byte[] header = reader.ReadBytes(4);
        stream.Position = 0;

        if (header.Length >= 2 && header[0] == 0x50 && header[1] == 0x4B) // "PK" - ZIP signature
        {
            return LoadPyTorchZipFormat(filePath, includeTensor);
        }

        // Legacy pickle format
        return LoadPyTorchPickleFormat(stream, reader, includeTensor);
    }

    /// <summary>
    /// Loads PyTorch weights from the ZIP-based format of <c>torch.save</c> (PyTorch 1.6+).
    /// </summary>
    /// <remarks>
    /// The archive holds <c>&lt;name&gt;/data.pkl</c>, a pickle of the state dictionary whose tensors reference storages by key
    /// through persistent ids <c>('storage', storage type, key, location, numel)</c>, and one raw storage per key in
    /// <c>&lt;name&gt;/data/&lt;key&gt;</c>. Each tensor is a view (<c>_rebuild_tensor_v2(storage, offset, size, stride, …)</c>)
    /// into its storage, so it is materialized through its own offset and strides; several tensors may share a storage.
    /// Nested dictionaries (a checkpoint holding <c>{"state_dict": …}</c>) are flattened with dotted names, and a pickled
    /// <c>nn.Module</c> gives the names of its <c>state_dict()</c>. No Python code in the file is executed.
    /// </remarks>
    private Dictionary<string, Tensor<float>> LoadPyTorchZipFormat(string filePath, Func<string, bool>? includeTensor = null)
    {
        var weights = new Dictionary<string, Tensor<float>>();
        using var archive = System.IO.Compression.ZipFile.OpenRead(filePath);
        var pklEntry = archive.Entries.FirstOrDefault(e => e.FullName.EndsWith("data.pkl", StringComparison.Ordinal))
            ?? throw new InvalidDataException("No data.pkl found in the PyTorch archive.");
        string prefix = pklEntry.FullName.Substring(0, pklEntry.FullName.Length - "data.pkl".Length);

        object? root;
        using (var pklStream = pklEntry.Open())
        using (var buffer = new MemoryStream())
        {
            pklStream.CopyTo(buffer);
            buffer.Position = 0;
            using var reader = new BinaryReader(buffer);
            root = new PickleParser(reader).Parse();
        }

        var tensors = new List<(string Name, TensorData Data)>();
        CollectTensors(root, string.Empty, tensors);
        var storages = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        foreach (var (name, data) in tensors)
        {
            if (includeTensor is not null && !includeTensor(name)) continue;
            if (!storages.TryGetValue(data.StorageKey, out var bytes))
            {
                var entry = archive.GetEntry(prefix + "data/" + data.StorageKey)
                    ?? throw new InvalidDataException($"The PyTorch archive has no storage '{data.StorageKey}' for tensor '{name}'.");
                using var dataStream = entry.Open();
                using var memStream = new MemoryStream();
                dataStream.CopyTo(memStream);
                bytes = memStream.ToArray();
                storages[data.StorageKey] = bytes;
            }
            weights[name] = MaterializeStrided(bytes, data);
        }
        return weights;
    }

    /// <summary>
    /// Loads a pickled dictionary of NumPy arrays (Detectron2's model zoo), nested names joined with dots. The parser creates
    /// nothing but arrays, numbers, strings and containers. A file that ends early or holds anything else is refused, so a part of the
    /// weights is never returned as the whole.
    /// </summary>
    internal Dictionary<string, Tensor<float>> LoadNumPyPickle(string filePath, Func<string, bool>? includeTensor = null)
    {
        var weights = new Dictionary<string, Tensor<float>>();
        try
        {
            using var stream = File.OpenRead(filePath);
            using var reader = new BinaryReader(stream);
            CollectArrays(new PickleParser(reader).Parse(strict: true), string.Empty, weights, new HashSet<Dictionary<string, object?>>());
        }
        catch (EndOfStreamException error)
        {
            throw new EndOfStreamException($"The pickle {filePath} is not complete: {error.Message}", error);
        }
        catch (NotSupportedException error)
        {
            throw new NotSupportedException($"The pickle {filePath} cannot be read: {error.Message}", error);
        }
        catch (Exception error) when (error is InvalidDataException or InvalidOperationException or InvalidCastException or FormatException or OverflowException)
        {
            throw new InvalidDataException($"The pickle {filePath} cannot be read: {error.Message}", error);
        }
        if (weights.Count == 0) throw new InvalidDataException($"The pickle {filePath} holds no NumPy arrays.");
        return includeTensor is null ? weights : weights.Where(pair => includeTensor(pair.Key))
            .ToDictionary(pair => pair.Key, pair => pair.Value);
    }

    private void CollectArrays(object? node, string prefix, Dictionary<string, Tensor<float>> weights,
        HashSet<Dictionary<string, object?>> ancestors)
    {
        if (node is not Dictionary<string, object?> dict) return;
        // Memoized dictionaries can appear under several names. Only a back edge to an ancestor is a cycle.
        if (!ancestors.Add(dict)) throw new InvalidDataException("A checkpoint dictionary contains a cycle.");
        try
        {
            foreach (var pair in dict)
            {
                string name = prefix.Length == 0 ? pair.Key : prefix + "." + pair.Key;
                if (PickleParser.ReadArray(pair.Value) is { } array) weights[name] = MaterializeStrided(array.Bytes, array.Data);
                else if (pair.Value is Dictionary<string, object?>) CollectArrays(pair.Value, name, weights, ancestors);
                else if (!PickleParser.IsPlainValue(pair.Value))
                    throw new InvalidDataException($"Its entry '{name}' is neither a NumPy array nor a plain value.");
            }
        }
        finally
        {
            ancestors.Remove(dict);
        }
    }

    // Every tensor of a (possibly nested) state dictionary, with dotted names; a file holding one bare tensor
    // (torch.save(tensor)) gives it under the empty name.
    private static void CollectTensors(object? node, string prefix, List<(string Name, TensorData Data)> tensors,
        HashSet<Dictionary<string, object?>>? ancestors = null)
    {
        if (node is TensorData bare && prefix.Length == 0)
        {
            tensors.Add((string.Empty, bare));
            return;
        }
        var module = node as PickleParser.NewObjResult;
        var dict = module?.State ?? node as Dictionary<string, object?>;
        if (dict is null || (module is not null && !dict.ContainsKey("_modules"))) return;
        ancestors ??= new HashSet<Dictionary<string, object?>>();
        if (!ancestors.Add(dict)) throw new InvalidDataException("A checkpoint dictionary contains a cycle.");
        try
        {
            if (module is not null)
            {
                // A pickled nn.Module: its parameters and buffers, then children, under state_dict() names.
                CollectTensors(dict.TryGetValue("_parameters", out var parameters) ? parameters : null, prefix, tensors, ancestors);
                CollectTensors(dict.TryGetValue("_buffers", out var buffers) ? buffers : null, prefix, tensors, ancestors);
                CollectTensors(dict["_modules"], prefix, tensors, ancestors);
                return;
            }
            foreach (var kvp in dict)
            {
                string name = prefix.Length == 0 ? kvp.Key : prefix + "." + kvp.Key;
                if (kvp.Value is TensorData data) tensors.Add((name, data));
                else CollectTensors(kvp.Value, name, tensors, ancestors);
            }
        }
        finally
        {
            ancestors.Remove(dict);
        }
    }

    // A tensor read from its storage through its offset and strides (elements, row-major logical order).
    private Tensor<float> MaterializeStrided(byte[] storage, TensorData data)
    {
        int rank = data.Shape.Length, count = 1;
        foreach (int d in data.Shape) count *= d;
        int elementSize = GetDTypeSize(data.DType);
        var stride = data.Stride.Length == rank ? data.Stride : ContiguousStrides(data.Shape);
        var values = new float[count];
        var index = new int[rank];
        for (int i = 0; i < count; i++)
        {
            long element = data.StorageOffset;
            for (int k = 0; k < rank; k++) element += (long)index[k] * stride[k];
            values[i] = ReadElement(storage, (int)(element * elementSize), data.DType);
            for (int k = rank - 1; k >= 0; k--)
            {
                if (++index[k] < data.Shape[k]) break;
                index[k] = 0;
            }
        }
        return new Tensor<float>(rank == 0 ? new[] { 1 } : data.Shape, new Vector<float>(values));
    }

    private static int[] ContiguousStrides(int[] shape)
    {
        var stride = new int[shape.Length];
        int running = 1;
        for (int k = shape.Length - 1; k >= 0; k--)
        {
            stride[k] = running;
            running *= shape[k];
        }
        return stride;
    }

    private float ReadElement(byte[] storage, int offset, string dtype) => dtype switch
    {
        "float32" => BitConverter.ToSingle(storage, offset),
        "float64" => (float)BitConverter.ToDouble(storage, offset),
        "float16" => HalfToFloat(storage, offset),
        "bfloat16" => BFloat16ToFloat(storage, offset),
        "int64" => BitConverter.ToInt64(storage, offset),
        "int32" => BitConverter.ToInt32(storage, offset),
        "int16" => BitConverter.ToInt16(storage, offset),
        "int8" => (sbyte)storage[offset],
        "uint8" => storage[offset],
        "bool" => storage[offset] != 0 ? 1f : 0f,
        _ => throw new NotSupportedException($"Unsupported PyTorch storage type '{dtype}'."),
    };

    /// <summary>
    /// Loads PyTorch weights from the legacy (pre-1.6, non-ZIP) format of <c>torch.save</c>.
    /// </summary>
    /// <remarks>
    /// <c>torch.serialization._legacy_save</c> writes five pickles (the magic number, the protocol version, the system
    /// information, the object with storages as persistent ids, and the sorted storage keys) and then, for each key in that
    /// order, the storage's element count (int64) and its raw bytes. Tensors are views into the storages, as in the ZIP
    /// format, and nested dictionaries are flattened with dotted names.
    /// </remarks>
    private Dictionary<string, Tensor<float>> LoadPyTorchPickleFormat(Stream stream, BinaryReader reader, Func<string, bool>? includeTensor)
    {
        stream.Position = 0;
        new PickleParser(reader).Parse();                      // magic number
        new PickleParser(reader).Parse();                      // protocol version
        new PickleParser(reader).Parse();                      // system information
        var root = new PickleParser(reader).Parse();
        var keys = new PickleParser(reader).Parse() as System.Collections.IEnumerable
            ?? throw new InvalidDataException("The legacy PyTorch file has no storage key list.");
        var tensors = new List<(string Name, TensorData Data)>();
        CollectTensors(root, string.Empty, tensors);
        var sizes = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var (_, data) in tensors) sizes[data.StorageKey] = GetDTypeSize(data.DType);
        // Keys describe the complete file, including optimizer storages. Keep a shared storage
        // whenever any selected tensor needs it, and skip the rest without allocating buffers.
        HashSet<string>? needed = null;
        if (includeTensor is not null)
        {
            tensors.RemoveAll(entry => !includeTensor(entry.Name));
            needed = new HashSet<string>(tensors.Select(entry => entry.Data.StorageKey), StringComparer.Ordinal);
        }
        var storages = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        foreach (var keyObject in keys)
        {
            string key = keyObject?.ToString() ?? throw new InvalidDataException("A null storage key.");
            long count = reader.ReadInt64();
            if (!sizes.TryGetValue(key, out int elementSize))
                throw new InvalidDataException($"The legacy PyTorch file's storage '{key}' has no tensor to give its type.");
            long size = checked(count * elementSize);
            if (size < 0 || size > stream.Length - stream.Position)
                throw new EndOfStreamException($"The legacy PyTorch file's storage '{key}' is truncated.");
            if (needed is not null && !needed.Contains(key)) stream.Seek(size, SeekOrigin.Current);
            else storages[key] = reader.ReadBytes(checked((int)size));
        }
        var weights = new Dictionary<string, Tensor<float>>();
        foreach (var (name, data) in tensors)
        {
            weights[name] = MaterializeStrided(storages.TryGetValue(data.StorageKey, out var bytes) ? bytes
                : throw new InvalidDataException($"The legacy PyTorch file has no storage '{data.StorageKey}' for tensor '{name}'."), data);
        }
        return weights;
    }

    /// <summary>
    /// Loads weights from SafeTensors format.
    /// </summary>
    /// <remarks>
    /// SafeTensors is a simple, safe format for storing tensors.
    /// Header is JSON with tensor metadata, followed by raw tensor data.
    /// </remarks>
    private Dictionary<string, Tensor<float>> LoadSafeTensors(string filePath)
    {
        // Delegate to the single shared safetensors loader (bounds-validated framing +
        // full dtype coverage including BF16); keeps one parser for the whole codebase.
        return new SafeTensorsLoader<float>().Load(filePath);
    }

    /// <summary>
    /// Loads a single NumPy array from .npy file.
    /// </summary>
    private Dictionary<string, Tensor<float>> LoadNumPySingle(string filePath)
    {
        var weights = new Dictionary<string, Tensor<float>>();

        using var stream = File.OpenRead(filePath);
        var tensor = LoadNpyTensor(stream);

        if (tensor != null)
        {
            string name = Path.GetFileNameWithoutExtension(filePath);
            weights[name] = tensor;
        }

        return weights;
    }

    /// <summary>
    /// Loads multiple NumPy arrays from .npz archive.
    /// </summary>
    private Dictionary<string, Tensor<float>> LoadNumPyArchive(string filePath)
    {
        var weights = new Dictionary<string, Tensor<float>>();

        using var archive = System.IO.Compression.ZipFile.OpenRead(filePath);

        foreach (var entry in archive.Entries)
        {
            if (entry.Name.EndsWith(".npy"))
            {
                using var entryStream = entry.Open();
                using var memStream = new MemoryStream();
                entryStream.CopyTo(memStream);
                memStream.Position = 0;

                var tensor = LoadNpyTensor(memStream);
                if (tensor != null)
                {
                    string name = Path.GetFileNameWithoutExtension(entry.Name);
                    weights[name] = tensor;
                }
            }
        }

        return weights;
    }

    /// <summary>
    /// Loads tensor from NumPy .npy format.
    /// </summary>
    private Tensor<float>? LoadNpyTensor(Stream stream)
    {
        using var reader = new BinaryReader(stream);

        // Magic number: 0x93NUMPY
        byte[] magic = reader.ReadBytes(6);
        if (magic[0] != 0x93 || magic[1] != 'N' || magic[2] != 'U' ||
            magic[3] != 'M' || magic[4] != 'P' || magic[5] != 'Y')
        {
            return null;
        }

        // Version
        byte major = reader.ReadByte();
        byte minor = reader.ReadByte();

        // Header length
        int headerLen;
        if (major == 1)
        {
            headerLen = reader.ReadUInt16();
        }
        else
        {
            headerLen = (int)reader.ReadUInt32();
        }

        // Read header (Python dict literal)
        byte[] headerBytes = reader.ReadBytes(headerLen);
        string header = Encoding.ASCII.GetString(headerBytes);

        // Parse shape and dtype from header
        var (shape, dtype, fortranOrder) = ParseNpyHeader(header);

        // Read data
        int elementCount = 1;
        foreach (int dim in shape)
        {
            elementCount *= dim;
        }

        int elementSize = GetDTypeSize(dtype);
        byte[] data = reader.ReadBytes(elementCount * elementSize);

        return ParseTensorData(data, shape, dtype);
    }

    /// <summary>
    /// Loads weights from raw binary format with shape metadata.
    /// </summary>
    private Dictionary<string, Tensor<float>> LoadBinaryWeights(string filePath)
    {
        var weights = new Dictionary<string, Tensor<float>>();

        using var stream = File.OpenRead(filePath);
        using var reader = new BinaryReader(stream);

        // Custom binary format: count, then (name_len, name, ndim, shape, dtype, data) for each tensor
        int tensorCount = reader.ReadInt32();

        for (int i = 0; i < tensorCount; i++)
        {
            // Read name
            int nameLen = reader.ReadInt32();
            string name = Encoding.UTF8.GetString(reader.ReadBytes(nameLen));

            // Read shape
            int ndim = reader.ReadInt32();
            int[] shape = new int[ndim];
            for (int d = 0; d < ndim; d++)
            {
                shape[d] = reader.ReadInt32();
            }

            // Read dtype (0=float32, 1=float64, 2=float16, 3=int32, 4=int64)
            int dtypeCode = reader.ReadInt32();
            string dtype = dtypeCode switch
            {
                0 => "float32",
                1 => "float64",
                2 => "float16",
                3 => "int32",
                4 => "int64",
                _ => "float32"
            };

            // Read data
            int elementCount = 1;
            foreach (int dim in shape)
            {
                elementCount *= dim;
            }

            int elementSize = GetDTypeSize(dtype);
            byte[] data = reader.ReadBytes(elementCount * elementSize);

            var tensor = ParseTensorData(data, shape, dtype);
            if (tensor != null)
            {
                weights[name] = tensor;
            }
        }

        return weights;
    }

    /// <summary>
    /// Parses raw tensor data bytes into a Tensor.
    /// </summary>
    private Tensor<float>? ParseTensorData(byte[] data, int[] shape, string dtype)
    {
        if (data == null || data.Length == 0 || shape == null || shape.Length == 0)
        {
            return null;
        }

        int elementCount = 1;
        foreach (int dim in shape)
        {
            elementCount *= dim;
        }

        var tensor = new Tensor<float>(shape);
        int elementSize = GetDTypeSize(dtype);

        if (data.Length < elementCount * elementSize)
        {
            return null;
        }

        for (int i = 0; i < elementCount; i++)
        {
            float value = dtype switch
            {
                "float32" or "f4" or "<f4" => BitConverter.ToSingle(data, i * 4),
                "float64" or "f8" or "<f8" => (float)BitConverter.ToDouble(data, i * 8),
                "float16" or "f2" or "<f2" => HalfToFloat(data, i * 2),
                "int32" or "i4" or "<i4" => BitConverter.ToInt32(data, i * 4),
                "int64" or "i8" or "<i8" => BitConverter.ToInt64(data, i * 8),
                "bfloat16" or "bf16" => BFloat16ToFloat(data, i * 2),
                _ => BitConverter.ToSingle(data, i * 4)
            };

            tensor[i] = value;
        }

        return tensor;
    }

    /// <summary>
    /// Converts IEEE 754 half-precision (float16) to single-precision (float32).
    /// </summary>
    private float HalfToFloat(byte[] data, int offset)
    {
        ushort bits = BitConverter.ToUInt16(data, offset);

        int sign = (bits >> 15) & 1;
        int exponent = (bits >> 10) & 0x1F;
        int mantissa = bits & 0x3FF;

        if (exponent == 0)
        {
            if (mantissa == 0)
            {
                return sign == 0 ? 0.0f : -0.0f;
            }
            // Subnormal
            float value = mantissa / 1024.0f * (float)Math.Pow(2, -14);
            return sign == 0 ? value : -value;
        }
        else if (exponent == 31)
        {
            if (mantissa == 0)
            {
                return sign == 0 ? float.PositiveInfinity : float.NegativeInfinity;
            }
            return float.NaN;
        }

        // Normal number
        float result = (float)((1.0 + mantissa / 1024.0) * Math.Pow(2, exponent - 15));
        return sign == 0 ? result : -result;
    }

    /// <summary>
    /// Converts bfloat16 to single-precision (float32).
    /// </summary>
    private float BFloat16ToFloat(byte[] data, int offset)
    {
        // bfloat16 is just the upper 16 bits of float32
        byte[] floatBytes = new byte[4];
        floatBytes[2] = data[offset];
        floatBytes[3] = data[offset + 1];
        return BitConverter.ToSingle(floatBytes, 0);
    }

    /// <summary>
    /// Gets the byte size of a data type.
    /// </summary>
    private int GetDTypeSize(string dtype)
    {
        return dtype switch
        {
            "float32" or "f4" or "<f4" or ">f4" => 4,
            "float64" or "f8" or "<f8" or ">f8" => 8,
            "float16" or "f2" or "<f2" or ">f2" => 2,
            "bfloat16" or "bf16" => 2,
            "int32" or "i4" or "<i4" or ">i4" => 4,
            "int64" or "i8" or "<i8" or ">i8" => 8,
            "int16" or "i2" or "<i2" or ">i2" => 2,
            "int8" or "i1" => 1,
            "uint8" or "u1" => 1,
            "bool" or "b1" => 1,
            _ => 4
        };
    }

    /// <summary>
    /// Parses NumPy .npy header to extract shape and dtype.
    /// </summary>
    private (int[] shape, string dtype, bool fortranOrder) ParseNpyHeader(string header)
    {
        // Header is a Python dict literal like: {'descr': '<f4', 'fortran_order': False, 'shape': (3, 224, 224), }
        int[] shape = Array.Empty<int>();
        string dtype = "float32";
        bool fortranOrder = false;

        // Parse dtype
        int descrStart = header.IndexOf("'descr':");
        if (descrStart >= 0)
        {
            int quoteStart = header.IndexOf("'", descrStart + 8);
            int quoteEnd = header.IndexOf("'", quoteStart + 1);
            if (quoteStart >= 0 && quoteEnd > quoteStart)
            {
                dtype = header.Substring(quoteStart + 1, quoteEnd - quoteStart - 1);
            }
        }

        // Parse fortran_order
        fortranOrder = header.Contains("'fortran_order': True");

        // Parse shape
        int shapeStart = header.IndexOf("'shape':");
        if (shapeStart >= 0)
        {
            int parenStart = header.IndexOf("(", shapeStart);
            int parenEnd = header.IndexOf(")", parenStart);
            if (parenStart >= 0 && parenEnd > parenStart)
            {
                string shapeStr = header.Substring(parenStart + 1, parenEnd - parenStart - 1);
                var dims = shapeStr.Split(',')
                    .Select(s => s.Trim())
                    .Where(s => !string.IsNullOrEmpty(s))
                    .Select(int.Parse)
                    .ToArray();
                shape = dims;
            }
        }

        return (shape, dtype, fortranOrder);
    }
}

/// <summary>
/// Represents tensor data extracted from a weight file.
/// </summary>
public class TensorData
{
    /// <summary>
    /// The shape of the tensor.
    /// </summary>
    public int[] Shape { get; set; } = Array.Empty<int>();

    /// <summary>
    /// The data type of the tensor.
    /// </summary>
    public string DType { get; set; } = "float32";

    /// <summary>
    /// The raw byte data of the tensor.
    /// </summary>
    public byte[] Data { get; set; } = Array.Empty<byte>();

    /// <summary>
    /// The key of the storage the tensor views (PyTorch archives keep one file per storage).
    /// </summary>
    public string StorageKey { get; set; } = string.Empty;

    /// <summary>
    /// The tensor's first element within its storage, in elements.
    /// </summary>
    public long StorageOffset { get; set; }

    /// <summary>
    /// The tensor's strides within its storage, in elements (empty: contiguous).
    /// </summary>
    public int[] Stride { get; set; } = Array.Empty<int>();
}

/// <summary>
/// Simple pickle parser for PyTorch weight files.
/// </summary>
/// <remarks>
/// This parser handles the subset of pickle protocol needed for PyTorch state dicts.
/// It supports protocols 2-5 which are commonly used by PyTorch.
/// </remarks>
internal class PickleParser
{
    private readonly BinaryReader _reader;
    private readonly bool _preserveByteKeys;
    private readonly Stack<object?> _stack;
    private readonly Stack<object?> _metaStack;
    private readonly Dictionary<int, object?> _memo;

    // Pickle opcodes
    private const byte PROTO = 0x80;
    private const byte FRAME = 0x95;
    private const byte STOP = 0x2E; // '.'
    private const byte MARK = 0x28; // '('
    private const byte POP = 0x30; // '0'
    private const byte POP_MARK = 0x31; // '1'
    private const byte DUP = 0x32; // '2'
    private const byte NONE = 0x4E; // 'N'
    private const byte NEWTRUE = 0x88;
    private const byte NEWFALSE = 0x89;
    private const byte BININT = 0x4A; // 'J'
    private const byte BININT1 = 0x4B; // 'K'
    private const byte BININT2 = 0x4D; // 'M'
    private const byte LONG1 = 0x8A;
    private const byte LONG4 = 0x8B;
    private const byte BINFLOAT = 0x47; // 'G'
    private const byte SHORT_BINUNICODE = 0x8C;
    private const byte BINUNICODE = 0x58; // 'X'
    private const byte BINUNICODE8 = 0x8D;
    private const byte SHORT_BINSTRING = 0x55; // 'U'
    private const byte BINSTRING = 0x54; // 'T'
    private const byte SHORT_BINBYTES = 0x43; // 'C'
    private const byte BINBYTES = 0x42; // 'B'
    private const byte BINBYTES8 = 0x8E;
    private const byte BYTEARRAY8 = 0x96;
    private const byte EMPTY_TUPLE = 0x29; // ')'
    private const byte TUPLE = 0x74; // 't'
    private const byte TUPLE1 = 0x85;
    private const byte TUPLE2 = 0x86;
    private const byte TUPLE3 = 0x87;
    private const byte EMPTY_LIST = 0x5D; // ']'
    private const byte LIST = 0x6C; // 'l'
    private const byte APPEND = 0x61; // 'a'
    private const byte APPENDS = 0x65; // 'e'
    private const byte EMPTY_DICT = 0x7D; // '}'
    private const byte DICT = 0x64; // 'd'
    private const byte SETITEM = 0x73; // 's'
    private const byte SETITEMS = 0x75; // 'u'
    private const byte GLOBAL = 0x63; // 'c'
    private const byte STACK_GLOBAL = 0x93;
    private const byte REDUCE = 0x52; // 'R'
    private const byte BUILD = 0x62; // 'b'
    private const byte BINPUT = 0x71; // 'q'
    private const byte LONG_BINPUT = 0x72; // 'r'
    private const byte BINGET = 0x68; // 'h'
    private const byte LONG_BINGET = 0x6A; // 'j'
    private const byte MEMOIZE = 0x94;
    private const byte NEWOBJ = 0x81;
    private const byte NEWOBJ_EX = 0x92;
    private const byte BINPERSID = 0x51; // 'Q'

    public PickleParser(BinaryReader reader, bool preserveByteKeys = false)
    {
        _preserveByteKeys = preserveByteKeys;
        _reader = reader;
        _stack = new Stack<object?>();
        _metaStack = new Stack<object?>();
        _memo = new Dictionary<int, object?>();
    }

    // The PyTorch readers historically accept partial metadata. A standalone NumPy checkpoint
    // has no separate storage index, so a partial dictionary must never be taken as complete.
    public object? Parse(bool strict = false)
    {
        byte[] ReadPayload(long length)
        {
            if (strict)
            {
                if (length < 0 || length > int.MaxValue) throw new InvalidDataException($"Invalid pickle length {length}.");
                if (length > _reader.BaseStream.Length - _reader.BaseStream.Position)
                    throw new EndOfStreamException("Truncated pickle payload.");
            }
            return _reader.ReadBytes((int)length);
        }

        try
        {
            while (true)
            {
                if (_reader.BaseStream.Position >= _reader.BaseStream.Length)
                {
                    if (strict) throw new EndOfStreamException("Pickle ended before STOP.");
                    break;
                }

                byte opcode = _reader.ReadByte();

                switch (opcode)
                {
                    case PROTO:
                        byte version = _reader.ReadByte();
                        if (strict && version > 5) throw new InvalidDataException($"Unsupported pickle protocol {version}.");
                        break;

                    case FRAME:
                        long frameSize = _reader.ReadInt64();
                        if (strict && frameSize < 0) throw new InvalidDataException("Negative pickle frame size.");
                        if (strict && frameSize > _reader.BaseStream.Length - _reader.BaseStream.Position)
                            throw new EndOfStreamException("Truncated pickle frame.");
                        break;

                    case STOP:
                        if (strict && (_stack.Count != 1 || _metaStack.Count != 0))
                            throw new InvalidDataException("Pickle STOP requires one complete object.");
                        return _stack.Count > 0 ? _stack.Pop() : null;

                    case MARK:
                        _metaStack.Push(_stack.Count);
                        break;

                    case POP:
                        if (_stack.Count > 0) _stack.Pop();
                        break;

                    case POP_MARK:
                        PopMark();
                        break;

                    case DUP:
                        if (_stack.Count > 0) _stack.Push(_stack.Peek());
                        break;

                    case NONE:
                        _stack.Push(null);
                        break;

                    case NEWTRUE:
                        _stack.Push(true);
                        break;

                    case NEWFALSE:
                        _stack.Push(false);
                        break;

                    case BININT:
                        _stack.Push(_reader.ReadInt32());
                        break;

                    case BININT1:
                        _stack.Push((int)_reader.ReadByte());
                        break;

                    case BININT2:
                        _stack.Push((int)_reader.ReadUInt16());
                        break;

                    case LONG1:
                        int len1 = _reader.ReadByte();
                        byte[] longBytes1 = ReadPayload(len1);
                        _stack.Push(BytesToLong(longBytes1));
                        break;

                    case LONG4:
                        int len4 = _reader.ReadInt32();
                        byte[] longBytes4 = ReadPayload(len4);
                        _stack.Push(BytesToLong(longBytes4));
                        break;

                    case BINFLOAT:
                        var floatBytes = ReadPayload(8);
                        if (floatBytes.Length != 8) throw new EndOfStreamException("Truncated pickle BINFLOAT.");
                        if (BitConverter.IsLittleEndian) Array.Reverse(floatBytes);
                        _stack.Push(BitConverter.ToDouble(floatBytes, 0));
                        break;

                    case SHORT_BINUNICODE:
                        int strLen1 = _reader.ReadByte();
                        _stack.Push(Encoding.UTF8.GetString(ReadPayload(strLen1)));
                        break;

                    case BINUNICODE:
                        int strLen4 = _reader.ReadInt32();
                        _stack.Push(Encoding.UTF8.GetString(ReadPayload(strLen4)));
                        break;

                    case BINUNICODE8:
                        long strLen8 = _reader.ReadInt64();
                        _stack.Push(Encoding.UTF8.GetString(ReadPayload(strLen8)));
                        break;

                    case SHORT_BINSTRING:
                        int bstrLen1 = _reader.ReadByte();
                        _stack.Push(Encoding.ASCII.GetString(ReadPayload(bstrLen1)));
                        break;

                    case BINSTRING:
                        int bstrLen4 = _reader.ReadInt32();
                        _stack.Push(Encoding.ASCII.GetString(ReadPayload(bstrLen4)));
                        break;

                    case SHORT_BINBYTES:
                        int bytesLen1 = _reader.ReadByte();
                        _stack.Push(ReadPayload(bytesLen1));
                        break;

                    case BINBYTES:
                        int bytesLen4 = _reader.ReadInt32();
                        _stack.Push(ReadPayload(bytesLen4));
                        break;

                    case BYTEARRAY8 when strict:
                    case BINBYTES8:
                        long bytesLen8 = _reader.ReadInt64();
                        _stack.Push(ReadPayload(bytesLen8));
                        break;

                    case EMPTY_TUPLE:
                        _stack.Push(Array.Empty<object>());
                        break;

                    case TUPLE:
                        _stack.Push(PopMarkToArray());
                        break;

                    case TUPLE1:
                        _stack.Push(new object?[] { _stack.Pop() });
                        break;

                    case TUPLE2:
                        var t2b = _stack.Pop();
                        var t2a = _stack.Pop();
                        _stack.Push(new object?[] { t2a, t2b });
                        break;

                    case TUPLE3:
                        var t3c = _stack.Pop();
                        var t3b = _stack.Pop();
                        var t3a = _stack.Pop();
                        _stack.Push(new object?[] { t3a, t3b, t3c });
                        break;

                    case EMPTY_LIST:
                        _stack.Push(new List<object?>());
                        break;

                    case LIST:
                        _stack.Push(new List<object?>(PopMarkToArray()));
                        break;

                    case APPEND:
                        var appendItem = _stack.Pop();
                        if (_stack.Peek() is List<object?> appendList)
                        {
                            appendList.Add(appendItem);
                        }
                        break;

                    case APPENDS:
                        var appendsItems = PopMarkToArray();
                        if (_stack.Peek() is List<object?> appendsList)
                        {
                            appendsList.AddRange(appendsItems);
                        }
                        break;

                    case EMPTY_DICT:
                        _stack.Push(new Dictionary<string, object?>());
                        break;

                    case DICT:
                        _stack.Push(PopMarkToDict());
                        break;

                    case SETITEM:
                        var siValue = _stack.Pop();
                        var siKey = _stack.Pop();
                        if (_stack.Peek() is Dictionary<string, object?> siDict && siKey != null)
                        {
                            siDict[DictionaryKey(siKey)] = siValue;
                        }
                        break;

                    case SETITEMS:
                        var setItems = PopMarkToArray();
                        if (strict && (setItems.Length % 2 != 0 || _stack.Peek() is not Dictionary<string, object?>))
                            throw new InvalidDataException("Invalid pickle SETITEMS operands.");
                        if (_stack.Peek() is Dictionary<string, object?> sisDict)
                        {
                            for (int i = 0; i < setItems.Length - 1; i += 2)
                            {
                                var key = setItems[i];
                                if (key != null)
                                {
                                    sisDict[DictionaryKey(key)] = setItems[i + 1];
                                }
                            }
                        }
                        break;

                    case GLOBAL:
                        string module = ReadLine();
                        string name = ReadLine();
                        _stack.Push(new GlobalRef { Module = module, Name = name });
                        break;

                    case STACK_GLOBAL:
                        var sgName = _stack.Pop() as string;
                        var sgModule = _stack.Pop() as string;
                        _stack.Push(new GlobalRef { Module = sgModule ?? "", Name = sgName ?? "" });
                        break;

                    case REDUCE:
                        var reduceArgs = _stack.Pop();
                        var reduceFunc = _stack.Pop();
                        _stack.Push(HandleReduce(reduceFunc, reduceArgs));
                        break;

                    case BUILD:
                        var buildState = _stack.Pop();
                        var buildObj = _stack.Peek();
                        HandleBuild(buildObj, buildState);
                        break;

                    case BINPUT:
                        int putIdx1 = _reader.ReadByte();
                        if (_stack.Count > 0)
                        {
                            _memo[putIdx1] = _stack.Peek();
                        }
                        break;

                    case LONG_BINPUT:
                        int putIdx4 = _reader.ReadInt32();
                        if (_stack.Count > 0)
                        {
                            _memo[putIdx4] = _stack.Peek();
                        }
                        break;

                    case BINGET:
                        int getIdx1 = _reader.ReadByte();
                        if (!_memo.TryGetValue(getIdx1, out var val1) && strict)
                            throw new InvalidDataException($"Unknown pickle memo index {getIdx1}.");
                        _stack.Push(val1);
                        break;

                    case LONG_BINGET:
                        int getIdx4 = _reader.ReadInt32();
                        if (!_memo.TryGetValue(getIdx4, out var val4) && strict)
                            throw new InvalidDataException($"Unknown pickle memo index {getIdx4}.");
                        _stack.Push(val4);
                        break;

                    case MEMOIZE:
                        if (_stack.Count > 0)
                        {
                            _memo[_memo.Count] = _stack.Peek();
                        }
                        break;

                    case NEWOBJ:
                        var noArgs = _stack.Pop();
                        var noClass = _stack.Pop();
                        _stack.Push(HandleNewObj(noClass, noArgs));
                        break;

                    case NEWOBJ_EX:
                        var noeKwargs = _stack.Pop();
                        var noeArgs = _stack.Pop();
                        var noeClass = _stack.Pop();
                        _stack.Push(HandleNewObj(noeClass, noeArgs));
                        break;

                    case BINPERSID:
                        var pid = _stack.Pop();
                        _stack.Push(HandlePersistentId(pid));
                        break;

                    default:
                        if (strict) throw new InvalidDataException($"Unsupported pickle opcode 0x{opcode:X2}.");
                        break;
                }
            }
        }
        catch when (!strict)
        {
            // Preserve the existing best-effort behavior for PyTorch metadata.
        }

        return _stack.Count > 0 ? _stack.Pop() : new Dictionary<string, object?>();
    }

    /// <summary>
    /// Whether a value is nothing but numbers, strings, bytes, or lists, tuples and dictionaries of them, such as a checkpoint's
    /// author or iteration.
    /// </summary>
    internal static bool IsPlainValue(object? value, int depth = 0) => value switch
    {
        null or string or bool or int or long or double or byte[] => true,
        // A list can hold itself.
        _ when depth > 32 => false,
        List<object?> list => list.All(item => IsPlainValue(item, depth + 1)),
        object?[] tuple => tuple.All(item => IsPlainValue(item, depth + 1)),
        Dictionary<string, object?> dictionary => dictionary.Values.All(item => IsPlainValue(item, depth + 1)),
        ReduceResult { Func: GlobalRef { Name: "scalar", Module: "numpy.core.multiarray" or "numpy._core.multiarray" } } => true,
        _ => false
    };

    private long BytesToLong(byte[] bytes)
    {
        if (bytes.Length == 0) return 0;

        long result = 0;
        for (int i = 0; i < Math.Min(bytes.Length, 8); i++)
        {
            result |= (long)bytes[i] << (i * 8);
        }

        // Handle sign extension
        if (bytes.Length > 0 && (bytes[bytes.Length - 1] & 0x80) != 0)
        {
            for (int i = bytes.Length; i < 8; i++)
            {
                result |= (long)0xFF << (i * 8);
            }
        }

        return result;
    }

    private string ReadLine()
    {
        var sb = new StringBuilder();
        while (true)
        {
            byte b = _reader.ReadByte();
            if (b == '\n') break;
            sb.Append((char)b);
        }
        return sb.ToString().TrimEnd('\r');
    }

    private void PopMark()
    {
        if (_metaStack.Count > 0)
        {
            var popped = _metaStack.Pop();
            if (popped is not int markPos)
            {
                throw new InvalidOperationException("Expected integer mark position on meta stack.");
            }

            while (_stack.Count > markPos)
            {
                _stack.Pop();
            }
        }
    }

    private object?[] PopMarkToArray()
    {
        if (_metaStack.Count == 0) return Array.Empty<object>();

        var popped = _metaStack.Pop();
        if (popped is not int markPos)
        {
            throw new InvalidOperationException("Expected integer mark position on meta stack.");
        }
        int count = _stack.Count - markPos;
        var items = new object?[count];

        for (int i = count - 1; i >= 0; i--)
        {
            items[i] = _stack.Pop();
        }

        return items;
    }

    private Dictionary<string, object?> PopMarkToDict()
    {
        var items = PopMarkToArray();
        var dict = new Dictionary<string, object?>();

        for (int i = 0; i < items.Length - 1; i += 2)
        {
            var key = items[i];
            if (key != null)
            {
                dict[DictionaryKey(key)] = items[i + 1];
            }
        }

        return dict;
    }

    // Opt-in metadata mode preserves byte-keyed tokenizer vocabularies without executing Python reducers.
    private string DictionaryKey(object key)
    {
        if (_preserveByteKeys && key is byte[] bytes) return "bytes:" + Convert.ToBase64String(bytes);
        return key.ToString() ?? throw new InvalidDataException("A pickle dictionary key has no string representation.");
    }


    private object? HandleReduce(object? func, object? args)
    {
        if (func is GlobalRef gref)
        {
            // Protocol 2 spells a byte string as this exact reduction. Decode the data here without
            // resolving or invoking a Python callable, for both NumPy payloads and byte-keyed vocabularies.
            if (gref.Module == "_codecs" && gref.Name == "encode" && args is object?[] { Length: 2 } encoded
                && encoded[0] is string text && encoded[1] is "latin1" or "latin-1")
            {
                var bytes = new byte[text.Length];
                for (int i = 0; i < text.Length; i++)
                {
                    if (text[i] > byte.MaxValue) throw new InvalidDataException("Invalid Latin-1 byte in pickle.");
                    bytes[i] = (byte)text[i];
                }
                return bytes;
            }

            // Handle PyTorch tensor reconstruction
            if (gref.Module == "torch._tensor" && gref.Name == "_rebuild_from_type_v2" &&
                args is object?[] wrapped && wrapped.Length >= 3 &&
                wrapped[0] is GlobalRef rebuild && rebuild.Module == "torch._utils" && rebuild.Name == "_rebuild_tensor_v2" &&
                wrapped[1] is GlobalRef tensorType && tensorType.Module == "torch" && tensorType.Name == "Tensor")
            {
                // Plain tensors with Python-side attributes use this wrapper. Read their storage descriptor;
                // no Python constructor or attached metadata is executed.
                return HandleRebuildTensor(wrapped[2]);
            }
            // _rebuild_tensor(storage, offset, size, stride) is what PyTorch wrote before 0.4, as in torchvision's vgg16-397923af.pth.
            if (gref.Module == "torch._utils" && (gref.Name == "_rebuild_tensor_v2" || gref.Name == "_rebuild_tensor"))
            {
                return HandleRebuildTensor(args);
            }
            if (gref.Module == "torch._utils" && (gref.Name == "_rebuild_parameter" || gref.Name == "_rebuild_parameter_with_state") &&
                args is object?[] parameter && parameter.Length > 0)
            {
                // nn.Parameter of a pickled module: (tensor, requires_grad, hooks[, state]).
                return parameter[0];
            }
            if (gref.Module == "torch" && gref.Name == "FloatStorage")
            {
                return HandleStorageRef(args, "float32");
            }
            if (gref.Module == "torch" && gref.Name == "HalfStorage")
            {
                return HandleStorageRef(args, "float16");
            }
            if (gref.Module == "torch" && gref.Name == "BFloat16Storage")
            {
                return HandleStorageRef(args, "bfloat16");
            }
            if (gref.Module == "collections" && gref.Name == "OrderedDict")
            {
                return OrderedDictionary(args);
            }
        }

        return new ReduceResult { Func = func, Args = args };
    }

    // Python 2 pickled an OrderedDict with its entries as the argument, a list of [key, value] lists (LPIPS's released linear
    // weights are such a file); Python 3 passes nothing and sets the entries afterwards.
    private Dictionary<string, object?> OrderedDictionary(object? args)
    {
        var result = new Dictionary<string, object?>();
        if (args is not object?[] { Length: > 0 } arguments) return result;
        if (arguments[0] is not List<object?> entries) throw new InvalidDataException("An OrderedDict in the pickle has no list of entries.");
        foreach (var entry in entries)
        {
            IReadOnlyList<object?>? pair = entry as object?[] ?? (IReadOnlyList<object?>?)(entry as List<object?>);
            if (pair is not { Count: 2 } || pair[0] is not { } key) throw new InvalidDataException("An OrderedDict entry in the pickle is no key and value.");
            result[DictionaryKey(key)] = pair[1];
        }

        return result;
    }

    private object? HandleRebuildTensor(object? args)
    {
        if (args is object?[] argsArray && argsArray.Length >= 4)
        {
            var storage = argsArray[0];
            var storageOffset = argsArray[1];
            var size = argsArray[2] as object?[];
            var stride = argsArray[3];

            if (storage is StorageRef storageRef && size != null)
            {
                int[] shape = size.Select(s => Convert.ToInt32(s)).ToArray();

                return new TensorData
                {
                    Shape = shape,
                    DType = storageRef.DType,
                    Data = storageRef.Data ?? Array.Empty<byte>(),
                    StorageKey = storageRef.Key,
                    StorageOffset = Convert.ToInt64(storageOffset ?? 0),
                    Stride = stride is object?[] strides ? strides.Select(v => Convert.ToInt32(v)).ToArray() : Array.Empty<int>(),
                };
            }
        }

        return null;
    }

    private object? HandleStorageRef(object? args, string dtype)
    {
        return new StorageRef { DType = dtype };
    }

    private void HandleBuild(object? obj, object? state)
    {
        if (obj is NewObjResult instance)
        {
            instance.State = state as Dictionary<string, object?>;
            return;
        }
        if (obj is ReduceResult reduced)
        {
            reduced.State = state;
            return;
        }
        if (obj is Dictionary<string, object?> dict && state is Dictionary<string, object?> stateDict)
        {
            foreach (var kvp in stateDict)
            {
                dict[kvp.Key] = kvp.Value;
            }
        }
    }

    private object? HandleNewObj(object? cls, object? args)
    {
        if (cls is GlobalRef gref)
        {
            if (gref.Module == "collections" && gref.Name == "OrderedDict")
            {
                return new Dictionary<string, object?>();
            }
        }
        return new NewObjResult { Class = cls, Args = args };
    }

    private object? HandlePersistentId(object? pid)
    {
        // Persistent IDs in PyTorch point to tensor storage: ('storage', storage_type, key, location, numel).
        if (pid is object?[] pidArray && pidArray.Length >= 5)
        {
            bool tagged = pidArray[0] is string tag && tag == "storage";
            var storageType = tagged ? pidArray[1] : pidArray[0];
            var key = (tagged ? pidArray[2] : pidArray[1])?.ToString();
            var size = tagged ? pidArray[4] : pidArray[3];

            string dtype = "float32";
            if (storageType is GlobalRef gref)
            {
                dtype = gref.Name switch
                {
                    "HalfStorage" => "float16",
                    "FloatStorage" => "float32",
                    "DoubleStorage" => "float64",
                    "BFloat16Storage" => "bfloat16",
                    "IntStorage" => "int32",
                    "LongStorage" => "int64",
                    "ShortStorage" => "int16",
                    "CharStorage" => "int8",
                    "ByteStorage" => "uint8",
                    "BoolStorage" => "bool",
                    _ => "float32"
                };
            }

            return new StorageRef
            {
                Key = key ?? "",
                DType = dtype,
                Size = Convert.ToInt64(size ?? 0)
            };
        }

        return null;
    }

    private class GlobalRef
    {
        public string Module { get; set; } = string.Empty;
        public string Name { get; set; } = string.Empty;
    }

    private class ReduceResult
    {
        public object? Func { get; set; }
        public object? Args { get; set; }
        public object? State { get; set; }
    }

    /// <summary>Extract a NumPy array's data and layout without executing the recorded constructors.</summary>
    internal static (byte[] Bytes, TensorData Data)? ReadArray(object? value)
    {
        if (value is not ReduceResult { Func: GlobalRef function } array) return null;
        object?[] state;
        if (function.Name == "_reconstruct" && function.Module is "numpy.core.multiarray" or "numpy._core.multiarray")
        {
            state = array.State as object?[] ?? throw new InvalidDataException("A pickled NumPy array has no state.");
        }
        else if (function.Name == "_frombuffer" && function.Module is "numpy.core.numeric" or "numpy._core.numeric")
        {
            // NumPy protocol 5 writes an in-band byte buffer, dtype, shape and order instead of a BUILD state.
            if (array.Args is not object?[] { Length: 4 } fields || fields[3] is not ("C" or "F"))
                throw new InvalidDataException("Invalid pickled NumPy buffer layout.");
            state = [1, fields[2], fields[1], fields[3] is "F", fields[0]];
        }
        else return null;
        if (state.Length != 5 || state[1] is not object?[] axes || state[3] is not bool)
            throw new InvalidDataException("Invalid pickled NumPy array layout.");
        var shape = Array.ConvertAll(axes, axis => Convert.ToInt32(axis, System.Globalization.CultureInfo.InvariantCulture));
        if (state[2] is not ReduceResult { Func: GlobalRef { Module: "numpy", Name: "dtype" }, Args: object?[] { Length: > 0 } arguments } type)
            throw new InvalidDataException("A pickled NumPy array has no readable type.");
        string dtype = arguments[0] switch
        {
            "f2" => "float16",
            "f4" => "float32",
            "f8" => "float64",
            "i8" => "int64",
            "i4" => "int32",
            "i2" => "int16",
            "i1" => "int8",
            "u1" => "uint8",
            "b1" => "bool",
            var other => throw new NotSupportedException($"Unsupported NumPy type '{other}'."),
        };
        if (type.State is object?[] { Length: > 1 } layout && layout[1] is ">")
            throw new NotSupportedException("Big-endian NumPy arrays are not supported.");
        byte[] bytes = state[4] as byte[] ?? throw new NotSupportedException("The NumPy array's values are not stored as bytes.");
        long count = shape.Aggregate(1L, (a, b) => checked(a * b));
        int size = dtype switch { "float64" or "int64" => 8, "float32" or "int32" => 4, "float16" or "int16" => 2, _ => 1 };
        if (shape.Any(d => d < 0) || bytes.LongLength != checked(count * size))
            throw new InvalidDataException($"A NumPy array of shape [{string.Join(", ", shape)}] holds {bytes.LongLength} bytes, not {count * size}.");
        var stride = new int[shape.Length];
        bool fortran = state[3] is true;
        int running = 1;
        for (int i = 0; i < shape.Length; i++)
        {
            int axis = fortran ? i : shape.Length - 1 - i;
            stride[axis] = running;
            running *= shape[axis];
        }
        return (bytes, new TensorData { Shape = shape, Stride = stride, DType = dtype });
    }

    /// <summary>An object the parser did not construct: its class, constructor arguments and attribute dictionary.</summary>
    internal class NewObjResult
    {
        public object? Class { get; set; }
        public object? Args { get; set; }
        public Dictionary<string, object?>? State { get; set; }
    }

    private class StorageRef
    {
        public string Key { get; set; } = string.Empty;
        public string DType { get; set; } = "float32";
        public long Size { get; set; }
        public byte[]? Data { get; set; }
    }
}
