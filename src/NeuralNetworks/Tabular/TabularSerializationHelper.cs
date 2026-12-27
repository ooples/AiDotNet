using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// Shared binary serialization helper for standalone tabular neural network families
/// that do not inherit from <see cref="NeuralNetworkBase{T}"/>.
/// </summary>
internal static class TabularSerializationHelper
{
    private const string Magic = "AIDN_TAB_V1";
    private const int FormatVersion = 1;

    [AiDotNet.Attributes.ScalarKernel("Binary serialization writes parameter elements sequentially to BinaryWriter")]
    public static byte[] Serialize<T>(
        string modelTag,
        Vector<T> parameters,
        INumericOperations<T> numOps,
        Action<BinaryWriter>? writeExtra = null)
    {
        using var ms = new MemoryStream();
        using (var writer = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(Magic);
            writer.Write(FormatVersion);
            writer.Write(modelTag);
            writer.Write(parameters.Length);
            var span = parameters.AsSpan();
            for (int i = 0; i < span.Length; i++)
            {
                writer.Write(numOps.ToDouble(span[i]));
            }

            writeExtra?.Invoke(writer);
            writer.Flush();
        }

        return ms.ToArray();
    }

    [AiDotNet.Attributes.ScalarKernel("Binary deserialization reads parameter elements sequentially from BinaryReader")]
    public static void Deserialize<T>(
        byte[] data,
        string expectedModelTag,
        INumericOperations<T> numOps,
        Action<Vector<T>> setParameters,
        Action<BinaryReader>? readExtra = null)
    {
        if (data is null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        using var ms = new MemoryStream(data, writable: false);
        using var reader = new BinaryReader(ms, Encoding.UTF8, leaveOpen: false);

        string magic = reader.ReadString();
        if (!string.Equals(magic, Magic, StringComparison.Ordinal))
        {
            throw new InvalidDataException($"Invalid tabular model header: expected '{Magic}', got '{magic}'.");
        }

        int version = reader.ReadInt32();
        if (version != FormatVersion)
        {
            throw new InvalidDataException($"Unsupported tabular model serialization version: {version}.");
        }

        string modelTag = reader.ReadString();
        if (!string.Equals(modelTag, expectedModelTag, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"Serialized model type mismatch: expected '{expectedModelTag}', got '{modelTag}'.");
        }

        int length = reader.ReadInt32();
        if (length < 0)
        {
            throw new InvalidDataException($"Invalid parameter count: {length}.");
        }

        var parameters = new Vector<T>(length);
        var span = parameters.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = numOps.FromDouble(reader.ReadDouble());
        }

        setParameters(parameters);
        readExtra?.Invoke(reader);
    }

    [AiDotNet.Attributes.ScalarKernel("Binary serialization writes tensor elements sequentially to BinaryWriter")]
    public static void WriteTensor<T>(BinaryWriter writer, Tensor<T>? tensor, INumericOperations<T> numOps)
    {
        if (tensor is null)
        {
            writer.Write(false);
            return;
        }

        writer.Write(true);
        int rank = tensor.Shape.Length;
        writer.Write(rank);
        for (int d = 0; d < rank; d++)
        {
            writer.Write(tensor.Shape[d]);
        }

        var span = tensor.AsSpan();
        writer.Write(span.Length);
        for (int i = 0; i < span.Length; i++)
        {
            writer.Write(numOps.ToDouble(span[i]));
        }
    }

    [AiDotNet.Attributes.ScalarKernel("Binary deserialization reads tensor elements sequentially from BinaryReader")]
    public static Tensor<T>? ReadTensor<T>(BinaryReader reader, INumericOperations<T> numOps)
    {
        bool hasTensor = reader.ReadBoolean();
        if (!hasTensor)
        {
            return null;
        }

        int rank = reader.ReadInt32();
        var shape = new int[rank];
        for (int d = 0; d < rank; d++)
        {
            shape[d] = reader.ReadInt32();
        }

        int length = reader.ReadInt32();
        var tensor = new Tensor<T>(shape);
        if (tensor.Length != length)
        {
            throw new InvalidDataException($"Tensor length mismatch: shape implies {tensor.Length}, stream has {length}.");
        }

        var span = tensor.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = numOps.FromDouble(reader.ReadDouble());
        }

        return tensor;
    }

    public static void WriteBatchNormStats<T>(
        BinaryWriter writer,
        IEnumerable<ILayer<T>> layers,
        INumericOperations<T> numOps)
    {
        var bnLayers = new List<BatchNormalizationLayer<T>>();
        foreach (var layer in layers)
        {
            if (layer is BatchNormalizationLayer<T> bn)
            {
                bnLayers.Add(bn);
            }
        }

        writer.Write(bnLayers.Count);
        foreach (var bn in bnLayers)
        {
            WriteTensor(writer, bn.GetRunningMean(), numOps);
            WriteTensor(writer, bn.GetRunningVariance(), numOps);
        }
    }

    public static void ReadBatchNormStats<T>(
        BinaryReader reader,
        IEnumerable<ILayer<T>> layers,
        INumericOperations<T> numOps)
    {
        var bnLayers = new List<BatchNormalizationLayer<T>>();
        foreach (var layer in layers)
        {
            if (layer is BatchNormalizationLayer<T> bn)
            {
                bnLayers.Add(bn);
            }
        }

        int count = reader.ReadInt32();
        if (count != bnLayers.Count)
        {
            throw new InvalidDataException(
                $"BatchNormalization layer count mismatch: expected {bnLayers.Count}, got {count}.");
        }

        foreach (var bn in bnLayers)
        {
            var mean = ReadTensor(reader, numOps);
            var variance = ReadTensor(reader, numOps);
            if (mean is not null)
            {
                var targetMean = bn.GetRunningMean();
                if (targetMean.Length == mean.Length)
                {
                    mean.AsSpan().CopyTo(targetMean.AsWritableSpan());
                }
            }

            if (variance is not null)
            {
                var targetVar = bn.GetRunningVariance();
                if (targetVar.Length == variance.Length)
                {
                    variance.AsSpan().CopyTo(targetVar.AsWritableSpan());
                }
            }
        }
    }
}
