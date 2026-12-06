using Google.Protobuf;

namespace AiDotNet.Deployment.Mobile.CoreML;

/// <summary>
/// One protobuf message of Apple's Core ML model format, written field by field. The field numbers used with it are
/// those of the published specification (Model.proto, FeatureTypes.proto, NeuralNetwork.proto and
/// TreeEnsemble.proto of coremltools 8.1).
/// </summary>
internal sealed class CoreMLMessage
{
    private readonly MemoryStream _stream = new();
    private readonly CodedOutputStream _output;

    internal CoreMLMessage()
    {
        _output = new CodedOutputStream(_stream, leaveOpen: true);
    }

    /// <summary>A signed integer field (int32, int64 or an enum).</summary>
    internal CoreMLMessage Int(int field, long value)
    {
        _output.WriteTag(field, WireFormat.WireType.Varint);
        _output.WriteInt64(value);
        return this;
    }

    /// <summary>An unsigned integer field (uint64).</summary>
    internal CoreMLMessage UInt(int field, ulong value)
    {
        _output.WriteTag(field, WireFormat.WireType.Varint);
        _output.WriteUInt64(value);
        return this;
    }

    internal CoreMLMessage Bool(int field, bool value)
    {
        _output.WriteTag(field, WireFormat.WireType.Varint);
        _output.WriteBool(value);
        return this;
    }

    internal CoreMLMessage Float(int field, float value)
    {
        _output.WriteTag(field, WireFormat.WireType.Fixed32);
        _output.WriteFloat(value);
        return this;
    }

    internal CoreMLMessage Double(int field, double value)
    {
        _output.WriteTag(field, WireFormat.WireType.Fixed64);
        _output.WriteDouble(value);
        return this;
    }

    internal CoreMLMessage Text(int field, string value)
    {
        _output.WriteTag(field, WireFormat.WireType.LengthDelimited);
        _output.WriteString(value);
        return this;
    }

    /// <summary>A nested message. An empty one is still written: its presence is what selects a oneof.</summary>
    internal CoreMLMessage Message(int field, CoreMLMessage value)
    {
        _output.WriteTag(field, WireFormat.WireType.LengthDelimited);
        _output.WriteBytes(ByteString.CopyFrom(value.ToArray()));
        return this;
    }

    /// <summary>A packed repeated float field.</summary>
    internal CoreMLMessage Floats(int field, float[] values)
    {
        _output.WriteTag(field, WireFormat.WireType.LengthDelimited);
        _output.WriteLength(values.Length * sizeof(float));
        foreach (float value in values) _output.WriteFloat(value);
        return this;
    }

    /// <summary>A packed repeated double field.</summary>
    internal CoreMLMessage Doubles(int field, double[] values)
    {
        _output.WriteTag(field, WireFormat.WireType.LengthDelimited);
        _output.WriteLength(values.Length * sizeof(double));
        foreach (double value in values) _output.WriteDouble(value);
        return this;
    }

    /// <summary>A packed repeated signed integer field.</summary>
    internal CoreMLMessage Ints(int field, IEnumerable<long> values)
    {
        using var packed = new MemoryStream();
        using (var writer = new CodedOutputStream(packed, leaveOpen: true))
        {
            foreach (long value in values) writer.WriteInt64(value);
            writer.Flush();
        }

        _output.WriteTag(field, WireFormat.WireType.LengthDelimited);
        _output.WriteBytes(ByteString.CopyFrom(packed.ToArray()));
        return this;
    }

    internal byte[] ToArray()
    {
        _output.Flush();
        return _stream.ToArray();
    }
}

/// <summary>The messages every Core ML model carries, whatever its type.</summary>
internal static class CoreMLProto
{
    /// <summary>FeatureTypes.proto, ArrayFeatureType.ArrayDataType.</summary>
    internal enum ArrayDataType
    {
        Float32 = 65568,
        Double = 65600,
    }

    // Model.proto, the Type oneof of Model.
    internal const int TreeEnsembleRegressorField = 302;
    internal const int NeuralNetworkField = 500;

    /// <summary>
    /// A whole model: the specification version, the description of its inputs and outputs, and one model type.
    /// </summary>
    internal static byte[] Model(int specificationVersion, CoreMLMessage description, int typeField, CoreMLMessage type) =>
        new CoreMLMessage()
            .Int(1, specificationVersion)
            .Message(2, description)
            .Message(typeField, type)
            .ToArray();

    /// <summary>ModelDescription: inputs, outputs, the predicted feature of a regressor, and the metadata.</summary>
    internal static CoreMLMessage Description(
        IEnumerable<CoreMLMessage> inputs, IEnumerable<CoreMLMessage> outputs, string? predictedFeatureName, CoreMLConfiguration config)
    {
        var description = new CoreMLMessage();
        foreach (var input in inputs) description.Message(1, input);
        foreach (var output in outputs) description.Message(10, output);
        if (predictedFeatureName is not null && predictedFeatureName.Length > 0) description.Text(11, predictedFeatureName);

        var metadata = new CoreMLMessage();
        metadata.Text(1, config.ModelDescription ?? "Exported by AiDotNet");
        metadata.Text(2, "1.0");
        metadata.Text(3, config.ModelAuthor ?? "AiDotNet");
        if (config.ModelLicense is not null && config.ModelLicense.Length > 0) metadata.Text(4, config.ModelLicense);
        return description.Message(100, metadata);
    }

    /// <summary>A multi-array feature. With no shape the feature's shape is left to the model.</summary>
    internal static CoreMLMessage ArrayFeature(string name, long[] shape, ArrayDataType dataType)
    {
        var array = new CoreMLMessage();
        if (shape.Length > 0) array.Ints(1, shape);
        array.Int(2, (long)dataType);
        return new CoreMLMessage().Text(1, name).Message(3, new CoreMLMessage().Message(5, array));
    }

    /// <summary>A feature holding one double.</summary>
    internal static CoreMLMessage DoubleFeature(string name) =>
        new CoreMLMessage().Text(1, name).Message(3, new CoreMLMessage().Message(2, new CoreMLMessage()));
}
