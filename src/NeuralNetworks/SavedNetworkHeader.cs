namespace AiDotNet.NeuralNetworks;

/// <summary>How the parameter values of a serialized network are stored.</summary>
internal enum SerializedParameterEncoding : byte
{
    /// <summary>8-byte IEEE doubles, used for every T other than float.</summary>
    Float64 = 0,

    /// <summary>4-byte IEEE floats, exact for a float network.</summary>
    Float32 = 1,
}

/// <summary>
/// The start of a saved network: how many layers follow and the type of the first. A model with a fixed set of layers reads
/// it to refuse a file of another network before it changes itself.
/// </summary>
internal static class SavedNetworkHeader
{
    internal const int Magic = 0x4E444941; // "AIDN" (little-endian int)

    /// <summary>
    /// 11 describes a layer inside another one without its values when the outer layer's values include them. A reader of
    /// format 10 does not know that form, so it has to refuse the file.
    /// </summary>
    internal const int Version = 11;

    /// <summary>
    /// The format of a network without the layers its published files hold (see <see cref="TrainedPartScope"/>). An earlier
    /// reader refuses it, and so does this one without those files.
    /// </summary>
    internal const int TrainedPartVersion = 12;

    /// <summary>Stands in place of the number of values of a layer that has the published ones.</summary>
    internal const int PublishedValues = -1;

    /// <summary>The oldest format that is still read. It has the values in both places.</summary>
    internal const int OldestVersion = 10;

    // Validate before installing any declared state. The descriptor follows in the payload window
    // that excludes the state trailer, so the caller needs the offset of its first byte.
    internal static long ReadPrefix(Stream source)
    {
        source.Position = 0;
        using var reader = new BinaryReader(source, System.Text.Encoding.UTF8, leaveOpen: true);
        try
        {
            if (reader.ReadInt32() != Magic)
                throw new InvalidDataException("Expected a versioned AIDN neural-network payload.");
            int version = reader.ReadInt32();
            if (version == TrainedPartVersion)
            {
                if (TrainedPartScope.IsReading) return source.Position;
                throw new InvalidDataException(
                    "This network was saved without its published weights. Only the result it was saved in can open it.");
            }

            if (version is < OldestVersion or > Version)
                throw new InvalidDataException(
                    $"Serialized network format version {version} is unsupported. Expected {OldestVersion} to {Version}.");
            return source.Position;
        }
        catch (EndOfStreamException ex)
        {
            throw new InvalidDataException("Expected a versioned AIDN neural-network payload.", ex);
        }
    }

    internal static (SerializedParameterEncoding Encoding, int MirrorCount, int Layers) ReadDescriptor<T>(
        NeuralNetworkArchitecture<T> architecture, BinaryReader reader, bool adopt)
    {
        var encoding = (SerializedParameterEncoding)reader.ReadByte();
        if (encoding != SerializedParameterEncoding.Float64 && encoding != SerializedParameterEncoding.Float32)
            throw new InvalidDataException($"Serialized network declares unknown parameter encoding {(byte)encoding}.");
        architecture.ReadAndRestoreDescriptor(reader, apply: adopt);
        int mirrorCount = reader.ReadInt32();
        int layers = reader.ReadInt32();
        if (layers < 0) throw new InvalidDataException("Serialized network declares a negative layer count.");
        return (encoding, mirrorCount, layers);
    }

    /// <summary>The layer count and the first layer's type, or null for a payload without them, which
    /// <see cref="NeuralNetworkBase{T}.Deserialize(Stream)"/> refuses for its format. The stream keeps its position.</summary>
    public static (int Layers, string FirstType)? Read<T>(NeuralNetworkArchitecture<T> architecture, Stream source)
    {
        long start = source.Position;
        try
        {
            ReadPrefix(source);
            using var reader = new BinaryReader(source, System.Text.Encoding.UTF8, leaveOpen: true);
            int layers = ReadDescriptor(architecture, reader, adopt: false).Layers;
            return (layers, layers > 0 ? reader.ReadString() : string.Empty);
        }
        catch (Exception ex) when (ex is EndOfStreamException or InvalidDataException)
        {
            return null;
        }
        finally
        {
            source.Position = start;
        }
    }
}
