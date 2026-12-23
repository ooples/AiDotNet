namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The start of a saved network: how many layers follow and the type of the first. A model with a fixed set of layers reads
/// it to refuse a file of another network before it changes itself.
/// </summary>
internal static class SavedNetworkHeader
{
    // As NeuralNetworkBase writes them: "AIDN", and the first format version that stores the architecture before the layers.
    private const int Magic = 0x4E444941;
    private const int FirstVersionWithArchitecture = 10;

    /// <summary>The layer count and the first layer's type, or null for a payload without them, which
    /// <see cref="NeuralNetworkBase{T}.Deserialize(Stream)"/> refuses for its format. The stream keeps its position.</summary>
    public static (int Layers, string FirstType)? Read<T>(NeuralNetworkArchitecture<T> architecture, Stream source)
    {
        long start = source.Position;
        try
        {
            source.Position = 0;
            using var reader = new BinaryReader(source, System.Text.Encoding.UTF8, leaveOpen: true);
            if (reader.ReadInt32() != Magic || reader.ReadInt32() < FirstVersionWithArchitecture) return null;
            _ = reader.ReadByte();   // the encoding of the weights
            architecture.ReadAndRestoreDescriptor(reader, apply: false);
            _ = reader.ReadInt32();  // the architecture's own layers
            int layers = reader.ReadInt32();
            return (layers, layers > 0 ? reader.ReadString() : string.Empty);
        }
        catch (EndOfStreamException)
        {
            return null;
        }
        finally
        {
            source.Position = start;
        }
    }
}
