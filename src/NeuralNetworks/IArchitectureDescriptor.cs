using System.IO;

namespace AiDotNet.NeuralNetworks;

/// <summary>An architecture's scalar settings as bytes, reachable where the numeric type is not known.</summary>
internal interface IArchitectureDescriptor
{
    /// <summary>Writes every scalar setting.</summary>
    void WriteDescriptor(BinaryWriter writer);

    /// <summary>Replaces every scalar setting with the written one.</summary>
    void ReadAndRestoreDescriptor(BinaryReader reader);
}
