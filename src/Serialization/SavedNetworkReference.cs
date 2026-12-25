using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Serialization;

/// <summary>Stands in the JSON for a network whose state is saved as its own bytes.</summary>
[InfraType(InfraType.Persistence)]
internal sealed class SavedNetworkReference
{
    /// <summary>The assembly the network's type is in.</summary>
    public string? Assembly { get; set; }

    /// <summary>The network's full type name.</summary>
    public string TypeName { get; set; } = string.Empty;

    internal static SavedNetworkReference To(Type type)
    {
        new SafeSerializationBinder().BindToName(type, out string? assembly, out string? name);
        return new SavedNetworkReference { Assembly = assembly, TypeName = name ?? type.FullName ?? type.Name };
    }

    /// <summary>The network's type. Only an allowed type is resolved.</summary>
    internal Type Resolve() => new SafeSerializationBinder().BindToType(Assembly, TypeName);
}
