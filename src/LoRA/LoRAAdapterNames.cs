using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.LoRA.Adapters;

namespace AiDotNet.LoRA;

/// <summary>
/// The names of the library's LoRA adapters in a saved LoRA configuration. A user's own adapter has none, so it is listed as
/// missing after loading.
/// </summary>
internal static class LoRAAdapterNames
{
    private static readonly Dictionary<string, Type> TypesByName = new Type[]
    {
        typeof(AdaLoRAAdapter<>),
        typeof(ChainLoRAAdapter<>),
        typeof(DVoRAAdapter<>),
        typeof(DeltaLoRAAdapter<>),
        typeof(DenseLoRAAdapter<>),
        typeof(DoRAAdapter<>),
        typeof(DyLoRAAdapter<>),
        typeof(FloraAdapter<>),
        typeof(GLoRAAdapter<>),
        typeof(GraphConvolutionalLoRAAdapter<>),
        typeof(HRAAdapter<>),
        typeof(LoHaAdapter<>),
        typeof(LoKrAdapter<>),
        typeof(LoRADropAdapter<>),
        typeof(LoRAFAAdapter<>),
        typeof(LoRAPlusAdapter<>),
        typeof(LoRAXSAdapter<>),
        typeof(LoRETTAAdapter<>),
        typeof(LoftQAdapter<>),
        typeof(LongLoRAAdapter<>),
        typeof(MoRAAdapter<>),
        typeof(MultiLoRAAdapter<>),
        typeof(NOLAAdapter<>),
        typeof(PiSSAAdapter<>),
        typeof(QALoRAAdapter<>),
        typeof(QLoRAAdapter<>),
        typeof(ReLoRAAdapter<>),
        typeof(RoSAAdapter<>),
        typeof(SLoRAAdapter<>),
        typeof(StandardLoRAAdapter<>),
        typeof(TiedLoRAAdapter<>),
        typeof(VBLoRAAdapter<>),
        typeof(VeRAAdapter<>),
        typeof(XLoRAAdapter<>)
    }.ToDictionary(type => type.Name.Substring(0, type.Name.IndexOf('`')), StringComparer.Ordinal);

    /// <summary>The saved name of an adapter type, or null when it is not one of the library's adapters.</summary>
    internal static string? NameOf(Type adapterType)
    {
        if (!adapterType.IsGenericType) return null;
        var definition = adapterType.GetGenericTypeDefinition();
        foreach (var entry in TypesByName)
        {
            if (entry.Value == definition) return entry.Key;
        }

        return null;
    }

    /// <summary>The adapter type a saved name stands for, or null when the name is not on the list.</summary>
    internal static Type? TypeOf<T>(string? name) =>
        name is not null && TypesByName.TryGetValue(name, out var definition) ? definition.MakeGenericType(typeof(T)) : null;
}
