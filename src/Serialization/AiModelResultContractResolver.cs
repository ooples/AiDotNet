using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.NeuralNetworks;
using Newtonsoft.Json.Serialization;

namespace AiDotNet.Serialization;

internal sealed class AiModelResultContractResolver : DefaultContractResolver
{
    protected override IList<JsonProperty> CreateProperties(Type type, MemberSerialization memberSerialization)
    {
        var properties = base.CreateProperties(type, memberSerialization);

        if (IsNeuralNetworkArchitecture(type) || IsOrDerivesFromRawGeneric(type, typeof(NeuralNetworkBase<>)))
        {
            properties = properties
                .Where(p => !string.Equals(p.PropertyName, "Layers", StringComparison.OrdinalIgnoreCase))
                .ToList();
        }

        // A diffusion model's networks are saved in the model's own bytes (SerializedModelData). Their JSON would hold only
        // the sizes that happen to be public, from which loading would build them a second time, wrongly or not at all.
        if (ImplementsRawGeneric(type, typeof(IDiffusionModel<>)))
        {
            properties = properties
                .Where(p => p.PropertyType is null || !DiffusionParts.Any(part => ImplementsRawGeneric(p.PropertyType, part)))
                .ToList();
        }

        return properties;
    }

    // Files written before the parts were left out still hold them, under names that match the constructor's parameters.
    protected override IList<JsonProperty> CreateConstructorParameters(System.Reflection.ConstructorInfo constructor, JsonPropertyCollection memberProperties)
    {
        var parameters = base.CreateConstructorParameters(constructor, memberProperties);
        if (constructor.DeclaringType is Type type && ImplementsRawGeneric(type, typeof(IDiffusionModel<>)))
        {
            foreach (var parameter in parameters)
            {
                if (parameter.PropertyType is Type part && DiffusionParts.Any(raw => ImplementsRawGeneric(part, raw))) parameter.Ignored = true;
            }
        }

        return parameters;
    }

    private static readonly Type[] DiffusionParts = { typeof(INoisePredictor<>), typeof(IVAEModel<>), typeof(IConditioningModule<>) };

    private static bool ImplementsRawGeneric(Type type, Type rawInterface) =>
        type.GetInterfaces().Append(type).Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == rawInterface);

    private static bool IsNeuralNetworkArchitecture(Type type)
    {
        return type.IsGenericType && type.GetGenericTypeDefinition() == typeof(NeuralNetworkArchitecture<>);
    }

    private static bool IsOrDerivesFromRawGeneric(Type type, Type rawGeneric)
    {
        // BaseType is null once the walk reaches the top of the chain, which is what the loop's null
        // check has always been for: object and every interface end it. Treating that as an error turns
        // a normal termination into a serialization failure.
        Type? candidate = type;
        while (candidate is not null && candidate != typeof(object))
        {
            var current = candidate.IsGenericType ? candidate.GetGenericTypeDefinition() : candidate;
            if (current == rawGeneric)
            {
                return true;
            }

            candidate = candidate.BaseType;
        }

        return false;
    }
}

