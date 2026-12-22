using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Statistics;
using Newtonsoft.Json;
using Newtonsoft.Json.Serialization;

namespace AiDotNet.Serialization;

internal sealed class AiModelResultContractResolver : DefaultContractResolver
{
    // Results whose properties have private setters. Without this they were written to the file and came back as zeros.
    private static readonly HashSet<Type> RestoredThroughPrivateSetters = new()
    {
        typeof(ErrorStats<>), typeof(PredictionStats<>), typeof(BasicStats<>), typeof(FoldResult<,,>)
    };

    /// <summary>A new contract for a type, for a resolver that changes it.</summary>
    internal JsonContract CreateUncachedContract(Type objectType) => CreateContract(objectType);

    protected override JsonProperty CreateProperty(MemberInfo member, MemberSerialization memberSerialization)
    {
        var property = base.CreateProperty(member, memberSerialization);
        if (member.DeclaringType is not { IsGenericType: true } declaring)
        {
            return property;
        }

        var definition = declaring.GetGenericTypeDefinition();
        if (RestoredThroughPrivateSetters.Contains(definition))
        {
            property.Writable |= member is PropertyInfo info && info.GetSetMethod(nonPublic: true) is not null;
        }
        else if (property.PropertyType is not null
            && (definition == typeof(OptimizationResult<,,>)
                && member.Name == nameof(OptimizationResult<double, object, object>.BestSolution)
                || definition == typeof(SavedModel<,,>)
                && member.Name == nameof(SavedModel<double, object, object>.Skeleton)))
        {
            property.Converter = new ModelSkeletonConverter(property.PropertyType);
        }

        return property;
    }

    protected override IList<JsonProperty> CreateProperties(Type type, MemberSerialization memberSerialization)
    {
        var properties = base.CreateProperties(type, memberSerialization);

        if (IsNeuralNetworkArchitecture(type) || IsOrDerivesFromRawGeneric(type, typeof(NeuralNetworkBase<>)))
        {
            properties = properties
                .Where(p => !string.Equals(p.PropertyName, "Layers", StringComparison.OrdinalIgnoreCase))
                .ToList();
        }

        return properties;
    }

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

