using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.ExceptionServices;
using AiDotNet.Interfaces;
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

    private readonly bool _skipsModel;

    /// <param name="skipsModel">
    /// Whether reading passes over the model in the file, because the caller already has the instance that takes the
    /// saved state.
    /// </param>
    internal AiModelResultContractResolver(bool skipsModel = false) => _skipsModel = skipsModel;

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
            if (_skipsModel && definition == typeof(OptimizationResult<,,>)) property.ShouldDeserialize = _ => false;
        }

        return property;
    }

    /// <summary>
    /// Creates a model with its constructor's own defaults for the arguments that the file does not have.
    /// </summary>
    /// <remarks>
    /// The JSON contract passes 0 or null for them, which constructors that check their arguments refuse, such as an
    /// anomaly detector's contamination. The model's own serializer restores the real values afterwards.
    /// </remarks>
    protected override JsonObjectContract CreateObjectContract(Type objectType)
    {
        var contract = base.CreateObjectContract(objectType);
        if (contract.DefaultCreator is not null || contract.OverrideCreator is not null
            || !ModelSkeletonConverter.IsFullModel(objectType))
        {
            return contract;
        }

        var constructors = objectType.GetConstructors();
        if (constructors.Length != 1) return contract;
        var constructor = constructors[0];
        var parameters = constructor.GetParameters();
        if (parameters.Length != contract.CreatorParameters.Count) return contract;

        contract.OverrideCreator = arguments =>
        {
            try
            {
                return constructor.Invoke(arguments.Select((value, i) => value ?? DefaultOf(parameters[i])).ToArray());
            }
            catch (TargetInvocationException failure) when (failure.InnerException is not null)
            {
                ExceptionDispatchInfo.Capture(failure.InnerException).Throw();
                throw;
            }
        };
        return contract;
    }

    private static object? DefaultOf(ParameterInfo parameter)
    {
        if (!parameter.HasDefaultValue || parameter.DefaultValue is not { } value) return null;

        // Reflection reports the default of a nullable enumeration as its number.
        return Nullable.GetUnderlyingType(parameter.ParameterType) is { IsEnum: true } enumeration
            ? Enum.ToObject(enumeration, value)
            : value;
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

