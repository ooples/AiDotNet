using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.CausalDiscovery;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Preprocessing;
using Newtonsoft.Json;
using Newtonsoft.Json.Serialization;

namespace AiDotNet.Serialization;

internal sealed class AiModelResultContractResolver : DefaultContractResolver
{
    private readonly bool _hasFactoryModel;
    internal bool HasDiffusionContract { get; private set; }

    internal AiModelResultContractResolver(bool hasFactoryModel = false)
        => _hasFactoryModel = hasFactoryModel;

    /// <summary>A shared resolver: it keeps the contracts it has built, and is safe to use from several threads.</summary>
    internal static AiModelResultContractResolver Instance { get; } = new();

    protected override IList<JsonProperty> CreateProperties(Type type, MemberSerialization memberSerialization)
    {
        var properties = base.CreateProperties(type, memberSerialization);
        // LoadModel(path, factory) restores the factory model from SerializedModelData, then assigns
        // BestSolution to that instance. The duplicate JSON object may have no JSON constructor.
        if (_hasFactoryModel && type.IsGenericType
            && type.GetGenericTypeDefinition() == typeof(AiDotNet.Models.Results.OptimizationResult<,,>))
        {
            foreach (var property in properties)
                if (property.UnderlyingName == "BestSolution")
                    property.ShouldDeserialize = _ => false;
        }

        if (IsNeuralNetworkArchitecture(type) || IsOrDerivesFromRawGeneric(type, typeof(NeuralNetworkBase<>)))
        {
            properties = properties
                .Where(p => !string.Equals(p.PropertyName, "Layers", StringComparison.OrdinalIgnoreCase))
                .ToList();
        }

        // SerializedModelData holds the diffusion weights. JSON cannot reconstruct injected networks
        // from their public properties. LoadModel(filePath, modelFactory) supplies them, and a
        // factory-free restore must report incompatible dimensions instead of guessing a network.
        if (ImplementsRawGeneric(type, typeof(IDiffusionModel<>)))
        {
            // Track constructor failures only on the per-load resolver, never on the shared serialization cache.
            if (!ReferenceEquals(this, Instance)) HasDiffusionContract = true;
            properties = properties
                .Where(p => p.PropertyType is null || !DiffusionParts.Any(part => ImplementsRawGeneric(p.PropertyType, part)))
                .ToList();
        }

        if (type.GetInterfaces().Any(implemented => implemented.IsGenericType
            && implemented.GetGenericTypeDefinition() == typeof(IDataTransformer<,,>)))
        {
            foreach (var property in properties)
            {
                if (property.PropertyType is { } held && typeof(IModelSerializer).IsAssignableFrom(held))
                {
                    property.Converter = new NestedModelJsonConverter();
                }
                else if (property.ValueProvider is { } provider)
                {
                    property.ValueProvider = new RestorableValueProvider(provider, type, property.PropertyName);
                }
            }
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


    /// <summary>
    /// Refuses to save a transformer's field that loading could not restore. The JSON library would fail on some of
    /// these with an unrelated message, and write others (a random generator, a model) as if they had been saved.
    /// </summary>
    private sealed class RestorableValueProvider : IValueProvider
    {
        private static readonly Type[] NotRestorable =
        {
            typeof(Delegate), typeof(Random), typeof(Stream), typeof(IEngine), typeof(IModelSerializer),
            typeof(ICausalDiscoveryAlgorithm<>), typeof(IAudioEnhancer<>), typeof(IAudioEffect<>),
        };

        private readonly IValueProvider _inner;
        private readonly Type _owner;
        private readonly string? _field;

        public RestorableValueProvider(IValueProvider inner, Type owner, string? field)
        {
            _inner = inner;
            _owner = owner;
            _field = field;
        }

        public object? GetValue(object target)
        {
            object? value = _inner.GetValue(target);
            if (value is null or ICollection { Count: 0 }) return value;
            if (Find(value.GetType()) is { } refused)
            {
                throw new JsonSerializationException(
                    $"{_owner.Name.Split('`')[0]} cannot be saved: its field '{_field}' holds a {refused.Name.Split('`')[0]}, " +
                    "which cannot be restored from a file. Build this transformer in code after loading instead, or " +
                    "create it without that argument if it is optional.");
            }

            return value;
        }

        public void SetValue(object target, object? value) => _inner.SetValue(target, value);

        // The type itself, or one it is a collection or tuple of.
        private static Type? Find(Type type)
        {
            if (NotRestorable.Any(refused => refused.IsAssignableFrom(type)
                || type.GetInterfaces().Any(implemented => implemented.IsGenericType && implemented.GetGenericTypeDefinition() == refused)))
            {
                return type;
            }

            if (type.IsArray) return type.GetElementType() is { } element ? Find(element) : null;
            return type.IsGenericType ? type.GetGenericArguments().Select(Find).FirstOrDefault(found => found is not null) : null;
        }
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

