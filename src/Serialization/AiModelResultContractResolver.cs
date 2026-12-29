using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.ExceptionServices;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.Statistics;
using AiDotNet.CausalDiscovery;
using AiDotNet.Preprocessing;
using Newtonsoft.Json;
using Newtonsoft.Json.Serialization;

namespace AiDotNet.Serialization;

internal sealed class AiModelResultContractResolver : DefaultContractResolver
{
    internal bool HasDiffusionContract { get; private set; }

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

    /// <summary>A shared resolver: it keeps the contracts it has built, and is safe to use from several threads.</summary>
    internal static AiModelResultContractResolver Instance { get; } = new();

    protected override IList<JsonProperty> CreateProperties(Type type, MemberSerialization memberSerialization)
    {
        var properties = base.CreateProperties(type, memberSerialization);

        if (IsNeuralNetworkArchitecture(type) || IsOrDerivesFromRawGeneric(type, typeof(NeuralNetworkBase<>)))
        {
            properties = properties
                .Where(p => !string.Equals(p.PropertyName, "Layers", StringComparison.OrdinalIgnoreCase))
                .ToList();
        }

        if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(OptimizationResult<,,>))
        {
            var best = properties.First(p => p.PropertyName == "BestSolution");
            if (best.ValueProvider is { } inner)
            {
                // Declared as object, so the JSON can hold the reference where the model would be.
                best.PropertyType = typeof(object);
                best.ValueProvider = new BestSolutionProvider(inner);
            }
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
    /// Writes a network, agent or diffusion model as its type only. Its state is saved as its own bytes, which also say how it
    /// was built. Most networks have no constructor the JSON library could call, and JSON has none of a diffusion model's parts.
    /// </summary>
    private sealed class BestSolutionProvider : IValueProvider
    {
        private readonly IValueProvider _inner;

        public BestSolutionProvider(IValueProvider inner) => _inner = inner;

        public object? GetValue(object target)
        {
            object? value = _inner.GetValue(target);
            return value is not null && (IsOrDerivesFromRawGeneric(value.GetType(), typeof(NeuralNetworkBase<>))
                    || IsOrDerivesFromRawGeneric(value.GetType(), typeof(ReinforcementLearningAgentBase<>))
                    || (IsOrDerivesFromRawGeneric(value.GetType(), typeof(AiDotNet.Diffusion.DiffusionModelBase<>))
                        && AiDotNet.Models.CloneEngine.DescribesConstruction(value)))
                ? SavedNetworkReference.To(value.GetType())
                : value;
        }

        public void SetValue(object target, object? value)
        {
            if (value is SavedNetworkReference reference)
            {
                target.GetType().GetProperty("SavedNetwork", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
                    ?.SetValue(target, reference);
                return;
            }

            _inner.SetValue(target, value);
        }
    }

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

