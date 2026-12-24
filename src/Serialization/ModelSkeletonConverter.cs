using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Newtonsoft.Json.Serialization;

namespace AiDotNet.Serialization;

/// <summary>
/// Writes a trained model inside a saved result as its type and constructor arguments only.
/// </summary>
/// <remarks>
/// A saved result holds the model's state as the bytes of the model's own serializer. The JSON next to it exists to
/// create an instance that can read those bytes. Writing the model's public properties there as well stored a second
/// copy of its state, which ignored what the model itself decides to save. Files that still hold that copy load as
/// before: the state they hold is ignored once the model has been created.
/// </remarks>
internal sealed class ModelSkeletonConverter : JsonConverter
{
    private static readonly SkeletonContractResolver Resolver = new();
    private readonly Type _declaredType;

    internal ModelSkeletonConverter(Type declaredType) => _declaredType = declaredType;

    public override bool CanConvert(Type objectType) => _declaredType.IsAssignableFrom(objectType);

    public override object? ReadJson(JsonReader reader, Type objectType, object? existingValue, JsonSerializer serializer)
    {
        if (reader.TokenType == JsonToken.Null) return null;
        var skeleton = JObject.Load(reader);
        var model = ModelCreation.CreateModelForLoading(typeof(double), header: null, skeleton, callerFactory: null).Model;
        return objectType.IsInstanceOfType(model)
            ? model
            : throw new JsonSerializationException($"The {model.GetType().Name} in the file cannot be used as {objectType.Name}.");
    }

    public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer)
    {
        var skeleton = JsonSerializer.Create(new JsonSerializerSettings
        {
            TypeNameHandling = serializer.TypeNameHandling,
            SerializationBinder = serializer.SerializationBinder,
            Converters = serializer.Converters.ToList(),
            ContractResolver = Resolver
        });

        // The declared type makes the serializer write the concrete type's name.
        if (value is null || !ModelConstructorArguments.AppliesTo(value.GetType())
            || ModelConstructorArguments.Save(value) is not { } arguments)
        {
            skeleton.Serialize(writer, value, _declaredType);
            return;
        }

        using var tokens = new JTokenWriter();
        skeleton.Serialize(tokens, value, _declaredType);
        if (tokens.Token is not JObject saved)
            throw new JsonSerializationException($"{value.GetType().Name} was not written as an object.");
        saved[ModelConstructorArguments.Member] = arguments;
        saved.WriteTo(writer);
    }

    private sealed class SkeletonContractResolver : DefaultContractResolver
    {
        private static readonly AiModelResultContractResolver Shared = new();

        protected override JsonContract CreateContract(Type objectType)
        {
            // A resolver of its own per type: contracts are cached per resolver, and the shared one must keep writing
            // every property.
            var contract = Shared.CreateUncachedContract(objectType);
            if (contract is JsonObjectContract model && IsFullModel(objectType))
            {
                var needed = new HashSet<JsonProperty>(model.CreatorParameters
                    .Select(parameter => model.Properties.GetClosestMatchProperty(parameter.PropertyName ?? string.Empty))
                    .OfType<JsonProperty>());
                foreach (var property in model.Properties.Where(property => !needed.Contains(property)))
                {
                    property.ShouldSerialize = _ => false;
                }
            }

            return contract;
        }
    }

    internal static bool IsFullModel(Type type) => type.GetInterfaces()
        .Any(contract => contract.IsGenericType && contract.GetGenericTypeDefinition() == typeof(IFullModel<,,>));
}
