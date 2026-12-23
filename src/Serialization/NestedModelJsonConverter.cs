using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Serialization;

/// <summary>
/// Saves a model that a transformer holds, such as the detector of an outlier filter, as its type and the bytes of its
/// own <see cref="IModelSerializer.Serialize"/>. Written member by member it would lose its fitted state.
/// </summary>
[InfraType(InfraType.Persistence)]
internal sealed class NestedModelJsonConverter : JsonConverter
{
    /// <inheritdoc />
    public override bool CanConvert(Type objectType) => typeof(IModelSerializer).IsAssignableFrom(objectType);

    /// <inheritdoc />
    public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer)
    {
        if (value is not IModelSerializer model)
        {
            writer.WriteNull();
            return;
        }

        var type = model.GetType();
        serializer.SerializationBinder.BindToName(type, out string? assembly, out string? name);
        if (name is null || DefaultConstructor(type) is null || !IsAllowed(serializer, assembly, name))
        {
            throw new JsonSerializationException(
                $"The {type.Name} at '{writer.Path}' cannot be saved: only an AiDotNet model that can be created without " +
                "arguments can be created again when the file is loaded.");
        }

        writer.WriteStartObject();
        writer.WritePropertyName("assembly");
        writer.WriteValue(assembly);
        writer.WritePropertyName("type");
        writer.WriteValue(name);
        writer.WritePropertyName("state");
        using (ModelPersistenceGuard.InternalOperation())
        {
            writer.WriteValue(Convert.ToBase64String(model.Serialize()));
        }

        writer.WriteEndObject();
    }

    /// <inheritdoc />
    public override object? ReadJson(JsonReader reader, Type objectType, object? existingValue, JsonSerializer serializer)
    {
        if (reader.TokenType == JsonToken.Null) return null;
        var saved = JObject.Load(reader);
        if (saved.Value<string>("type") is not { } name || saved.Value<string>("state") is not { } state)
        {
            throw new JsonSerializationException($"The model at '{reader.Path}' has no type or no state.");
        }

        var type = serializer.SerializationBinder.BindToType(saved.Value<string>("assembly"), name);
        if (!objectType.IsAssignableFrom(type) || DefaultConstructor(type) is not { } constructor)
        {
            throw new JsonSerializationException($"'{name}' cannot be loaded as the {objectType.Name} at '{reader.Path}'.");
        }

        var model = (IModelSerializer)constructor.Invoke(
            constructor.GetParameters().Select(parameter => parameter.DefaultValue).ToArray());
        using (ModelPersistenceGuard.InternalOperation())
        {
            model.Deserialize(Convert.FromBase64String(state));
        }

        return model;
    }

    private static System.Reflection.ConstructorInfo? DefaultConstructor(Type type) => type.IsAbstract
        ? null
        : type.GetConstructors().OrderBy(candidate => candidate.GetParameters().Length)
            .FirstOrDefault(candidate => candidate.GetParameters().All(parameter => parameter.HasDefaultValue));

    private static bool IsAllowed(JsonSerializer serializer, string? assembly, string name)
    {
        try
        {
            serializer.SerializationBinder.BindToType(assembly, name);
            return true;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }
}
