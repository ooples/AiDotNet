using System.IO;
using AiDotNet.Models;
using AiDotNet.Serialization;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Helpers;

/// <summary>Reads single parts of a saved result's JSON, before the model it belongs to exists.</summary>
internal static class ModelResultJson
{
    /// <summary>The saved model's type and constructor arguments, or <c>null</c> when the JSON doesn't have them.</summary>
    internal static JObject? FindSkeleton(string json)
        => Find(json, reader => reader.TokenType == JsonToken.StartObject ? JObject.Load(reader) : null,
            "OptimizationResult", "BestSolution");

    /// <summary>Only the metadata: creating the model in the file is what the caller's factory is for.</summary>
    internal static ModelMetadata<T> ReadMetadata<T>(string json)
    {
        var serializer = JsonSerializer.Create(new JsonSerializerSettings
        {
            // Matches serialization and minimizes type info exposure
            TypeNameHandling = TypeNameHandling.Auto,
            SerializationBinder = new SafeSerializationBinder(),
            Converters = JsonConverterRegistry.GetAllConverters(),
            ConstructorHandling = ConstructorHandling.AllowNonPublicDefaultConstructor
        });
        return Find(json, serializer.Deserialize<ModelMetadata<T>>, "ModelMetaData") ?? new ModelMetadata<T>();
    }

    private static TValue? Find<TValue>(string json, Func<JsonReader, TValue?> read, params string[] path)
        where TValue : class
    {
        using var reader = new JsonTextReader(new StringReader(json)) { DateParseHandling = DateParseHandling.None };
        int level = 0;
        while (reader.Read())
        {
            // A property at a depth we aren't in, or one with another name, is passed over with everything in it.
            if (reader.TokenType != JsonToken.PropertyName) continue;
            if (!string.Equals(reader.Value as string, path[level], StringComparison.Ordinal))
            {
                reader.Skip();
                continue;
            }

            reader.Read();
            if (++level == path.Length) return read(reader);
            if (reader.TokenType != JsonToken.StartObject) return null;
        }

        return null;
    }
}
