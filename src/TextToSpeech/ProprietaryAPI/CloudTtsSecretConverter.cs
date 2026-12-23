using Newtonsoft.Json;

namespace AiDotNet.TextToSpeech.ProprietaryAPI;

/// <summary>Reads a credential from JSON and writes null in its place, so a saved options file never holds it.</summary>
internal sealed class CloudTtsSecretConverter : JsonConverter
{
    /// <inheritdoc />
    public override bool CanConvert(Type objectType) => objectType == typeof(string);

    /// <inheritdoc />
    public override object? ReadJson(JsonReader reader, Type objectType, object? existingValue, JsonSerializer serializer)
        => reader.Value?.ToString() ?? existingValue;

    /// <inheritdoc />
    public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer) => writer.WriteNull();
}
