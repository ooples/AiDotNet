using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>Reads vocoder options, and gives options saved by an older release the settings their network was built and
/// trained with, where a later release added an option whose default is another network.</summary>
internal sealed class SavedVocoderOptionsConverter : JsonConverter
{
    public override bool CanWrite => false;
    public override bool CanConvert(Type objectType) => typeof(VocoderOptions).IsAssignableFrom(objectType);

    /// <summary>Applies <see cref="AiDotNet.Models.ISavedOptionsUpgrade"/> for the settings the file names.</summary>
    internal static void Upgrade(object options, IEnumerable<string> names)
    {
        if (options is AiDotNet.Models.ISavedOptionsUpgrade saved) saved.UpgradeSaved(names.ToList());
    }

    public override object? ReadJson(JsonReader reader, Type objectType, object? existingValue, JsonSerializer serializer)
    {
        if (reader.TokenType == JsonToken.Null) return null;
        var data = JObject.Load(reader);
        var options = existingValue ?? serializer.ContractResolver.ResolveContract(objectType).DefaultCreator?.Invoke()
            ?? throw new JsonSerializationException($"Cannot construct {objectType.FullName} options.");
        using var saved = data.CreateReader();
        serializer.Populate(saved, options);
        Upgrade(options, data.Properties().Select(p => p.Name));
        return options;
    }

    public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer)
        => throw new NotSupportedException("Serialization uses the default options contract.");
}
