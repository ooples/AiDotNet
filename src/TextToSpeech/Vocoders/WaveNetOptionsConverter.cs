using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>Preserves saved native dimensions over legacy shared aliases, independently of property order.</summary>
internal sealed class WaveNetOptionsConverter : JsonConverter
{
    public override bool CanWrite => false;
    public override bool CanConvert(Type objectType) => typeof(WaveNetOptions).IsAssignableFrom(objectType);

    public override object? ReadJson(JsonReader reader, Type objectType, object? existingValue, JsonSerializer serializer)
    {
        if (reader.TokenType == JsonToken.Null) return null;
        var data = JObject.Load(reader);
        // Old configurations stored this width under HiddenDim. A native value wins in either JSON order.
        if (data.GetValue("HiddenDim", StringComparison.OrdinalIgnoreCase) is { } legacyWidth
            && data.GetValue("ResidualChannels", StringComparison.OrdinalIgnoreCase) is null)
            data["ResidualChannels"] = legacyWidth;
        foreach (var alias in data.Properties().Where(p => p.Name.Equals("HiddenDim", StringComparison.OrdinalIgnoreCase)).ToArray())
            alias.Remove();
        foreach (var pair in new[] { ("UpsampleScales", "HopSize") })
            if (data.GetValue(pair.Item1, StringComparison.OrdinalIgnoreCase) is not null)
                foreach (var alias in data.Properties().Where(p => p.Name.Equals(pair.Item2, StringComparison.OrdinalIgnoreCase)).ToArray())
                    alias.Remove();
        var options = existingValue ?? serializer.ContractResolver.ResolveContract(objectType).DefaultCreator?.Invoke()
            ?? throw new JsonSerializationException($"Cannot construct {objectType.FullName} options.");
        using var normalized = data.CreateReader();
        serializer.Populate(normalized, options);
        return options;
    }

    public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer)
        => throw new NotSupportedException("Serialization uses the default options contract.");
}
