using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Engines;
using Newtonsoft.Json;
using Newtonsoft.Json.Converters;
using Newtonsoft.Json.Linq;
using Newtonsoft.Json.Serialization;

namespace AiDotNet.Serialization;

/// <summary>
/// Writes a <see cref="DeploymentConfiguration"/> as text and reads it back. The telemetry address and everything that looks
/// like a password, key, token or connection string stays out of the text, and is listed when the result is loaded.
/// </summary>
internal static class DeploymentSettingsSerializer
{
    // The settings classes as this library declares them: a user's subclass is written with these members only.
    private static readonly Type[] SettingsTypes =
    [
        typeof(DeploymentConfiguration), typeof(QuantizationConfiguration), typeof(LayerQuantizationParams), typeof(CacheConfig),
        typeof(VersioningConfig), typeof(ABTestingConfig), typeof(ABTest), typeof(TelemetryConfig), typeof(ExportConfig),
        typeof(GpuAccelerationConfig), typeof(CompressionConfig), typeof(ProfilingConfig)
    ];

    private static readonly JsonSerializerSettings Settings = new()
    {
        TypeNameHandling = TypeNameHandling.None,
        MetadataPropertyHandling = MetadataPropertyHandling.Ignore,
        ContractResolver = new SettingsContractResolver(),
        Converters = { new StringEnumConverter() },
        // Lists and dictionaries with default entries are replaced by the saved ones, not extended with them.
        ObjectCreationHandling = ObjectCreationHandling.Replace
    };

    /// <summary>The settings as JSON text; the names of the settings that were left out are added to <paramref name="leftOut"/>.</summary>
    internal static string Write(DeploymentConfiguration configuration, ISet<string> leftOut)
    {
        var json = JObject.FromObject(configuration, JsonSerializer.Create(Settings));
        if (!string.IsNullOrEmpty(configuration.Telemetry?.ExportEndpoint))
            leftOut.Add($"{nameof(DeploymentConfiguration.Telemetry)}.{nameof(TelemetryConfig.ExportEndpoint)}");
        RemoveSecrets(json, leftOut);
        return json.ToString(Formatting.None);
    }

    /// <summary>Reads what <see cref="Write"/> wrote.</summary>
    /// <exception cref="JsonException">The text is damaged or holds a value a setting does not allow.</exception>
    internal static DeploymentConfiguration? Read(string json) =>
        JsonConvert.DeserializeObject<DeploymentConfiguration>(json, Settings);

    private static void RemoveSecrets(JToken token, ISet<string> leftOut)
    {
        foreach (var child in token.Children().ToList())
        {
            if (child is JProperty { Value: JValue { Type: JTokenType.String } } property
                && SecretSettings.LooksLikeSecretName(property.Name)
                || child is JValue { Type: JTokenType.String, Value: string text } && SecretSettings.LooksLikeSecret(text))
            {
                // The path names the setting, never its value.
                leftOut.Add(child.Path);
                (child is JValue && child.Parent is JProperty owner ? owner : child).Remove();
                continue;
            }

            RemoveSecrets(child, leftOut);
        }
    }

    private sealed class SettingsContractResolver : DefaultContractResolver
    {
        public override JsonContract ResolveContract(Type type) =>
            base.ResolveContract(SettingsTypes.FirstOrDefault(known => known.IsAssignableFrom(type)) ?? type);

        protected override List<MemberInfo> GetSerializableMembers(Type objectType)
        {
            var members = base.GetSerializableMembers(objectType);
            // Measured during the build and not public, but the bit widths of the saved weights follow from it.
            if (objectType == typeof(QuantizationConfiguration)
                && objectType.GetProperty(nameof(QuantizationConfiguration.AllocatedLayerBitWidths),
                    BindingFlags.Instance | BindingFlags.NonPublic) is { } allocated)
            {
                members.Add(allocated);
            }

            return members;
        }

        protected override JsonProperty CreateProperty(MemberInfo member, MemberSerialization memberSerialization)
        {
            var property = base.CreateProperty(member, memberSerialization);
            if (member.DeclaringType == typeof(TelemetryConfig) && member.Name == nameof(TelemetryConfig.ExportEndpoint))
            {
                property.Ignored = true;
            }
            else if (member.DeclaringType == typeof(QuantizationConfiguration)
                     && member.Name == nameof(QuantizationConfiguration.AllocatedLayerBitWidths))
            {
                property.Ignored = false;
                property.Readable = true;
                property.ObjectCreationHandling = ObjectCreationHandling.Reuse; // it has no setter
            }

            return property;
        }
    }
}
