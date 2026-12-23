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
    // Words that mark a setting as a secret wherever they stand in its name.
    private static readonly HashSet<string> SecretWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "password", "passwords", "passwd", "passphrase", "pwd", "secret", "secrets", "credential", "credentials", "connectionstring"
    };

    // Words that do so only at the end of the name: "ApiKey" and "access_token_2", but not "KeyMetric" or "TokenCount".
    private static readonly HashSet<string> SecretLastWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "key", "apikey", "apikeys", "accesskey", "accesskeys", "token", "auth", "authorization", "bearer", "cookie", "signature",
        "sas", "dsn", "webhook"
    };

    // What may follow such a last word without changing its meaning.
    private static readonly HashSet<string> Qualifiers = new(StringComparer.OrdinalIgnoreCase) { "id", "value", "text", "header" };

    // How keys and tokens of common services begin, and their least length: "sk-learn" is too short to be one.
    private static readonly (string Prefix, int Length)[] SecretPrefixes =
    [
        ("eyJ", 32), ("sk-", 32), ("sk_", 32), ("ghp_", 32), ("gho_", 32), ("github_pat_", 32), ("glpat-", 24), ("xoxb-", 32),
        ("xoxp-", 32), ("AKIA", 20), ("AIza", 32), ("hf_", 32)
    ];

    // Entries of connection strings and addresses, with the least length of what follows: "token=short" is not one.
    private static readonly (string Name, int Length)[] SecretEntries =
    [
        ("password=", 1), ("pwd=", 1), ("accountkey=", 1), ("sharedaccesskey=", 1), ("sharedaccesssignature=", 1), ("secret=", 8),
        ("apikey=", 8), ("api_key=", 8), ("access_token=", 8), ("token=", 16), ("sig=", 16)
    ];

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
                && LooksLikeSecretName(property.Name)
                || child is JValue { Type: JTokenType.String, Value: string text } && LooksLikeSecret(text))
            {
                // The path names the setting, never its value.
                leftOut.Add(child.Path);
                (child is JValue && child.Parent is JProperty owner ? owner : child).Remove();
                continue;
            }

            RemoveSecrets(child, leftOut);
        }
    }

    internal static bool LooksLikeSecret(string text)
    {
        var trimmed = text.Trim();
        if (trimmed.StartsWith("-----BEGIN", StringComparison.Ordinal)) return true;
        if (trimmed.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase)) trimmed = trimmed.Substring(7).TrimStart();
        if (!trimmed.Any(char.IsWhiteSpace) && (trimmed.Length < text.Trim().Length && trimmed.Length >= 16
            || SecretPrefixes.Any(known => trimmed.Length >= known.Length && trimmed.StartsWith(known.Prefix, StringComparison.Ordinal))))
        {
            return true;
        }

        return SecretEntries.Any(entry => HasEntry(trimmed, entry.Name, entry.Length)) || HasLogin(trimmed);
    }

    // True when the entry stands at the start or after a separator and has a value of at least the given length.
    private static bool HasEntry(string text, string name, int length)
    {
        for (int at = text.IndexOf(name, StringComparison.OrdinalIgnoreCase); at >= 0;
             at = text.IndexOf(name, at + 1, StringComparison.OrdinalIgnoreCase))
        {
            int start = at + name.Length;
            int end = text.IndexOfAny([';', '&', ' ', ',', '"', '\''], start);
            if ((at == 0 || !char.IsLetterOrDigit(text[at - 1]) && text[at - 1] != '_')
                && (end < 0 ? text.Length : end) - start >= length)
            {
                return true;
            }
        }

        return false;
    }

    // An address with a user name in it: scheme://user@host
    private static bool HasLogin(string text)
    {
        int scheme = text.IndexOf("://", StringComparison.Ordinal);
        if (scheme < 0) return false;
        int end = text.IndexOfAny(['/', '?', '#', ' '], scheme + 3);
        int at = text.IndexOf('@', scheme + 3);
        return at >= 0 && (end < 0 || at < end);
    }

    internal static bool LooksLikeSecretName(string name)
    {
        var words = Words(name);
        while (words.Count > 1 && Qualifiers.Contains(words[words.Count - 1])) words.RemoveAt(words.Count - 1);
        if (words.Count == 0) return false;
        if (words.Any(SecretWords.Contains) || SecretLastWords.Contains(words[words.Count - 1])) return true;
        for (int i = 1; i < words.Count; i++)
        {
            string pair = words[i - 1] + words[i];
            if (SecretWords.Contains(pair) || i == words.Count - 1 && SecretLastWords.Contains(pair)) return true;
        }

        return false;
    }

    // The words of a name, without digits and separators: "ApiKey", "api_key" and "API-KEY-2" are all "api" and "key".
    private static List<string> Words(string name)
    {
        var words = new List<string>();
        int start = -1;
        for (int i = 0; i <= name.Length; i++)
        {
            bool letter = i < name.Length && char.IsLetter(name[i]);
            bool begins = letter && start >= 0 && char.IsUpper(name[i])
                          && (char.IsLower(name[i - 1]) || i + 1 < name.Length && char.IsLower(name[i + 1]));
            if (start >= 0 && (!letter || begins))
            {
                words.Add(name.Substring(start, i - start));
                start = -1;
            }

            if (letter && start < 0) start = i;
        }

        return words;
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
