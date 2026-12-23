using System.Reflection;
using System.Text;
using AiDotNet.Deployment.Configuration;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Helpers;

/// <summary>
/// Descriptive and provenance metadata stored in the header of an AIMF model file (envelope version 2 and later).
/// </summary>
/// <remarks>
/// <para>
/// This is the AIMF counterpart of a Hugging Face model card's front matter and safetensors' <c>__metadata__</c>, of
/// ONNX's <c>producer_name</c>, <c>producer_version</c>, <c>model_version</c>, <c>doc_string</c> and
/// <c>metadata_props</c>, and of the descriptive fields of an MLflow <c>MLmodel</c> file. It sits in the header, so
/// it can be read with <see cref="ModelLoader.Inspect"/> without reading, decrypting or deserializing the payload.
/// </para>
/// <para>
/// The license is an SPDX license expression (for example <c>Apache-2.0</c>, <c>MIT OR Apache-2.0</c> or
/// <c>LicenseRef-Proprietary</c>), checked when the model is configured and again when the file is read.
/// </para>
/// <para><b>For Beginners:</b> This is the "label on the box": what the model is called, which version it is, who
/// made it, under which license you may use it, and which program wrote it. You set the descriptive parts through
/// <see cref="ExportConfig"/> (<c>ConfigureExport</c>) and read them back with <c>ModelLoader.Inspect(path).Metadata</c>.
/// </para>
/// </remarks>
public sealed class ModelFileMetadata
{
    /// <summary>The largest metadata section, in bytes of UTF-8 JSON, a file may carry.</summary>
    internal const int MaxSerializedBytes = 1024 * 1024;

    /// <summary>The most authors, tags or properties a file may carry.</summary>
    internal const int MaxEntries = 4096;

    internal const string DefaultProducerName = "AiDotNet";

    private const string ClipWordEndsKey = "clip_word_ends";

    private static readonly IReadOnlyList<string> NoStrings = Array.Empty<string>();
    private static readonly IReadOnlyDictionary<string, string> NoProperties =
        new Dictionary<string, string>(StringComparer.Ordinal);

    /// <summary>Metadata for a file written before envelope version 2, which carries none.</summary>
    internal static readonly ModelFileMetadata None = new(null, null, null, null, null, null, null, string.Empty,
        string.Empty, null, readsClipWordEnds: false);

    internal ModelFileMetadata(
        string? name,
        string? version,
        string? description,
        string? license,
        IEnumerable<string>? authors,
        IEnumerable<string>? tags,
        IEnumerable<KeyValuePair<string, string>>? properties,
        string producerName,
        string producerVersion,
        string? elementType,
        bool readsClipWordEnds = true)
    {
        ReadsClipWordEnds = readsClipWordEnds;
        Name = name;
        Version = version;
        Description = description;
        License = license;
        Authors = authors is null ? NoStrings : authors.ToList().AsReadOnly();
        Tags = tags is null ? NoStrings : tags.ToList().AsReadOnly();
        if (properties is null)
        {
            Properties = NoProperties;
        }
        else
        {
            var copy = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var pair in properties) copy[pair.Key] = pair.Value;
            Properties = copy;
        }

        ProducerName = producerName ?? string.Empty;
        ProducerVersion = producerVersion ?? string.Empty;
        ElementType = elementType;
    }

    /// <summary>Gets the model's name, or null when none was set.</summary>
    public string? Name { get; }

    /// <summary>Gets the model's version string, or null when none was set.</summary>
    public string? Version { get; }

    /// <summary>Gets a human-readable description of the model, or null when none was set.</summary>
    public string? Description { get; }

    /// <summary>Gets the SPDX license expression the model is distributed under, or null when none was set.</summary>
    public string? License { get; }

    /// <summary>Gets the model's authors, in the order they were given.</summary>
    public IReadOnlyList<string> Authors { get; }

    /// <summary>Gets free-form tags (task, domain, dataset and so on), in the order they were given.</summary>
    public IReadOnlyList<string> Tags { get; }

    /// <summary>Gets free-form string key/value properties, like ONNX <c>metadata_props</c>.</summary>
    public IReadOnlyDictionary<string, string> Properties { get; }

    /// <summary>Gets the name of the library that wrote the file ("AiDotNet"), or empty for a version-1 file.</summary>
    public string ProducerName { get; }

    /// <summary>Gets the version of the library that wrote the file, or empty for a version-1 file.</summary>
    public string ProducerVersion { get; }

    /// <summary>
    /// Gets the numeric element type of the model's parameters and tensors (<c>float32</c>, <c>float64</c>,
    /// <c>float16</c>, <c>int32</c> and so on, as in ONNX and MLflow signatures), or null when it is not known.
    /// </summary>
    public string? ElementType { get; }

    /// <summary>Whether the version that wrote the file reads the word ends in CLIP's vocabulary (see
    /// <see cref="Tokenization.ClipTokenIdNotice"/>).</summary>
    internal bool ReadsClipWordEnds { get; }

    /// <summary>The metadata every AIMF writer records: the producer, and nothing descriptive.</summary>
    internal static ModelFileMetadata ProducerOnly() =>
        new(null, null, null, null, null, null, null, DefaultProducerName, LibraryVersion, null);

    /// <summary>Builds the metadata written by the facade's save from the user's export configuration.</summary>
    internal static ModelFileMetadata FromExportConfig(ExportConfig? config, Type elementType)
    {
        string? element = ElementTypeName(elementType);
        if (config is null || !config.IncludeMetadata)
        {
            return new ModelFileMetadata(null, null, null, null, null, null, null, DefaultProducerName,
                LibraryVersion, element);
        }

        config.Validate();
        return new ModelFileMetadata(config.ModelName, config.ModelVersion, config.ModelDescription, config.License,
            config.Authors, config.Tags, config.Properties, DefaultProducerName, LibraryVersion, element);
    }

    /// <summary>Gets the ONNX-style name of a numeric element type, or null when it has none.</summary>
    internal static string? ElementTypeName(Type type)
    {
        if (type == typeof(float)) return "float32";
        if (type == typeof(double)) return "float64";
#if NET5_0_OR_GREATER
        if (type == typeof(Half)) return "float16";
#endif
        if (type == typeof(decimal)) return "decimal128";
        if (type == typeof(sbyte)) return "int8";
        if (type == typeof(byte)) return "uint8";
        if (type == typeof(short)) return "int16";
        if (type == typeof(ushort)) return "uint16";
        if (type == typeof(int)) return "int32";
        if (type == typeof(uint)) return "uint32";
        if (type == typeof(long)) return "int64";
        if (type == typeof(ulong)) return "uint64";
        if (type == typeof(bool)) return "bool";
        return type.FullName ?? type.Name;
    }

    private static readonly string LibraryVersion = ComputeLibraryVersion();

    private static string ComputeLibraryVersion()
    {
        {
            var assembly = typeof(ModelFileMetadata).Assembly;
            string? informational = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
            if (!string.IsNullOrWhiteSpace(informational) && informational is not null)
            {
                // Drop the "+<commit>" source-revision suffix so the version is stable across rebuilds of one release.
                int plus = informational.IndexOf('+');
                return plus >= 0 ? informational.Substring(0, plus) : informational;
            }

            return assembly.GetName().Version?.ToString() ?? string.Empty;
        }
    }

    /// <summary>Serializes the metadata as compact UTF-8 JSON with a fixed key order.</summary>
    internal byte[] ToJsonBytes()
    {
        var root = new JObject();
        AddIfSet(root, "name", Name);
        AddIfSet(root, "version", Version);
        AddIfSet(root, "description", Description);
        AddIfSet(root, "license", License);
        if (Authors.Count > 0) root["authors"] = new JArray(Authors);
        if (Tags.Count > 0) root["tags"] = new JArray(Tags);
        if (Properties.Count > 0)
        {
            var properties = new JObject();
            foreach (var key in Properties.Keys.OrderBy(k => k, StringComparer.Ordinal))
                properties[key] = Properties[key];
            root["properties"] = properties;
        }

        root["producer_name"] = ProducerName;
        root["producer_version"] = ProducerVersion;
        AddIfSet(root, "element_type", ElementType);
        if (ReadsClipWordEnds) root[ClipWordEndsKey] = true;

        byte[] bytes = Encoding.UTF8.GetBytes(root.ToString(Formatting.None));
        if (bytes.Length > MaxSerializedBytes)
        {
            throw new InvalidOperationException(
                $"The model metadata is {bytes.Length} bytes of JSON; at most {MaxSerializedBytes} bytes fit in an AIMF header.");
        }

        return bytes;
    }

    /// <summary>Parses metadata written by <see cref="ToJsonBytes"/>; rejects anything malformed.</summary>
    internal static ModelFileMetadata FromJsonBytes(byte[] json)
    {
        JObject root;
        try
        {
            using var text = new StringReader(Encoding.UTF8.GetString(json));
            using var reader = new JsonTextReader(text)
            {
                MaxDepth = 4,
                DateParseHandling = DateParseHandling.None,
                FloatParseHandling = FloatParseHandling.Decimal
            };
            root = JObject.Load(reader);

            // JObject.Load stops at the root's closing brace; the section must hold nothing after it but whitespace.
            if (reader.Read())
            {
                throw new JsonReaderException("The metadata section has content after its JSON object.");
            }
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException("The AIMF header's metadata section is not valid JSON.", ex);
        }

        string? license = ReadString(root, "license");
        if (license is not null && SpdxLicenseExpression.Validate(license) is { } licenseError)
        {
            throw new InvalidOperationException($"The AIMF header's license is not a valid SPDX expression: {licenseError}");
        }

        return new ModelFileMetadata(
            ReadString(root, "name"),
            ReadString(root, "version"),
            ReadString(root, "description"),
            license,
            ReadStringArray(root, "authors"),
            ReadStringArray(root, "tags"),
            ReadProperties(root),
            ReadString(root, "producer_name") ?? string.Empty,
            ReadString(root, "producer_version") ?? string.Empty,
            ReadString(root, "element_type"),
            root.TryGetValue(ClipWordEndsKey, StringComparison.Ordinal, out JToken? wordEnds) && wordEnds.Type == JTokenType.Boolean
                && wordEnds.Value<bool>());
    }

    private static void AddIfSet(JObject root, string key, string? value)
    {
        if (value is not null) root[key] = value;
    }

    private static string? ReadString(JObject root, string key)
    {
        if (!root.TryGetValue(key, StringComparison.Ordinal, out JToken? token) || token is null
            || token.Type == JTokenType.Null)
        {
            return null;
        }

        if (token.Type != JTokenType.String)
            throw new InvalidOperationException($"The AIMF header's metadata field '{key}' must be a string.");
        return token.Value<string>();
    }

    private static List<string>? ReadStringArray(JObject root, string key)
    {
        if (!root.TryGetValue(key, StringComparison.Ordinal, out JToken? token) || token is null
            || token.Type == JTokenType.Null)
        {
            return null;
        }

        if (token is not JArray array || array.Count > MaxEntries)
            throw new InvalidOperationException(
                $"The AIMF header's metadata field '{key}' must be an array of at most {MaxEntries} strings.");
        var values = new List<string>(array.Count);
        foreach (var item in array)
        {
            if (item.Type != JTokenType.String)
                throw new InvalidOperationException($"The AIMF header's metadata field '{key}' must hold only strings.");
            values.Add(item.Value<string>() ?? string.Empty);
        }

        return values;
    }

    private static List<KeyValuePair<string, string>>? ReadProperties(JObject root)
    {
        if (!root.TryGetValue("properties", StringComparison.Ordinal, out JToken? token) || token is null
            || token.Type == JTokenType.Null)
        {
            return null;
        }

        if (token is not JObject properties || properties.Count > MaxEntries)
            throw new InvalidOperationException(
                $"The AIMF header's metadata field 'properties' must be an object of at most {MaxEntries} strings.");
        var values = new List<KeyValuePair<string, string>>(properties.Count);
        foreach (var property in properties.Properties())
        {
            if (property.Value.Type != JTokenType.String)
                throw new InvalidOperationException(
                    $"The AIMF header's metadata property '{property.Name}' must be a string.");
            values.Add(new KeyValuePair<string, string>(property.Name, property.Value.Value<string>() ?? string.Empty));
        }

        return values;
    }
}
