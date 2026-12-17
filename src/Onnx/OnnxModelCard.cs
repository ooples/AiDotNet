using AiDotNet.Deployment.Configuration;
using AiDotNet.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Onnx;

/// <summary>
/// Maps <see cref="ModelFileMetadata"/> to and from an ONNX <c>ModelProto</c>.
/// </summary>
/// <remarks>
/// <para>
/// The ONNX fields are used where ONNX has one: <c>producer_name</c>, <c>producer_version</c>, <c>doc_string</c>
/// (description) and <c>model_version</c> (when the version is an integer, the only form ONNX allows). Everything
/// else goes into <c>metadata_props</c>. The keys there are the AIMF metadata keys, which follow Hugging Face model
/// card names (<c>license</c>, <c>tags</c>): <c>name</c>, <c>version</c>, <c>description</c>, <c>license</c> (an
/// SPDX expression), <c>authors</c> and <c>tags</c> (JSON arrays of strings) and <c>element_type</c>. The user's
/// own properties are written under their own keys, which <see cref="ExportConfig.Validate"/> keeps disjoint from
/// these.
/// </para>
/// <para>
/// Reading is the inverse. A file written by another tool keeps every <c>metadata_props</c> entry: the ones whose
/// key is reserved but whose value does not parse (for example a non-SPDX <c>license</c>) are kept as properties
/// rather than dropped or trusted.
/// </para>
/// </remarks>
internal static class OnnxModelCard
{
    internal const string NameKey = "name";
    internal const string VersionKey = "version";
    internal const string DescriptionKey = "description";
    internal const string LicenseKey = "license";
    internal const string AuthorsKey = "authors";
    internal const string TagsKey = "tags";
    internal const string ElementTypeKey = "element_type";

    /// <summary>The <c>metadata_props</c> keys this mapping writes itself; user properties may not use them.</summary>
    internal static readonly IReadOnlyCollection<string> ReservedKeys = new HashSet<string>(StringComparer.Ordinal)
    {
        NameKey, VersionKey, DescriptionKey, LicenseKey, AuthorsKey, TagsKey, ElementTypeKey
    };

    /// <summary>The <c>metadata_props</c> entries for <paramref name="card"/>, keyed in ordinal order.</summary>
    internal static SortedDictionary<string, string> ToMetadataProps(ModelFileMetadata card)
    {
        if (card is null) throw new ArgumentNullException(nameof(card));
        var props = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (var pair in card.Properties) props[pair.Key] = pair.Value;
        SetIfPresent(props, NameKey, card.Name);
        SetIfPresent(props, VersionKey, card.Version);
        SetIfPresent(props, DescriptionKey, card.Description);
        SetIfPresent(props, LicenseKey, card.License);
        if (card.Authors.Count > 0) props[AuthorsKey] = new JArray(card.Authors).ToString(Formatting.None);
        if (card.Tags.Count > 0) props[TagsKey] = new JArray(card.Tags).ToString(Formatting.None);
        SetIfPresent(props, ElementTypeKey, card.ElementType);
        return props;
    }

    /// <summary>The ONNX <c>model_version</c> for a version string: its value when it is a non-negative integer, else 0.</summary>
    internal static long ToModelVersion(string? version) =>
        version is not null
        && long.TryParse(version, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out long value)
            ? value
            : 0L;

    /// <summary>
    /// Returns <paramref name="options"/> with the model card from <paramref name="config"/> filled in where the
    /// caller left the field unset: an explicit <see cref="OnnxExportOptions.MetadataProps"/>, description or
    /// producer version wins.
    /// </summary>
    internal static OnnxExportOptions WithModelCard(OnnxExportOptions? options, ExportConfig? config, Type elementType)
    {
        options ??= new OnnxExportOptions();
        var card = ModelFileMetadata.FromExportConfig(config, elementType);
        string? description = options.ModelDescription ?? card.Description;
        SortedDictionary<string, string>? derivedProps = null;
        if (options.MetadataProps is null)
        {
            // doc_string and metadata_props["description"] must agree, and import reads the property first.
            derivedProps = ToMetadataProps(card);
            if (description is null) derivedProps.Remove(DescriptionKey);
            else derivedProps[DescriptionKey] = description;
        }

        return new OnnxExportOptions
        {
            OpsetVersion = options.OpsetVersion,
            ProducerName = options.ProducerName,
            ProducerVersion = string.IsNullOrEmpty(options.ProducerVersion) ? card.ProducerVersion : options.ProducerVersion,
            ModelDescription = description,
            InputNames = options.InputNames,
            OutputNames = options.OutputNames,
            ModelVersion = options.ModelVersion != 0 ? options.ModelVersion : ToModelVersion(card.Version),
            MetadataProps = options.MetadataProps ?? derivedProps
        };
    }

    /// <summary>
    /// The export options <see cref="AiDotNet.Deployment.Export.Onnx.OnnxModelExporter{T, TInput, TOutput}"/> uses:
    /// the opset, the description, and the model card the configuration carries, if any.
    /// </summary>
    internal static OnnxExportOptions ForExporter(int opsetVersion, AiDotNet.Deployment.Export.ExportConfiguration config)
    {
        if (config is null) throw new ArgumentNullException(nameof(config));
        var card = config.ModelCard;
        // IncludeMetadata = false leaves out the descriptive header fields as well as the card, as the stream
        // export does; the producer stays.
        bool include = config.IncludeMetadata;
        return new OnnxExportOptions
        {
            OpsetVersion = opsetVersion,
            ProducerVersion = card?.ProducerVersion ?? string.Empty,
            ModelDescription = include ? config.ModelDescription ?? card?.Description : null,
            ModelVersion = include ? ToModelVersion(config.ModelVersion ?? card?.Version) : 0L,
            MetadataProps = card is null ? null : ToMetadataProps(card)
        };
    }

    /// <summary>
    /// Rebuilds the model card from an ONNX file's header fields and <c>metadata_props</c>.
    /// </summary>
    internal static ModelFileMetadata FromOnnx(
        IReadOnlyDictionary<string, string>? metadataProps,
        string? docString,
        string? producerName,
        string? producerVersion)
    {
        var props = new Dictionary<string, string>(StringComparer.Ordinal);
        if (metadataProps is not null)
        {
            foreach (var pair in metadataProps) props[pair.Key] = pair.Value;
        }

        string? name = Take(props, NameKey);
        string? version = Take(props, VersionKey);
        string? description = Take(props, DescriptionKey) ?? (string.IsNullOrEmpty(docString) ? null : docString);
        string? license = null;
        if (props.TryGetValue(LicenseKey, out string? licenseValue)
            && SpdxLicenseExpression.Validate(licenseValue) is null)
        {
            license = licenseValue;
            props.Remove(LicenseKey);
        }

        var authors = TakeStringArray(props, AuthorsKey);
        var tags = TakeStringArray(props, TagsKey);
        string? elementType = Take(props, ElementTypeKey);

        return new ModelFileMetadata(name, version, description, license, authors, tags, props,
            producerName ?? string.Empty, producerVersion ?? string.Empty, elementType);
    }

    private static void SetIfPresent(IDictionary<string, string> props, string key, string? value)
    {
        if (value is not null) props[key] = value;
    }

    private static string? Take(Dictionary<string, string> props, string key)
    {
        if (!props.TryGetValue(key, out string? value)) return null;
        props.Remove(key);
        return value;
    }

    private static List<string>? TakeStringArray(Dictionary<string, string> props, string key)
    {
        if (!props.TryGetValue(key, out string? raw)) return null;
        try
        {
            using var text = new StringReader(raw);
            using var reader = new JsonTextReader(text) { MaxDepth = 2, DateParseHandling = DateParseHandling.None };
            if (JToken.ReadFrom(reader) is not JArray array || array.Count > ModelFileMetadata.MaxEntries)
                return null;
            // ReadFrom stops at the array's closing bracket; anything after it but whitespace is not this mapping's.
            if (reader.Read())
                return null;
            var values = new List<string>(array.Count);
            foreach (var item in array)
            {
                if (item.Type != JTokenType.String) return null;
                values.Add(item.Value<string>() ?? string.Empty);
            }

            props.Remove(key);
            return values;
        }
        catch (JsonException)
        {
            // Not the JSON array this mapping writes: keep the raw value as a property.
            return null;
        }
    }
}
