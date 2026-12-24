using System.Collections.Concurrent;
using System.IO;
using System.Reflection;
using AiDotNet.Enums;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Models;

/// <summary>Reads the verification records that ship inside the assembly.</summary>
/// <remarks>
/// The records are the files of <c>verification/</c>. Continuous integration rebuilds each one from test results and
/// rejects any other content (tools/ModelDone), so this is the only source of a model's status.
/// </remarks>
internal static class ModelVerificationRecords
{
    private static readonly ConcurrentDictionary<Type, ModelVerificationStatus> Cache = new();

    /// <summary>The status of exactly this model; a class derived from a verified model is not verified.</summary>
    internal static ModelVerificationStatus StatusOf(Type modelType)
    {
        var definition = modelType.IsGenericType ? modelType.GetGenericTypeDefinition() : modelType;
        return Cache.GetOrAdd(definition, Load);
    }

    /// <summary>The status a record states; anything incomplete or unknown is <see cref="ModelVerificationStatus.NotYetVerified"/>.</summary>
    internal static ModelVerificationStatus Parse(string record, string modelName)
    {
        var json = JObject.Parse(record);
        if ((string?)json["model"] != modelName || !JToken.DeepEquals(json["done"], new JValue(true)))
        {
            return ModelVerificationStatus.NotYetVerified;
        }

        string? name = json["status"]?.ToString();
        foreach (ModelVerificationStatus status in Enum.GetValues(typeof(ModelVerificationStatus)))
        {
            if (status.ToString() == name) return status;
        }

        return ModelVerificationStatus.NotYetVerified;
    }

    private static ModelVerificationStatus Load(Type definition)
    {
        string? name = definition.FullName;
        if (name is null) return ModelVerificationStatus.NotYetVerified;
        using var stream = typeof(ModelVerificationRecords).GetTypeInfo().Assembly
            .GetManifestResourceStream($"AiDotNet.verification.{name.Replace('`', '-')}.json");
        if (stream is null) return ModelVerificationStatus.NotYetVerified;
        using var reader = new StreamReader(stream);
        return Parse(reader.ReadToEnd(), name);
    }
}
