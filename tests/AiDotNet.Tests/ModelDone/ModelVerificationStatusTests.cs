using System;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.TextToSpeech.StyleEmotion;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

/// <summary>The status users read must come from a complete record and from nothing else.</summary>
public class ModelVerificationStatusTests
{
    private const string Model = "N.A.Foo`1";

    private static string Record(object done, string status, string model = Model) =>
        new JObject { ["model"] = model, ["done"] = JToken.FromObject(done), ["status"] = status }.ToString();

    [Theory]
    [InlineData(ModelVerificationStatus.VerifiedAgainstOfficialCode)]
    [InlineData(ModelVerificationStatus.VerifiedAgainstIndependentCode)]
    [InlineData(ModelVerificationStatus.VerifiedAgainstPaperOnly)]
    [InlineData(ModelVerificationStatus.Approximation)]
    public void ACompleteRecordGivesItsStatus(ModelVerificationStatus status) =>
        Assert.Equal(status, ModelVerificationRecords.Parse(Record(true, status.ToString()), Model));

    [Theory]
    [InlineData(false, "VerifiedAgainstOfficialCode", Model)]
    [InlineData("true", "VerifiedAgainstOfficialCode", Model)]
    [InlineData(true, "1", Model)]
    [InlineData(true, "Perfect", Model)]
    [InlineData(true, "VerifiedAgainstOfficialCode", "N.A.Bar`1")]
    public void AnythingElseIsNotVerified(object done, string status, string model) =>
        Assert.Equal(ModelVerificationStatus.NotYetVerified, ModelVerificationRecords.Parse(Record(done, status, model), Model));

    [Fact]
    public void AModelWithoutARecordIsNotVerified()
    {
        var metadata = new ModelMetadata<double>();
        metadata.ReadVerificationStatus(typeof(ModelVerificationStatusTests));
        Assert.Equal(ModelVerificationStatus.NotYetVerified, metadata.VerificationStatus);
    }

    [Fact]
    public void TheStatusIsNotStoredWithAModel() =>
        Assert.DoesNotContain(nameof(ModelMetadata<double>.VerificationStatus), JsonConvert.SerializeObject(new ModelMetadata<double>()));

    /// <summary>Every record in the repository ships in the assembly under the name of a model that exists.</summary>
    [Fact]
    public void EveryRecordShipsAndNamesAnExistingModel()
    {
        var assembly = typeof(EmotiVoice<>).Assembly;
        const string prefix = "AiDotNet.verification.";
        var shipped = assembly.GetManifestResourceNames().Where(n => n.StartsWith(prefix, StringComparison.Ordinal))
            .Select(n => n.Substring(prefix.Length)).OrderBy(n => n, StringComparer.Ordinal).ToList();
        foreach (string name in shipped)
            Assert.NotNull(assembly.GetType(Path.GetFileNameWithoutExtension(name).Replace('-', '`')));

        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (!File.Exists(Path.Combine(dir.FullName, "src", "AiDotNet.csproj"))) continue;
            string records = Path.Combine(dir.FullName, "verification");
            var committed = Directory.Exists(records)
                ? Directory.GetFiles(records, "*.json").Select(f => Path.GetFileName(f)).OrderBy(n => n, StringComparer.Ordinal).ToList()
                : new();
            Assert.Equal(committed, shipped);
            return;
        }

        throw new DirectoryNotFoundException($"Could not find src/AiDotNet.csproj above {AppContext.BaseDirectory}.");
    }
}
