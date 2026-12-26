using System.Linq;
using AiDotNet.NeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Every entry of <see cref="RuntimeFidelityBaseline"/> names a model and an option that exist. No generated test runs for
/// a renamed or deleted one, so nothing else would ever report the entry as stale.
/// </summary>
public class RuntimeFidelityBaselineTests
{
    [Fact]
    public void OptionSensitivity_NamesOnlyExistingOptions()
    {
        var stale = RuntimeFidelityBaseline.OptionSensitivity.Keys
            .Select(key => (Key: key, Problem: OptionProblem(key)))
            .Where(entry => entry.Problem is not null)
            .Select(entry => $"{entry.Key}: {entry.Problem}")
            .ToList();
        Assert.True(stale.Count == 0,
            "Remove these entries from RuntimeFidelityBaseline.OptionSensitivity, or rename them if the model moved:\n"
            + string.Join("\n", stale));
    }

    [Fact]
    public void ToyTaskFailures_NameOnlyExistingModels()
    {
        var stale = RuntimeFidelityBaseline.ToyTaskFailures.Where(key => FindModel(Split(key).Model) is null).ToList();
        Assert.True(stale.Count == 0,
            "Remove these entries from RuntimeFidelityBaseline.ToyTaskFailures:\n" + string.Join("\n", stale));
    }

    [Theory]
    [InlineData("AiDotNet.PointCloud.Models.DGCNN`1::LearningRate", null)]
    [InlineData("AiDotNet.PointCloud.Models.DGCNN`1::NoSuchOption", "its options have no such setting")]
    [InlineData("AiDotNet.PointCloud.Models.NoSuchModel`1::LearningRate", "no such model")]
    public void OptionProblem_ReportsWhatIsMissing(string key, string? expected) => Assert.Equal(expected, OptionProblem(key));

    private static string? OptionProblem(string key)
    {
        var (modelName, option) = Split(key);
        if (FindModel(modelName) is not { } model) return "no such model";
        // A model without an options constructor is itself the listed defect (OptionsNotHeld).
        if (OptionSensitivityHarness.FindDeclaredOptionsType(model) is not { } options) return null;
        return OptionSensitivityHarness.HasOption(options, option) ? null : "its options have no such setting";
    }

    private static System.Type? FindModel(string name) => typeof(NeuralNetworkBase<>).Assembly.GetType(name);

    private static (string Model, string Property) Split(string key)
    {
        int separator = key.IndexOf("::", System.StringComparison.Ordinal);
        return separator < 0 ? (key, string.Empty) : (key.Substring(0, separator), key.Substring(separator + 2));
    }
}
