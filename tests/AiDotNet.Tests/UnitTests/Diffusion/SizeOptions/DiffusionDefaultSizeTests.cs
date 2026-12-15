using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;

/// <summary>
/// Leaving every size setting unset must build exactly the network each model built before the settings existed.
/// </summary>
/// <remarks>
/// Construction is cheap: the predictors and VAEs declare their parameter counts from their shapes and allocate weights
/// on first use, so a paper-scale model (FLUX, Stable Diffusion 3.5) is counted here without its gigabytes of weights.
/// </remarks>
public class DiffusionDefaultSizeTests
{
    public static IEnumerable<object[]> Models =>
        DiffusionModelCatalog.ModelTypes
            .Select(DiffusionModelCatalog.NameOf)
            .Where(name => !DiffusionModelCatalog.CannotBuild.ContainsKey(name))
            .Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Models))]
    public void UnsetSizes_BuildThePaperNetwork(string modelName)
    {
        Assert.True(DiffusionModelCatalog.PaperParameterCounts.TryGetValue(modelName, out long expected),
            $"{modelName} has no recorded paper parameter count; record it from a default build.");

        using var model = DiffusionModelCatalog.Build(DiffusionModelCatalog.Find(modelName), options: null);

        Assert.Equal(expected, model.ParameterCount);
    }

    public static IEnumerable<object[]> OptionsModels =>
        Models.Where(row => !DiffusionModelCatalog.SizedElsewhere.ContainsKey((string)row[0]));

    [Theory]
    [MemberData(nameof(OptionsModels))]
    public void DefaultOptionsObject_BuildsThePaperNetwork(string modelName)
    {
        // An options object a caller made but left every size unset on is the same request as passing none.
        using var model = DiffusionModelCatalog.Build(DiffusionModelCatalog.Find(modelName), new DiffusionModelOptions<float>());

        Assert.Equal(DiffusionModelCatalog.PaperParameterCounts[modelName], model.ParameterCount);
    }

    [Fact]
    public void EveryRecordedModelStillExists()
    {
        var names = DiffusionModelCatalog.ModelTypes.Select(DiffusionModelCatalog.NameOf).ToHashSet(StringComparer.Ordinal);
        Assert.Empty(DiffusionModelCatalog.PaperParameterCounts.Keys.Where(name => !names.Contains(name)));
    }
}
