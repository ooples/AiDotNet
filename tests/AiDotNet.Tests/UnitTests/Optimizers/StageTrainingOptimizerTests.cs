using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// A speech model that trains its networks in stages, or builds its optimizer on first use, must say which optimizer
/// steps before it has trained. The network default was reported instead, with another algorithm and rate.
/// </summary>
public class StageTrainingOptimizerTests
{
    [Theory(Timeout = 300000)]
    [InlineData("Pheme")]
    [InlineData("SoundStorm")]
    [InlineData("SPEARTTS")]
    [InlineData("VALLE")]
    [InlineData("ChatTTS")]
    [InlineData("CSM")]
    [InlineData("Dia")]
    [InlineData("Zonos")]
    [InlineData("CosyVoice")]
    public async Task ResolveTrainingOptimizer_IsTheModelsRecipe(string model)
    {
        await Task.Yield();
        using var network = Create(model);
        var optimizer = network.ResolveTrainingOptimizer();
        string kind = optimizer.GetType().Name.Split('`')[0].Replace("Optimizer", string.Empty);
        var declared = network.GetType().GetCustomAttributes<PaperOptimizerAttribute>(inherit: true).Select(recipe => recipe.Optimizer.ToString()).ToList();

        Assert.NotEmpty(declared);
        // ChatTTS's authors state no optimizer; its declaration names AdamW as the library's own choice.
        Assert.Contains(kind, declared.Select(name => name == nameof(OptimizerKind.Unspecified) ? "AdamW" : name));
        Assert.Same(optimizer, network.ResolveTrainingOptimizer());
        Assert.Same(optimizer, network.ActiveStepOptimizer);
    }

    // The small network of the model's own generated family test.
    private static NeuralNetworkBase<float> Create(string model)
    {
        var fixture = typeof(StageTrainingOptimizerTests).Assembly.GetTypes()
            .Single(type => type.Name == model + "Tests" && type.Namespace?.Contains("ModelFamilyTests") == true && !type.IsAbstract);
        var create = fixture.GetMethod("CreateNetwork", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
            ?? throw new MissingMethodException(fixture.Name, "CreateNetwork");
        return Assert.IsAssignableFrom<NeuralNetworkBase<float>>(create.Invoke(Activator.CreateInstance(fixture), null));
    }
}
