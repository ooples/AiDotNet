using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// A speech model that trains its networks in stages, or builds its optimizer on first use, must say which optimizer
/// steps before it has trained. The network default was reported instead, with another algorithm and rate.
/// </summary>
public class StageTrainingOptimizerTests
{
    /// <remarks>The small networks of the family tests train at a rate of their own, so the recipe's rate is read from the
    /// model's default options, and the optimizer must have the rate of the options its network was built with.</remarks>
    /// <param name="model">The model's name.</param>
    /// <param name="rate">The peak rate of its recipe; null for SPEAR-TTS, whose Adafactor sets the rate itself.</param>
    [Theory(Timeout = 300000)]
    [InlineData("Pheme", 5e-4)]
    [InlineData("SoundStorm", 3e-4)]
    [InlineData("SPEARTTS", null)]
    [InlineData("VALLE", 5e-4)]
    [InlineData("ChatTTS", 1e-4)]
    [InlineData("CSM", 5e-5)]
    [InlineData("Dia", 5e-5)]
    [InlineData("Zonos", 5e-5)]
    [InlineData("CosyVoice", 1e-3)]
    public async Task ResolveTrainingOptimizer_IsTheModelsRecipe(string model, double? rate)
    {
        await Task.Yield();
        using var network = Create(model);
        var optimizer = network.ResolveTrainingOptimizer();
        string kind = optimizer.GetType().Name.Split('`')[0].Replace("Optimizer", string.Empty);
        var declared = network.GetType().GetCustomAttributes<PaperOptimizerAttribute>(inherit: true).Select(recipe => recipe.Optimizer.ToString()).ToList();

        Assert.NotEmpty(declared);
        // ChatTTS's authors state no optimizer; its declaration names AdamW as the library's own choice.
        Assert.Contains(kind, declared.Select(name => name == nameof(OptimizerKind.Unspecified) ? "AdamW" : name));
        var settings = Assert.IsAssignableFrom<GradientBasedOptimizerOptions<float, Tensor<float>, Tensor<float>>>(optimizer.GetOptions());
        if (rate is { } expected)
        {
            var options = network.GetOptions();
            var defaults = Activator.CreateInstance(options.GetType()) ?? throw new MissingMethodException(options.GetType().Name, ".ctor");
            Assert.Equal(expected, LearningRate(defaults), 12);
            Assert.Equal(LearningRate(options), settings.InitialLearningRate, 12);
        }
        else Assert.True(Assert.IsType<AdafactorOptimizerOptions<float, Tensor<float>, Tensor<float>>>(settings).UseRelativeStepSize);
        Assert.Same(optimizer, network.ResolveTrainingOptimizer());
        Assert.Same(optimizer, network.ActiveStepOptimizer);
    }

    /// <summary>A loaded model trained on with the rate it had before it was loaded.</summary>
    [Fact(Timeout = 300000)]
    public async Task ZonosLoadedWithAnotherRate_TrainsWithIt()
    {
        await Task.Yield();
        using var saved = Create("Zonos");
        using var loaded = Create("Zonos");
        Assert.IsType<ZonosOptions>(saved.GetOptions()).LearningRate = 2e-5;
        var before = loaded.ResolveTrainingOptimizer();

        loaded.Deserialize(saved.Serialize());

        var after = Assert.IsAssignableFrom<GradientBasedOptimizerOptions<float, Tensor<float>, Tensor<float>>>(
            loaded.ResolveTrainingOptimizer().GetOptions());
        Assert.NotSame(before, loaded.ResolveTrainingOptimizer());
        Assert.Equal(2e-5, after.InitialLearningRate, 12);
    }

    private static double LearningRate(object options)
        => Assert.IsType<double>(options.GetType().GetProperty("LearningRate")?.GetValue(options));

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
