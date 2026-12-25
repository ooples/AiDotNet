using System;
using AiDotNet.Audio.SourceSeparation;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// A learning rate or weight decay changed on a model's options wins over its paper's recipe; an unchanged one leaves
/// the recipe in force; and a clone keeps an optimizer the user supplied (#3176).
/// </summary>
public class ChangedOptionsOverrideRecipeTests
{
    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 32);

    private static AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> Recipe(DannaSepOptions options)
    {
        using var model = new DannaSep<double>(Architecture(), options);
        var optimizer = PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model);
        Assert.NotNull(optimizer);
        return Assert.IsType<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
    }

    [Fact]
    public void ChangedLearningRate_WinsOverTheRecipe()
        => Assert.Equal(3e-3, Recipe(new DannaSepOptions { LearningRate = 3e-3 }).InitialLearningRate, 12);

    [Fact]
    public void UnchangedLearningRate_LeavesTheRecipeInForce()
    {
        // The paper's rate is 1e-4 at a batch of 100, which the factory scales to the batch the model trains at.
        var untouched = Recipe(new DannaSepOptions());
        var restated = Recipe(new DannaSepOptions { LearningRate = new DannaSepOptions().LearningRate });
        Assert.Equal(untouched.InitialLearningRate, restated.InitialLearningRate, 15);
        Assert.True(untouched.InitialLearningRate <= 1e-4, $"rate {untouched.InitialLearningRate}");
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-1e-3)]
    [InlineData(double.NaN)]
    public void InvalidChangedLearningRate_IsRefused(double rate)
        => Assert.Throws<ArgumentOutOfRangeException>(() => Recipe(new DannaSepOptions { LearningRate = rate }));

    [Fact]
    public void ChangedLearningRate_ReachesAnOptimizerBuiltWithoutOptions()
    {
        using var model = new DannaSep<double>(Architecture(), new DannaSepOptions { LearningRate = 3e-3 });
        var optimizer = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(model);
        var options = Assert.IsType<AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
        Assert.Equal(3e-3, options.InitialLearningRate, 12);
    }

    [Fact]
    public void Clone_KeepsASuppliedOptimizer()
    {
        var supplied = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.0123 });
        using var model = new DannaSep<double>(Architecture(), new DannaSepOptions(), supplied);
        using var clone = (DannaSep<double>)CloneEngine.CopyConfiguration(model);

        var field = typeof(DannaSep<double>).GetField("_optimizer",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(field);
        var kept = Assert.IsAssignableFrom<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>(field.GetValue(clone));
        var options = Assert.IsType<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(kept.GetOptions());
        Assert.Equal(0.0123, options.InitialLearningRate, 12);
    }
}
