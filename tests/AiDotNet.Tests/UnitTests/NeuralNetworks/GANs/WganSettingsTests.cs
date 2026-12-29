using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using RmsProp = AiDotNet.Optimizers.RootMeanSquarePropagationOptimizer<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using RmsPropOptions = AiDotNet.Models.Options.RootMeanSquarePropagationOptimizerOptions<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.GANs;

public class WganSettingsTests
{
    // Arjovsky et al., arXiv:1701.07875, Algorithm 1. The authors' main.py uses
    // torch.optim.RMSprop for both updates with its default alpha (0.99).
    [Theory]
    [InlineData(false, 0.00005, 0.0, 0.01, 5)]
    [InlineData(true, 0.0003, 0.125, 0.025, 2)]
    public void TrainingUsesBothOptimizersAndClampsOnlyTheCritic(
        bool customize, double rate, double gradNorm, double weightLimit, int criticSteps)
    {
        var options = customize ? new WGANOptions
        {
            InitialLearningRate = rate,
            MaxGradNorm = gradNorm,
            WeightClipValue = weightLimit,
            CriticIterations = criticSteps
        } : null;
        using var result = Builder(options).BuildForInference();
        var model = Assert.IsType<WGAN<float>>(result.Model);
        Assert.Equal(gradNorm, model.MaxGradNormValue);
        AssertSettings(model.Generator, Optimizer(model, "_generatorOptimizer"), rate, gradNorm);
        AssertSettings(model.Critic, Optimizer(model, "_criticOptimizer"), rate, gradNorm);

        var noise = Batch(8);
        var before = result.Predict(noise).ToArray();
        int generatorCount = Steps(model.Generator), criticCount = Steps(model.Critic);
        result.FineTune(noise, Batch(4), epochs: 1);
        Assert.Equal(1, Steps(model.Generator) - generatorCount);
        Assert.Equal(criticSteps, Steps(model.Critic) - criticCount);
        var after = result.Predict(noise).ToArray();
        Assert.All(after, x => Assert.True(!float.IsNaN(x) && !float.IsInfinity(x)));
        Assert.False(before.SequenceEqual(after));
        Assert.All(model.Critic.GetParameters().ToArray(), w => Assert.InRange(w, -(float)weightLimit, (float)weightLimit));
        Assert.Contains(model.Generator.GetParameters().ToArray(), w => Math.Abs(w) > weightLimit);
    }

    [Fact]
    public void CallerOptimizersKeepTheirSeparateSettings()
    {
        var generator = new RmsProp(null, new RmsPropOptions
        {
            InitialLearningRate = 0.002, EnableGradientClipping = true, MaxGradientNorm = 0.75
        });
        var critic = new RmsProp(null, new RmsPropOptions
        {
            InitialLearningRate = 0.003, EnableGradientClipping = false
        });
        using var result = Builder(new WGANOptions { InitialLearningRate = 0.0001 }, generator, critic).BuildForInference();
        var model = Assert.IsType<WGAN<float>>(result.Model);
        Assert.Same(generator, Optimizer(model, "_generatorOptimizer"));
        Assert.Same(critic, Optimizer(model, "_criticOptimizer"));
        result.FineTune(Batch(8), Batch(4), epochs: 1);
        Assert.Equal(0.002, generator.GetOptions().InitialLearningRate);
        Assert.Equal(0.003, critic.GetOptions().InitialLearningRate);
        Assert.Equal(0.75, generator.TapeStepGradientClipNorm);
        Assert.Equal(0.0, critic.TapeStepGradientClipNorm);
    }

    private static AiModelBuilder<float, Tensor<float>, Tensor<float>> Builder(
        WGANOptions? options, RmsProp? generator = null, RmsProp? critic = null)
    {
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureModel(new WGAN<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 8, outputSize: 4) { RandomSeed = 23 },
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 4, outputSize: 1) { RandomSeed = 24 },
            InputType.OneDimensional, options, generator, critic));
        return builder;
    }

    private static void AssertSettings(NeuralNetworkBase<float> network, RmsProp optimizer, double rate, double norm)
    {
        var settings = Assert.IsType<RmsPropOptions>(optimizer.GetOptions());
        Assert.Equal(rate, settings.InitialLearningRate);
        Assert.Equal(0.99, settings.Decay);
        Assert.Equal(norm > 0, settings.EnableGradientClipping);
        Assert.Equal(norm, optimizer.TapeStepGradientClipNorm);
        Assert.Equal(norm, network.MaxGradNormValue);
        Assert.Equal(norm, network.StepMaxGradNorm(optimizer));
    }

    private static RmsProp Optimizer(WGAN<float> model, string field)
        => Assert.IsType<RmsProp>(typeof(WGAN<float>).GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model));

    private static int Steps(NeuralNetworkBase<float> network)
        => network.CustomFusedStepCount + network.CustomEagerStepCount;

    private static Tensor<float> Batch(int width)
    {
        var tensor = new Tensor<float>(new[] { 4, width });
        for (int i = 0; i < tensor.Length; ++i) tensor.SetFlat(i, (float)Math.Sin(i + width));
        return tensor;
    }
}
