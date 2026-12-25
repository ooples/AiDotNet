using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.ReinforcementLearning.Agents.A2C;
using AiDotNet.ReinforcementLearning.Agents.MADDPG;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// The norm a model's own optimizer clips at is the one of its paper or of the authors' training code. Each model names its
/// source beside the value.
/// </summary>
public class PaperGradientClipNormTests
{
    [Theory]
    [InlineData("YOLOv8Seg", 10.0)]
    [InlineData("YOLO11Seg", 10.0)]
    [InlineData("YOLO26Seg", 10.0)]
    [InlineData("FastSAM", 10.0)]
    [InlineData("BiomedParse", 5.0)]
    [InlineData("Sonata", 3.0)]
    [InlineData("Concerto", 3.0)]
    [InlineData("CUPS", 1.0)]
    [InlineData("U2Seg", 1.0)]
    [InlineData("OMGLLaVA", 1.0)]
    [InlineData("PromptNER", 1.0)]
    [InlineData("EoMT", 0.01)]
    [InlineData("EdgeSAM", 0.01)]
    [InlineData("PointTransformerV3", 0.0)]
    [InlineData("ViTAdapter", 0.0)]
    [InlineData("VMamba", 0.0)]
    [InlineData("MobileSAM", 1.0)] // no source gives a norm: the library's default
    public void AModelsOwnOptimizer_ClipsAtTheNormOfItsSource(string model, double norm)
    {
        // The model at the size its family test trains it at.
        var fixture = Assert.Single(typeof(PaperGradientClipNormTests).Assembly.GetTypes(),
            type => type.Name == model + "Tests" && !type.IsAbstract && Factory(type) is not null);
        var network = Factory(fixture)!.Invoke(Activator.CreateInstance(fixture), null);
        using (network as IDisposable)
        {
            double actual = network switch
            {
                NeuralNetworkBase<float> single => OptimizerNorm(single),
                NeuralNetworkBase<double> real => OptimizerNorm(real),
                _ => throw new InvalidOperationException($"{fixture} creates {network?.GetType()}."),
            };
            Assert.Equal(norm, actual);
        }
    }

    [Theory]
    [InlineData(InternImageModelSize.Tiny, 0.0)]
    [InlineData(InternImageModelSize.Base, 0.0)]
    [InlineData(InternImageModelSize.XL, 0.1)]
    [InlineData(InternImageModelSize.Huge, 0.1)]
    public void InternImage_ClipsOnlyAtTheSizesItsConfigurationsClip(InternImageModelSize size, double norm)
    {
        var architecture = new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 3);
        using var model = InternImage<float>.WithWidths(architecture, new InternImageOptions { NumClasses = 3, ModelSize = size },
            new[] { 16, 32, 64, 128 }, new[] { 1, 1, 1, 1 }, 16);
        Assert.Equal(norm, OptimizerNorm(model));
    }

    [Fact]
    public void A2C_ClipsItsValueNetworkAtOneHalf()
    {
        var agent = new A2CAgent<double>(new A2COptions<double>
        {
            StateSize = 3, ActionSize = 2, PolicyHiddenLayers = new List<int> { 4 }, ValueHiddenLayers = new List<int> { 4 },
        });
        var value = typeof(A2CAgent<double>).GetField("_valueNetwork", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(agent);
        Assert.Equal(0.5, OptimizerNorm(Assert.IsAssignableFrom<NeuralNetworkBase<double>>(value)));
    }

    [Fact]
    public void MADDPG_ClipsEveryActorAndCriticAtOneHalf()
    {
        var agent = new MADDPGAgent<double>(new MADDPGOptions<double>
        {
            NumAgents = 2, StateSize = 3, ActionSize = 2,
            ActorHiddenLayers = new List<int> { 4 }, CriticHiddenLayers = new List<int> { 4 },
        });
        foreach (string field in new[] { "_actorNetworks", "_criticNetworks" })
        {
            var networks = Assert.IsAssignableFrom<System.Collections.IEnumerable>(
                typeof(MADDPGAgent<double>).GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(agent));
            var norms = networks.Cast<NeuralNetworkBase<double>>().Select(OptimizerNorm).ToArray();
            Assert.Equal(new[] { 0.5, 0.5 }, norms);
        }
    }

    private static MethodInfo? Factory(Type fixture)
        => fixture.GetMethod("CreateNetwork", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public, null, Type.EmptyTypes, null);

    private static double OptimizerNorm<T>(NeuralNetworkBase<T> network)
        => Assert.IsAssignableFrom<GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>>(network.ResolveTrainingOptimizer())
            .TapeStepGradientClipNorm;
}
