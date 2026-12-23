using System;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// A gradient is clipped by the optimizer and by the network, and the smaller norm wins. Models whose official training
/// code does not clip must leave both off, and a norm the user sets must reach both.
/// </summary>
public class RecipeGradientClippingTests
{
    [Fact]
    public void ModelsWhoseOfficialCodeDoesNotClip_LeaveBothClipsOff()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Simple,
            inputSize: 6, outputSize: 3);

        AssertClips(new GraphNeuralNetwork<double>(architecture), 0.0);
        AssertClips(new GraphAttentionNetwork<double>(architecture), 0.0);
        AssertClips(new GraphIsomorphismNetwork<double>(architecture), 0.0);
        AssertClips(new GraphGenerationModel<double>(), 0.0);
        AssertClips(new MeshCNN<double>(new MeshCNNOptions { NumClasses = 3 }), 0.0);
        AssertClips(new OccupancyNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification, NetworkComplexity.Simple,
            inputSize: 3, outputSize: 1)), 0.0);
    }

    [Fact]
    public void GraphGenerationModel_NormFromTheOptions_ReachesTheOptimizerAndTheNetwork()
    {
        AssertClips(new GraphGenerationModel<double>(
            options: new GraphGenerationModelOptions { MaxGradNorm = 2.5 }), 2.5);
    }

    [Fact]
    public void MeshCnn_LearningRateFromTheOptions_ReachesTheOptimizer()
    {
        var byDefault = Optimizer(new MeshCNN<double>(new MeshCNNOptions { NumClasses = 3 }));
        var configured = Optimizer(new MeshCNN<double>(new MeshCNNOptions { NumClasses = 3, LearningRate = 0.003 }));

        Assert.Equal(0.0002, ((AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>)byDefault.GetOptions()).InitialLearningRate);
        Assert.Equal(0.003, ((AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>)configured.GetOptions()).InitialLearningRate);
    }

    private static void AssertClips(NeuralNetworkBase<double> network, double norm)
    {
        Assert.Equal(norm, network.MaxGradNormValue);
        Assert.Equal(norm, Optimizer(network).TapeStepGradientClipNorm);
    }

    /// <summary>The optimizer the network trains with when the user passes none.</summary>
    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Optimizer(NeuralNetworkBase<double> network)
    {
        var method = typeof(NeuralNetworkBase<double>).GetMethod(
            "GetOrCreateBaseOptimizer", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
            ?? throw new InvalidOperationException("The network has no base optimizer method.");
        return Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            method.Invoke(network, null));
    }
}
