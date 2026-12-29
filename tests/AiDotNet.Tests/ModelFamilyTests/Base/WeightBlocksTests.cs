using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// The compiled-training test reads the weights of a network too large to copy tensor by tensor. That must be the same
/// weights in the same order as the flat copy it compares smaller networks by.
/// </summary>
public class WeightBlocksTests
{
    [Fact]
    public void TensorByTensor_GivesTheSameWeightsAsTheFlatCopy()
    {
        using var network = new NeuralNetwork<float>(new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1, layers: new List<ILayer<float>>
            {
                new DenseLayer<float>(4, activationFunction: new IdentityActivation<float>()),
                new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
            }));
        network.Predict(new Tensor<float>(new[] { 2, 3 }));

        var flat = NeuralNetworkModelTestBase<float>.WeightBlocks(network, byTensor: false).ToList();
        var parts = NeuralNetworkModelTestBase<float>.WeightBlocks(network, byTensor: true).ToList();

        Assert.Single(flat);
        Assert.True(parts.Count > 1);
        Assert.Equal(flat[0], parts.SelectMany(part => part).ToArray());
    }

    [Theory]
    [InlineData(385_000_000L, 16L << 30, true)]
    [InlineData(385_000_000L, 64L << 30, false)]
    [InlineData(1_000_000L, 16L << 30, false)]
    public void CopyExceedsMemory_DependsOnTheWeightsAndTheMemory(long parameters, long available, bool exceeds)
        => Assert.Equal(exceeds, NeuralNetworkModelTestBase<double>.CopyExceedsMemory(parameters, available));
}
