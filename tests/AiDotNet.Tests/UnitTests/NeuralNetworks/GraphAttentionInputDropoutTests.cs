using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>GAT drops the inputs of its layers and the attention coefficients (Velickovic et al. 2018, section 3.3).</summary>
[Collection("FusedTrainingSerial")]
public sealed class GraphAttentionInputDropoutTests
{
    private const int Nodes = 4, Width = 6;

    private static GraphAttentionLayer<double> Layer()
    {
        // No attention dropout, so only the input dropout can change a training forward.
        var layer = new GraphAttentionLayer<double>(Width, 3, numHeads: 1, dropoutRate: 0.0);
        layer.SetAdjacencyMatrix(Graph());
        return layer;
    }

    private static Tensor<double> Graph()
        => new(new[] { Nodes, Nodes }, new Vector<double>(Enumerable.Repeat(1.0, Nodes * Nodes).ToArray()));

    private static Tensor<double> Features() => new(
        new[] { Nodes, Width }, new Vector<double>(Enumerable.Range(0, Nodes * Width).Select(i => 1 + Math.Sin(0.7 * i)).ToArray()));

    [Fact]
    [Trait("category", "unit")]
    public void Input_dropout_acts_in_training_only_and_is_off_by_default()
    {
        var layer = Layer();
        layer.SetTrainingMode(false);
        double[] expected = layer.Forward(Features()).ToArray();
        layer.SetTrainingMode(true);
        Assert.Equal(expected, layer.Forward(Features()).ToArray());

        layer.InputDropoutRate = 0.6;
        Assert.NotEqual(expected, layer.Forward(Features()).ToArray());
        layer.SetTrainingMode(false);
        Assert.Equal(expected, layer.Forward(Features()).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void The_network_drops_the_inputs_of_every_layer_and_a_reopened_one_does_too()
    {
        GraphAttentionNetwork<double> Create() => new(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
                NetworkComplexity.Simple, inputSize: Width, outputSize: 3),
            options: new GraphAttentionNetworkOptions { HiddenSize = 8, NumHeads = 2, DropoutRate = 0.4 });
        var network = Create();
        network.SetAdjacencyMatrix(Graph());
        double[] expected = network.Predict(Features()).ToArray();
        var reopened = Create();
        reopened.Deserialize(network.Serialize());
        reopened.SetAdjacencyMatrix(Graph());
        Assert.Equal(expected, reopened.Predict(Features()).ToArray());

        foreach (var model in new[] { network, reopened })
        {
            model.SetTrainingMode(true);
            model.ForwardForTraining(Features());
            var layers = model.Layers.OfType<GraphAttentionLayer<double>>().ToArray();
            Assert.Equal(2, layers.Length);
            Assert.All(layers, layer => Assert.Equal(0.4, layer.InputDropoutRate));
        }
    }
}
