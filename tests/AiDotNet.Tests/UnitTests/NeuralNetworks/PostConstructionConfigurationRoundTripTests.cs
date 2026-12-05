using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Deserializing a saved network INTO an existing network must carry over configuration each layer takes after
/// construction, not only its constructor values and weights. The concrete case is the attention-sink-free sigmoid
/// gate: on Gated DeltaProduct it switches an existing gate's activation without changing the parameter layout, so an
/// in-place reuse of the destination's layer used to keep the destination's setting under the source's weights. On
/// attention and grouped-query attention it adds a weight, so the parameter-count path is covered too.
/// </summary>
public class PostConstructionConfigurationRoundTripTests
{
    private const int Seq = 3;

    public enum Kind { Attention, GroupedQuery, GatedDeltaProduct }

    private static int ModelDim(Kind kind) => kind == Kind.Attention ? 5 : 8;

    private static LayerBase<double> CreateLayer(Kind kind) => kind switch
    {
        Kind.Attention => new AttentionLayer<double>(4, (IActivationFunction<double>?)null),
        Kind.GroupedQuery => new GroupedQueryAttentionLayer<double>(Seq, 8, numHeads: 4, numKVHeads: 2),
        _ => new GatedDeltaProductLayer<double>(Seq, modelDimension: 8, numHeads: 2, numHouseholders: 2),
    };

    private static FeedForwardNeuralNetwork<double> CreateNetwork(Kind kind, bool gate, int seed)
    {
        LayerInitializationSeedScope.ResetForModelConstruction(seed);
        try
        {
            var layer = CreateLayer(kind);
            ((IAttentionSinkFreeGatedLayer)layer).UseAttentionSinkFreeSigmoidGate = gate;
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.TwoDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputHeight: Seq,
                inputWidth: ModelDim(kind),
                outputSize: 2,
                layers: new List<ILayer<double>> { layer, new DenseLayer<double>(outputSize: 2) });
            var network = new FeedForwardNeuralNetwork<double>(architecture);
            _ = network.Predict(Input(kind));
            return network;
        }
        finally
        {
            LayerInitializationSeedScope.ResetForModelConstruction(null);
        }
    }

    private static Tensor<double> Input(Kind kind)
    {
        var rng = RandomHelper.CreateSeededRandom(5);
        var x = new Tensor<double>(new[] { 2, Seq, ModelDim(kind) });
        var span = x.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = rng.NextDouble() * 2.0 - 1.0;
        return x;
    }

    private static void Randomize(FeedForwardNeuralNetwork<double> network, int seed)
    {
        var p = network.GetParameters();
        var rng = RandomHelper.CreateSeededRandom(seed);
        var span = p.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.5;
        network.SetParameters(p);
    }

    private static bool Gate(FeedForwardNeuralNetwork<double> network) =>
        ((IAttentionSinkFreeGatedLayer)network.Layers[0]).UseAttentionSinkFreeSigmoidGate;

    [Theory]
    [InlineData(Kind.GatedDeltaProduct, true)]
    [InlineData(Kind.GatedDeltaProduct, false)]
    [InlineData(Kind.Attention, true)]
    [InlineData(Kind.Attention, false)]
    [InlineData(Kind.GroupedQuery, true)]
    [InlineData(Kind.GroupedQuery, false)]
    public void DeserializingIntoANetworkWithTheOppositeGate_RestoresTheSourceGateAndOutputs(Kind kind, bool sourceGate)
    {
        using var source = CreateNetwork(kind, sourceGate, seed: 1);
        Randomize(source, 7);
        var x = Input(kind);
        var expected = source.Predict(x).ToArray();
        byte[] bytes = source.Serialize();

        using var destination = CreateNetwork(kind, !sourceGate, seed: 2);
        destination.Deserialize(bytes);

        Assert.Equal(sourceGate, Gate(destination));
        Assert.Equal(source.GetParameters().Length, destination.GetParameters().Length);
        var actual = destination.Predict(x).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-12,
                $"Output {i}: source {expected[i]:R}, restored {actual[i]:R}.");
    }

    [Theory]
    [InlineData(Kind.GatedDeltaProduct)]
    [InlineData(Kind.Attention)]
    [InlineData(Kind.GroupedQuery)]
    public void DeserializingIntoANetworkWithTheSameGate_StillRoundTrips(Kind kind)
    {
        using var source = CreateNetwork(kind, gate: true, seed: 1);
        Randomize(source, 9);
        var x = Input(kind);
        var expected = source.Predict(x).ToArray();

        using var destination = CreateNetwork(kind, gate: true, seed: 2);
        destination.Deserialize(source.Serialize());

        Assert.True(Gate(destination));
        Assert.Equal(expected, destination.Predict(x).ToArray());
    }

    [Fact]
    public void TheGatedDeltaProductGate_IsLayoutNeutral_SoOnlyMetadataDistinguishesTheTwoSettings()
    {
        using var on = CreateNetwork(Kind.GatedDeltaProduct, gate: true, seed: 1);
        using var off = CreateNetwork(Kind.GatedDeltaProduct, gate: false, seed: 1);
        Assert.Equal(on.GetParameters().Length, off.GetParameters().Length);
        Assert.True(((LayerBase<double>)on.Layers[0]).GetMetadata().ContainsKey(AttentionSinkFreeOutputGate.MetadataKey));
        Assert.False(((LayerBase<double>)off.Layers[0]).GetMetadata().ContainsKey(AttentionSinkFreeOutputGate.MetadataKey));
    }
}
