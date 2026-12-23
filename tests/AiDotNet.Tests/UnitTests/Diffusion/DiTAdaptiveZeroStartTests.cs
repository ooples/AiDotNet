using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// The start of a diffusion transformer's weights, checked against the statements in Peebles and Xie, "Scalable Diffusion
/// Models with Transformers" (arXiv 2212.09748), Sec. 3.2 and 4. The paper gives no reference values, so these tests
/// check its stated properties: the gates are zero, each block is the identity, and the final linear layer is zero.
/// </summary>
public class DiTAdaptiveZeroStartTests
{
    private const int Hidden = 16;
    private const int Context = 12;
    private const int Channels = 2;
    private const int PatchDimension = Channels * 2 * 2;

    private static DiTNoisePredictor<double> Create(TransformerZeroStart? start = null, int numLayers = 2)
    {
        var predictor = new DiTNoisePredictor<double>(
            inputChannels: Channels, hiddenSize: Hidden, numLayers: numLayers, numHeads: 2, patchSize: 2,
            contextDim: Context, latentSpatialSize: 8, seed: 5);
        if (start is { } chosen) predictor.ZeroStart = chosen;
        return predictor;
    }

    private static Tensor<double> Random(int[] shape, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var values = new double[shape.Aggregate(1, (a, b) => a * b)];
        for (int i = 0; i < values.Length; i++) values[i] = rng.NextDouble() * 2 - 1;
        return new Tensor<double>(values, shape);
    }

    private static Tensor<double> Sample() => Random(new[] { 1, Channels, 8, 8 }, 1);

    private static Tensor<double> Text() => Random(new[] { 1, 3, Context }, 2);

    private static double MaxAbs(Tensor<double> tensor) => tensor.ToArray().Max(Math.Abs);

    /// <summary>The dense layers with the given input and output widths; a dense layer's first parameter is its weight.</summary>
    private static List<DenseLayer<double>> DenseLayers(DiTNoisePredictor<double> predictor, int inputs, int outputs) =>
        CopyOnWriteCloneHelper.CollectTrainableLayers<double>(predictor).OfType<DenseLayer<double>>()
            .Where(layer => layer.GetTrainableParameters()[0].Shape.ToArray().SequenceEqual(new[] { inputs, outputs }))
            .ToList();

    private static bool IsZero(DenseLayer<double> layer) => layer.GetTrainableParameters().All(p => MaxAbs(p) == 0.0);

    [Fact]
    public void Default_StartsBlockModulationAndFinalLinearLayerAtZero()
    {
        var predictor = Create();
        predictor.PredictNoise(Sample(), 10, Text());

        var modulation = DenseLayers(predictor, Hidden, 6 * Hidden);
        Assert.Equal(2, modulation.Count);
        Assert.All(modulation, layer => Assert.True(IsZero(layer)));
        Assert.True(IsZero(Assert.Single(DenseLayers(predictor, Hidden, PatchDimension))));

        // Everything else keeps its random start: the MLPs, the patch embedding and the final modulation.
        Assert.All(DenseLayers(predictor, Hidden, 4 * Hidden), layer => Assert.False(IsZero(layer)));
        Assert.All(DenseLayers(predictor, PatchDimension, Hidden), layer => Assert.False(IsZero(layer)));
        Assert.False(IsZero(Assert.Single(DenseLayers(predictor, Hidden, 2 * Hidden))));
    }

    [Fact]
    public void Default_PredictsZeroBeforeTraining()
    {
        Assert.Equal(0.0, MaxAbs(Create().PredictNoise(Sample(), 10, Text())));
    }

    /// <summary>
    /// With identity blocks the network is the patch embedding followed by the final layer, whatever the number of
    /// blocks. The final layer keeps random weights here, so that the output shows what reaches it.
    /// </summary>
    [Fact]
    public void IdentityBlocks_LeaveTheTokensUnchanged()
    {
        const TransformerZeroStart identity = TransformerZeroStart.BlockModulation | TransformerZeroStart.CrossAttentionOutput;
        var predictor = Create(identity);
        var first = predictor.PredictNoise(Sample(), 10, Text());
        Assert.True(MaxAbs(first) > 1e-6);

        // Different weights inside the blocks can't change the output while the gates are zero.
        var other = (DiTNoisePredictor<double>)predictor.Clone();
        var hiddenLayers = DenseLayers(other, Hidden, 4 * Hidden);
        Assert.Equal(2, hiddenLayers.Count);
        foreach (var layer in hiddenLayers)
        {
            var weights = layer.GetTrainableParameters()[0];
            for (int i = 0; i < weights.Length; i++) weights[i] = 0.25;
        }

        var second = other.PredictNoise(Sample(), 10, Text());
        Assert.Equal(first.ToArray(), second.ToArray());

        // Nor can the text, which only enters through the cross-attention.
        var otherText = predictor.PredictNoise(Sample(), 10, Random(new[] { 1, 3, Context }, 9));
        Assert.Equal(first.ToArray(), otherText.ToArray());
    }

    [Fact]
    public void WithoutCrossAttentionZero_TheTextReachesTheOutput()
    {
        var predictor = Create(TransformerZeroStart.BlockModulation);
        var first = predictor.PredictNoise(Sample(), 10, Text());
        var second = predictor.PredictNoise(Sample(), 10, Random(new[] { 1, 3, Context }, 9));
        Assert.NotEqual(first.ToArray(), second.ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(8)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(31)]
    public void EachChoice_ZeroesExactlyTheLayersItNames(int value)
    {
        var start = (TransformerZeroStart)value;
        var predictor = Create(start);
        predictor.PredictNoise(Sample(), 10, Text());

        Assert.All(DenseLayers(predictor, Hidden, 6 * Hidden),
            layer => Assert.Equal((start & TransformerZeroStart.BlockModulation) != 0, IsZero(layer)));
        Assert.Equal((start & TransformerZeroStart.FinalModulation) != 0,
            IsZero(Assert.Single(DenseLayers(predictor, Hidden, 2 * Hidden))));
        Assert.Equal((start & TransformerZeroStart.OutputProjection) != 0,
            IsZero(Assert.Single(DenseLayers(predictor, Hidden, PatchDimension))));
        Assert.All(DenseLayers(predictor, 4 * Hidden, Hidden),
            layer => Assert.Equal((start & TransformerZeroStart.FeedForwardOutput) != 0, IsZero(layer)));
    }

    [Fact]
    public void Clone_BeforeFirstUse_KeepsTheChoice()
    {
        var clone = (DiTNoisePredictor<double>)Create(TransformerZeroStart.OutputProjection).Clone();
        Assert.Equal(TransformerZeroStart.OutputProjection, clone.ZeroStart);

        clone.PredictNoise(Sample(), 10, Text());
        Assert.All(DenseLayers(clone, Hidden, 6 * Hidden), layer => Assert.False(IsZero(layer)));
    }

    [Fact]
    public void Clone_AfterFirstUse_GivesTheSamePrediction()
    {
        var predictor = Create(TransformerZeroStart.BlockModulation);
        var expected = predictor.PredictNoise(Sample(), 10, Text());
        var clone = (DiTNoisePredictor<double>)predictor.Clone();
        Assert.Equal(TransformerZeroStart.BlockModulation, clone.ZeroStart);
        Assert.Equal(expected.ToArray(), clone.PredictNoise(Sample(), 10, Text()).ToArray());
    }

    [Fact]
    public void ChangingTheChoiceAfterTheLayersExist_Throws()
    {
        var predictor = Create();
        predictor.PredictNoise(Sample(), 10, Text());
        Assert.Throws<InvalidOperationException>(() => predictor.ZeroStart = TransformerZeroStart.None);
        predictor.ZeroStart = TransformerZeroStart.IdentityBlocksAndZeroOutput;
    }
}
