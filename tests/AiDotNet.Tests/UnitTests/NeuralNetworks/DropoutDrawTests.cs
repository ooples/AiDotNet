using System;
using System.Linq;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

public class DropoutDrawTests
{
    /// <summary>
    /// The masks of successive steps are independent: with a rate of 0.8, two of them keep the same unit with a chance of
    /// 0.2 * 0.2 = 0.04. Seeds that differed only in their low bits gave masks that shared most of their units.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(42)]
    [InlineData(1234567)]
    public void SuccessiveMasks_AreIndependent(int seed)
    {
        const int units = 20000, steps = 12;
        var layer = new DropoutLayer<double>(0.8) { RandomSeed = seed };
        layer.SetTrainingMode(true);
        var ones = Tensor<double>.CreateDefault([1, units], 1.0);
        var kept = Enumerable.Range(0, steps).Select(_ => layer.Forward(ones).ToArray().Select(v => v != 0).ToArray()).ToArray();

        Assert.All(kept, mask => Assert.InRange(mask.Count(k => k) / (double)units, 0.18, 0.22));
        for (int i = 0; i < steps; i++)
            for (int j = i + 1; j < steps; j++)
                Assert.InRange(kept[i].Zip(kept[j], (a, b) => a && b).Count(both => both) / (double)units, 0.03, 0.05);
    }

    /// <summary>
    /// The shortcut convolution, built on the first input, takes its seed from the block. It took one from whatever the
    /// thread had built before, so two blocks with the same seed started from different weights.
    /// </summary>
    [Fact]
    public void BasicBlocksWithTheSameSeed_StartAlike_WhenAnotherModelWasBuiltInBetween()
    {
        double[] expected = StartedBlock(otherSeed: 11).GetParameters().ToArray();
        Assert.Equal(expected, StartedBlock(otherSeed: 12).GetParameters().ToArray());
    }

    /// <summary>Saved weights replace the drawn ones, whatever seed those came from.</summary>
    [Fact]
    public void BasicBlock_KeepsWeightsGivenBeforeItsFirstInput()
    {
        var saved = StartedBlock(otherSeed: 11).GetParameters();
        Assert.Equal(saved.ToArray(), StartedBlock(otherSeed: 12, saved).GetParameters().ToArray());
    }

    private static BasicBlock<double> StartedBlock(int otherSeed, Vector<double>? saved = null)
    {
        var block = new BasicBlock<double>(8, stride: 2) { RandomSeed = saved is null ? 5 : 6 };
        if (saved is not null) block.SetParameters(saved);
        // Another model leaves its own seed sequence on the thread before the block sees its first input.
        using var other = new FeedForwardNeuralNetwork<double>(
            new NeuralNetworkArchitecture<double>(inputFeatures: 4, outputSize: 2) { RandomSeed = otherSeed });
        var input = new Tensor<double>(new[] { 1, 4, 8, 8 },
            new Vector<double>(Enumerable.Range(0, 4 * 8 * 8).Select(i => Math.Sin(i)).ToArray()));
        block.Forward(input);
        return block;
    }
}
