using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// The starting weights of the attention and GRU layers follow the distributions of <c>torch.nn.MultiheadAttention</c> and
/// <c>torch.nn.GRU</c>.
/// </summary>
public class TorchStartingWeightsTests
{
    private const int Width = 64;

    // Uniform within the bound: nothing outside it, values close to both ends, mean 0 and standard deviation bound / sqrt(3).
    private static void IsUniform(IReadOnlyCollection<double> values, double bound)
    {
        Assert.InRange(values.Max(), 0.99 * bound, bound);
        Assert.InRange(values.Min(), -bound, -0.99 * bound);
        Assert.InRange(values.Average(), -0.06 * bound, 0.06 * bound);
        Assert.InRange(Math.Sqrt(values.Average(v => v * v)), 0.95 * bound / Math.Sqrt(3), 1.05 * bound / Math.Sqrt(3));
    }

    private static List<double[]> Weights(LayerBase<double> layer, int features)
    {
        layer.RandomSeed = 11;
        layer.Forward(new Tensor<double>(new[] { 1, 3, features }));
        return layer.GetTrainableParameters().Select(parameter => parameter.ToArray()).ToList();
    }

    [Fact(Timeout = 60000)]
    public async Task Attention_StartsAsTorchs()
    {
        await Task.Yield();
        var weights = Weights(new MultiHeadAttentionLayer<double>(4, Width / 4), Width);
        Assert.Equal(new[] { Width * Width, Width * Width, Width * Width, Width * Width, Width }, weights.Select(w => w.Length));

        // Query, key and value are one [3 * width, width] matrix for Xavier's fan-in and fan-out.
        for (int i = 0; i < 3; i++) IsUniform(weights[i], Math.Sqrt(6.0 / (4 * Width)));
        IsUniform(weights[3], 1 / Math.Sqrt(Width));
        Assert.All(weights[4], bias => Assert.Equal(0.0, bias));
    }

    [Fact(Timeout = 60000)]
    public async Task Gru_StartsAsTorchs()
    {
        await Task.Yield();
        const int features = 32;
        var weights = Weights(new GRULayer<double>(Width), features);
        Assert.Equal(9, weights.Count);
        double bound = 1 / Math.Sqrt(Width);
        for (int i = 0; i < 6; i++)
        {
            Assert.Equal(Width * (i < 3 ? features : Width), weights[i].Length);
            IsUniform(weights[i], bound);
        }

        // An update or reset gate's bias is the sum of torch's two, the candidate's is torch's input bias.
        double Spread(double[] values) => Math.Sqrt(values.Average(v => v * v));
        foreach (var gate in new[] { weights[6], weights[7] })
        {
            Assert.InRange(gate.Max(value => Math.Abs(value)), bound, 2 * bound);
            Assert.InRange(Spread(gate), 0.7 * bound * Math.Sqrt(2.0 / 3), 1.3 * bound * Math.Sqrt(2.0 / 3));
        }

        Assert.InRange(weights[8].Max(value => Math.Abs(value)), 0.85 * bound, bound);
        Assert.InRange(Spread(weights[8]), 0.7 * bound / Math.Sqrt(3), 1.3 * bound / Math.Sqrt(3));
    }

    [Fact(Timeout = 60000)]
    public async Task TheSameSeed_GivesTheSameWeights()
    {
        await Task.Yield();
        Assert.Equal(Weights(new GRULayer<double>(8), 4), Weights(new GRULayer<double>(8), 4));
        Assert.Equal(Weights(new MultiHeadAttentionLayer<double>(2, 4), 8), Weights(new MultiHeadAttentionLayer<double>(2, 4), 8));
    }

    // The first forward allocates the weights. A step arena or tensor scope around it must not own them.
    [Fact(Timeout = 60000)]
    public async Task Gru_KeepsItsWeightsAfterTheScopeOfTheFirstForward()
    {
        await Task.Yield();
        var layer = new GRULayer<double>(Width) { RandomSeed = 11 };
        var input = new Tensor<double>(new[] { 1, 3, Width });
        double[][] first;
        using (TensorArena.Create())
        using (TensorScope.Begin())
        {
            layer.Forward(input);
            first = layer.GetTrainableParameters().Select(parameter => parameter.ToArray()).ToArray();
            Assert.All(layer.GetTrainableParameters(), parameter => Assert.False(parameter.IsView));
        }

        using (var arena = TensorArena.Create())
        {
            for (int pass = 0; pass < 3; pass++)
            {
                for (int i = 0; i < 16; i++) TensorAllocator.RentUninitialized<double>(new[] { Width }).Fill(1e9);
                arena.Reset();
            }
        }
        Assert.Equal(first, layer.GetTrainableParameters().Select(parameter => parameter.ToArray()).ToArray());
    }
}
