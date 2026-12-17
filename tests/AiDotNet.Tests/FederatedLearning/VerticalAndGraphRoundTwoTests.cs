using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.FederatedLearning.Graph;
using AiDotNet.FederatedLearning.Vertical;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.FederatedLearning;

/// <summary>
/// Regression tests for issue #2997 items 10 and 11: the vertical FL SGD step was lr / B times the gradient of the
/// mean loss, and GraphNodeGenerator misread 2-D [N, N] / [N, F] inputs and could not be seeded.
/// </summary>
public class VerticalAndGraphRoundTwoTests
{
    private static Tensor<double> Filled(int rows, int cols, Func<int, int, double> value)
    {
        var data = new double[rows * cols];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                data[i * cols + j] = value(i, j);
            }
        }

        return new Tensor<double>(data, new[] { rows, cols });
    }

    [Fact(Timeout = 60000)]
    public async Task SplitNetwork_TopBiasStep_IsLrTimesMeanLossGradient()
    {
        await Task.Yield();
        const int batch = 32;
        const double lr = 0.1;
        var split = new SplitNeuralNetwork<double>(2, 4, 1, null, 3);
        var embeddings = new List<Tensor<double>>
        {
            Filled(batch, 4, (i, j) => Math.Sin(i + j)),
            Filled(batch, 4, (i, j) => Math.Cos(i - j)),
        };
        split.ForwardTopModel(split.AggregateEmbeddings(embeddings));
        double before = split.GetTopModelParameters()[3].Clone().GetFlat(0);

        // lossGradient already holds d(mean loss)/d(prediction) per row
        var gradient = Filled(batch, 1, (i, j) => 0.5);
        split.UpdateFromGradient(gradient, lr);
        double after = split.GetTopModelParameters()[3].GetFlat(0);

        // gradient of the bias = sum over rows = 0.5 * 32; step = -lr * 16 (was -lr * 16 / 32)
        Assert.Equal(-lr * 0.5 * batch, after - before, 10);
    }

    [Fact(Timeout = 60000)]
    public async Task PartyClient_EmbeddingBiasStep_IsLrTimesGradient()
    {
        await Task.Yield();
        const int rows = 8;
        const double lr = 0.05;
        var ids = new string[rows];
        for (int i = 0; i < rows; i++) ids[i] = "e" + i;
        var client = new VerticalPartyClient<double>("bank", Filled(rows, 3, (i, j) => 0.1 * (i + 1) * (j + 1)), ids,
            embeddingDimension: 2, hiddenDimension: 4, seed: 5);
        var indices = new List<int>();
        for (int i = 0; i < rows; i++) indices.Add(i);
        client.ComputeForward(indices);
        double before = client.GetParameters()[3].Clone().GetFlat(0);

        client.ApplyBackward(Filled(rows, 2, (i, j) => 1.0), lr);
        double after = client.GetParameters()[3].GetFlat(0);

        Assert.Equal(-lr * rows, after - before, 10);
    }

    // A 30-node ring with smooth features, given flattened and as [N, N] / [N, F] tensors.
    private static (Tensor<double> Adjacency2D, Tensor<double> Features2D) Ring(int n, int f)
    {
        var adjacency = Filled(n, n, (i, j) => (j == (i + 1) % n || j == (i + n - 1) % n) ? 1.0 : 0.0);
        var features = Filled(n, f, (i, j) => Math.Sin(2 * Math.PI * i / n + j));
        return (adjacency, features);
    }

    [Fact(Timeout = 60000)]
    public async Task GraphNodeGenerator_TwoDimensionalInputs_MatchFlattened_AndSeedReproduces()
    {
        await Task.Yield();
        const int n = 30;
        const int f = 4;
        var (adjacency, features) = Ring(n, f);
        var flatAdjacency = adjacency.Reshape(new[] { n * n });
        var flatFeatures = features.Reshape(new[] { n * f });

        var fromFlat = new GraphNodeGenerator<double>(f, hiddenDim: 16, learningRate: 0.05, seed: 7);
        fromFlat.Train(flatAdjacency, flatFeatures, f, epochs: 50);
        var from2D = new GraphNodeGenerator<double>(f, hiddenDim: 16, learningRate: 0.05, seed: 7);
        from2D.Train(adjacency, features, f, epochs: 50);

        var border = new Tensor<double>(new[] { 0.1, -0.2, 0.3, 0.4 }, new[] { f });
        var a = fromFlat.Generate(border);
        var b = from2D.Generate(border);
        for (int i = 0; i < f; i++)
        {
            Assert.Equal(a.GetFlat(i), b.GetFlat(i), 12);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task GraphNodeGenerator_RejectsMisshapenInputs()
    {
        await Task.Yield();
        var generator = new GraphNodeGenerator<double>(4, seed: 1);
        var (adjacency, features) = Ring(30, 4);
        Assert.Throws<ArgumentException>(() =>
            generator.Train(new Tensor<double>(new double[30], new[] { 30 }), features.Reshape(new[] { 120 }), 4));
        Assert.Throws<ArgumentException>(() => generator.Train(adjacency, Filled(30, 3, (i, j) => 0.0), 4));
    }
}
