using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Verifies cooperative cancellation via <see cref="BuildCancellation"/> across
/// <see cref="NeuralNetworkBase{T}"/> and iterative graph neural network trainers.
/// </summary>
public class NeuralNetworkCancellationTests
{
    private static readonly (int A, int B)[] Edges = { (0, 1), (1, 2), (2, 3), (3, 0), (1, 3), (4, 5) };

    private static NeuralNetworkArchitecture<double> GraphArch() => new(
        InputType.OneDimensional,
        NeuralNetworkTaskType.MultiClassClassification,
        inputSize: 5,
        outputSize: 3);

    private static Tensor<double> Features() => new(
        new[] { 6, 5 },
        new Vector<double>(Enumerable.Range(0, 30).Select(i => Math.Sin(0.3 + (0.7548776662466927 * i))).ToArray()));

    private static Tensor<double> Labels()
    {
        var y = new Tensor<double>(new[] { 6, 3 });
        for (int i = 0; i < 6; i++) y[i, ((2 * i) + 1) % 3] = 1.0;
        return y;
    }

    private static Tensor<double> Adjacency()
    {
        var a = new Tensor<double>(new[] { 6, 6 });
        foreach (var (u, v) in Edges) { a[u, v] = 1.0; a[v, u] = 1.0; }
        return a;
    }

    [Fact]
    public void NeuralNetworkBase_Train_PreCancelled_ThrowsPromptly()
    {
        var nn = new FeedForwardNeuralNetwork<double>(GraphArch());
        var x = Features();
        var y = Labels();

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => nn.Train(x, y));
        }
    }

    [Fact]
    public void GraphAttentionNetwork_TrainOnGraph_PreCancelled_ThrowsPromptly()
    {
        var gat = new GraphAttentionNetwork<double>(GraphArch());
        var x = Features();
        var a = Adjacency();
        var y = Labels();

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => gat.TrainOnGraph(x, a, y, epochs: int.MaxValue));
        }
    }

    [Fact]
    public void GraphSAGENetwork_TrainOnGraph_PreCancelled_ThrowsPromptly()
    {
        var sage = new GraphSAGENetwork<double>(GraphArch());
        var x = Features();
        var a = Adjacency();
        var y = Labels();

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => sage.TrainOnGraph(x, a, y, epochs: int.MaxValue));
        }
    }

    [Fact]
    public void GraphIsomorphismNetwork_TrainOnGraph_PreCancelled_ThrowsPromptly()
    {
        var gin = new GraphIsomorphismNetwork<double>(GraphArch());
        var x = Features();
        var a = Adjacency();
        var y = Labels();

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => gin.TrainOnGraph(x, a, y, epochs: int.MaxValue));
        }
    }

    [Fact]
    public void GraphSAGENetwork_TrainOnGraph_MidTrainingCancellation_StopsPromptly()
    {
        var sage = new GraphSAGENetwork<double>(GraphArch());
        var x = Features();
        var a = Adjacency();
        var y = Labels();

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));

        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => sage.TrainOnGraph(x, a, y, epochs: 100_000));
        }
    }
}
