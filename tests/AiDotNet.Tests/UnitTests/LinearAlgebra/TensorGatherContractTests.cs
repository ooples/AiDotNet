using System;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.LinearAlgebra;

/// <summary>
/// The two gathers the library's callers depend on. TensorGather is numpy.take: the whole index tensor is applied
/// along the axis for every position of the other axes. INFLODetector relies on that when it gathers each query's
/// neighbour mask at the flattened kNN lists of every training row. TensorTakeAlongDim is torch.take_along_dim:
/// every row uses its own index row. CausalForest's split search needs that to sort each candidate feature by its
/// own order; it called TensorGather and scored every feature but the first in the first feature's order. A change
/// to either contract would silently break one of the two.
/// </summary>
public class TensorGatherContractTests
{
    private static readonly IEngine Engine = AiDotNetEngine.Current;

    [Fact(Timeout = 60000)]
    public async Task TensorGather_AppliesTheWholeIndexToEveryRow()
    {
        await Task.Yield();
        var source = new Tensor<double>(new double[] { 3, 1, 2, 9, 8, 7 }, new[] { 2, 3 });
        var order = new Tensor<int>(new[] { 1, 2, 0, 2, 1, 0 }, new[] { 2, 3 });

        var taken = Engine.TensorGather(source, order, 1);

        Assert.Equal(new[] { 2, 6 }, taken.Shape.ToArray());
        Assert.Equal(new double[] { 1, 2, 3, 2, 1, 3, 8, 7, 9, 7, 8, 9 }, taken.ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task TensorTakeAlongDim_UsesEachRowsOwnIndices()
    {
        await Task.Yield();
        var source = new Tensor<double>(new double[] { 3, 1, 2, 9, 8, 7 }, new[] { 2, 3 });
        var order = Engine.TensorArgsort(source, 1, false);

        var sorted = Engine.TensorTakeAlongDim(source, order, 1);

        Assert.Equal(new[] { 2, 3 }, sorted.Shape.ToArray());
        Assert.Equal(new double[] { 1, 2, 3, 7, 8, 9 }, sorted.ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task TensorTakeAlongDim_SortsATransposedView()
    {
        await Task.Yield();
        // CausalForest's case: the candidate features are a transposed view of the node's rows
        var rows = new Tensor<double>(new double[] { 3, 9, 1, 8, 2, 7 }, new[] { 3, 2 });
        var features = Engine.TensorTranspose(rows);
        var order = Engine.TensorArgsort(features, 1, false);

        var sorted = Engine.TensorTakeAlongDim(features, order, 1);

        Assert.Equal(new double[] { 1, 2, 3, 7, 8, 9 }, sorted.ToArray());
    }
}
