using System;
using System.Reflection;
using AiDotNet.DistributedTraining;
using AiDotNet.DistributedTraining.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.DistributedTraining;

/// <summary>
/// SetFromFullWeights copies the shard with span slices: a wrong-rank weight must still be rejected (the slice
/// bounds alone would accept a flat tensor of the right length), and the shard's Version must advance.
/// </summary>
public class TensorParallelShardLoadingTests
{
    [Fact]
    public void ColumnParallel_FlatWeight_IsRejected()
    {
        var layer = new ColumnParallelLinear<double>(Backend(), 2, 2, gatherOutput: false);
        var flatWeight = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0 }, new[] { 4 });
        Assert.Throws<ArgumentException>(() => layer.SetFromFullWeights(flatWeight, new Tensor<double>(new[] { 2 })));
    }

    [Fact]
    public void RowParallel_FlatWeight_IsRejected()
    {
        var layer = new RowParallelLinear<double>(Backend(), 2, 2);
        var flatWeight = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0 }, new[] { 4 });
        Assert.Throws<ArgumentException>(() => layer.SetFromFullWeights(flatWeight, new Tensor<double>(new[] { 2 })));
    }

    [Fact]
    public void ColumnParallel_FullWeights_AreCopiedAndVersionAdvances()
    {
        var layer = new ColumnParallelLinear<double>(Backend(), 2, 2, gatherOutput: false);
        var shard = Field(layer, "_weightShard");
        int before = shard.Version;

        layer.SetFromFullWeights(
            new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0 }, new[] { 2, 2 }),
            new Tensor<double>(new[] { 5.0, 6.0 }, new[] { 2 }));

        Assert.Equal(new[] { 1.0, 2.0, 3.0, 4.0 }, shard.ToArray());
        Assert.Equal(new[] { 5.0, 6.0 }, Field(layer, "_biasShard").ToArray());
        Assert.True(shard.Version > before);
    }

    [Fact]
    public void RowParallel_FullWeights_AreCopiedAndVersionAdvances()
    {
        var layer = new RowParallelLinear<double>(Backend(), 2, 2);
        var shard = Field(layer, "_weightShard");
        int before = shard.Version;

        layer.SetFromFullWeights(
            new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0 }, new[] { 2, 2 }),
            new Tensor<double>(new[] { 5.0, 6.0 }, new[] { 2 }));

        Assert.Equal(new[] { 1.0, 2.0, 3.0, 4.0 }, shard.ToArray());
        Assert.Equal(new[] { 5.0, 6.0 }, Field(layer, "_bias").ToArray());
        Assert.True(shard.Version > before);
    }

    private static InMemoryCommunicationBackend<double> Backend()
        => new(rank: 0, worldSize: 1, environmentId: Guid.NewGuid().ToString("N"));

    private static Tensor<double> Field(object layer, string name)
    {
        var field = layer.GetType().GetField(name, BindingFlags.NonPublic | BindingFlags.Instance);
        Assert.NotNull(field);
        var value = field?.GetValue(layer) as Tensor<double>;
        Assert.NotNull(value);
        return value ?? throw new InvalidOperationException(name);
    }
}
