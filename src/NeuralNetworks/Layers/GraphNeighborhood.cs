namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Combines the features of a node's neighbours with operations the gradient tape records.
/// </summary>
/// <remarks>
/// The features are [batch, nodes, features] and the adjacency is [batch, rows, nodes]: row r collects from every node with
/// a nonzero entry. The rows are usually the nodes themselves, or whole graphs when a graph is reduced to one row.
/// </remarks>
/// <typeparam name="T">The numeric type of the features.</typeparam>
internal static class GraphNeighborhood<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static AiDotNet.Tensors.Engines.IEngine Engine => AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

    /// <summary>The mean over the neighbours, weighted by the adjacency; zero for a row without any.</summary>
    internal static Tensor<T> Mean(Tensor<T> input, Tensor<T> adjacency)
    {
        // Only an isolated node divides by 1. Clamping the sum at 1 would also catch fractional edge weights
        // that sum to less than 1, whose neighbourhood would then not be averaged.
        var degrees = Engine.ReduceSum(adjacency, [2], keepDims: true);
        var divisor = Engine.TensorAdd(degrees, Engine.TensorEquals(degrees, NumOps.Zero));
        return Engine.TensorDivide(Engine.BatchMatMul(adjacency, input), Engine.TensorTile(divisor, [1, 1, input.Shape[2]]));
    }

    /// <summary>The largest value of each feature over the neighbours; zero for a row without any.</summary>
    internal static Tensor<T> Max(Tensor<T> input, Tensor<T> adjacency)
    {
        int batchSize = input.Shape[0];
        int nodes = input.Shape[1];
        int features = input.Shape[2];
        int rows = adjacency.Shape[1];

        // [batch, rows, nodes, features]
        var candidates = Engine.TensorTile(Engine.Reshape(input, [batchSize, 1, nodes, features]), [1, rows, 1, 1]);
        var edges = Engine.Reshape(adjacency, [batchSize, rows, nodes, 1]);
        var zero = new Tensor<T>(edges._shape);
        zero.Fill(NumOps.Zero);
        var isNeighbor = Engine.TensorTile(Engine.TensorGreaterThan(edges, zero), [1, 1, 1, features]);
        var excluded = new Tensor<T>(candidates._shape);
        excluded.Fill(NumOps.MinValue);
        var largest = Engine.ReduceMax(Engine.TensorWhere(isNeighbor, candidates, excluded), [2], keepDims: false, out _);

        // A row with no neighbour has every candidate masked, so its max is the MinValue fill. An empty neighbourhood
        // aggregates to zero (PyG / DGL). MinValue is finite, so MinValue * 0 is 0 and not NaN.
        var hasNeighbor = Engine.TensorTile(
            Engine.TensorGreaterThan(Engine.ReduceMax(adjacency, [2], keepDims: true), NumOps.Zero), [1, 1, features]);
        return Engine.TensorMultiply(largest, hasNeighbor);
    }
}
