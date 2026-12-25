using AiDotNet.Tensors.Engines;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>Scaled dot-product attention over the tokens of table rows, on projections that are already computed.</summary>
internal static class TokenAttention
{
    /// <summary>
    /// Mixes the values by how well each query matches each key, one part of the width per head.
    /// </summary>
    /// <param name="engine">The engine that runs the operations.</param>
    /// <param name="queries">The queries, <c>[rows, queries, width]</c>.</param>
    /// <param name="keys">The keys, <c>[rows, tokens, width]</c>.</param>
    /// <param name="values">The values, <c>[rows, tokens, width]</c>.</param>
    /// <param name="heads">The number of heads, which divides the width.</param>
    /// <param name="dropout">Dropout on the attention weights, or null for none.</param>
    /// <param name="attention">The weights before dropout, <c>[rows * heads, queries, tokens]</c>.</param>
    /// <returns>The mixed values, <c>[rows, queries, width]</c>.</returns>
    internal static Tensor<T> Attend<T>(IEngine engine, Tensor<T> queries, Tensor<T> keys, Tensor<T> values, int heads,
        DropoutLayer<T>? dropout, out Tensor<T> attention)
    {
        int rows = queries.Shape[0], outputs = queries.Shape[1], width = queries.Shape[2];
        var scores = engine.TensorMultiplyScalar(
            engine.BatchMatMul(Split(queries), engine.TensorPermute(Split(keys), new[] { 0, 2, 1 }).Contiguous()),
            MathHelper.GetNumericOperations<T>().FromDouble(1.0 / Math.Sqrt(width / heads)));
        attention = engine.TensorSoftmax(scores, 2);
        var mixed = engine.BatchMatMul(dropout is null ? attention : dropout.Forward(attention), Split(values));
        if (heads == 1) return mixed;
        var perHead = engine.Reshape(mixed, new[] { rows, heads, outputs, width / heads });
        return engine.Reshape(engine.TensorPermute(perHead, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { rows, outputs, width });

        // [rows, tokens, width] -> [rows * heads, tokens, width / heads].
        Tensor<T> Split(Tensor<T> x)
        {
            if (heads == 1) return x;
            int tokens = x.Shape[1];
            var split = engine.Reshape(x, new[] { rows, tokens, heads, width / heads });
            return engine.Reshape(engine.TensorPermute(split, new[] { 0, 2, 1, 3 }).Contiguous(),
                new[] { rows * heads, tokens, width / heads });
        }
    }
}
