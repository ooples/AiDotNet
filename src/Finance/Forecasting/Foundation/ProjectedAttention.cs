using AiDotNet.Interfaces;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>Multi-head attention over projections a model holds as four separate layers.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class ProjectedAttention<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Attention of [rows, L, width] queries over [rows, S, width] keys and values. The layers are the query, key, value
    /// and output projections; <paramref name="drop"/> is applied to the attention weights.
    /// </summary>
    public static Tensor<T> Attend(
        IReadOnlyList<ILayer<T>> projections, Tensor<T> queries, Tensor<T> keys, Tensor<T> values, int heads,
        Func<Tensor<T>, Tensor<T>> drop)
    {
        int rows = queries.Shape[0], length = queries.Shape[1], width = queries.Shape[2], headWidth = width / heads;

        Tensor<T> Heads(Tensor<T> x)
        {
            int tokens = x.Shape[1];
            var split = Engine.TensorPermute(
                Engine.Reshape(x, new[] { rows, tokens, heads, headWidth }), new[] { 0, 2, 1, 3 }).Contiguous();
            return Engine.Reshape(split, new[] { rows * heads, tokens, headWidth });
        }

        var q = Heads(projections[0].Forward(queries));
        var k = Heads(projections[1].Forward(keys));
        var v = Heads(projections[2].Forward(values));
        var scores = Engine.TensorMultiplyScalar(
            Engine.TensorBatchMatMul(q, Engine.TensorPermute(k, new[] { 0, 2, 1 }).Contiguous()),
            NumOps.FromDouble(1.0 / Math.Sqrt(headWidth)));
        var read = Engine.TensorBatchMatMul(drop(Engine.Softmax(scores, axis: -1)), v);

        var merged = Engine.TensorPermute(
            Engine.Reshape(read, new[] { rows, heads, length, headWidth }), new[] { 0, 2, 1, 3 }).Contiguous();
        return projections[3].Forward(Engine.Reshape(merged, new[] { rows, length, width }));
    }
}
