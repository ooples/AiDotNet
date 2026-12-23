using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.VisionLanguage;

/// <summary>
/// Attention over the patches of one image with rotary positions, as the vision transformers that read images at their own size
/// compute it (Qwen2-VL, MoonViT).
/// </summary>
internal static class RotaryVisionAttention<T>
{
    // The most attention scores computed at once; more patches are read in several blocks of queries.
    private const long ScoresAtOnce = 1L << 26;

    /// <summary>The heads' answers side by side, <c>[patches, width]</c>.</summary>
    /// <param name="engine">The engine.</param>
    /// <param name="joint">Queries, keys and values next to each other, <c>[patches, 3 · width]</c>.</param>
    /// <param name="heads">The number of heads.</param>
    /// <param name="cos">Cosines <c>[1, patches, head width / 2]</c>, one for each pair of dimensions that turns together.</param>
    /// <param name="sin">Sines of the same shape.</param>
    /// <param name="neighbours">Whether dimensions 2i and 2i + 1 are pair i; otherwise i and i + half the head width are.</param>
    public static Tensor<T> Run(IEngine engine, Tensor<T> joint, int heads, Tensor<T> cos, Tensor<T> sin, bool neighbours)
    {
        int n = joint.Shape[0], width = joint.Shape[1] / 3, size = width / heads, half = size / 2;
        var split = engine.TensorPermute(engine.Reshape(joint, new[] { n, 3, heads, size }), new[] { 1, 2, 0, 3 });
        Tensor<T> Part(int index) => engine.Reshape(engine.TensorNarrow(split, 0, index, 1), new[] { heads, n, size });
        // Scores do not depend on the order of a head's dimensions, so neighbours are not put back next to each other.
        Tensor<T> Turn(Tensor<T> t)
        {
            if (neighbours)
                t = engine.Reshape(engine.TensorPermute(engine.Reshape(t, new[] { heads, n, half, 2 }), new[] { 0, 1, 3, 2 }), new[] { heads, n, size });
            var shape = new[] { heads, n, half };
            Tensor<T> first = engine.TensorNarrow(t, 2, 0, half), second = engine.TensorNarrow(t, 2, half, half);
            Tensor<T> c = engine.TensorBroadcastTo(cos, shape), s = engine.TensorBroadcastTo(sin, shape);
            return engine.TensorConcatenate(new[]
            {
                engine.TensorSubtract(engine.TensorMultiply(first, c), engine.TensorMultiply(second, s)),
                engine.TensorAdd(engine.TensorMultiply(second, c), engine.TensorMultiply(first, s)),
            }, 2);
        }
        var query = engine.TensorMultiplyScalar(Turn(Part(0)), MathHelper.GetNumericOperations<T>().FromDouble(1.0 / Math.Sqrt(size)));
        var key = engine.TensorPermute(Turn(Part(1)), new[] { 0, 2, 1 });
        var value = Part(2);
        int step = (int)Math.Max(1, Math.Min(n, ScoresAtOnce / ((long)heads * n)));
        var parts = new List<Tensor<T>>();
        for (int at = 0; at < n; at += step)
        {
            var asked = step >= n ? query : engine.TensorNarrow(query, 1, at, Math.Min(step, n - at));
            parts.Add(engine.BatchMatMul(engine.Softmax(engine.BatchMatMul(asked, key), axis: 2), value));
        }
        var context = parts.Count == 1 ? parts[0] : engine.TensorConcatenate(parts.ToArray(), 1);
        return engine.Reshape(engine.TensorPermute(context, new[] { 1, 0, 2 }), new[] { n, width });
    }
}
