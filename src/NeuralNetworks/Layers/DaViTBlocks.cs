using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The building blocks of DaViT (Ding et al., "DaViT: Dual Attention Vision Transformers", ECCV 2022), shared by
/// Florence-2's <see cref="DaViTLayer{T}"/> and the multi-scale DaViT backbone of the segmentation models: the
/// spatial (window) attention, the channel (group) attention and the block that wraps either with its depthwise
/// position convolutions and MLP. Everything runs on one image: tokens are <c>[H*W, C]</c> in row-major order and
/// maps are <c>[1, C, H, W]</c>.
/// </summary>
internal static class DaViTBlocks
{
    /// <summary>
    /// One spatial or channel block (the official <c>SpatialBlock</c> / <c>ChannelBlock</c>, each wrapped in
    /// <c>PreNorm</c>): <c>x += conv1(x); x += dropPath(attention(norm1(x))); x += conv2(x); x += dropPath(mlp(norm2(x)))</c>,
    /// where the convolutions are the 3×3 depthwise position encodings (<c>ConvPosEnc</c>).
    /// </summary>
    /// <param name="engine">The tensor engine.</param>
    /// <param name="x">The map <c>[1, C, H, W]</c>.</param>
    /// <param name="conv1">The depthwise convolution before the attention.</param>
    /// <param name="norm1">The attention's pre-norm.</param>
    /// <param name="attention">The attention over normalized tokens <c>[H*W, C]</c> of an <c>H×W</c> map.</param>
    /// <param name="conv2">The depthwise convolution before the MLP.</param>
    /// <param name="norm2">The MLP's pre-norm.</param>
    /// <param name="mlp">The MLP over normalized tokens.</param>
    /// <param name="dropPath">Stochastic depth on a residual branch (the identity when none).</param>
    internal static Tensor<T> Block<T>(IEngine engine, Tensor<T> x, ConvolutionalLayer<T> conv1, LayerNormalizationLayer<T> norm1,
        Func<Tensor<T>, int, int, Tensor<T>> attention, ConvolutionalLayer<T> conv2, LayerNormalizationLayer<T> norm2,
        Func<Tensor<T>, Tensor<T>> mlp, Func<Tensor<T>, Tensor<T>> dropPath)
    {
        int c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        x = engine.TensorAdd(x, conv1.Forward(x));
        var t = Tokens(engine, x);
        x = Map(engine, engine.TensorAdd(t, dropPath(attention(norm1.Forward(t), h, w))), c, h, w);
        x = engine.TensorAdd(x, conv2.Forward(x));
        t = Tokens(engine, x);
        t = engine.TensorAdd(t, dropPath(mlp(norm2.Forward(t))));
        return Map(engine, t, c, h, w);
    }

    /// <summary>
    /// The official <c>WindowAttention</c> over row-major tokens <c>[h*w, C]</c>: multi-head attention inside
    /// non-overlapping <paramref name="windowSize"/>² windows, the map zero-padded to whole windows (the padding attends
    /// unmasked, as in the reference) and the scores scaled by <c>head_dim^-1/2</c>.
    /// </summary>
    internal static Tensor<T> WindowAttention<T>(IEngine engine, DenseLayer<T> qkvLayer, DenseLayer<T> projLayer, Tensor<T> t,
        int h, int w, int heads, int windowSize)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int c = t.Shape[1], ws = windowSize, dh = c / heads, perWindow = ws * ws;
        // Window order is (windowY, windowX, y, x), as in the reference's view/permute; see WindowPartition.
        var (gather, inverse, windows) = WindowPartition.Indices(h, w, ws);
        var windowed = WindowPartition.Partition(t, gather);                                      // [W*P, C]
        var qkv = engine.Reshape(qkvLayer.Forward(windowed), new[] { windows, perWindow, 3, heads, dh });
        qkv = engine.Reshape(engine.TensorPermute(qkv, new[] { 2, 0, 3, 1, 4 }), new[] { 3, windows * heads, perWindow, dh });
        Tensor<T> Part(int i) => engine.Reshape(
            engine.TensorSlice(qkv, new[] { i, 0, 0, 0 }, new[] { 1, windows * heads, perWindow, dh }), new[] { windows * heads, perWindow, dh });
        var q = Part(0);
        var k = Part(1);
        var v = Part(2);
        var scores = engine.TensorMultiplyScalar(
            engine.TensorBatchMatMul<T>(q, engine.TensorPermute(k, new[] { 0, 2, 1 })), ops.FromDouble(Math.Pow(dh, -0.5)));
        var context = engine.TensorBatchMatMul<T>(engine.TensorSoftmax(scores, 2), v);              // [W*H, P, dh]
        context = engine.TensorPermute(engine.Reshape(context, new[] { windows, heads, perWindow, dh }), new[] { 0, 2, 1, 3 });
        var projected = projLayer.Forward(engine.Reshape(context, new[] { windows * perWindow, c }));
        return WindowPartition.Merge(projected, inverse);                                         // [N, C]
    }

    /// <summary>
    /// The official <c>ChannelAttention</c> over tokens <c>[N, C]</c>: the channels split into
    /// <paramref name="groups"/> groups attend channel-to-channel over every position, the scores scaled by <c>N^-1/2</c>.
    /// </summary>
    internal static Tensor<T> ChannelAttention<T>(IEngine engine, DenseLayer<T> qkvLayer, DenseLayer<T> projLayer, Tensor<T> t, int groups)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int n = t.Shape[0], c = t.Shape[1], cg = c / groups;
        var qkv = engine.Reshape(qkvLayer.Forward(t), new[] { n, 3, groups, cg });
        qkv = engine.TensorPermute(qkv, new[] { 1, 2, 3, 0 });                                    // [3, G, C/G, N]
        Tensor<T> Part(int i) => engine.Reshape(
            engine.TensorSlice(qkv, new[] { i, 0, 0, 0 }, new[] { 1, groups, cg, n }), new[] { groups, cg, n });
        var q = Part(0);
        var k = Part(1);
        var v = Part(2);
        var scores = engine.TensorMultiplyScalar(
            engine.TensorBatchMatMul<T>(q, engine.TensorPermute(k, new[] { 0, 2, 1 })), ops.FromDouble(Math.Pow(n, -0.5)));
        var context = engine.TensorBatchMatMul<T>(engine.TensorSoftmax(scores, 2), v);              // [G, C/G, N]
        var merged = engine.Reshape(engine.TensorPermute(context, new[] { 2, 0, 1 }), new[] { n, c });
        return projLayer.Forward(merged);
    }

    /// <summary>A LayerNorm over the channels of a map <c>[1, C, H, W]</c>.</summary>
    internal static Tensor<T> ChannelNorm<T>(IEngine engine, LayerNormalizationLayer<T> norm, Tensor<T> x)
    {
        int c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        return Map(engine, norm.Forward(Tokens(engine, x)), c, h, w);
    }

    /// <summary>A map <c>[1, C, H, W]</c> as row-major tokens <c>[H*W, C]</c>.</summary>
    internal static Tensor<T> Tokens<T>(IEngine engine, Tensor<T> x)
    {
        int c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        return engine.TensorPermute(engine.Reshape(x, new[] { c, h * w }), new[] { 1, 0 });        // [HW, C]
    }

    /// <summary>Row-major tokens <c>[H*W, C]</c> as a map <c>[1, C, H, W]</c>.</summary>
    internal static Tensor<T> Map<T>(IEngine engine, Tensor<T> t, int c, int h, int w) =>
        engine.Reshape(engine.TensorPermute(t, new[] { 1, 0 }), new[] { 1, c, h, w });
}
