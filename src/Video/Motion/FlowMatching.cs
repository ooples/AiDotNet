using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Video.Motion;

/// <summary>
/// Correspondence operators shared by the matching-based optical flow models (GMFlow's global matching and flow
/// propagation, the convex upsampler, and the sine position embedding), written against the published code of
/// GMFlow / UniMatch (<c>unimatch/matching.py</c>, <c>unimatch/attention.py</c>, <c>unimatch/position.py</c>,
/// <c>utils/utils.py</c>). Every operation stays on the autodiff tape.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class FlowMatching<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Pixel-coordinate grid in GMFlow's <c>coords_grid</c> order, x then y: [1, H*W, 2].</summary>
    internal static Tensor<T> CoordinateGrid(int height, int width)
    {
        var data = new double[height * width * 2];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                data[(y * width + x) * 2] = x;
                data[(y * width + x) * 2 + 1] = y;
            }
        }
        return new Tensor<double>(data, [1, height * width, 2]).Cast<T>();
    }

    /// <summary>
    /// GMFlow's <c>global_correlation_softmax</c>: every pixel of <paramref name="feature0"/> is compared with every
    /// pixel of <paramref name="feature1"/> (<c>F0 F1^T / sqrt(C)</c>), the scores are soft-maxed over the target
    /// image, the matched position is the probability-weighted pixel grid, and the flow is that position minus the
    /// pixel's own coordinate. Inputs are [B, C, H, W]; the flow is [B, 2, H, W] (x, y).
    /// </summary>
    internal static Tensor<T> GlobalCorrelationSoftmax(Tensor<T> feature0, Tensor<T> feature1)
    {
        int b = feature0.Shape[0], c = feature0.Shape[1], h = feature0.Shape[2], w = feature0.Shape[3];
        int n = h * w;
        var left = Engine.TensorPermute(Engine.Reshape(feature0, [b, c, n]), [0, 2, 1]).Contiguous(); // [B, N, C]
        var right = Engine.Reshape(feature1, [b, c, n]);                                               // [B, C, N]
        var scores = Engine.TensorMultiplyScalar(Engine.BatchMatMul(left, right), NumOps.FromDouble(1.0 / Math.Sqrt(c)));
        var prob = Engine.Softmax(scores, axis: -1);                                                    // [B, N, N]
        var grid = Engine.TensorBroadcastTo(CoordinateGrid(h, w), [b, n, 2]).Contiguous();              // [B, N, 2]
        var correspondence = Engine.BatchMatMul(prob, grid);                                            // [B, N, 2]
        var flow = Engine.TensorSubtract(correspondence, grid);
        return Engine.TensorPermute(Engine.Reshape(flow, [b, h, w, 2]), [0, 3, 1, 2]).Contiguous();
    }

    /// <summary>
    /// GMFlow's <c>SelfAttnPropagation</c> (global form): query = q_proj(F0), key = k_proj(query) (the published
    /// code projects the already projected query), and the flow is re-read as <c>softmax(Q K^T / sqrt(C)) flow</c>,
    /// which carries the matched flow into occluded and untextured pixels from similar-looking ones.
    /// </summary>
    internal static Tensor<T> SelfAttentionPropagation(DenseLayer<T> queryProjection, DenseLayer<T> keyProjection,
        Tensor<T> feature0, Tensor<T> flow)
    {
        int b = feature0.Shape[0], c = feature0.Shape[1], h = feature0.Shape[2], w = feature0.Shape[3];
        int n = h * w;
        int flowChannels = flow.Shape[1];
        var tokens = Engine.TensorPermute(Engine.Reshape(feature0, [b, c, n]), [0, 2, 1]).Contiguous(); // [B, N, C]
        var query = queryProjection.Forward(tokens);
        var key = keyProjection.Forward(query);
        var value = Engine.TensorPermute(Engine.Reshape(flow, [b, flowChannels, n]), [0, 2, 1]).Contiguous();
        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(query, Engine.TensorPermute(key, [0, 2, 1]).Contiguous()),
            NumOps.FromDouble(1.0 / Math.Sqrt(c)));
        var output = Engine.BatchMatMul(Engine.Softmax(scores, axis: -1), value);                       // [B, N, 2]
        return Engine.TensorPermute(Engine.Reshape(output, [b, h, w, flowChannels]), [0, 3, 1, 2]).Contiguous();
    }

    /// <summary>
    /// Convex upsampling (<c>upsample_flow_with_mask</c>): <paramref name="mask"/> is [B, 9 * F^2, H, W] laid out as
    /// the reference's <c>view(B, 1, 9, F, F, H, W)</c>; it is soft-maxed over the nine 3x3 neighbours and each
    /// full-resolution flow vector is that convex combination of <c>F * flow</c> around its low-resolution pixel.
    /// </summary>
    internal static Tensor<T> ConvexUpsample(Tensor<T> flow, Tensor<T> mask, int factor)
    {
        int b = flow.Shape[0], c = flow.Shape[1], h = flow.Shape[2], w = flow.Shape[3];
        int f2 = factor * factor;
        var weights = Engine.Softmax(Engine.Reshape(mask, [b, 1, 9, f2, h, w]), axis: 2);

        var padded = Engine.Pad(Engine.TensorMultiplyScalar(flow, NumOps.FromDouble(factor)), 1, 1, 1, 1, NumOps.Zero);
        var patches = new Tensor<T>[9];
        for (int dy = 0; dy < 3; dy++)
            for (int dx = 0; dx < 3; dx++)
                patches[dy * 3 + dx] = Engine.Reshape(Engine.Crop(padded, dy, dx, h, w), [b, c, 1, 1, h, w]);
        var unfolded = Engine.TensorConcatenate(patches, axis: 2);                                       // [B, C, 9, 1, H, W]

        var product = Engine.TensorMultiply(
            Engine.TensorBroadcastTo(weights, [b, c, 9, f2, h, w]),
            Engine.TensorBroadcastTo(unfolded, [b, c, 9, f2, h, w]));
        var summed = Engine.ReduceSum(product, [2], keepDims: false);                                   // [B, C, F^2, H, W]
        return Engine.PixelShuffle(Engine.Reshape(summed, [b, c * f2, h, w]), factor);
    }

    /// <summary>
    /// GMFlow's <c>PositionEmbeddingSine</c> (normalize=True, scale 2*pi, temperature 10000) for
    /// <paramref name="channels"/> channels: [1, C, H, W], y features first, then x.
    /// </summary>
    internal static Tensor<T> SinePositionEmbedding(int channels, int height, int width)
    {
        int numPosFeats = channels / 2;
        const double scale = 2 * Math.PI, eps = 1e-6, temperature = 10000;
        var data = new double[channels * height * width];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double yEmbed = (y + 1) / (height + eps) * scale;
                double xEmbed = (x + 1) / (width + eps) * scale;
                for (int k = 0; k < numPosFeats; k++)
                {
                    double dim = Math.Pow(temperature, 2.0 * (k / 2) / numPosFeats);
                    double py = yEmbed / dim, px = xEmbed / dim;
                    // stack(sin(even), cos(odd)).flatten: channel 2i is sin of feature 2i, 2i+1 is cos of 2i+1.
                    int pair = k / 2;
                    int slot = (k % 2 == 0) ? 2 * pair : 2 * pair + 1;
                    data[(slot * height + y) * width + x] = k % 2 == 0 ? Math.Sin(py) : Math.Cos(py);
                    data[((numPosFeats + slot) * height + y) * width + x] = k % 2 == 0 ? Math.Sin(px) : Math.Cos(px);
                }
            }
        }
        return new Tensor<double>(data, [1, channels, height, width]).Cast<T>();
    }

    /// <summary>
    /// RAFT's <c>CorrBlock</c> pyramid: the all-pairs volume <c>F1^T F2 / sqrt(C)</c> as [B*H*W, 1, H, W], then
    /// <paramref name="levels"/> - 1 successive 2x2 average poolings of its target axes.
    /// </summary>
    internal static List<Tensor<T>> CorrelationPyramid(Tensor<T> fmap1, Tensor<T> fmap2, int levels)
    {
        int b = fmap1.Shape[0], c = fmap1.Shape[1], h = fmap1.Shape[2], w = fmap1.Shape[3];
        var left = Engine.TensorPermute(Engine.Reshape(fmap1, [b, c, h * w]), [0, 2, 1]).Contiguous();
        var right = Engine.Reshape(fmap2, [b, c, h * w]);
        var volume = Engine.TensorMultiplyScalar(Engine.BatchMatMul(left, right), NumOps.FromDouble(1.0 / Math.Sqrt(c)));
        var level = Engine.Reshape(volume, [b * h * w, 1, h, w]);
        var pyramid = new List<Tensor<T>>(levels) { level };
        for (int l = 1; l < levels; l++)
        {
            // avg_pool2d(corr, 2, stride=2). An axis already down to one cell keeps it (the reference cannot pool
            // it and fails); every lookup then reads that cell.
            int poolH = Math.Min(2, level.Shape[2]);
            int poolW = Math.Min(2, level.Shape[3]);
            level = poolH == 2 && poolW == 2
                ? Engine.AvgPool2D(level, 2, 2, 0)
                : Engine.AvgPool2D(level, [poolH, poolW], [poolH, poolW]);
            pyramid.Add(level);
        }
        return pyramid;
    }

    /// <summary>
    /// SEA-RAFT's <c>CorrBlock</c> pyramid: level l correlates <paramref name="fmap1"/> with <paramref name="fmap2"/>
    /// bilinearly downsampled by 2^l (<c>F.interpolate(scale_factor=0.5, align_corners=False)</c> per level), each
    /// scaled by <c>1 / sqrt(C)</c>; same [B*H*W, 1, h_l, w_l] layout as <see cref="CorrelationPyramid"/>.
    /// </summary>
    internal static List<Tensor<T>> DownsampledTargetCorrelationPyramid(Tensor<T> fmap1, Tensor<T> fmap2, int levels)
    {
        int b = fmap1.Shape[0], c = fmap1.Shape[1], h = fmap1.Shape[2], w = fmap1.Shape[3];
        var left = Engine.TensorPermute(Engine.Reshape(fmap1, [b, c, h * w]), [0, 2, 1]).Contiguous();
        var pyramid = new List<Tensor<T>>(levels);
        var target = fmap2;
        for (int l = 0; l < levels; l++)
        {
            int h2 = target.Shape[2], w2 = target.Shape[3];
            var volume = Engine.TensorMultiplyScalar(
                Engine.BatchMatMul(left, Engine.Reshape(target, [b, c, h2 * w2])), NumOps.FromDouble(1.0 / Math.Sqrt(c)));
            pyramid.Add(Engine.Reshape(volume, [b * h * w, 1, h2, w2]));
            if (l + 1 < levels)
                target = Engine.Interpolate(target, new[] { Math.Max(1, h2 / 2), Math.Max(1, w2 / 2) },
                    InterpolateMode.Bilinear, alignCorners: false);
        }
        return pyramid;
    }

    /// <summary>
    /// RAFT's <c>CorrBlock.__call__</c> as published: around <c>x + flow(x)</c> (scaled to each level) a
    /// (2r+1)^2 window is sampled bilinearly (align_corners, zero padding). The window channel is
    /// <c>i * (2r+1) + j</c> with the x offset <c>i - r</c> and the y offset <c>j - r</c>, which is the reference's
    /// <c>meshgrid(dy, dx)</c> stacked against (x, y) coordinates. Returns [B, levels * (2r+1)^2, H, W].
    /// </summary>
    internal static Tensor<T> CorrelationLookup(List<Tensor<T>> pyramid, Tensor<T> flow, int radius)
    {
        int b = flow.Shape[0], h = flow.Shape[2], w = flow.Shape[3];
        int pixels = b * h * w;
        int window = 2 * radius + 1;
        var (gridX, gridY) = Engine.TensorMeshgrid(Engine.TensorArange<T>(0, w, 1), Engine.TensorArange<T>(0, h, 1));
        var targetX = Engine.TensorAdd(Engine.Reshape(Engine.TensorNarrow(flow, 1, 0, 1), [b, h, w]),
            Engine.TensorBroadcastTo(gridX, [b, h, w]));
        var targetY = Engine.TensorAdd(Engine.Reshape(Engine.TensorNarrow(flow, 1, 1, 1), [b, h, w]),
            Engine.TensorBroadcastTo(gridY, [b, h, w]));
        targetX = Engine.Reshape(targetX, [pixels, 1, 1, 1]);
        targetY = Engine.Reshape(targetY, [pixels, 1, 1, 1]);

        var levels = new Tensor<T>[pyramid.Count];
        for (int l = 0; l < pyramid.Count; l++)
        {
            var volume = pyramid[l];
            int lh = volume.Shape[2], lw = volume.Shape[3];
            double scale = 1.0 / (1 << l);
            double unitX = lw > 1 ? 2.0 / (lw - 1) : 0.0;
            double unitY = lh > 1 ? 2.0 / (lh - 1) : 0.0;
            var ox = new double[window * window];
            var oy = new double[window * window];
            for (int i = 0; i < window; i++)
            {
                for (int j = 0; j < window; j++)
                {
                    ox[i * window + j] = (i - radius) * unitX;
                    oy[i * window + j] = (j - radius) * unitY;
                }
            }
            var offsetX = new Tensor<double>(ox, [1, window, window, 1]).Cast<T>();
            var offsetY = new Tensor<double>(oy, [1, window, window, 1]).Cast<T>();
            var centerX = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(targetX, NumOps.FromDouble(scale * unitX)),
                NumOps.FromDouble(lw > 1 ? -1.0 : 0.0));
            var centerY = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(targetY, NumOps.FromDouble(scale * unitY)),
                NumOps.FromDouble(lh > 1 ? -1.0 : 0.0));
            var sampleX = Engine.TensorAdd(Engine.TensorBroadcastTo(centerX, [pixels, window, window, 1]),
                Engine.TensorBroadcastTo(offsetX, [pixels, window, window, 1]));
            var sampleY = Engine.TensorAdd(Engine.TensorBroadcastTo(centerY, [pixels, window, window, 1]),
                Engine.TensorBroadcastTo(offsetY, [pixels, window, window, 1]));
            var grid = Engine.TensorConcatenate([sampleX, sampleY], axis: 3);
            var sampled = Engine.GridSample(volume, grid, GridSampleMode.Bilinear, GridSamplePadding.Zeros, true);
            levels[l] = Engine.TensorPermute(
                Engine.Reshape(sampled, [b, h, w, window * window]), [0, 3, 1, 2]).Contiguous();
        }
        return Engine.TensorConcatenate(levels, axis: 1);
    }

    /// <summary>PyTorch's default <c>nn.GELU</c> (exact): <c>0.5 x (1 + erf(x / sqrt 2))</c>.</summary>
    internal static Tensor<T> Gelu(Tensor<T> x)
    {
        var erf = Engine.TensorErf(Engine.TensorMultiplyScalar(x, NumOps.FromDouble(1.0 / Math.Sqrt(2.0))));
        return Engine.TensorMultiply(Engine.TensorMultiplyScalar(x, NumOps.FromDouble(0.5)), Engine.TensorAddScalar(erf, NumOps.One));
    }

    /// <summary>
    /// The 1/8-resolution convolution encoder the RAFT-family flow models here use in place of the published
    /// normalized residual encoders: 7x7/2 (64), 3x3 (64), 3x3/2 (96), 3x3/2 (128), all ReLU, then a linear 1x1 to
    /// <paramref name="outputs"/> channels.
    /// </summary>
    internal static List<ConvolutionalLayer<T>> ConvEncoder(int outputs, IInitializationStrategy<T>? init = null) =>
    [
        new ConvolutionalLayer<T>(64, 7, 2, 3, (IActivationFunction<T>)new ReLUActivation<T>(), init),
        new ConvolutionalLayer<T>(64, 3, 1, 1, (IActivationFunction<T>)new ReLUActivation<T>(), init),
        new ConvolutionalLayer<T>(96, 3, 2, 1, (IActivationFunction<T>)new ReLUActivation<T>(), init),
        new ConvolutionalLayer<T>(128, 3, 2, 1, (IActivationFunction<T>)new ReLUActivation<T>(), init),
        new ConvolutionalLayer<T>(outputs, 1, 1, 0, (IActivationFunction<T>)new IdentityActivation<T>(), init),
    ];

    /// <summary>Runs <paramref name="encoder"/> in order.</summary>
    internal static Tensor<T> Run(IEnumerable<ConvolutionalLayer<T>> encoder, Tensor<T> x)
    {
        foreach (var conv in encoder) x = conv.Forward(x);
        return x;
    }

    /// <summary>
    /// GMA's content-only <c>Attention</c> (one head): <c>to_qk</c> splits into q and k of
    /// <paramref name="headDim"/> channels each and the result is <c>softmax(extraScale q k^T / sqrt(headDim))</c>, [B, N, N].
    /// </summary>
    internal static Tensor<T> ContextAttention(ConvolutionalLayer<T> toQueryKey, Tensor<T> inp, int headDim, double extraScale = 1.0)
    {
        int b = inp.Shape[0], h = inp.Shape[2], w = inp.Shape[3];
        int n = h * w;
        var qk = toQueryKey.Forward(inp);
        var q = Engine.TensorPermute(Engine.Reshape(Engine.TensorNarrow(qk, 1, 0, headDim), [b, headDim, n]), [0, 2, 1]).Contiguous();
        var k = Engine.Reshape(Engine.TensorNarrow(qk, 1, headDim, headDim), [b, headDim, n]).Contiguous();
        q = Engine.TensorMultiplyScalar(q, NumOps.FromDouble(extraScale / Math.Sqrt(headDim)));
        return Engine.Softmax(Engine.BatchMatMul(q, k), axis: -1);
    }

    /// <summary>GMA's <c>Aggregate</c> without the residual: <c>attention · to_v(x)</c>, [B, C, H, W].</summary>
    internal static Tensor<T> Aggregate(ConvolutionalLayer<T> toValue, Tensor<T> attention, Tensor<T> x)
    {
        var v = toValue.Forward(x);
        int b = v.Shape[0], c = v.Shape[1], h = v.Shape[2], w = v.Shape[3];
        var tokens = Engine.TensorPermute(Engine.Reshape(v, [b, c, h * w]), [0, 2, 1]).Contiguous();
        var output = Engine.BatchMatMul(attention, tokens);
        return Engine.Reshape(Engine.TensorPermute(output, [0, 2, 1]).Contiguous(), [b, c, h, w]);
    }

    /// <summary>A learned scalar read as a [1, 1, 1, 1] tensor (GMA's <c>gamma</c>), stored in a 1x1 bias-free dense layer.</summary>
    internal static Tensor<T> Scalar(DenseLayer<T> holder)
        => Engine.Reshape(holder.Forward(Tensor<T>.CreateDefault([1, 1], NumOps.One)), [1, 1, 1, 1]);

    /// <summary>A 1x1 bias-free dense layer holding one learned scalar.</summary>
    internal static DenseLayer<T> ScalarHolder()
        => new(1, (IActivationFunction<T>)new IdentityActivation<T>(), biasMode: BiasMode.Never);

    /// <summary>Linear projection without bias, as GMFlow's attention projections are declared.</summary>
    internal static DenseLayer<T> Linear(int outputs, bool bias = false, IInitializationStrategy<T>? init = null)
        => new(outputs, (IActivationFunction<T>)new IdentityActivation<T>(), init, biasMode: bias ? BiasMode.Always : BiasMode.Never);
}

/// <summary>
/// One GMFlow / UniMatch <c>TransformerLayer</c> with a single head and global attention: q, k, v and merge
/// projections without bias, LayerNorm on the message, and (when it has a feed-forward part) the
/// <c>Linear(2C, 8C) -&gt; GELU -&gt; Linear(8C, C)</c> MLP over <c>[source, message]</c> followed by a second LayerNorm;
/// the result is added to the source.
/// </summary>
internal sealed class MatchingTransformerLayer<T> : ILayerAliasOwner<T>
{
    /// <summary>
    /// Repoints this helper's layer references at a deserialize's or clone's replacement layers, so the restored model
    /// runs its trained layers rather than the constructor's.
    /// </summary>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers)
        => LayerAliasGraph.Rebind(this, previousLayers, replacementLayers);

    private static IEngine Engine => AiDotNetEngine.Current;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly int _channels;
    private readonly DenseLayer<T> _query, _key, _value, _merge;
    private readonly LayerNormalizationLayer<T> _norm1;
    private readonly DenseLayer<T>? _mlpIn, _mlpOut;
    private readonly LayerNormalizationLayer<T>? _norm2;

    /// <param name="channels">Token width.</param>
    /// <param name="withFeedForward">Whether the layer has the feed-forward part.</param>
    /// <param name="ffnExpansion">Hidden width of the feed-forward part as a multiple of <c>2C</c>.</param>
    /// <param name="projectionBias">Whether q, k, v and merge carry biases (GMFlow: no; NeuFlow v2: yes).</param>
    internal MatchingTransformerLayer(int channels, bool withFeedForward, int ffnExpansion = 4, bool projectionBias = false)
    {
        _channels = channels;
        _query = FlowMatching<T>.Linear(channels, projectionBias);
        _key = FlowMatching<T>.Linear(channels, projectionBias);
        _value = FlowMatching<T>.Linear(channels, projectionBias);
        _merge = FlowMatching<T>.Linear(channels, projectionBias);
        _norm1 = new LayerNormalizationLayer<T>(channels, 1e-5);
        if (withFeedForward)
        {
            _mlpIn = FlowMatching<T>.Linear(2 * channels * ffnExpansion);
            _mlpOut = FlowMatching<T>.Linear(channels);
            _norm2 = new LayerNormalizationLayer<T>(channels, 1e-5);
        }
    }

    /// <summary>The trainable layers in parameter order: q, k, v, merge, norm1[, mlp0, mlp2, norm2].</summary>
    internal IEnumerable<ILayer<T>> Layers
    {
        get
        {
            yield return _query;
            yield return _key;
            yield return _value;
            yield return _merge;
            yield return _norm1;
            if (_mlpIn is not null && _mlpOut is not null && _norm2 is not null)
            {
                yield return _mlpIn;
                yield return _mlpOut;
                yield return _norm2;
            }
        }
    }

    /// <summary>Source and target are token sequences [B, N, C].</summary>
    internal Tensor<T> Forward(Tensor<T> source, Tensor<T> target)
    {
        var q = _query.Forward(source);
        var k = _key.Forward(target);
        var v = _value.Forward(target);
        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(q, Engine.TensorPermute(k, [0, 2, 1]).Contiguous()),
            NumOps.FromDouble(1.0 / Math.Sqrt(_channels)));
        var message = Engine.BatchMatMul(Engine.Softmax(scores, axis: -1), v);
        message = _norm1.Forward(_merge.Forward(message));
        if (_mlpIn is not null && _mlpOut is not null && _norm2 is not null)
        {
            var hidden = FlowMatching<T>.Gelu(_mlpIn.Forward(Engine.TensorConcatenate([source, message], axis: 2)));
            message = _norm2.Forward(_mlpOut.Forward(hidden));
        }
        return Engine.TensorAdd(source, message);
    }
}

/// <summary>
/// GMFlow / UniMatch <c>FeatureTransformer</c>: a stack of blocks, each a self-attention layer (no feed-forward)
/// followed by a cross-attention layer with feed-forward. Both frames are processed together, frame 0 attending to
/// frame 1 and frame 1 to frame 0, and each block reads the previous block's updated pair.
/// </summary>
internal sealed class MatchingFeatureTransformer<T> : ILayerAliasOwner<T>
{
    /// <summary>
    /// Repoints this helper's layer references at a deserialize's or clone's replacement layers, so the restored model
    /// runs its trained layers rather than the constructor's.
    /// </summary>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers)
    {
        foreach (var (self, cross) in _blocks)
        {
            self.RebindLayerAliases(previousLayers, replacementLayers);
            cross.RebindLayerAliases(previousLayers, replacementLayers);
        }
    }

    private static IEngine Engine => AiDotNetEngine.Current;

    private readonly List<(MatchingTransformerLayer<T> Self, MatchingTransformerLayer<T> Cross)> _blocks = [];

    internal MatchingFeatureTransformer(int channels, int numLayers)
    {
        for (int i = 0; i < numLayers; i++)
            _blocks.Add((new MatchingTransformerLayer<T>(channels, false), new MatchingTransformerLayer<T>(channels, true)));
    }

    internal IEnumerable<ILayer<T>> Layers
    {
        get
        {
            foreach (var (self, cross) in _blocks)
            {
                foreach (var layer in self.Layers) yield return layer;
                foreach (var layer in cross.Layers) yield return layer;
            }
        }
    }

    /// <summary>Features are [B, C, H, W]; returns the enhanced pair in the same layout.</summary>
    internal (Tensor<T> Feature0, Tensor<T> Feature1) Forward(Tensor<T> feature0, Tensor<T> feature1)
    {
        int b = feature0.Shape[0], c = feature0.Shape[1], h = feature0.Shape[2], w = feature0.Shape[3];
        int n = h * w;
        var t0 = Engine.TensorPermute(Engine.Reshape(feature0, [b, c, n]), [0, 2, 1]).Contiguous();
        var t1 = Engine.TensorPermute(Engine.Reshape(feature1, [b, c, n]), [0, 2, 1]).Contiguous();
        var concat0 = Engine.TensorConcatenate([t0, t1], axis: 0);
        var concat1 = Engine.TensorConcatenate([t1, t0], axis: 0);
        foreach (var (self, cross) in _blocks)
        {
            concat0 = self.Forward(concat0, concat0);
            concat0 = cross.Forward(concat0, concat1);
            concat1 = Engine.TensorConcatenate(
                [Engine.TensorNarrow(concat0, 0, b, b), Engine.TensorNarrow(concat0, 0, 0, b)], axis: 0);
        }
        var out0 = Engine.TensorNarrow(concat0, 0, 0, b);
        var out1 = Engine.TensorNarrow(concat0, 0, b, b);
        return (
            Engine.Reshape(Engine.TensorPermute(out0, [0, 2, 1]).Contiguous(), [b, c, h, w]),
            Engine.Reshape(Engine.TensorPermute(out1, [0, 2, 1]).Contiguous(), [b, c, h, w]));
    }
}

/// <summary>
/// A model's list of layer-holding helper blocks that rebinds each block's layer references when a deserialize or
/// clone replaces the model's layers (a plain list of helpers is invisible to the generated rebinding).
/// </summary>
internal sealed class LayerAliasOwnerList<TOwner, T> : List<TOwner>, ILayerAliasOwner<T>
    where TOwner : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers)
    {
        foreach (var block in this) block.RebindLayerAliases(previousLayers, replacementLayers);
    }
}
