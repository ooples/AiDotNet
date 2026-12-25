using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// CondInst's dynamic-convolution mask head as UNINEXT uses it (MasterBin-IIAU/UNINEXT
/// <c>uninext/models/ddetrs_dn.py</c>: <c>MaskHeadSmallConv</c>, <c>dynamic_mask_with_coords</c>,
/// <c>parse_dynamic_params</c>, <c>mask_heads_forward</c>, <c>aligned_bilinear</c>, <c>compute_locations</c>).
/// </summary>
/// <remarks>
/// <para>
/// The mask branch fuses the encoder's stride-32, -16 and -8 levels top-down (3x3 convolution + ReLU, nearest upsampling
/// and addition, twice; a third 3x3 convolution + ReLU), then narrows them to <c>D / 32</c> channels (two 3x3
/// convolutions + ReLU). Each query's controller output is split into the weights and biases of three 1x1 convolutions
/// (<c>D/32 + 2 -> 8 -> 8 -> 1</c>, ReLU between), which run on the mask-branch features with the query's relative
/// coordinates prepended: the reference point's pixel position <c>(cx W, cy H)</c> minus each stride-8 location
/// <c>(8 x + 4, 8 y + 4)</c>, unnormalized as in the reference. The stride-8 logits are upsampled 2x by
/// <c>aligned_bilinear</c> to stride 4.
/// </para>
/// </remarks>
internal sealed class CondInstMaskHead<T>
{
    /// <summary><c>dynamic_mask_channels</c>.</summary>
    internal const int Channels = 8;

    /// <summary><c>CTRL_LAYERS</c>.</summary>
    internal const int DynamicLayers = 3;

    /// <summary>The mask branch's stride (<c>mask_feat_stride</c>).</summary>
    internal const int FeatureStride = 8;

    /// <summary>The output stride (<c>MASK_STRIDE</c>).</summary>
    internal const int OutputStride = 4;

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public CondInstMaskHead(IEngine engine, List<LayerBase<T>> layers, int dim)
    {
        if (dim % 32 != 0) throw new ArgumentException("CondInst's mask branch narrows the width to dim / 32.", nameof(dim));
        _constructionEngine = engine;
        Dim = dim;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }

        Lay3 = Own(ConvolutionalLayer<T>.WithInputDepth(dim, dim, 3, 1, 1));
        Lay4 = Own(ConvolutionalLayer<T>.WithInputDepth(dim, dim, 3, 1, 1));
        Lay5 = Own(ConvolutionalLayer<T>.WithInputDepth(dim, dim, 3, 1, 1));
        Lay1 = Own(ConvolutionalLayer<T>.WithInputDepth(dim, dim / 4, 3, 1, 1));
        Lay2 = Own(ConvolutionalLayer<T>.WithInputDepth(dim / 4, dim / 32, 3, 1, 1));
    }

    internal int Dim { get; }

    /// <summary>The mask-branch width <c>D / 32</c> (<c>in_channels</c>).</summary>
    internal int InputChannels => Dim / 32;

    /// <summary><c>MaskHeadSmallConv</c>'s <c>lay3</c>, <c>lay4</c>, <c>jia_dcn</c>, <c>lay1</c>, <c>lay2</c>.</summary>
    internal ConvolutionalLayer<T> Lay3 { get; }
    internal ConvolutionalLayer<T> Lay4 { get; }
    internal ConvolutionalLayer<T> Lay5 { get; }
    internal ConvolutionalLayer<T> Lay1 { get; }
    internal ConvolutionalLayer<T> Lay2 { get; }

    internal IEnumerable<ConvolutionalLayer<T>> Convolutions => new[] { Lay3, Lay4, Lay5, Lay1, Lay2 };

    /// <summary>The weights then the biases of the dynamic layers (<c>weight_nums</c>, <c>bias_nums</c>).</summary>
    internal static (int[] Weights, int[] Biases) DynamicSizes(int inputChannels)
        => (new[] { (inputChannels + 2) * Channels, Channels * Channels, Channels }, new[] { Channels, Channels, 1 });

    /// <summary><c>num_gen_params</c>: the controller's output width (169 at <c>D = 256</c>).</summary>
    internal static int DynamicParameterCount(int dim)
    {
        var (weights, biases) = DynamicSizes(dim / 32);
        return weights.Sum() + biases.Sum();
    }

    /// <summary>The mask branch's parameter count.</summary>
    internal static long ParameterCount(int dim)
    {
        long d = dim;
        return 3 * (d * d * 9 + d) + (d * (d / 4) * 9 + d / 4) + ((d / 4) * (d / 32) * 9 + d / 32);
    }

    /// <summary>The reference initialization: <c>kaiming_uniform_(a=1)</c> kernels (bound <c>sqrt(3 / fan_in)</c>), zero biases.</summary>
    [AiDotNet.Attributes.ScalarKernel("One-time mask-head initialization from host random draws.")]
    internal void Initialize(Random random)
    {
        foreach (var conv in Convolutions)
        {
            var parameters = conv.GetParameters();
            int kernels = parameters.Length - conv.OutputDepth;
            double bound = Math.Sqrt(3.0 / (kernels / conv.OutputDepth));
            var ops = MathHelper.GetNumericOperations<T>();
            var values = new T[parameters.Length];
            for (int i = 0; i < kernels; i++) values[i] = ops.FromDouble((random.NextDouble() * 2 - 1) * bound);
            for (int i = kernels; i < values.Length; i++) values[i] = ops.Zero;
            conv.SetParameters(new Vector<T>(values));
        }
    }

    /// <summary>
    /// <c>MaskHeadSmallConv.forward(x, fpns=None)</c> on the stride-32, -16 and -8 encoder maps <c>[B, D, h, w]</c>:
    /// the mask-branch features <c>[B, D / 32, h8, w8]</c>.
    /// </summary>
    public Tensor<T> Features(Tensor<T> stride32, Tensor<T> stride16, Tensor<T> stride8)
    {
        var engine = _engine;
        var x = engine.ReLU(Lay3.Forward(stride32));
        x = engine.ReLU(Lay4.Forward(engine.TensorAdd(stride16, Nearest(x, stride16.Shape[2], stride16.Shape[3]))));
        x = engine.ReLU(Lay5.Forward(engine.TensorAdd(stride8, Nearest(x, stride8.Shape[2], stride8.Shape[3]))));
        return engine.ReLU(Lay2.Forward(engine.ReLU(Lay1.Forward(x))));
    }

    /// <summary>
    /// The dynamic mask logits <c>[B, N, 2 h8, 2 w8]</c> of every query: its controller output
    /// <paramref name="parameters"/> <c>[B, N, P]</c> applied to <paramref name="features"/> <c>[B, C, h8, w8]</c> with
    /// the relative coordinates of its reference point <paramref name="centers"/> <c>[B, N, 2]</c> (normalized cx, cy)
    /// in an image of <paramref name="imageHeight"/> x <paramref name="imageWidth"/> pixels.
    /// </summary>
    public Tensor<T> Masks(Tensor<T> features, Tensor<T> parameters, Tensor<T> centers, int imageHeight, int imageWidth)
    {
        var engine = _engine;
        var ops = MathHelper.GetNumericOperations<T>();
        int b = features.Shape[0], c = features.Shape[1], h = features.Shape[2], w = features.Shape[3], hw = h * w;
        int n = parameters.Shape[1], rows = b * n;
        var (weightSizes, biasSizes) = DynamicSizes(c);
        if (parameters.Shape[2] != weightSizes.Sum() + biasSizes.Sum())
            throw new ArgumentException($"The controller gives {parameters.Shape[2]} parameters per query; the head needs {weightSizes.Sum() + biasSizes.Sum()}.", nameof(parameters));

        // relative_coords = (cx W, cy H) - (8 x + 4, 8 y + 4), x before y, then the shared features.
        var scale = new Tensor<double>(new[] { 1, 1, 2 }, new Vector<double>(new double[] { imageWidth, imageHeight })).Cast<T>();
        var pixels = engine.Reshape(engine.TensorMultiply(centers, engine.TensorBroadcastTo(scale, new[] { b, n, 2 })), new[] { rows, 2, 1 });
        var locations = new double[2 * hw];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                locations[y * w + x] = x * FeatureStride + FeatureStride / 2;
                locations[hw + y * w + x] = y * FeatureStride + FeatureStride / 2;
            }

        var grid = engine.TensorBroadcastTo(new Tensor<double>(new[] { 1, 2, hw }, new Vector<double>(locations)).Cast<T>(), new[] { rows, 2, hw });
        var relative = engine.TensorSubtract(engine.TensorBroadcastTo(pixels, new[] { rows, 2, hw }), grid);
        var shared = engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(features, new[] { b, 1, c, hw }), new[] { b, n, c, hw }), new[] { rows, c, hw });
        var x0 = engine.TensorConcatenate(new[] { relative, shared }, 1);                              // [R, C + 2, HW]

        var flat = engine.Reshape(parameters, new[] { rows, parameters.Shape[2] });
        int offset = 0;
        Tensor<T> Take(int count, int[] shape)
        {
            var part = engine.Reshape(engine.TensorSlice(flat, new[] { 0, offset }, new[] { rows, count }), shape);
            offset += count;
            return part;
        }

        int[] inputs = { c + 2, Channels, Channels }, outputs = { Channels, Channels, 1 };
        var weights = new Tensor<T>[DynamicLayers];
        for (int l = 0; l < DynamicLayers; l++) weights[l] = Take(weightSizes[l], new[] { rows, outputs[l], inputs[l] });
        var activation = x0;
        for (int l = 0; l < DynamicLayers; l++)
        {
            var bias = Take(biasSizes[l], new[] { rows, outputs[l], 1 });
            activation = engine.TensorAdd(engine.BatchMatMul(weights[l], activation), engine.TensorBroadcastTo(bias, new[] { rows, outputs[l], hw }));
            if (l < DynamicLayers - 1) activation = engine.ReLU(activation);
        }

        var logits = engine.Reshape(activation, new[] { b, n, h, w });
        int factor = FeatureStride / OutputStride;
        return SpatialResampling.Apply(engine, logits, AlignedBilinear(h, factor), AlignedBilinear(w, factor));
    }

    /// <summary>
    /// <c>aligned_bilinear(x, factor)</c> along one axis as <c>[factor * n, n]</c> weights: replicate-pad one sample at
    /// the end, resize to <c>factor * n + 1</c> with <c>align_corners=True</c>, replicate-pad <c>factor / 2</c> at the
    /// start and keep the first <c>factor * n</c>.
    /// </summary>
    internal static double[,] AlignedBilinear(int n, int factor)
    {
        var m = new double[factor * n, n];
        for (int o = 0; o < factor * n; o++)
        {
            double source = Math.Max(o - factor / 2, 0) / (double)factor;                          // position in the padded n + 1 samples
            int low = (int)Math.Floor(source);
            double frac = source - low;
            m[o, Math.Min(low, n - 1)] += 1 - frac;
            if (frac > 0) m[o, Math.Min(low + 1, n - 1)] += frac;
        }

        return m;
    }

    /// <summary><c>F.interpolate(x, size, mode="nearest")</c>: source index <c>floor(o * in / out)</c>.</summary>
    private Tensor<T> Nearest(Tensor<T> x, int height, int width)
    {
        static double[,] Axis(int input, int output)
        {
            var m = new double[output, input];
            for (int o = 0; o < output; o++) m[o, Math.Min((int)Math.Floor(o * (double)input / output), input - 1)] = 1;
            return m;
        }

        return SpatialResampling.Apply(_engine, x, Axis(x.Shape[2], height), Axis(x.Shape[3], width));
    }
}
