using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Video.Motion;

/// <summary>The feature and context branches expose every trainable module in execution order.</summary>
internal abstract class FlowImageEncoder<T>
{
    protected static IEngine Engine => AiDotNetEngine.Current;
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    internal List<ILayer<T>> Layers { get; } = [];

    protected TLayer Register<TLayer>(TLayer layer) where TLayer : ILayer<T>
    {
        Layers.Add(layer);
        return layer;
    }

    /// <summary>Both references draw convolution weights from N(0, 2 / fan-out) and start biases at zero.</summary>
    protected ConvolutionalLayer<T> Conv(int dim, int kernel, int stride, int padding, int groups = 1)
        => Register(new ConvolutionalLayer<T>(dim, kernel, stride, padding,
            (IActivationFunction<T>)new IdentityActivation<T>(),
            new NormalInitializationStrategy<T>(0.0, Math.Sqrt(2.0 / (kernel * kernel * (dim / groups)))), groups: groups));

    internal abstract Tensor<T> Forward(Tensor<T> images);
}

/// <summary>MemFlow's BasicEncoder. The feature branch uses non-affine instance normalization,
/// the context branch uses batch normalization with running statistics.</summary>
internal sealed class MemFlowImageEncoder<T> : FlowImageEncoder<T>
{
    private readonly bool _context;
    private readonly Unit _stem;
    private readonly List<(Unit First, Unit Second, Unit? Skip)> _blocks = [];
    private readonly ConvolutionalLayer<T> _output;

    private sealed record Unit(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T>? Norm);

    internal MemFlowImageEncoder(int outputs, bool context)
    {
        _context = context;
        _stem = Build(64, 7, 2);
        foreach (int width in new[] { 64, 96, 128 })
        {
            int stride = width == 64 ? 1 : 2;
            _blocks.Add((Build(width, 3, stride), Build(width, 3, 1), stride == 1 ? null : Build(width, 1, stride)));
            _blocks.Add((Build(width, 3, 1), Build(width, 3, 1), null));
        }
        _output = Conv(outputs, 1, 1, 0);
    }

    private Unit Build(int width, int kernel, int stride)
        => new(Conv(width, kernel, stride, kernel / 2),
            _context ? Register(new BatchNormalizationLayer<T>(width, 1e-5)) : null);

    private static Tensor<T> Apply(Unit unit, Tensor<T> x)
    {
        var y = unit.Conv.Forward(x);
        if (unit.Norm is not null) return unit.Norm.Forward(y);
        var mean = Engine.ReduceMean(y, [2, 3], true);
        var centered = Engine.TensorSubtract(y, Engine.TensorBroadcastTo(mean, y._shape));
        var variance = Engine.ReduceMean(Engine.TensorMultiply(centered, centered), [2, 3], true);
        var std = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(1e-5)));
        return Engine.TensorDivide(centered, Engine.TensorBroadcastTo(std, y._shape));
    }

    internal override Tensor<T> Forward(Tensor<T> images)
    {
        var x = Engine.ReLU(Apply(_stem, images));
        foreach (var (first, second, skip) in _blocks)
        {
            var y = Engine.ReLU(Apply(first, x));
            y = Engine.ReLU(Apply(second, y));
            x = Engine.ReLU(Engine.TensorAdd(skip is null ? x : Apply(skip, x), y));
        }
        return _output.Forward(x);
    }
}

/// <summary>FlowFormer++ and BOFNet use stages 1 and 2 of Twins-SVT-Large. At the published
/// width of 128 each stage has one local and one spatially reduced global attention block.</summary>
internal sealed class TwinsFlowImageEncoder<T> : FlowImageEncoder<T>
{
    private const int Window = 7;
    private readonly List<Stage> _stages = [];

    private sealed record FeedForward(LayerNormalizationLayer<T> Norm, DenseLayer<T> Expand, DenseLayer<T> Contract);

    private sealed record Stage(int Heads, int Reduction, ConvolutionalLayer<T> Patch, LayerNormalizationLayer<T> PatchNorm,
        LayerNormalizationLayer<T> LocalNorm, DenseLayer<T> Qkv, DenseLayer<T> LocalOut, FeedForward LocalMlp,
        ConvolutionalLayer<T> Position, LayerNormalizationLayer<T> GlobalNorm, DenseLayer<T> Query,
        ConvolutionalLayer<T> Reduce, LayerNormalizationLayer<T> ReduceNorm, DenseLayer<T> Kv,
        DenseLayer<T> GlobalOut, FeedForward GlobalMlp);

    internal TwinsFlowImageEncoder(int width)
    {
        for (int i = 0; i < 2; i++)
        {
            int dim = width << i, patch = 4 >> i, reduction = 8 >> i;
            int heads = 4 << i;
            while (dim % heads != 0) heads /= 2;
            LayerNormalizationLayer<T> Norm(double epsilon = 1e-6) => Register(new LayerNormalizationLayer<T>(dim, epsilon));
            DenseLayer<T> Linear(int size) => Register(FlowMatching<T>.Linear(size, true, new NormalInitializationStrategy<T>(0.0, 0.02)));
            FeedForward Mlp() => new(Norm(), Linear(4 * dim), Linear(dim));

            _stages.Add(new Stage(heads, reduction, Conv(dim, patch, patch, 0), Norm(1e-5),
                Norm(), Linear(3 * dim), Linear(dim), Mlp(), Conv(dim, 3, 1, 1, dim),
                Norm(), Linear(dim), Conv(dim, reduction, reduction, 0), Norm(1e-5),
                Linear(2 * dim), Linear(dim), Mlp()));
        }
    }

    private static Tensor<T> MlpResidual(FeedForward mlp, Tensor<T> x)
    {
        var hidden = TransformerOps<T>.Linear(mlp.Expand, TransformerOps<T>.Norm(mlp.Norm, x));
        return Engine.TensorAdd(x, TransformerOps<T>.Linear(mlp.Contract, FlowMatching<T>.Gelu(hidden)));
    }

    private static Tensor<T> Tokens(Tensor<T> x) => Engine.Reshape(
        Engine.TensorPermute(x, [0, 2, 3, 1]).Contiguous(), [x.Shape[0], x.Shape[2] * x.Shape[3], x.Shape[1]]);

    private static Tensor<T> Map(Tensor<T> x, int h, int w) => Engine.TensorPermute(
        Engine.Reshape(x, [x.Shape[0], h, w, x.Shape[2]]), [0, 3, 1, 2]).Contiguous();

    private static Tensor<T> LocalAttention(Stage stage, Tensor<T> x, int h, int w)
    {
        int b = x.Shape[0], c = x.Shape[2];
        int rows = (h + Window - 1) / Window, cols = (w + Window - 1) / Window;
        int hp = rows * Window, wp = cols * Window;
        var map = Map(TransformerOps<T>.Norm(stage.LocalNorm, x), h, w);
        if (hp != h || wp != w)
            map = Engine.PadNd(map, [0, wp - w, 0, hp - h], AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);
        // Partition into non-overlapping 7x7 windows. The reference includes padded tokens in softmax.
        var grid = Engine.Reshape(Tokens(map), [b, rows, Window, cols, Window, c]);
        var windows = Engine.Reshape(Engine.TensorPermute(grid, [0, 1, 3, 2, 4, 5]).Contiguous(),
            [b * rows * cols, Window * Window, c]);
        var qkv = TransformerOps<T>.Linear(stage.Qkv, windows);
        Tensor<T> Slice(int i) => Engine.TensorNarrow(qkv, 2, i * c, c).Contiguous();
        var output = TransformerOps<T>.MultiHead(Slice(0), Slice(1), Slice(2), stage.Heads);
        var blocked = Engine.Reshape(output, [b, rows, cols, Window, Window, c]);
        var merged = Engine.Reshape(Engine.TensorPermute(blocked, [0, 1, 3, 2, 4, 5]).Contiguous(), [b, hp, wp, c]);
        if (hp != h) merged = Engine.TensorNarrow(merged, 1, 0, h);
        if (wp != w) merged = Engine.TensorNarrow(merged, 2, 0, w);
        var local = TransformerOps<T>.Linear(stage.LocalOut, Engine.Reshape(merged.Contiguous(), [b, h * w, c]));
        return MlpResidual(stage.LocalMlp, Engine.TensorAdd(x, local));
    }

    private static Tensor<T> GlobalAttention(Stage stage, Tensor<T> x, int h, int w)
    {
        int c = x.Shape[2], r = stage.Reduction;
        var norm = TransformerOps<T>.Norm(stage.GlobalNorm, x);
        var query = TransformerOps<T>.Linear(stage.Query, norm);
        var map = Map(norm, h, w);
        // Support images smaller than a reduction kernel by extending to one spatial key.
        if (h < r || w < r)
            map = Engine.PadNd(map, [0, Math.Max(0, r - w), 0, Math.Max(0, r - h)],
                AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);
        var reduced = TransformerOps<T>.Norm(stage.ReduceNorm, Tokens(stage.Reduce.Forward(map)));
        var kv = TransformerOps<T>.Linear(stage.Kv, reduced);
        var output = TransformerOps<T>.MultiHead(query, Engine.TensorNarrow(kv, 2, 0, c).Contiguous(),
            Engine.TensorNarrow(kv, 2, c, c).Contiguous(), stage.Heads);
        return MlpResidual(stage.GlobalMlp, Engine.TensorAdd(x, TransformerOps<T>.Linear(stage.GlobalOut, output)));
    }

    internal override Tensor<T> Forward(Tensor<T> images)
    {
        var map = images;
        foreach (var stage in _stages)
        {
            map = stage.Patch.Forward(map);
            int h = map.Shape[2], w = map.Shape[3];
            var x = LocalAttention(stage, TransformerOps<T>.Norm(stage.PatchNorm, Tokens(map)), h, w);
            x = Engine.TensorAdd(x, Tokens(stage.Position.Forward(Map(x, h, w))));
            map = Map(GlobalAttention(stage, x, h, w), h, w);
        }
        return map;
    }
}
