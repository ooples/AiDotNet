using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>The shape of a Point-BERT encoder; the defaults are the 8192-point model with colour that PointLLM uses.</summary>
internal sealed record PointBertConfiguration
{
    /// <summary>Values per point: the position, then the colour.</summary>
    public int Channels { get; init; } = 6;

    /// <summary>Groups the cloud is divided into, one token each.</summary>
    public int Groups { get; init; } = 512;

    /// <summary>Points per group.</summary>
    public int GroupSize { get; init; } = 32;

    /// <summary>Width of the group embedding (<c>encoder_dims</c>).</summary>
    public int GroupDim { get; init; } = 256;

    /// <summary>Transformer width (<c>trans_dim</c>).</summary>
    public int Hidden { get; init; } = 384;

    public int Layers { get; init; } = 12;

    public int Heads { get; init; } = 6;
}

/// <summary>
/// Point-BERT's point cloud transformer (Yu et al. 2022): farthest-point centres, the nearest points around each as one
/// group relative to its centre, a small PointNet per group, and a transformer over a class token and the group tokens
/// that adds the position embeddings again before every block.
/// </summary>
/// <remarks>Parameter names are those of the official <c>PointTransformer</c>. The batch norms run on their stored
/// statistics: PointLLM keeps this encoder frozen in both training stages.</remarks>
internal sealed class PointBertEncoder<T>
{
    private const int FirstWidth = 128, PointWidth = 256, SecondWidth = 512, PositionWidth = 128;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    private sealed record Block(LayerNormalizationLayer<T> Norm1, BiasFreeLinearLayer<T> Qkv, DenseLayer<T> Project,
        LayerNormalizationLayer<T> Norm2, DenseLayer<T> Fc1, DenseLayer<T> Fc2);

    private readonly DenseLayer<T> _first1, _first2, _second1, _second2, _reduce, _position1, _position2;
    private readonly BatchNormalizationLayer<T> _firstNorm, _secondNorm;
    private readonly BiasFreeLinearLayer<T> _classToken, _classPosition;
    private readonly List<Block> _blocks = new();
    private readonly LayerNormalizationLayer<T> _norm;

    public PointBertEncoder(IEngine engine, List<LayerBase<T>> layers, PointBertConfiguration configuration)
    {
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        if (c.Channels < 3) throw new ArgumentException("A point needs its three coordinates.", nameof(configuration));
        if (c.Groups <= 0 || c.GroupSize <= 0) throw new ArgumentException("There must be at least one group of one point.", nameof(configuration));
        if (c.Heads <= 0 || c.Hidden % c.Heads != 0) throw new ArgumentException("The width must divide by the head count.", nameof(configuration));
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        BatchNormalizationLayer<T> BatchNorm(int width)
        {
            var norm = Add(new BatchNormalizationLayer<T>(width, 1e-5, 0.9));
            norm.SetTrainingMode(false);
            return norm;
        }
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(c.Hidden, 1e-5));
        _first1 = Linear(FirstWidth);
        _firstNorm = BatchNorm(FirstWidth);
        _first2 = Linear(PointWidth);
        _second1 = Linear(SecondWidth);
        _secondNorm = BatchNorm(SecondWidth);
        _second2 = Linear(c.GroupDim);
        _reduce = Linear(c.Hidden);
        _classToken = Add(new BiasFreeLinearLayer<T>(1, c.Hidden));
        _classPosition = Add(new BiasFreeLinearLayer<T>(1, c.Hidden));
        _position1 = Linear(PositionWidth);
        _position2 = Linear(c.Hidden);
        for (int i = 0; i < c.Layers; i++)
            _blocks.Add(new Block(Norm(), Add(new BiasFreeLinearLayer<T>(c.Hidden, 3 * c.Hidden)), Linear(c.Hidden), Norm(),
                Linear(4 * c.Hidden), Linear(c.Hidden)));
        _norm = Norm();
    }

    public PointBertConfiguration Configuration { get; }

    /// <summary>Output tokens per cloud: the class token and one per group.</summary>
    public int Tokens => Configuration.Groups + 1;

    /// <summary>Keeps the batch norms on their stored statistics after a model-wide change of training mode.</summary>
    public void Freeze()
    {
        _firstNorm.SetTrainingMode(false);
        _secondNorm.SetTrainingMode(false);
    }

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    private Tensor<T> Value(BiasFreeLinearLayer<T> holder) => holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));

    private Tensor<T> Cloud(Tensor<T> batch, int index)
    {
        int n = batch.Shape[1], channels = batch.Shape[2];
        return _engine.Reshape(_engine.TensorSlice(batch, new[] { index, 0, 0 }, new[] { 1, n, channels }), new[] { n, channels });
    }

    private Tensor<T> Xyz(Tensor<T> points)
        => _engine.TensorSlice(points, new[] { 0, 0 }, new[] { points.Shape[0], 3 });

    private Tensor<T> WithAttributes(Tensor<T> xyz, Tensor<T> points)
        => points.Shape[1] == 3 ? xyz : _engine.TensorConcatenate(new[] { xyz,
            _engine.TensorSlice(points, new[] { 0, 3 }, new[] { points.Shape[0], points.Shape[1] - 3 }) }, 1);

    private Tensor<T> SquaredLengths(Tensor<T> xyz)
        => _engine.ReduceSum(_engine.TensorMultiply(xyz, xyz), new[] { 1 }, false);

    // Pointnet2 starts at row zero, then maximizes the minimum distance to a chosen point.
    // TensorTopK refreshes its index tensor on replay. Keep it intact for TensorIndexSelect.
    private Tensor<T> Sample(Tensor<T> cloud, int count, Tensor<T>[]? groups = null, int offset = 0)
    {
        var c = Configuration;
        int n = cloud.Shape[0];
        var xyz = Xyz(cloud);
        var rows = new Tensor<T>[count];
        rows[0] = _engine.TensorSlice(cloud, new[] { 0, 0 }, new[] { 1, c.Channels });
        Tensor<T>? nearest = null;
        for (int i = 0; i < count; i++)
        {
            if (groups is null && i + 1 == count) break;
            var centre = Xyz(rows[i]);
            var distances = SquaredLengths(_engine.TensorSubtract(xyz,
                _engine.TensorBroadcastTo(centre, new[] { n, 3 })));
            if (groups is not null)
            {
                _engine.TensorTopK(_engine.TensorNegate(distances), c.GroupSize, 0, out var neighbours);
                var points = _engine.TensorIndexSelect(cloud, neighbours, 0);
                var relative = _engine.TensorSubtract(Xyz(points),
                    _engine.TensorBroadcastTo(centre, new[] { c.GroupSize, 3 }));
                groups[offset + i] = WithAttributes(relative, points);
            }
            if (i + 1 == count) break;
            nearest = nearest is null ? distances : _engine.TensorMin(nearest, distances);
            _engine.TensorTopK(nearest, 1, 0, out var farthest);
            rows[i + 1] = _engine.TensorIndexSelect(cloud, farthest, 0);
        }
        return _engine.TensorConcatenate(rows, 0);
    }

    // Sampling and normalization must also use the current invocation's points on a compiled replay.
    internal Tensor<T> Prepare(Tensor<T> input, int maxPoints)
    {
        int b = input.Rank == 3 ? input.Shape[0] : 1, n = input.Shape[input.Rank - 2], kept = Math.Min(n, maxPoints);
        if (kept < Math.Max(Configuration.Groups, Configuration.GroupSize))
            throw new ArgumentException("Too few points for the configured groups.", nameof(input));
        var batch = _engine.Reshape(input, new[] { b, n, Configuration.Channels });
        var prepared = new Tensor<T>[b];
        for (int i = 0; i < b; i++)
        {
            var cloud = Cloud(batch, i);
            if (n > kept) cloud = Sample(cloud, kept);
            var xyz = Xyz(cloud);
            var centre = _engine.ReduceMean(xyz, new[] { 0 }, true);
            var centred = _engine.TensorSubtract(xyz, _engine.TensorBroadcastTo(centre, new[] { kept, 3 }));
            var radius = _engine.TensorSqrt(_engine.ReduceMax(SquaredLengths(centred), new[] { 0 }, true));
            // A cloud of coincident points has zero radius. Leave its centred coordinates at zero.
            var divisor = _engine.TensorAdd(radius, _engine.TensorEquals(radius, NumOps.Zero));
            prepared[i] = WithAttributes(_engine.TensorDivide(centred,
                _engine.TensorBroadcastTo(divisor, new[] { kept, 3 })), cloud);
        }
        return _engine.Reshape(_engine.TensorConcatenate(prepared, 0), new[] { b, kept, Configuration.Channels });
    }

    private (Tensor<T> Groups, Tensor<T> Centres) Group(Tensor<T> points)
    {
        int batch = points.Shape[0], count = Configuration.Groups;
        var groups = new Tensor<T>[batch * count];
        var centres = new Tensor<T>[batch];
        for (int b = 0; b < batch; b++)
            centres[b] = Xyz(Sample(Cloud(points, b), count, groups, b * count));
        return (_engine.TensorConcatenate(groups, 0), _engine.TensorConcatenate(centres, 0));
    }

    /// <summary>The features <c>[B, 1 + Groups, Hidden]</c> of point clouds <c>[B, N, Channels]</c>, class token first.</summary>
    public Tensor<T> Forward(Tensor<T> points)
    {
        var c = Configuration;
        if (points.Rank != 3 || points.Shape[2] != c.Channels)
            throw new ArgumentException($"The point encoder reads [B, points, {c.Channels}]; got [{string.Join(", ", points.Shape.ToArray())}].", nameof(points));
        int b = points.Shape[0], n = points.Shape[1];
        if (n < Math.Max(c.Groups, c.GroupSize))
            throw new ArgumentException($"The cloud has {n} points; the encoder needs at least {Math.Max(c.Groups, c.GroupSize)}.", nameof(points));
        var (grouped, centres) = Group(points);

        // A PointNet per group, with the group's maximum joined to each point's features halfway.
        int all = b * c.Groups;
        Tensor<T> Largest(Tensor<T> perPoint, int width) => _engine.ReduceMax(_engine.Reshape(perPoint, new[] { all, c.GroupSize, width }), new[] { 1 }, true, out _);
        var features = _first2.Forward(_engine.ReLU(_firstNorm.Forward(_first1.Forward(grouped))));
        var shared = _engine.TensorBroadcastTo(Largest(features, PointWidth), new[] { all, c.GroupSize, PointWidth });
        features = _engine.TensorConcatenate(new[] { _engine.Reshape(shared, new[] { all * c.GroupSize, PointWidth }), features }, 1);
        features = _second2.Forward(_engine.ReLU(_secondNorm.Forward(_second1.Forward(features))));
        var tokens = _engine.Reshape(_reduce.Forward(_engine.Reshape(Largest(features, c.GroupDim), new[] { all, c.GroupDim })), new[] { b, c.Groups, c.Hidden });

        Tensor<T> WithClass(BiasFreeLinearLayer<T> holder, Tensor<T> rest) => _engine.TensorConcatenate(new[]
        {
            _engine.TensorBroadcastTo(_engine.Reshape(Value(holder), new[] { 1, 1, c.Hidden }), new[] { b, 1, c.Hidden }), rest,
        }, 1);
        var x = WithClass(_classToken, tokens);
        var position = _position2.Forward(ActivationHelper.ExactGelu(_position1.Forward(centres), _engine));
        position = WithClass(_classPosition, _engine.Reshape(position, new[] { b, c.Groups, c.Hidden }));
        foreach (var block in _blocks) x = Run(block, _engine.TensorAdd(x, position));
        return Rows(_norm, x);
    }

    private Tensor<T> Run(Block block, Tensor<T> x)
    {
        var c = Configuration;
        int b = x.Shape[0], n = x.Shape[1], hd = c.Hidden / c.Heads;
        var qkv = _engine.Reshape(Rows(block.Qkv, Rows(block.Norm1, x)), new[] { b, n, 3, c.Heads, hd });
        Tensor<T> Part(int i) => _engine.Reshape(_engine.TensorPermute(_engine.Reshape(
            _engine.TensorSlice(qkv, new[] { 0, 0, i, 0, 0 }, new[] { b, n, 1, c.Heads, hd }), new[] { b, n, c.Heads, hd }), new[] { 0, 2, 1, 3 }),
            new[] { b * c.Heads, n, hd });
        var q = _engine.TensorMultiplyScalar(Part(0), NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        var attention = _engine.Softmax(_engine.BatchMatMul(q, _engine.TensorPermute(Part(1), new[] { 0, 2, 1 })), axis: 2);
        var context = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(_engine.BatchMatMul(attention, Part(2)), new[] { b, c.Heads, n, hd }),
            new[] { 0, 2, 1, 3 }), new[] { b, n, c.Hidden });
        x = _engine.TensorAdd(x, Rows(block.Project, context));
        return _engine.TensorAdd(x, Rows(block.Fc2, ActivationHelper.ExactGelu(Rows(block.Fc1, Rows(block.Norm2, x)), _engine)));
    }

    /// <summary>Loads the official <c>PointTransformer</c>'s state dict (without its classification head).</summary>
    public void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        var c = Configuration;
        int h = c.Hidden;
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs, bool convolution = false) => TorchParameters.Linear(_engine, layer,
            inputs, outputs, source, $"{name}.weight", $"{name}.bias", convolution ? new[] { outputs, inputs, 1 } : null);
        void Norm(LayerNormalizationLayer<T> norm, string name) => TorchParameters.LayerNorm(_engine, norm, source, $"{name}.weight", $"{name}.bias");
        Linear(_first1, "encoder.first_conv.0", c.Channels, FirstWidth, true);
        TorchParameters.BatchNorm(_firstNorm, source, "encoder.first_conv.1.", FirstWidth);
        Linear(_first2, "encoder.first_conv.3", FirstWidth, PointWidth, true);
        Linear(_second1, "encoder.second_conv.0", 2 * PointWidth, SecondWidth, true);
        TorchParameters.BatchNorm(_secondNorm, source, "encoder.second_conv.1.", SecondWidth);
        Linear(_second2, "encoder.second_conv.3", SecondWidth, c.GroupDim, true);
        Linear(_reduce, "reduce_dim", c.GroupDim, h);
        TorchParameters.Linear(_classToken, 1, h, source, "cls_token", new[] { 1, 1, h });
        TorchParameters.Linear(_classPosition, 1, h, source, "cls_pos", new[] { 1, 1, h });
        Linear(_position1, "pos_embed.0", 3, PositionWidth);
        Linear(_position2, "pos_embed.2", PositionWidth, h);
        for (int i = 0; i < _blocks.Count; i++)
        {
            var block = _blocks[i];
            string n = $"blocks.blocks.{i}";
            Norm(block.Norm1, $"{n}.norm1");
            TorchParameters.Linear(block.Qkv, h, 3 * h, source, $"{n}.attn.qkv.weight");
            Linear(block.Project, $"{n}.attn.proj", h, h);
            Norm(block.Norm2, $"{n}.norm2");
            Linear(block.Fc1, $"{n}.mlp.fc1", h, 4 * h);
            Linear(block.Fc2, $"{n}.mlp.fc2", 4 * h, h);
        }
        Norm(_norm, "norm");
    }
}
