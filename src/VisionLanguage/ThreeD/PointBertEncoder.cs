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
    private readonly IEngine _engine;

    private sealed record Block(LayerNormalizationLayer<T> Norm1, BiasFreeLinearLayer<T> Qkv, DenseLayer<T> Project,
        LayerNormalizationLayer<T> Norm2, DenseLayer<T> Fc1, DenseLayer<T> Fc2);

    private readonly DenseLayer<T> _first1, _first2, _second1, _second2, _reduce, _position1, _position2;
    private readonly BatchNormalizationLayer<T> _firstNorm, _secondNorm;
    private readonly BiasFreeLinearLayer<T> _classToken, _classPosition;
    private readonly List<Block> _blocks = new();
    private readonly LayerNormalizationLayer<T> _norm;

    public PointBertEncoder(IEngine engine, List<LayerBase<T>> layers, PointBertConfiguration configuration)
    {
        _engine = engine;
        Configuration = configuration;
        var c = configuration;
        if (c.Channels < 3) throw new ArgumentException("A point needs its three coordinates.", nameof(configuration));
        if (c.Groups <= 0 || c.GroupSize <= 0) throw new ArgumentException("There must be at least one group of one point.", nameof(configuration));
        if (c.Heads <= 0 || c.Hidden % c.Heads != 0) throw new ArgumentException("The width must divide by the head count.", nameof(configuration));
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            _own.Add(layer);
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

    /// <summary>Every layer of the encoder.</summary>
    public IReadOnlyList<LayerBase<T>> OwnLayers => _own;

    private readonly List<LayerBase<T>> _own = new();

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

    /// <summary>
    /// The indices of <paramref name="count"/> points, each the farthest from those already chosen, starting at point 0
    /// (pointnet2's <c>furthest_point_sample</c>); the first of equally far points wins.
    /// </summary>
    internal static int[] FarthestPoints(double[] points, int channels, int count)
    {
        int n = points.Length / channels;
        if (count > n) throw new ArgumentException($"{count} points were asked of a cloud of {n}.", nameof(count));
        var distance = new double[n];
        for (int i = 0; i < n; i++) distance[i] = double.PositiveInfinity;
        var chosen = new int[count];
        for (int k = 1; k < count; k++)
        {
            int last = chosen[k - 1] * channels, farthest = 0;
            for (int i = 0; i < n; i++)
            {
                double dx = points[i * channels] - points[last], dy = points[i * channels + 1] - points[last + 1], dz = points[i * channels + 2] - points[last + 2];
                double d = dx * dx + dy * dy + dz * dz;
                if (d < distance[i]) distance[i] = d;
                if (distance[i] > distance[farthest]) farthest = i;
            }
            chosen[k] = farthest;
        }
        return chosen;
    }

    /// <summary>One cloud <c>[points, channels]</c> or several <c>[B, points, channels]</c> as <c>[B, points, channels]</c>: of more
    /// than <paramref name="most"/> points the most spread out, moved to their center and scaled into the unit sphere.</summary>
    internal static Tensor<T> Prepare(Tensor<T> clouds, int most)
    {
        int channels = clouds.Shape[clouds.Rank - 1], batch = clouds.Rank == 3 ? clouds.Shape[0] : 1, given = clouds.Shape[clouds.Rank - 2], kept = Math.Min(given, most);
        var values = ConversionsHelper.ToDoubles<T>(clouds.ToArray());
        var prepared = new double[batch * kept * channels];
        for (int b = 0; b < batch; b++)
        {
            var cloud = new double[given * channels];
            Array.Copy(values, b * cloud.Length, cloud, 0, cloud.Length);
            var chosen = given > kept ? FarthestPoints(cloud, channels, kept) : Enumerable.Range(0, given).ToArray();
            var centre = new double[3];
            foreach (int p in chosen)
                for (int axis = 0; axis < 3; axis++) centre[axis] += cloud[p * channels + axis] / kept;
            double radius = 0;
            foreach (int p in chosen)
            {
                double x = cloud[p * channels] - centre[0], y = cloud[p * channels + 1] - centre[1], z = cloud[p * channels + 2] - centre[2];
                radius = Math.Max(radius, Math.Sqrt(x * x + y * y + z * z));
            }
            if (!(radius > 0)) radius = 1;   // every point in one place
            for (int k = 0; k < kept; k++)
            {
                int to = (b * kept + k) * channels;
                Array.Copy(cloud, chosen[k] * channels, prepared, to, channels);
                for (int axis = 0; axis < 3; axis++) prepared[to + axis] = (prepared[to + axis] - centre[axis]) / radius;
            }
        }
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(prepared), new[] { batch, kept, channels });
    }

    // Every group's points relative to its centre (only the position is relative), and the centres.
    private (Tensor<T> Groups, Tensor<T> Centres) Group(double[] points, int batch)
    {
        var c = Configuration;
        int ch = c.Channels, n = points.Length / (batch * ch);
        var groups = new double[batch * c.Groups * c.GroupSize * ch];
        var centres = new double[batch * c.Groups * 3];
        for (int b = 0; b < batch; b++)
        {
            var cloud = new double[n * ch];
            Array.Copy(points, b * n * ch, cloud, 0, cloud.Length);
            var chosen = FarthestPoints(cloud, ch, c.Groups);
            var distance = new double[n];
            var order = new int[n];
            for (int g = 0; g < c.Groups; g++)
            {
                int centre = chosen[g] * ch;
                for (int i = 0; i < n; i++)
                {
                    double dx = cloud[i * ch] - cloud[centre], dy = cloud[i * ch + 1] - cloud[centre + 1], dz = cloud[i * ch + 2] - cloud[centre + 2];
                    distance[i] = dx * dx + dy * dy + dz * dz;
                    order[i] = i;
                }
                Array.Sort(distance, order);
                Array.Copy(cloud, centre, centres, (b * c.Groups + g) * 3, 3);
                for (int k = 0; k < c.GroupSize; k++)
                {
                    int from = order[k] * ch, to = ((b * c.Groups + g) * c.GroupSize + k) * ch;
                    Array.Copy(cloud, from, groups, to, ch);
                    for (int axis = 0; axis < 3; axis++) groups[to + axis] -= cloud[centre + axis];
                }
            }
        }
        return (new Tensor<T>(ConversionsHelper.FromDoubles<T>(groups), new[] { batch * c.Groups * c.GroupSize, ch }),
            new Tensor<T>(ConversionsHelper.FromDoubles<T>(centres), new[] { batch * c.Groups, 3 }));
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
        var (grouped, centres) = Group(ConversionsHelper.ToDoubles<T>(points.ToArray()), b);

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

    /// <summary>PyTorch's defaults, which also suit the linear layers after the encoder: uniform in ±1/√fan-in for weights and biases,
    /// unit norms, a zero class token and a standard normal class position.</summary>
    internal static AiDotNet.ModelLoading.TorchTensorSource InitialWeights(Random random)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double bound = 0;
        return AiDotNet.ModelLoading.TorchTensorSource.From((name, shape) =>
        {
            int count = shape.Aggregate(1, (a, s) => a * s);
            var values = new double[count];
            if (name.EndsWith("cls_token", StringComparison.Ordinal) || name.EndsWith("running_mean", StringComparison.Ordinal)) return values;
            bool classPosition = name.EndsWith("cls_pos", StringComparison.Ordinal), bias = name.EndsWith(".bias", StringComparison.Ordinal);
            if (!classPosition && (name.Contains("norm") || name.Contains("_conv.1.")))
                return bias ? values : Enumerable.Repeat(1.0, count).ToArray();
            // A bias is read right after its weight, whose fan-in it shares.
            if (!bias && !classPosition) bound = 1.0 / Math.Sqrt(shape[1]);
            for (int i = 0; i < count; i++) values[i] = classPosition ? Normal() : (2 * random.NextDouble() - 1) * bound;
            return values;
        });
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
