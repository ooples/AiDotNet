using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Training;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>The shape of an OWL detector; the defaults are OWL-ViT B/32's text side.</summary>
internal sealed record OwlConfiguration
{
    public ClipVisionConfiguration Vision { get; init; } = new();

    public int VocabSize { get; init; } = 49408;

    /// <summary>Tokens of a query, start and end included (16).</summary>
    public int QueryLength { get; init; } = 16;

    public int TextHidden { get; init; } = 512;

    public int TextIntermediate { get; init; } = 2048;

    public int TextLayers { get; init; } = 12;

    public int TextHeads { get; init; } = 8;

    /// <summary>The width queries and boxes are compared in.</summary>
    public int ProjectionDim { get; init; } = 512;

    /// <summary>Whether the network has OWLv2's objectness head.</summary>
    public bool Objectness { get; init; }

    /// <summary>The stochastic depth rate of the image encoder's last layer; earlier layers scale down linearly.</summary>
    public double VisionLayerDrop { get; init; } = 0.2;

    /// <summary>The same for the text encoder.</summary>
    public double TextLayerDrop { get; init; } = 0.1;

    /// <summary>The share of image patches, by lowest pixel variance, a training step leaves out (OWLv2).</summary>
    public double TokenDropRate { get; init; }

    /// <summary>The most tokens, by objectness, a training step predicts boxes for (OWLv2); 0 for all.</summary>
    public int InstanceTopK { get; init; }

    public double[] ImageMean { get; init; } = [0.48145466, 0.4578275, 0.40821073];

    public double[] ImageStd { get; init; } = [0.26862954, 0.26130258, 0.27577711];
}

/// <summary>What an OWL detector predicts for a batch of images.</summary>
/// <param name="Logits">Each token's score for each query, <c>[B, N, Q]</c>.</param>
/// <param name="Boxes">Each token's box as (cx, cy, w, h) in 0..1, <c>[B, N, 4]</c>.</param>
/// <param name="Objectness">Each token's objectness logit <c>[B, N]</c>, or null without that head.</param>
internal sealed record OwlOutput<T>(Tensor<T> Logits, Tensor<T> Boxes, Tensor<T>? Objectness);

/// <summary>
/// The network of OWL-ViT (Minderer et al. 2022) and OWLv2 (Minderer et al. 2023): CLIP's image and text encoders, where
/// every image token, multiplied by the class token and normalized, predicts one box and is scored against every query.
/// </summary>
/// <remarks>
/// <para>It follows the official code (google-research/scenic, <c>projects/owl_vit</c>): the box and objectness heads use the
/// tanh GELU and the LayerNorm after the class-token product an epsilon of 1e-6. Hugging Face's port uses the exact GELU
/// and 1e-5 there.</para>
/// <para>Weights load from the Hugging Face checkpoints' names.</para>
/// </remarks>
internal sealed class OwlNetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly Random _random;
    private readonly ClipTextEncoderLayer<T> _text;
    private readonly DenseLayer<T> _textProjection;
    private readonly LayerNormalizationLayer<T> _mergedNorm;
    private readonly DenseLayer<T> _classDense;
    private readonly DenseLayer<T> _logitShift;
    private readonly DenseLayer<T> _logitScale;
    private readonly DenseLayer<T>[] _boxHead;
    private readonly DenseLayer<T>[] _objectnessHead;

    public OwlNetwork(IEngine engine, List<LayerBase<T>> layers, OwlConfiguration configuration, int seed)
    {
        _engine = engine;
        Configuration = configuration;
        var c = configuration;
        if (!(c.VisionLayerDrop is >= 0 and < 1) || !(c.TextLayerDrop is >= 0 and < 1))
            throw new ArgumentException("A layer drop rate must be at least 0 and less than 1.", nameof(configuration));
        if (!(c.TokenDropRate is >= 0 and < 1))
            throw new ArgumentException("The token drop rate must be at least 0 and less than 1.", nameof(configuration));
        if (c.InstanceTopK < 0) throw new ArgumentException("The number of selected instances cannot be negative.", nameof(configuration));
        if (c.InstanceTopK > 0 && !c.Objectness)
            throw new ArgumentException("Selecting instances needs the objectness head.", nameof(configuration));
        if (c.ImageMean.Length != c.Vision.Channels || c.ImageStd.Length != c.Vision.Channels || c.ImageStd.Any(s => !(s > 0)))
            throw new ArgumentException($"The image mean and deviation need {c.Vision.Channels} values each, the deviations above 0.", nameof(configuration));

        int width = c.Vision.Hidden;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Dense(int inputs, int outputs, bool bias = true) => Add(TextEncoderMath<T>.Dense(inputs, outputs, 0.02, bias));
        Vision = new ClipVisionNetwork<T>(engine, layers, c.Vision);
        _text = Add(new ClipTextEncoderLayer<T>(c.VocabSize, c.QueryLength, c.TextHidden, c.TextIntermediate, c.TextLayers, c.TextHeads,
            quickGelu: true, siglip: false, epsilon: 1e-5, attentionDropout: 0.0));
        _textProjection = Dense(c.TextHidden, c.ProjectionDim, bias: false);
        _mergedNorm = Add(new LayerNormalizationLayer<T>(width, 1e-6));
        _classDense = Dense(width, c.ProjectionDim);
        _logitShift = Dense(width, 1);
        _logitScale = Dense(width, 1);
        _boxHead = new[] { Dense(width, width), Dense(width, width), Dense(width, 4) };
        _objectnessHead = c.Objectness ? new[] { Dense(width, width), Dense(width, width), Dense(width, 1) } : Array.Empty<DenseLayer<T>>();
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
    }

    public OwlConfiguration Configuration { get; }

    public ClipVisionNetwork<T> Vision { get; }

    /// <summary>The text encoder and its projection, which the papers train at a rate of their own.</summary>
    public IReadOnlyList<LayerBase<T>> TextLayers => new LayerBase<T>[] { _text, _textProjection };

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x) => layer.Forward(x);

    /// <summary>Images in 0..1 normalized with CLIP's mean and deviation.</summary>
    public Tensor<T> Normalize(Tensor<T> images)
    {
        int channels = Configuration.Vision.Channels;
        var mean = new Tensor<T>(ConversionsHelper.FromDoubles<T>(Configuration.ImageMean), new[] { 1, channels, 1, 1 });
        var scale = new Tensor<T>(ConversionsHelper.FromDoubles<T>(Array.ConvertAll(Configuration.ImageStd, s => 1.0 / s)), new[] { 1, channels, 1, 1 });
        return _engine.TensorMultiply(_engine.TensorSubtract(images, _engine.TensorBroadcastTo(mean, images._shape)),
            _engine.TensorBroadcastTo(scale, images._shape));
    }

    /// <summary>
    /// The feature of every image token <c>[B · N, Hidden]</c>, of images in 0..1, and the box prior of each,
    /// <c>[B · N, 4]</c>. A training step drops tokens and layers.
    /// </summary>
    public (Tensor<T> Features, Tensor<T> BoxBias) EncodeImage(Tensor<T> images, bool training)
    {
        var c = Configuration;
        int b = images.Shape[0], width = c.Vision.Hidden, patches = Vision.Patches;
        var bias = BoxBias(b);
        int kept = training ? Math.Max(1, patches - (int)Math.Floor(patches * c.TokenDropRate)) : patches;
        Func<Tensor<T>, Tensor<T>>? choose = null;
        if (kept < patches)
        {
            var keptPatches = SelectStrongest("OwlTokenDrop", PatchVariance(images), b, patches, kept);
            bias = _engine.TensorEmbeddingLookupFromFloatIndices(bias, keptPatches);
            var rows = WithClassToken(keptPatches, b, patches, kept);
            choose = x => _engine.Reshape(_engine.TensorEmbeddingLookupFromFloatIndices(
                _engine.Reshape(x, new[] { b * (patches + 1), width }), rows), new[] { b, kept + 1, width });
        }
        Func<int, Tensor<T>, Tensor<T>>? drop = null;
        if (training && c.VisionLayerDrop > 0)
            drop = (i, y) => LayerDrop(y, b, kept + 1, width, Rate(i, c.Vision.Layers, c.VisionLayerDrop));
        var last = Vision.Forward(Normalize(images), choose, drop)[^1];
        var normed = _engine.Reshape(Rows(Vision.PostNorm, _engine.Reshape(last, new[] { b * (kept + 1), width })), new[] { b, kept + 1, width });
        var classToken = _engine.TensorBroadcastTo(_engine.TensorSlice(normed, new[] { 0, 0, 0 }, new[] { b, 1, width }), new[] { b, kept, width });
        var merged = _engine.TensorMultiply(_engine.TensorSlice(normed, new[] { 0, 1, 0 }, new[] { b, kept, width }), classToken);
        return (Rows(_mergedNorm, _engine.Reshape(merged, new[] { b * kept, width })), bias);
    }

    /// <summary>The embedding <c>[Q, ProjectionDim]</c> of each query's token ids <c>[Q, S]</c>: the end token's projected state.</summary>
    public Tensor<T> EncodeQueries(Tensor<T> ids, bool training)
    {
        var c = Configuration;
        int queries = ids.Shape[0], length = ids.Shape[1];
        Func<int, Tensor<T>, Tensor<T>>? drop = null;
        if (training && c.TextLayerDrop > 0)
            drop = (i, y) => LayerDrop(y, queries, length, c.TextHidden, Rate(i, c.TextLayers, c.TextLayerDrop));
        var states = _engine.Reshape(_text.Encode(ids, null, null, drop), new[] { queries * length, c.TextHidden });
        return Rows(_textProjection, _engine.TensorEmbeddingLookupFromFloatIndices(states, EndTokens(ids, queries, length)));
    }

    /// <summary>Boxes and scores of images in 0..1 <c>[B, 3, S, S]</c> for query embeddings <c>[Q, ProjectionDim]</c>.</summary>
    public OwlOutput<T> Detect(Tensor<T> images, Tensor<T> queries, bool training)
    {
        var (features, bias) = EncodeImage(images, training);
        int b = images.Shape[0], width = Configuration.Vision.Hidden, tokens = features.Shape[0] / b, count = queries.Shape[0];
        Tensor<T>? objectness = null;
        if (_objectnessHead.Length > 0)
        {
            objectness = _engine.Reshape(Head(_objectnessHead, _engine.StopGradient(features)), new[] { b, tokens });
            int top = Configuration.InstanceTopK;
            if (training && top > 0 && top < tokens)
            {
                var selected = SelectStrongest("OwlInstanceSelection", objectness, b, tokens, top);
                features = _engine.TensorEmbeddingLookupFromFloatIndices(features, selected);
                bias = _engine.TensorEmbeddingLookupFromFloatIndices(bias, selected);
                objectness = _engine.Reshape(_engine.TensorEmbeddingLookupFromFloatIndices(
                    _engine.Reshape(objectness, new[] { b * tokens, 1 }), selected), new[] { b, top });
                tokens = top;
            }
        }
        var similarity = _engine.TensorMatMul(Unit(ClassEmbeddings(features)), _engine.TensorTranspose(Unit(queries)));
        var shape = similarity._shape;
        var shift = _engine.TensorBroadcastTo(Rows(_logitShift, features), shape);
        var scale = _engine.TensorBroadcastTo(_engine.TensorAddScalar(_engine.ELU(Rows(_logitScale, features), 1.0), NumOps.One), shape);
        var logits = _engine.TensorMultiply(_engine.TensorAdd(similarity, shift), scale);
        var boxes = _engine.Sigmoid(_engine.TensorAdd(Head(_boxHead, features), bias));
        return new OwlOutput<T>(_engine.Reshape(logits, new[] { b, tokens, count }), _engine.Reshape(boxes, new[] { b, tokens, 4 }), objectness);
    }

    /// <summary>The class embedding <c>[N, ProjectionDim]</c> of token features, which also serves as an image query.</summary>
    public Tensor<T> ClassEmbeddings(Tensor<T> features) => Rows(_classDense, features);

    // The official normalization: x / (‖x‖ + 1e-6).
    private Tensor<T> Unit(Tensor<T> x)
    {
        var norm = _engine.TensorSqrt(_engine.ReduceSum(_engine.TensorMultiply(x, x), new[] { 1 }, keepDims: true));
        return _engine.TensorDivide(x, _engine.TensorBroadcastTo(_engine.TensorAddScalar(norm, NumOps.FromDouble(1e-6)), x._shape));
    }

    private Tensor<T> Head(DenseLayer<T>[] layers, Tensor<T> x)
    {
        for (int i = 0; i < layers.Length; i++)
        {
            x = Rows(layers[i], x);
            // flax's nn.gelu is the tanh approximation.
            if (i < layers.Length - 1) x = _engine.GELU(x);
        }
        return x;
    }

    /// <summary>
    /// The prior that makes each token predict a patch-sized box at its place on the grid, as the official
    /// <c>compute_box_bias</c>: logits of the lower right corner and of the patch size, <c>[B · Patches, 4]</c>.
    /// </summary>
    private Tensor<T> BoxBias(int batch)
    {
        int side = Configuration.Vision.ImageSize / Configuration.Vision.PatchSize, count = side * side;
        static double Logit(double p) => Math.Log(p + 1e-4) - Math.Log(1.0 - p + 1e-4);
        var values = new double[batch * count * 4];
        double size = Logit(1.0 / side);
        for (int i = 0; i < batch * count; i++)
        {
            int patch = i % count;
            values[i * 4] = Logit((patch % side + 1.0) / side);
            values[i * 4 + 1] = Logit((patch / side + 1.0) / side);
            values[i * 4 + 2] = size;
            values[i * 4 + 3] = size;
        }
        return new Tensor<double>(values, new[] { batch * count, 4 }).Cast<T>();
    }

    /// <summary>
    /// The mean over the channels of each patch's pixel variance, <c>[B, Patches]</c>, after adding uniform noise in
    /// 0..0.01 to the image (Minderer et al. 2023, appendix A.5).
    /// </summary>
    private Tensor<T> PatchVariance(Tensor<T> images)
    {
        int b = images.Shape[0], p = Configuration.Vision.PatchSize, channels = Configuration.Vision.Channels, patches = Vision.Patches;
        var random = _random;
        var noise = CompiledStepRandom<T>.Draw(images.Shape.ToArray(), destination =>
        {
            var values = new double[destination.Length];
            for (int i = 0; i < values.Length; i++) values[i] = 0.01 * random.NextDouble();
            new Tensor<double>(values, destination.Shape.ToArray()).Cast<T>().AsSpan().CopyTo(destination.AsWritableSpan());
        });
        var pixels = _engine.Reshape(_engine.Unfold(_engine.TensorAdd(_engine.StopGradient(images), noise), new[] { p, p }, new[] { p, p }, new[] { 0, 0 }),
            new[] { b * channels, p * p, patches });
        var mean = _engine.ReduceMean(pixels, new[] { 1 }, keepDims: true);
        var centered = _engine.TensorSubtract(pixels, _engine.TensorBroadcastTo(mean, pixels._shape));
        var variance = _engine.ReduceMean(_engine.TensorMultiply(centered, centered), new[] { 1 }, keepDims: false);
        return _engine.ReduceMean(_engine.Reshape(variance, new[] { b, channels, patches }), new[] { 1 }, keepDims: false);
    }

    private static double Rate(int layer, int layers, double rate) => rate * layer / Math.Max(layers - 1, 1);

    /// <summary>One draw per example that drops a residual branch; what is kept is not rescaled, as in the official code.</summary>
    private Tensor<T> LayerDrop(Tensor<T> branch, int examples, int length, int width, double rate)
    {
        if (rate <= 0) return branch;
        var random = _random;
        var keep = CompiledStepRandom<T>.Draw(new[] { examples, 1, 1 }, destination =>
        {
            var span = destination.AsWritableSpan();
            for (int i = 0; i < span.Length; i++) span[i] = random.NextDouble() < rate ? NumOps.Zero : NumOps.One;
        });
        var mask = _engine.TensorBroadcastTo(keep, new[] { examples, length, width });
        return _engine.TensorMultiply(branch, _engine.Reshape(mask, branch._shape));
    }

    // The nodes below recompute on every replay of a compiled step. Each has a static method of its own, so that the plan
    // holds only sizes, not the network.

    /// <summary>The rows (image · count + token) of each image's <paramref name="kept"/> highest scores, highest first.</summary>
    private static Tensor<T> SelectStrongest(string name, Tensor<T> scores, int batch, int count, int kept)
        => CompiledStepHostValue<T>.Compute(name, new[] { scores }, new[] { batch * kept }, (inputs, destination) =>
        {
            var values = inputs[0].Contiguous().Cast<double>().ToArray();
            var rows = new double[batch * kept];
            for (int i = 0; i < batch; i++)
            {
                int start = i * count;
                var best = Enumerable.Range(start, count).OrderByDescending(t => values[t]).ThenBy(t => t).Take(kept).ToArray();
                for (int k = 0; k < kept; k++) rows[i * kept + k] = best[k];
            }
            Write(rows, destination);
        });

    /// <summary>The token rows of the kept patches with each image's class token before them.</summary>
    private static Tensor<T> WithClassToken(Tensor<T> keptPatches, int batch, int patches, int kept)
        => CompiledStepHostValue<T>.Compute("OwlKeptTokens", new[] { keptPatches }, new[] { batch * (kept + 1) }, (inputs, destination) =>
        {
            var chosen = inputs[0].Contiguous().Cast<double>().ToArray();
            var rows = new double[batch * (kept + 1)];
            for (int i = 0; i < batch; i++)
            {
                int first = i * (patches + 1);
                rows[i * (kept + 1)] = first;
                for (int k = 0; k < kept; k++) rows[i * (kept + 1) + 1 + k] = first + 1 + chosen[i * kept + k] - i * patches;
            }
            Write(rows, destination);
        });

    /// <summary>The row of each query's end token, CLIP's highest id.</summary>
    private static Tensor<T> EndTokens(Tensor<T> ids, int queries, int length)
        => CompiledStepHostValue<T>.Compute("OwlEndToken", new[] { ids }, new[] { queries }, (inputs, destination) =>
        {
            var values = inputs[0].Contiguous().Cast<double>().ToArray();
            var rows = new double[queries];
            for (int q = 0; q < queries; q++)
            {
                int best = q * length;
                for (int j = best + 1; j < (q + 1) * length; j++)
                    if (values[j] > values[best]) best = j;
                rows[q] = best;
            }
            Write(rows, destination);
        });

    private static void Write(double[] values, Tensor<T> destination)
        => new Tensor<double>(values, destination.Shape.ToArray()).Cast<T>().AsSpan().CopyTo(destination.AsWritableSpan());

    /// <summary>Loads a Hugging Face <c>OwlViTForObjectDetection</c> or <c>Owlv2ForObjectDetection</c> state dict.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        var c = Configuration;
        int width = c.Vision.Hidden;
        string backbone = c.Objectness ? "owlv2." : "owlvit.";
        Vision.LoadTorchWeights(source, backbone + "vision_model.");
        _text.LoadTorchWeights(source.WithPrefix(backbone + "text_model."));
        TextEncoderMath<T>.LoadLinear(_engine, _textProjection, c.TextHidden, c.ProjectionDim, source, backbone + "text_projection");
        LoadHeads(source);
    }

    private void LoadHeads(TorchTensorSource source)
    {
        int width = Configuration.Vision.Hidden;
        void Linear(DenseLayer<T> layer, string name, int outputs) => TextEncoderMath<T>.LoadLinear(_engine, layer, width, outputs, source, name);
        TorchParameters.LayerNorm(_engine, _mergedNorm, source, "layer_norm.weight", "layer_norm.bias");
        Linear(_classDense, "class_head.dense0", Configuration.ProjectionDim);
        Linear(_logitShift, "class_head.logit_shift", 1);
        Linear(_logitScale, "class_head.logit_scale", 1);
        for (int i = 0; i < _boxHead.Length; i++) Linear(_boxHead[i], $"box_head.dense{i}", i < 2 ? width : 4);
        for (int i = 0; i < _objectnessHead.Length; i++) Linear(_objectnessHead[i], $"objectness_head.dense{i}", i < 2 ? width : 1);
    }

    /// <summary>
    /// CLIP's initialization for the encoders, which the papers start from pretrained weights, and the official heads':
    /// zero biases, unit LayerNorm, a class projection N(0, 1e-6²), a zero last layer in the box and objectness heads,
    /// and flax's LeCun normal (truncated at two deviations) elsewhere.
    /// </summary>
    private void InitializeLikeReference(Random random)
    {
        Vision.InitializeLikeReference(random);
        var c = Configuration;
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double Truncated()
        {
            double z;
            do z = Normal(); while (Math.Abs(z) > 2.0);
            return z;
        }
        double[] Draw(int count, Func<double> next)
        {
            var values = new double[count];
            for (int i = 0; i < count; i++) values[i] = next();
            return values;
        }
        // The deviation of a unit normal truncated at two deviations.
        double lecun = Math.Pow(c.Vision.Hidden, -0.5) / 0.87962566103423978;
        double projection = Math.Pow(c.TextHidden, -0.5);
        var source = TorchTensorSource.From((name, shape) =>
        {
            int count = shape.Aggregate(1, (a, s) => a * s);
            if (name.EndsWith(".bias", StringComparison.Ordinal)) return new double[count];
            if (name == "layer_norm.weight") return Draw(count, () => 1.0);
            if (name == "text_projection.weight") return Draw(count, () => projection * Normal());
            if (name == "class_head.dense0.weight") return Draw(count, () => 1e-6 * Normal());
            if (name.EndsWith("_head.dense2.weight", StringComparison.Ordinal)) return new double[count];
            return Draw(count, () => lecun * Truncated());
        });
        TextEncoderMath<T>.LoadLinear(_engine, _textProjection, c.TextHidden, c.ProjectionDim, source, "text_projection");
        LoadHeads(source);
    }
}
