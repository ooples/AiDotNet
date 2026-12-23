using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>
/// 3DGraphLLM's trained parts (Zemskova and Yudin 2024, section 3): three projections that turn the objects' point-cloud
/// features, image features and relation features into tokens of a Llama decoder.
/// </summary>
internal sealed class ThreeDGraphLlmNetwork<T>
{
    private readonly IEngine _engine;
    private readonly ThreeDGraphLLMOptions _options;
    private readonly DenseLayer<T>[] _points, _images, _relations;
    private readonly DropoutLayer<T>? _dropout;
    private readonly LayerNormalizationLayer<T> _norm;

    public ThreeDGraphLlmNetwork(IEngine engine, List<LayerBase<T>> layers, ThreeDGraphLLMOptions options)
    {
        _engine = engine;
        _options = options;
        DenseLayer<T>[] Pair()
        {
            var pair = Enumerable.Range(0, 2).Select(_ => new DenseLayer<T>(options.DecoderDim, (IActivationFunction<T>)new IdentityActivation<T>())).ToArray();
            Projections.AddRange(pair);
            return pair;
        }
        _points = Pair();
        _images = Pair();
        _relations = Pair();
        _norm = new LayerNormalizationLayer<T>(1e-5);
        Projections.Add(_norm);
        layers.AddRange(Projections);
        if (options.RelationDropoutRate > 0) layers.Add(_dropout = new DropoutLayer<T>(options.RelationDropoutRate));
        var language = new List<LayerBase<T>>();
        Llm = new LlamaNetwork<T>(engine, language, new LlamaConfiguration
        {
            VocabSize = options.VocabSize + options.MaxObjects, Hidden = options.DecoderDim, Layers = options.NumDecoderLayers,
            Heads = options.NumHeads, KeyValueHeads = options.NumKeyValueHeads, Intermediate = options.FeedForwardDim,
            RopeTheta = options.RoPETheta, LoraRank = options.LoraRank, LoraAlpha = options.LoraAlpha, LoraDropout = options.LoraDropoutRate,
            LoraTargets = LlamaLoraTargets.Query | LlamaLoraTargets.Key | LlamaLoraTargets.Value | LlamaLoraTargets.Output
                | LlamaLoraTargets.Gate | LlamaLoraTargets.Up | LlamaLoraTargets.Down,
            FrozenEmbeddings = options.VocabSize,
        });
        layers.AddRange(language);
        Trained = Projections.Concat(Llm.LoraLayers)
            .Append(Llm.Embeddings ?? throw new InvalidOperationException("The decoder has no token table."))
            .Append(Llm.LmHead ?? throw new InvalidOperationException("The decoder has no head.")).ToList();
    }

    public LlamaNetwork<T> Llm { get; }

    /// <summary>Whether dropout is active.</summary>
    public bool Training
    {
        set
        {
            Llm.Training = value;
            _dropout?.SetTrainingMode(value);
        }
    }

    public List<LayerBase<T>> Projections { get; } = new();

    /// <summary>What training changes: the projections, the LoRA branches, the output head and the objects' tokens.</summary>
    public IReadOnlyList<LayerBase<T>> Trained { get; }

    /// <summary>
    /// The tokens of a scene, object by object: its identifier, its image feature, and for each neighbor the triplet of the
    /// object's point feature, the relation's feature and the neighbor's point feature.
    /// </summary>
    /// <param name="points">Point-cloud features <c>[objects, PointFeatureDim]</c>.</param>
    /// <param name="images">Image features <c>[objects, ImageFeatureDim]</c>.</param>
    /// <param name="relations">Relation features <c>[objects, NumNeighbors, RelationFeatureDim]</c>; null without neighbors.</param>
    /// <param name="neighbors">Each object's neighbors, equally many for all.</param>
    public Tensor<T> Tokens(Tensor<T> points, Tensor<T> images, Tensor<T>? relations, int[][] neighbors)
    {
        int n = points.Shape[0], width = _options.DecoderDim, count = neighbors.Length == 0 ? 0 : neighbors[0].Length;
        Tensor<T> Column(Tensor<T> rows) => _engine.Reshape(rows, new[] { n, 1, width });
        var ids = new int[1, n];
        for (int i = 0; i < n; i++) ids[0, i] = _options.VocabSize + i;
        var parts = new List<Tensor<T>> { Column(Llm.Embed(ids)), Column(Project(_images, images)) };
        if (count == 0 || relations is null) return Interleaved(parts, n, width);   // one object alone has no relations

        var self = Project(_points, points);
        for (int k = 0; k < count; k++)
        {
            var relation = _engine.Reshape(_engine.TensorNarrow(relations, 1, k, 1), new[] { n, _options.RelationFeatureDim });
            var other = new Tensor<int>(neighbors.Select(row => row[k]).ToArray(), new[] { n });
            parts.Add(Column(self));
            parts.Add(Column(Project(_relations, relation, _dropout, _norm)));
            parts.Add(Column(_engine.TensorIndexSelect(self, other, 0)));
        }
        return Interleaved(parts, n, width);
    }

    private Tensor<T> Interleaved(List<Tensor<T>> parts, int objects, int width)
        => _engine.Reshape(_engine.TensorConcatenate(parts.ToArray(), 1), new[] { objects * parts.Count, width });

    // Rows of unit length (zero rows stay zero) through two linear layers with GELU between them.
    private Tensor<T> Project(DenseLayer<T>[] layers, Tensor<T> rows, DropoutLayer<T>? dropout = null, LayerNormalizationLayer<T>? norm = null)
    {
        var x = ActivationHelper.ExactGelu(layers[0].Forward(Unit(rows)), _engine);
        if (dropout is not null) x = dropout.Forward(x);
        if (norm is not null) x = norm.Forward(x);
        return layers[1].Forward(x);
    }

    // torch.nn.functional.normalize: x / max(|x|, 1e-12).
    private Tensor<T> Unit(Tensor<T> rows)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();   // published features, not trained
        var length = _engine.TensorSqrt(_engine.ReduceSum(_engine.TensorMultiply(rows, rows), new[] { 1 }, keepDims: true));
        return _engine.TensorDivide(rows, _engine.TensorBroadcastTo(_engine.TensorClamp(length, ops.FromDouble(1e-12), ops.MaxValue), rows.Shape.ToArray()));
    }

    /// <summary>Loads the projections by the release's names (<c>object_proj</c>, <c>object_img_proj</c>, <c>edge_proj</c>).</summary>
    public void LoadProjections(TorchTensorSource source)
    {
        void Pair(DenseLayer<T>[] layers, string name, int inputs, int last)
        {
            TorchParameters.Linear(_engine, layers[0], inputs, _options.DecoderDim, source, $"{name}.0.weight", $"{name}.0.bias");
            TorchParameters.Linear(_engine, layers[1], _options.DecoderDim, _options.DecoderDim, source, $"{name}.{last}.weight", $"{name}.{last}.bias");
        }
        Pair(_points, "object_proj", _options.PointFeatureDim, 2);
        Pair(_images, "object_img_proj", _options.ImageFeatureDim, 2);
        Pair(_relations, "edge_proj", _options.RelationFeatureDim, 4);
        _norm.Forward(new Tensor<T>(new[] { 1, _options.DecoderDim }));   // gives the layer its width
        TorchParameters.LayerNorm(_engine, _norm, source, "edge_proj.3.weight", "edge_proj.3.bias");
    }

    /// <summary>PyTorch's defaults for the projections (uniform in ±1/√inputs, a unit LayerNorm) and Hugging Face's for the
    /// decoder, whose LoRA branches start without effect.</summary>
    private static TorchTensorSource InitialProjections(Random random)
    {
        double bound = 0;
        return TorchTensorSource.From((name, shape) =>
        {
            var values = new double[shape.Aggregate(1, (a, s) => a * s)];
            bool bias = name.EndsWith(".bias", StringComparison.Ordinal);
            if (name.StartsWith("edge_proj.3", StringComparison.Ordinal)) return bias ? values : Enumerable.Repeat(1.0, values.Length).ToArray();
            if (!bias) bound = 1.0 / Math.Sqrt(shape[1]);   // a bias follows its weight and shares its inputs
            for (int i = 0; i < values.Length; i++) values[i] = (2 * random.NextDouble() - 1) * bound;
            return values;
        });
    }

    /// <summary>
    /// Fills the network: the published language model where one is given, whose table and head get new rows for the objects'
    /// tokens; over it a published 3DGraphLLM checkpoint; and the reference initialization for what neither holds.
    /// </summary>
    public void Load(TorchTensorSource? language, TorchTensorSource? checkpoint, Random random)
    {
        var initial = LlamaNetwork<T>.InitialWeights(random);
        TorchTensorSource decoder = language is null ? initial
            : new ResizedTokenSource(language, initial, _options.VocabSize, "model.embed_tokens.weight", "lm_head.weight");
        if (checkpoint is null)
        {
            LoadProjections(InitialProjections(random));
            Llm.LoadTorchWeights(decoder);
            return;
        }
        // peft's names under the checkpoint's "model" entry.
        var trained = checkpoint.WithNames(name => "model.llama_model.base_model.model."
            + name.Replace(".lora_A.weight", ".lora_A.default.weight").Replace(".lora_B.weight", ".lora_B.default.weight"));
        Llm.LoadTorchWeights(trained.Or(decoder));
        LoadProjections(checkpoint.WithPrefix("model."));
    }

    /// <summary>
    /// The neighbors of each object: the <paramref name="count"/> nearest by the distance of the box centers, among the objects
    /// that are not duplicates of a later one (overlap above <paramref name="duplicateIoU"/>). An object closer than
    /// <paramref name="minDistance"/>, itself included, counts as 100 away, so it is taken only when no others are left.
    /// </summary>
    /// <param name="boxes">Rows of center x, y, z and size x, y, z.</param>
    public static int[][] Neighbors(double[] boxes, int count, double duplicateIoU, double minDistance)
    {
        int n = boxes.Length / 6;
        double At(int i, int d) => boxes[6 * i + d];
        double Overlap(int i, int j)
        {
            double shared = 1, first = 1, second = 1;
            for (int d = 0; d < 3; d++)
            {
                double a = At(i, d + 3), b = At(j, d + 3);
                shared *= Math.Max(0, Math.Min(At(i, d) + a / 2, At(j, d) + b / 2) - Math.Max(At(i, d) - a / 2, At(j, d) - b / 2));
                first *= a;
                second *= b;
            }
            return shared / (first + second - shared + 1e-8);
        }
        var kept = Enumerable.Range(0, n).Where(i => !Enumerable.Range(i + 1, n - i - 1).Any(j => Overlap(i, j) > duplicateIoU)).ToArray();
        return Enumerable.Range(0, n).Select(i =>
        {
            double Distance(int j)
            {
                double x = At(i, 0) - At(j, 0), y = At(i, 1) - At(j, 1), z = At(i, 2) - At(j, 2);
                double distance = Math.Sqrt(x * x + y * y + z * z + 1e-10);
                return distance < minDistance ? 100 : distance;
            }
            return kept.OrderBy(Distance).Take(Math.Min(count, Math.Min(n - 1, kept.Length))).ToArray();
        }).ToArray();
    }
}
