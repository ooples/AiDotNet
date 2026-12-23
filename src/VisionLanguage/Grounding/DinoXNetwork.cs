using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>The shape of DINO-X.</summary>
internal sealed record DinoXConfiguration
{
    /// <summary>The detector behind the prompts; it has no text encoder of its own and returns the stride-4 map.</summary>
    public GroundingDinoConfiguration Detector { get; init; } = new();

    public int VocabSize { get; init; } = 49408;

    public int TextLength { get; init; } = 77;

    public int TextHidden { get; init; } = 512;

    public int TextIntermediate { get; init; } = 2048;

    public int TextLayers { get; init; } = 12;

    public int TextHeads { get; init; } = 8;

    /// <summary>The width of CLIP's text embedding.</summary>
    public int ProjectionDim { get; init; } = 512;

    public int PromptLayers { get; init; } = 3;

    public int PromptFfn { get; init; } = 1024;

    public int KeypointLayers { get; init; } = 4;

    /// <summary>Keypoints of each head: a person's and a hand's.</summary>
    public int[] Keypoints { get; init; } = { 17, 21 };

    /// <summary>The number of learned prompt embeddings.</summary>
    public int CustomPrompts { get; init; }
}

/// <summary>A visual prompt: a box (cx, cy, w, h) or a point (x, y), as fractions of its image.</summary>
internal readonly record struct DinoXVisualPrompt(double[] Coordinates)
{
    public bool IsBox => Coordinates.Length == 4;
}

/// <summary>
/// DINO-X (Ren et al. 2024) around Grounding DINO 1.5's detector. Every prompt is one token: a phrase's CLIP embedding, an
/// embedding gathered from example boxes or points (T-Rex2's visual prompt encoder, Jiang et al. 2024, section 3.1), or a
/// learned one. The detector fuses the tokens with the image; heads then read masks and keypoints off its queries.
/// </summary>
internal sealed partial class DinoXNetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;

    private sealed record PromptLayer(GroundingDinoNetwork<T>.Deformable Attention, LayerNormalizationLayer<T> Norm);

    private sealed record KeypointLayer(GroundingDinoNetwork<T>.Attention SelfAttention, LayerNormalizationLayer<T> SelfNorm,
        GroundingDinoNetwork<T>.Deformable ImageAttention, LayerNormalizationLayer<T> ImageNorm, DenseLayer<T> Fc1, DenseLayer<T> Fc2,
        LayerNormalizationLayer<T> FinalNorm);

    private sealed record KeypointHead(int Count, BiasFreeLinearLayer<T> Embeddings, BiasFreeLinearLayer<T> Sizes, DenseLayer<T>[] Centers,
        KeypointLayer[] Layers, DenseLayer<T>[] Position, DenseLayer<T>[] Refinement, DenseLayer<T> Visibility);

    private readonly ClipTextEncoderLayer<T> _text;
    private readonly DenseLayer<T> _clipProjection, _textProjection;
    private readonly DenseLayer<T> _boxProjection, _pointProjection, _boxQuery, _pointQuery;
    private readonly BiasFreeLinearLayer<T> _promptContent;
    private readonly PromptLayer[] _promptLayers;
    private readonly GroundingDinoNetwork<T>.Attention _promptAttention;
    private readonly LayerNormalizationLayer<T> _promptAttentionNorm, _promptFinalNorm;
    private readonly DenseLayer<T> _promptFc1, _promptFc2;
    private readonly BiasFreeLinearLayer<T>? _custom;
    private readonly ConvolutionalLayer<T> _maskLateral, _maskOutput, _maskFeatures;
    private readonly GroupNormalizationLayer<T> _maskLateralNorm, _maskOutputNorm;
    private readonly DenseLayer<T>[] _maskEmbedding;
    private readonly KeypointHead[] _keypointHeads;
    private readonly List<LayerBase<T>>[] _keypointLayers;
    private readonly List<LayerBase<T>> _grounding = new();

    public DinoXNetwork(IEngine engine, List<LayerBase<T>> layers, DinoXConfiguration configuration, int seed)
    {
        _engine = engine;
        Configuration = configuration;
        var c = configuration;
        int d = c.Detector.Dim, heads = c.Detector.DecoderHeads, levels = c.Detector.Levels, points = c.Detector.DecoderPoints;
        if (c.Detector.Text is not null || !c.Detector.StrideFour)
            throw new ArgumentException("DINO-X's detector reads prompt tokens and returns the stride-4 map.", nameof(configuration));
        Detector = new GroundingDinoNetwork<T>(engine, _grounding, c.Detector);

        var into = _grounding;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            into.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(d, c.Detector.LayerNormEpsilon));
        GroundingDinoNetwork<T>.Attention Attend() => new(Linear(d), Linear(d), Linear(d), Linear(d), heads);
        GroundingDinoNetwork<T>.Deformable Sample() => new(Linear(heads * levels * points * 2), Linear(heads * levels * points), Linear(d), Linear(d), heads, points);
        ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, bool bias) => Add(ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, 1,
            padding: kernel / 2, biasMode: bias ? BiasMode.Always : BiasMode.Never));
        GroupNormalizationLayer<T> Group() => Add(new GroupNormalizationLayer<T>(c.Detector.GroupNormGroups, d, 1e-5));

        _text = Add(new ClipTextEncoderLayer<T>(c.VocabSize, c.TextLength, c.TextHidden, c.TextIntermediate, c.TextLayers, c.TextHeads,
            quickGelu: true, siglip: false, epsilon: 1e-5, attentionDropout: 0.0));
        _clipProjection = Add(TextEncoderMath<T>.Dense(c.TextHidden, c.ProjectionDim, 0.02, false));
        _textProjection = Linear(d);
        _boxProjection = Linear(d);
        _pointProjection = Linear(d);
        _boxQuery = Linear(d);
        _pointQuery = Linear(d);
        _promptContent = Add(new BiasFreeLinearLayer<T>(1, 2 * d));
        _promptLayers = Enumerable.Range(0, c.PromptLayers).Select(_ => new PromptLayer(Sample(), Norm())).ToArray();
        _promptAttention = Attend();
        _promptAttentionNorm = Norm();
        _promptFc1 = Linear(c.PromptFfn);
        _promptFc2 = Linear(d);
        _promptFinalNorm = Norm();
        _maskLateral = Conv(Detector.Backbone.OutChannels[0], d, 1, false);
        _maskLateralNorm = Group();
        _maskOutput = Conv(d, d, 3, false);
        _maskOutputNorm = Group();
        _maskFeatures = Conv(d, d, 1, true);
        _maskEmbedding = new[] { Linear(d), Linear(d), Linear(d) };

        // The second stage's parts: each keypoint head, and the learned prompts.
        _keypointLayers = c.Keypoints.Select(_ => new List<LayerBase<T>>()).ToArray();
        _keypointHeads = new KeypointHead[c.Keypoints.Length];
        for (int h = 0; h < _keypointHeads.Length; h++)
        {
            into = _keypointLayers[h];
            int count = c.Keypoints[h];
            _keypointHeads[h] = new KeypointHead(count, Add(new BiasFreeLinearLayer<T>(1, count * d)), Add(new BiasFreeLinearLayer<T>(1, count * 2)),
                new[] { Linear(d), Linear(d), Linear(count * 2) },
                Enumerable.Range(0, c.KeypointLayers).Select(_ => new KeypointLayer(Attend(), Norm(), Sample(), Norm(), Linear(c.Detector.DecoderFfn), Linear(d), Norm())).ToArray(),
                new[] { Linear(d), Linear(d) }, new[] { Linear(d), Linear(d), Linear(2) }, Linear(1));
        }
        layers.AddRange(_grounding);
        foreach (var head in _keypointLayers) layers.AddRange(head);
        if (c.CustomPrompts > 0)
        {
            _custom = new BiasFreeLinearLayer<T>(1, c.CustomPrompts * d);
            layers.Add(_custom);
        }

        Detector.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        InitializeOwnParts(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 2));
        Detector.SeedRandom(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1));
        Detector.Training = false;
    }

    public DinoXConfiguration Configuration { get; }

    public GroundingDinoNetwork<T> Detector { get; }

    /// <summary>What the first stage trains: everything but the keypoint heads and the learned prompts.</summary>
    public IReadOnlyList<LayerBase<T>> GroundingLayers => _grounding;

    public IReadOnlyList<LayerBase<T>> KeypointLayers(int head) => _keypointLayers[head];

    public IReadOnlyList<LayerBase<T>> CustomPromptLayers => _custom is null
        ? throw new InvalidOperationException("The options name no custom prompts.")
        : new LayerBase<T>[] { _custom };

    /// <summary>The layers that start pre-trained and learn at a tenth of the rate: the image backbone and CLIP.</summary>
    public IEnumerable<LayerBase<T>> PretrainedLayers => Detector.BackboneLayers.Append(_text).Append(_clipProjection);

    private int Dim => Configuration.Detector.Dim;

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x) => Detector.Rows(layer, x);

    private Tensor<T> Constant(double[] values, params int[] shape) => new(ConversionsHelper.FromDoubles<T>(values), shape);

    /// <summary>The prompt tokens <c>[P, Dim]</c> of phrases, from their token ids <c>[P, S]</c> and the row of each end token.</summary>
    public Tensor<T> TextPrompts(Tensor<T> ids, Tensor<T> ends)
    {
        int width = Configuration.TextHidden;
        var states = _engine.Reshape(_text.Encode(ids, null, null, null), new[] { ids.Length, width });
        return Rows(_textProjection, _clipProjection.Forward(_engine.TensorEmbeddingLookupFromFloatIndices(states, ends)));
    }

    /// <summary>The learned prompt tokens <c>[CustomPrompts, Dim]</c>.</summary>
    public Tensor<T> CustomPrompts()
        => _engine.Reshape(Detector.Value(_custom ?? throw new InvalidOperationException("The options name no custom prompts.")),
            new[] { Configuration.CustomPrompts, Dim });

    /// <summary>
    /// T-Rex2's visual prompt encoder (equations 1 to 5): one token per category <c>[N, Dim]</c>, from the image levels its
    /// boxes or points lie on. Each prompt's query, and one global query per category, gathers the image around it by deformable
    /// attention; the category's queries then attend to each other, and the global one is the prompt.
    /// </summary>
    public Tensor<T> VisualPrompts(IReadOnlyList<Tensor<T>> maps, IReadOnlyList<IReadOnlyList<DinoXVisualPrompt>> categories)
    {
        int d = Dim, levels = maps.Count;
        // Box queries first, then point queries: the two kinds have projections and sampling windows of their own.
        var rows = new List<(int Category, double[] At, bool Global)>();
        for (int c = 0; c < categories.Count; c++)
        {
            if (categories[c].Count == 0) throw new ArgumentException("A visual prompt needs at least one box or point.", nameof(categories));
            foreach (var prompt in categories[c]) rows.Add((c, prompt.Coordinates, false));
            rows.Add((c, categories[c][0].IsBox ? new[] { 0.5, 0.5, 1.0, 1.0 } : new[] { 0.5, 0.5 }, true));
        }
        rows = rows.Where(r => r.At.Length == 4).Concat(rows.Where(r => r.At.Length == 2)).ToList();
        int boxes = rows.Count(r => r.At.Length == 4), total = rows.Count;

        var shapes = maps.Select(m => (H: m.Shape[2], W: m.Shape[3])).ToArray();
        var starts = new int[levels];
        for (int l = 1; l < levels; l++) starts[l] = starts[l - 1] + shapes[l - 1].H * shapes[l - 1].W;
        var memory = _engine.TensorConcatenate(maps.Select(m => _engine.TensorPermute(
            _engine.Reshape(m, new[] { 1, d, m.Shape[2] * m.Shape[3] }), new[] { 0, 2, 1 })).ToArray(), 1);

        var content = _engine.Reshape(Detector.Value(_promptContent), new[] { 2, d });
        var parts = new List<(int First, int Count, int Width)>();
        if (boxes > 0) parts.Add((0, boxes, 4));
        if (boxes < total) parts.Add((boxes, total - boxes, 2));
        var queries = new Tensor<T>[parts.Count];
        var references = new Tensor<T>[parts.Count];
        for (int p = 0; p < parts.Count; p++)
        {
            var (first, count, width) = parts[p];
            var chosen = rows.GetRange(first, count);
            var positions = Constant(chosen.SelectMany(r => GroundingDinoNetwork<T>.SineFeatures(r.At, d)).ToArray(), count, width * d);
            var own = _engine.TensorEmbeddingLookupFromFloatIndices(content, Constant(chosen.Select(r => r.Global ? 1.0 : 0.0).ToArray(), count));
            queries[p] = _engine.Reshape(Rows(width == 4 ? _boxQuery : _pointQuery,
                _engine.TensorConcatenate(new[] { own, Rows(width == 4 ? _boxProjection : _pointProjection, positions) }, 1)), new[] { 1, count, d });
            references[p] = Constant(chosen.SelectMany(r => Enumerable.Repeat(r.At, levels).SelectMany(v => v)).ToArray(), 1, count, levels, width);
        }
        foreach (var layer in _promptLayers)
            for (int p = 0; p < parts.Count; p++)
                queries[p] = Rows(layer.Norm, _engine.TensorAdd(queries[p], Detector.Sample(layer.Attention, queries[p], memory, references[p], shapes, starts)));

        var all = queries.Length == 1 ? queries[0] : _engine.TensorConcatenate(queries, 1);
        int heads = Configuration.Detector.DecoderHeads;
        var apart = new double[heads * total * total];
        for (int h = 0; h < heads; h++)
            for (int q = 0; q < total; q++)
                for (int k = 0; k < total; k++)
                    if (rows[q].Category != rows[k].Category) apart[(h * total + q) * total + k] = -1e9;
        all = Rows(_promptAttentionNorm, _engine.TensorAdd(all, Detector.Attend(_promptAttention, all, all, all, Constant(apart, heads, total, total))));
        all = Rows(_promptFinalNorm, _engine.TensorAdd(all, Rows(_promptFc2, _engine.ReLU(Rows(_promptFc1, all)))));
        var globals = Enumerable.Range(0, categories.Count).Select(c => (double)rows.FindIndex(r => r.Global && r.Category == c)).ToArray();
        return _engine.TensorEmbeddingLookupFromFloatIndices(_engine.Reshape(all, new[] { total, d }), Constant(globals, globals.Length));
    }

    /// <summary>The detector on one image's levels and its prompt tokens <c>[P, Dim]</c>. Prompts do not see each other in the
    /// enhancer, as Grounding DINO's phrases do not.</summary>
    public GroundingDinoOutput<T> Detect(List<Tensor<T>> maps, Tensor<T> prompts)
    {
        int count = prompts.Shape[0], most = Configuration.Detector.MaxTextLength;
        if (count > most) throw new ArgumentException($"{count} prompts are more than the {most} the detector scores at once.", nameof(prompts));
        var mask = new bool[1, count];
        var self = new bool[1, count, count];
        for (int i = 0; i < count; i++) mask[0, i] = self[0, i, i] = true;
        return Detector.Detect(maps, _engine.Reshape(prompts, new[] { 1, count, Dim }), mask, self, new int[1, count]);
    }

    /// <summary>
    /// Mask logits <c>[M, h, w]</c> at a quarter of the image size, of the queries <c>[M, Dim]</c>: their embeddings against
    /// a map that adds the enhancer's stride-8 level, enlarged, to the backbone's stride-4 one (Mask2Former's and Mask DINO's
    /// pixel embedding).
    /// </summary>
    public Tensor<T> Masks(GroundingDinoOutput<T> output, Tensor<T> strideFour, Tensor<T> queries)
    {
        int d = Dim, h = strideFour.Shape[2], w = strideFour.Shape[3];
        var memory = output.Memory ?? throw new ArgumentException("The output has no image tokens.", nameof(output));
        var (fineH, fineW) = output.LevelShapes[0];
        var fine = _engine.Reshape(_engine.TensorPermute(_engine.TensorSlice(memory, new[] { 0, output.LevelStarts[0], 0 },
            new[] { 1, fineH * fineW, d }), new[] { 0, 2, 1 }), new[] { 1, d, fineH, fineW });
        var map = _engine.TensorAdd(_maskLateralNorm.Forward(_maskLateral.Forward(strideFour)),
            ComputerVision.Segmentation.OpenVocabulary.OpenVocabOps.Resize(fine, h, w));
        map = _maskFeatures.Forward(_engine.ReLU(_maskOutputNorm.Forward(_maskOutput.Forward(map))));
        var logits = _engine.TensorMatMul(Detector.Mlp(_maskEmbedding, queries), _engine.Reshape(map, new[] { d, h * w }));
        return _engine.Reshape(logits, new[] { queries.Shape[0], h, w });
    }

    /// <summary>
    /// A keypoint head (ED-Pose's keypoint decoder, Yang et al. 2023, section 3.3, without its human queries) on detections'
    /// queries <c>[M, Dim]</c> and boxes <c>[M, 4]</c>: per layer the keypoints <c>[M, K, 2]</c>, and visibility logits <c>[M, K]</c>.
    /// </summary>
    public (Tensor<T>[] Points, Tensor<T>[] Visibility) Keypoints(int head, GroundingDinoOutput<T> output, Tensor<T> queries, Tensor<T> boxes)
    {
        var k = _keypointHeads[head];
        int d = Dim, m = queries.Shape[0], n = k.Count, total = m * n, levels = output.LevelShapes.Length;
        // The detector stays as the first stage left it.
        queries = _engine.StopGradient(queries);
        boxes = _engine.StopGradient(boxes);
        var memory = _engine.StopGradient(output.Memory ?? throw new ArgumentException("The output has no image tokens.", nameof(output)));

        var hidden = _engine.TensorAdd(_engine.TensorBroadcastTo(_engine.Reshape(queries, new[] { m, 1, d }), new[] { m, n, d }),
            _engine.TensorBroadcastTo(_engine.Reshape(Detector.Value(k.Embeddings), new[] { 1, n, d }), new[] { m, n, d }));
        Tensor<T> PerKeypoint(int first) => _engine.TensorBroadcastTo(_engine.Reshape(
            _engine.TensorSlice(boxes, new[] { 0, first }, new[] { m, 2 }), new[] { m, 1, 2 }), new[] { m, n, 2 });
        var centers = _engine.Sigmoid(_engine.TensorAdd(GroundingDinoNetwork<T>.Logit(_engine, PerKeypoint(0)),
            _engine.Reshape(Detector.Mlp(k.Centers, queries), new[] { m, n, 2 })));
        var sizes = _engine.TensorMultiply(PerKeypoint(2),
            _engine.TensorBroadcastTo(_engine.Reshape(Detector.Value(k.Sizes), new[] { 1, n, 2 }), new[] { m, n, 2 }));

        var points = new Tensor<T>[k.Layers.Length + 1];
        var visibility = new Tensor<T>[k.Layers.Length];
        points[0] = centers;
        for (int i = 0; i < k.Layers.Length; i++)
        {
            var layer = k.Layers[i];
            var reference = _engine.TensorConcatenate(new[] { i == 0 ? centers : _engine.StopGradient(centers), sizes }, 2);        // [M, K, 4]
            var position = Detector.Mlp(k.Position, Detector.SineFeatures(reference, d / 2));
            var asked = _engine.TensorAdd(hidden, position);
            hidden = Rows(layer.SelfNorm, _engine.TensorAdd(hidden, Detector.Attend(layer.SelfAttention, asked, asked, hidden, null)));
            var windows = _engine.TensorBroadcastTo(_engine.Reshape(reference, new[] { 1, total, 1, 4 }), new[] { 1, total, levels, 4 });
            var seen = Detector.Sample(layer.ImageAttention, _engine.Reshape(_engine.TensorAdd(hidden, position), new[] { 1, total, d }), memory, windows,
                output.LevelShapes, output.LevelStarts);
            hidden = Rows(layer.ImageNorm, _engine.TensorAdd(hidden, _engine.Reshape(seen, new[] { m, n, d })));
            hidden = Rows(layer.FinalNorm, _engine.TensorAdd(hidden, Rows(layer.Fc2, _engine.ReLU(Rows(layer.Fc1, hidden)))));
            var from = GroundingDinoNetwork<T>.Logit(_engine, i == 0 ? centers : _engine.StopGradient(centers));
            centers = _engine.Sigmoid(_engine.TensorAdd(from, Detector.Mlp(k.Refinement, hidden)));
            points[i + 1] = centers;
            visibility[i] = _engine.Reshape(Rows(k.Visibility, hidden), new[] { m, n });
        }
        return (points, visibility);
    }
}
