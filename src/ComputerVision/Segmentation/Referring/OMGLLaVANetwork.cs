using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// The shape of OMG-LLaVA (Zhang et al., NeurIPS 2024; lxtGH/OMG-Seg <c>omg_llava_7b_finetune_8gpus.py</c>). The
/// defaults are the paper's: OMG-Seg on the CLIP ConvNeXt-L at 1024x1024 (300 queries, COCO-panoptic's 133 classes in
/// CLIP-L's 768-wide text space), the last ConvNeXt stage pixel-shuffled by 2, InternLM2-chat-7B (with the four added
/// special tokens) under LoRA r 512, alpha 256 on every linear projection, and the 2-layer projectors.
/// </summary>
internal sealed record OMGLLaVAConfiguration
{
    public int ImageSize { get; init; } = 1024;

    /// <summary>OMG-Seg's network (frozen in the fine-tuning stage).</summary>
    public Mask2FormerNetworkConfiguration Seg { get; init; } = OMGSeg<double>.PaperConfiguration(OMGSegModelSize.Large, 133, 300);

    /// <summary>The CLIP text width of OMG-Seg's class embeddings.</summary>
    public int TextDim { get; init; } = 768;

    /// <summary>InternLM2-chat-7B: 92,544 tokens plus <c>[SEG]</c>, <c>&lt;p&gt;</c>, <c>&lt;/p&gt;</c> and <c>&lt;region&gt;</c>.</summary>
    public LlamaConfiguration Llm { get; init; } = new()
    {
        VocabSize = 92548,
        Hidden = 4096,
        Layers = 32,
        Heads = 32,
        KeyValueHeads = 8,
        Intermediate = 14336,
        RopeTheta = 1_000_000,
        LoraRank = 512,
        LoraAlpha = 256,
        LoraDropout = 0.05,
        LoraTargets = LlamaLoraTargets.All,
        FusedLora = true,
        FusedGateUpLora = false,
    };

    /// <summary>The pixel-shuffle factor on the last ConvNeXt stage (<c>pixel_shuffle_down_ratio</c>).</summary>
    public int PixelShuffle { get; init; } = 2;

    /// <summary>The smoothing of the perception prior: <c>P = (score (1 - r) + r) sigmoid(mask)</c>.</summary>
    public double SmoothRatio { get; init; } = 0.5;

    /// <summary>The id of <c>[SEG]</c>, the first added token.</summary>
    public int SegTokenId { get; init; } = 92544;

    /// <summary>InternLM2's <c>&lt;|im_start|&gt;</c> and <c>&lt;|im_end|&gt;</c>.</summary>
    public int ImStartId { get; init; } = 92543;

    public int ImEndId { get; init; } = 92542;

    public int QueryWidth => 2 * Seg.Dim;

    public int ShuffledWidth => Seg.Backbone.Channels[3] * PixelShuffle * PixelShuffle;

    public int Grid => ImageSize / 32 / PixelShuffle;
}

/// <summary>
/// OMG-LLaVA's network: OMG-Seg (the frozen CLIP ConvNeXt, pixel decoder, masked-attention decoder and CLIP-space
/// classifier) as the universal perception module; the perception prior embedding (each pixel's softmax over the
/// queries' smoothed masks mixes their <c>[query ‖ query_pos]</c>) concatenated to the pixel-shuffled last ConvNeXt
/// stage; the visual projector (<c>model_feat</c> for the pixel tokens; <c>query_proj</c> and <c>model</c> for the object
/// tokens; a separator embedding); InternLM2 with LoRA; and the text-to-vision projector that maps the <c>[SEG]</c>
/// token's hidden state to a query and query position decoded by OMG-Seg's frozen decoder against the cached mask
/// features.
/// </summary>
internal sealed class OMGLLaVANetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static readonly double[] ClipMean = { 0.48145466, 0.4578275, 0.40821073 };
    private static readonly double[] ClipStd = { 0.26862954, 0.26130258, 0.27577711 };
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    /// <summary>The image tokens and the cached perception of a batch.</summary>
    internal sealed record Perception(Tensor<T> PixelTokens, Tensor<T> QueryTokens, bool[,] ValidQueries, Tensor<T> MaskFeatures,
        IReadOnlyList<Mask2FormerMemoryLevel<T>> Levels);

    public OMGLLaVANetwork(IEngine engine, List<LayerBase<T>> layers, OMGLLaVAConfiguration configuration, Random random)
    {
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        if (c.ImageSize % (32 * c.PixelShuffle) != 0) throw new ArgumentException("The image side must divide by 32 times the pixel-shuffle factor.");
        if (c.SegTokenId < 0 || c.SegTokenId >= c.Llm.VocabSize) throw new ArgumentException("[SEG] must be a token of the vocabulary.");
        Seg = new OMGSegNetwork<T>(engine, SegLayers, c.Seg, c.TextDim, random);
        Llm = new LlamaNetwork<T>(engine, LlmLayers, c.Llm);
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            ProjectorLayers.Add(layer);
            return layer;
        }
        IActivationFunction<T> identity = new IdentityActivation<T>(), gelu = new ExactGELUActivation<T>();
        int h = c.Llm.Hidden;
        PixelMlp1 = Own(new DenseLayer<T>(h, gelu));
        PixelMlp2 = Own(new DenseLayer<T>(h, identity));
        QueryProjection = Own(new DenseLayer<T>(c.ShuffledWidth, identity));
        QueryMlp1 = Own(new DenseLayer<T>(h, gelu));
        QueryMlp2 = Own(new DenseLayer<T>(h, identity));
        Separator = Own(new BiasFreeLinearLayer<T>(1, h));
        TextToVision1 = Own(new DenseLayer<T>(c.QueryWidth, gelu));
        TextToVision2 = Own(new DenseLayer<T>(c.QueryWidth, identity));
        foreach (var list in new[] { SegLayers, LlmLayers, ProjectorLayers }) layers.AddRange(list);
    }

    public OMGLLaVAConfiguration Configuration { get; }

    public List<LayerBase<T>> SegLayers { get; } = new();

    public List<LayerBase<T>> LlmLayers { get; } = new();

    public List<LayerBase<T>> ProjectorLayers { get; } = new();

    public OMGSegNetwork<T> Seg { get; }

    public LlamaNetwork<T> Llm { get; }

    public DenseLayer<T> PixelMlp1 { get; }
    public DenseLayer<T> PixelMlp2 { get; }
    public DenseLayer<T> QueryProjection { get; }
    public DenseLayer<T> QueryMlp1 { get; }
    public DenseLayer<T> QueryMlp2 { get; }
    public BiasFreeLinearLayer<T> Separator { get; }
    public DenseLayer<T> TextToVision1 { get; }
    public DenseLayer<T> TextToVision2 { get; }

    public bool Training
    {
        get => Llm.Training;
        set => Llm.Training = value;
    }

    /// <summary>
    /// The layers fine-tuning trains: the projectors, the LoRA adapters, and the LLM's token table and output head
    /// (unfrozen by OMG-LLaVA's <c>tok_</c> / <c>output.</c> rule). OMG-Seg and the LLM's other weights stay frozen.
    /// </summary>
    public IEnumerable<LayerBase<T>> TrainableLayers()
    {
        foreach (var layer in ProjectorLayers) yield return layer;
        foreach (var layer in Llm.LoraLayers) yield return layer;
        if (Llm.Embeddings is not null) yield return Llm.Embeddings;
        if (Llm.LmHead is not null) yield return Llm.LmHead;
    }

    public void Initialize(Random random) => Llm.InitializeLikeReference(random);

    private Tensor<T> Rows(ILayer<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    /// <summary>
    /// Runs the frozen perception on images in [0, 1] at the configured side and builds the visual tokens: 256 pixel
    /// tokens (the shuffled last stage with its perception prior, through <c>model_feat</c>) and one object token per
    /// query (<c>query_proj</c> then <c>model</c>), with the queries that win at least one pixel marked valid.
    /// </summary>
    public Perception Perceive(Tensor<T> images)
    {
        var c = Configuration;
        int b = images.Shape[0], g = c.Grid, n = g * g, d = c.Seg.Dim, q = c.Seg.Queries;
        Tensor<T> shuffled, prior, queryFeatures, maskFeatures;
        List<Mask2FormerMemoryLevel<T>> levels;
        var valid = new bool[b, q];
        using (new NoGradScope<T>())
        {
            var mean = new Tensor<double>(ClipMean, new[] { 1, 3, 1, 1 }).Cast<T>();
            var scale = new Tensor<double>(ClipStd.Select(s => 1.0 / s).ToArray(), new[] { 1, 3, 1, 1 }).Cast<T>();
            var x = _engine.TensorMultiply(_engine.TensorSubtract(images, _engine.TensorBroadcastTo(mean, images.Shape.ToArray())),
                _engine.TensorBroadcastTo(scale, images.Shape.ToArray()));
            var features = Seg.Image.Backbone.Forward(x);
            (maskFeatures, levels) = Seg.Image.PixelDecoder.Forward(features);
            var predictions = Seg.Decode(maskFeatures, levels);
            var final = predictions[predictions.Count - 1];

            // pixel_shuffle_feat: [B, C, h, w] -> [B, r r C, h / r, w / r] (rows of r, columns of r, then channels).
            var last = features[3];
            int ch = last.Shape[1], lh = last.Shape[2], lw = last.Shape[3], r = c.PixelShuffle;
            shuffled = _engine.Reshape(_engine.TensorPermute(
                _engine.Reshape(last, new[] { b, ch, lh / r, r, lw / r, r }), new[] { 0, 3, 5, 1, 2, 4 }), new[] { b, r * r * ch, n });
            shuffled = _engine.TensorPermute(shuffled, new[] { 0, 2, 1 });                                // [B, n, rrC]

            // panoptic_postprocess: P = (score (1 - r) + r) sigmoid(mask), bilinear to the token grid, softmax over the
            // queries; the prior mixes [query ‖ query_pos] by it, and a query is valid where it is some pixel's argmax.
            int k = final.ClassLogits.Shape[2] - 1;
            var probabilities = _engine.TensorSlice(_engine.TensorSoftmax(final.ClassLogits, 2), new[] { 0, 0, 0 }, new[] { b, q, k });
            var score = _engine.ReduceMax(probabilities, new[] { 2 }, true);                               // [B, Q, 1]
            var weight = _engine.TensorAddScalar(_engine.TensorMultiplyScalar(score, NumOps.FromDouble(1 - c.SmoothRatio)),
                NumOps.FromDouble(c.SmoothRatio));
            var masks = _engine.TensorMultiply(_engine.TensorBroadcastTo(weight, final.MaskLogits.Shape.ToArray()), _engine.TensorSigmoid(final.MaskLogits));
            var grid = _engine.Reshape(SpatialResampling.Resize(_engine, _engine.Reshape(masks, new[] { b, q, final.Height, final.Width }), g, g),
                new[] { b, q, n });
            var mixing = _engine.TensorSoftmax(grid, 1);                                                  // over the queries
            var positions = _engine.TensorBroadcastTo(_engine.Reshape(Seg.Image.QueryPositions(), new[] { 1, q, d }), new[] { b, q, d });
            queryFeatures = _engine.TensorConcatenate(new[] { final.Queries, positions }, 2);              // [B, Q, 2D]
            prior = _engine.TensorMatMul(_engine.TensorPermute(mixing, new[] { 0, 2, 1 }), queryFeatures);   // [B, n, 2D]
            var values = grid.Cast<double>().ToArray();
            for (int i = 0; i < b; i++)
                for (int p = 0; p < n; p++)
                {
                    int best = 0;
                    double top = double.NegativeInfinity;
                    for (int j = 0; j < q; j++)
                    {
                        double v = values[(i * q + j) * n + p];
                        if (v > top) { top = v; best = j; }
                    }
                    valid[i, best] = true;
                }
        }

        var pixelTokens = Rows(PixelMlp2, Rows(PixelMlp1, _engine.TensorConcatenate(new[] { shuffled, prior }, 2)));
        var queryTokens = Rows(QueryMlp2, Rows(QueryMlp1, Rows(QueryProjection, queryFeatures)));
        return new Perception(pixelTokens, queryTokens, valid, maskFeatures, levels);
    }

    /// <summary>
    /// The <c>[SEG]</c> mask logits <c>[B, 1, h, w]</c> at the mask-feature resolution: the LLM reads
    /// <paramref name="before"/>, the image tokens (pixels, separator, valid object tokens) and <paramref name="after"/>,
    /// whose last token is <c>[SEG]</c>; its last hidden state there, through <c>projector_text2vision</c>, is the query
    /// and query position OMG-Seg's decoder segments with.
    /// </summary>
    public Tensor<T> SegmentationMask(Perception perception, int[] before, int[] after)
    {
        var c = Configuration;
        if (after.Length == 0 || after[^1] != c.SegTokenId) throw new ArgumentException("The prompt must end with [SEG].", nameof(after));
        int b = perception.PixelTokens.Shape[0], h = c.Llm.Hidden, n = perception.PixelTokens.Shape[1], q = perception.QueryTokens.Shape[1];
        Tensor<T> Embed(int[] ids)
        {
            var table = new int[b, ids.Length];
            for (int i = 0; i < b; i++)
                for (int j = 0; j < ids.Length; j++) table[i, j] = ids[j];
            return Llm.Embed(table);
        }
        var separator = _engine.TensorBroadcastTo(_engine.Reshape(Separator.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }))),
            new[] { 1, 1, h }), new[] { b, 1, h });
        var sequence = _engine.TensorConcatenate(new[] { Embed(before), perception.PixelTokens, separator, perception.QueryTokens, Embed(after) }, 1);
        int length = sequence.Shape[1], objectStart = before.Length + n + 1;
        // Invalid object tokens are left out: masked as keys and skipped by the positions, as dropping them does.
        var mask = new bool[b, length];
        var positionIds = new int[b, length];
        for (int i = 0; i < b; i++)
        {
            int next = 0;
            for (int j = 0; j < length; j++)
            {
                bool keep = j < objectStart || j >= objectStart + q || perception.ValidQueries[i, j - objectStart];
                mask[i, j] = keep;
                positionIds[i, j] = next;
                if (keep) next++;
            }
        }
        // Only the [SEG] token's hidden state is read, so the language-model head (a vocabulary-wide projection) is skipped.
        var (hidden, _) = Llm.Forward(sequence, mask, positionIds, cache: null, lastLogitsOnly: false, computeLogits: false);
        var seg = _engine.TensorSlice(hidden, new[] { 0, length - 1, 0 }, new[] { b, 1, h });              // [B, 1, H]
        var query = Rows(TextToVision2, Rows(TextToVision1, seg));                                       // [B, 1, 2D]
        int d = c.Seg.Dim;
        var feature = _engine.TensorSlice(query, new[] { 0, 0, 0 }, new[] { b, 1, d });
        var position = _engine.TensorSlice(query, new[] { 0, 0, d }, new[] { b, 1, d });
        var predictions = Seg.Image.DecodeQueries(perception.MaskFeatures, perception.Levels, feature, position);
        var final = predictions[predictions.Count - 1];
        return _engine.Reshape(final.MaskLogits, new[] { b, 1, final.Height, final.Width });
    }

    // ---- Parameter counts, mirroring the construction ----

    /// <summary>The visual projector (paper: 89,155,584).</summary>
    internal static long ProjectorParameterCount(OMGLLaVAConfiguration c)
    {
        long h = c.Llm.Hidden, qw = c.QueryWidth, s = c.ShuffledWidth;
        return (qw * s + s) + (s * h + h) + (h * h + h) + ((s + qw) * h + h) + (h * h + h) + h;
    }

    /// <summary><c>projector_text2vision</c> (paper: 2,360,320).</summary>
    internal static long TextToVisionParameterCount(OMGLLaVAConfiguration c)
    {
        long h = c.Llm.Hidden, qw = c.QueryWidth;
        return (h * qw + qw) + (qw * qw + qw);
    }

    /// <summary>The LLM's base weights (InternLM2-7B with the four added tokens: 7,737,741,312).</summary>
    internal static long LlmParameterCount(LlamaConfiguration c)
    {
        long h = c.Hidden, hd = h / c.Heads, kv = c.KeyValueHeads * hd, i = c.Intermediate;
        long layer = 2 * h + h * h + 2 * h * kv + h * h + 3 * h * i;
        return 2 * c.VocabSize * h + c.Layers * layer + h;
    }

    /// <summary>The LoRA adapters: fused <c>wqkv</c>, then <c>wo</c>, <c>w1</c>, <c>w3</c>, <c>w2</c> (r 512: 1,207,959,552).</summary>
    internal static long LoraParameterCount(LlamaConfiguration c)
    {
        long h = c.Hidden, r = c.LoraRank, hd = h / c.Heads, kv = c.KeyValueHeads * hd, i = c.Intermediate;
        long layer = r * (h + h + 2 * kv) + r * (h + h) + 2 * r * (h + i) + r * (i + h);
        return c.Layers * layer;
    }

    /// <summary>OMG-Seg's network as built (ConvNeXt, pixel decoder, decoder, CLIP-space classifier).</summary>
    internal static long SegParameterCount(OMGLLaVAConfiguration c) => OMGSegNetwork<T>.ParameterCount(c.Seg, c.TextDim);

    /// <summary>Every parameter of the network.</summary>
    internal static long ParameterCount(OMGLLaVAConfiguration c)
        => SegParameterCount(c) + LlmParameterCount(c.Llm) + LoraParameterCount(c.Llm) + ProjectorParameterCount(c) + TextToVisionParameterCount(c);

    /// <summary>The fine-tuned parameters: projectors, LoRA, token table and output head.</summary>
    internal static long TrainableParameterCount(OMGLLaVAConfiguration c)
        => ProjectorParameterCount(c) + TextToVisionParameterCount(c) + LoraParameterCount(c.Llm) + 2L * c.Llm.VocabSize * c.Llm.Hidden;
}
