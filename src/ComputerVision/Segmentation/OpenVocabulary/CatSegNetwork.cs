using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>CAT-Seg's configuration (KU-CVLAB/CAT-Seg <c>configs/vitb_384.yaml</c>: CLIP ViT-B/16 at 384 x 384).</summary>
internal sealed record CatSegConfiguration
{
    /// <summary>The CLIP image tower.</summary>
    public ClipVisionTransformerConfiguration Clip { get; init; } = new();

    /// <summary>The side every image is resized to for CLIP (384 for ViT-B/16).</summary>
    public int ClipResolution { get; init; } = 384;

    /// <summary>The CLIP blocks whose patch tokens become the decoder guidance (<c>layer_indexes</c> 3 and 7 for ViT-B).</summary>
    public int[] GuidanceLayers { get; init; } = { 3, 7 };

    /// <summary>The prompt templates per class (<c>prompt_channel</c>; 1 for the "single" ensemble).</summary>
    public int Prompts { get; init; } = 1;

    /// <summary><c>HIDDEN_DIMS</c> (128).</summary>
    public int Hidden { get; init; } = 128;

    /// <summary><c>TEXT_GUIDANCE_PROJ_DIM</c> (128).</summary>
    public int TextGuidance { get; init; } = 128;

    /// <summary><c>APPEARANCE_GUIDANCE_PROJ_DIM</c> (128).</summary>
    public int AppearanceGuidance { get; init; } = 128;

    /// <summary><c>DECODER_DIMS</c> (64, 32).</summary>
    public int[] DecoderDims { get; init; } = { 64, 32 };

    /// <summary><c>DECODER_GUIDANCE_DIMS</c> (256, 128): the widths the intermediate CLIP tokens are upsampled to.</summary>
    public int[] DecoderGuidanceDims { get; init; } = { 256, 128 };

    /// <summary><c>DECODER_GUIDANCE_PROJ_DIMS</c> (32, 16).</summary>
    public int[] DecoderGuidanceProjDims { get; init; } = { 32, 16 };

    /// <summary><c>NUM_LAYERS</c> (2 aggregator layers).</summary>
    public int Layers { get; init; } = 2;

    /// <summary><c>NUM_HEADS</c> (4).</summary>
    public int Heads { get; init; } = 4;

    /// <summary><c>POOLING_SIZES</c> (2 x 2).</summary>
    public int Pooling { get; init; } = 2;

    /// <summary><c>WINDOW_SIZES</c> (12).</summary>
    public int Window { get; init; } = 12;

    /// <summary>The class-aggregation padding length (<c>pad_len</c>, 256).</summary>
    public int PadLength { get; init; } = 256;
}

/// <summary>
/// CAT-Seg (Cho et al., CVPR 2024) as KU-CVLAB/CAT-Seg builds it: a cost volume of CLIP's dense image embeddings
/// against the class text embeddings, aggregated spatially (Swin blocks guided by CLIP's embeddings) and across classes
/// (linear attention guided by the text), then upsampled with guidance from CLIP's intermediate layers.
/// </summary>
/// <remarks>
/// <para><b>CLIP.</b> The image is resized to 384 x 384 (the positional embedding resized bicubically to the 24 x 24 grid);
/// blocks run as usual except the last, which runs <c>forward_dense</c> (the value path plus the class token); every token
/// then goes through <c>ln_post</c> and the projection. The patch embeddings are the image side of the cost volume and
/// the appearance guidance; the patch tokens after blocks 3 and 7 are upsampled by transposed convolutions (2x to 256
/// channels, 4x to 128) for the decoder.</para>
/// <para><b>Aggregation.</b> The cosine cost volume <c>[B, P, T, 24, 24]</c> is embedded by a 7 x 7 convolution to 128
/// channels per class. Each of the two aggregator layers runs two Swin blocks (window 12, shifted by 6; queries and keys
/// also see the LayerNorm'd, projected appearance guidance; no relative position bias) on every class's map, then the
/// class-aggregation layer (<see cref="ClassAggregationLayer{T}"/>, 2 x 2 pooling, padding to 256 classes).</para>
/// <para><b>Decoder.</b> Two upsampling stages (2 x 2 transposed convolution, concatenated projected guidance, DoubleConv)
/// and a 3 x 3 head give one logit map per class at stride 4. More than 256 classes keep only the 256 with the highest
/// initial cost, the rest scoring -100.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class CatSegNetwork<T> : ILayerAliasOwner<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "CAT-Seg");

    /// <summary>A Swin block whose attention queries and keys also see the appearance guidance.</summary>
    internal sealed class SwinBlock
    {
        internal SwinBlock(LayerNormalizationLayer<T> norm1, DenseLayer<T> query, DenseLayer<T> key, DenseLayer<T> value, DenseLayer<T> projection,
            LayerNormalizationLayer<T> norm2, DenseLayer<T> fc1, DenseLayer<T> fc2, int shift)
        {
            Norm1 = norm1; Query = query; Key = key; Value = value; Projection = projection; Norm2 = norm2; Fc1 = fc1; Fc2 = fc2; Shift = shift;
        }

        internal LayerNormalizationLayer<T> Norm1 { get; private set; }
        internal DenseLayer<T> Query { get; private set; }
        internal DenseLayer<T> Key { get; private set; }
        internal DenseLayer<T> Value { get; private set; }
        internal DenseLayer<T> Projection { get; private set; }
        internal LayerNormalizationLayer<T> Norm2 { get; private set; }
        internal DenseLayer<T> Fc1 { get; private set; }
        internal DenseLayer<T> Fc2 { get; private set; }
        internal int Shift { get; }
    }

    /// <summary>An aggregator layer: two Swin blocks sharing a guidance norm, then the class aggregation.</summary>
    internal sealed class AggregatorLayer
    {
        internal AggregatorLayer(SwinBlock first, SwinBlock second, LayerNormalizationLayer<T> guidanceNorm, ClassAggregationLayer<T> classes)
        {
            First = first; Second = second; GuidanceNorm = guidanceNorm; Classes = classes;
        }

        internal SwinBlock First { get; }
        internal SwinBlock Second { get; }
        internal LayerNormalizationLayer<T> GuidanceNorm { get; private set; }
        internal ClassAggregationLayer<T> Classes { get; }
    }

    /// <summary>An upsampling stage (<c>Up</c>).</summary>
    internal sealed class UpStage
    {
        internal UpStage(SpatialConvolutionLayer<T> up, GuidedDoubleConv<T> conv) { Up = up; Conv = conv; }

        internal SpatialConvolutionLayer<T> Up { get; private set; }
        internal GuidedDoubleConv<T> Conv { get; }
    }

    internal CatSegNetwork(OpenVocabLayerFactory<T> factory, CatSegConfiguration configuration, int textDim)
    {
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.ClipResolution % c.Clip.PatchSize != 0) throw new ArgumentException("The CLIP resolution must be a multiple of its patch.", nameof(configuration));
        if (c.GuidanceLayers.Length != 2 || c.GuidanceLayers.Any(l => l < 0 || l >= c.Clip.Layers - 1))
            throw new ArgumentException("CAT-Seg reads two intermediate CLIP blocks before the last.", nameof(configuration));
        if (c.DecoderDims.Length != 2 || c.DecoderGuidanceDims.Length != 2 || c.DecoderGuidanceProjDims.Length != 2)
            throw new ArgumentException("CAT-Seg's decoder has two stages.", nameof(configuration));
        if (textDim != c.Clip.OutputDim) throw new ArgumentException("The CLIP projection must map to the text embedding width.", nameof(textDim));
        Configuration = c;
        _constructionEngine = factory.Engine;
        _textDim = textDim;
        Clip = new ClipVisionTransformer<T>(factory, c.Clip);
        int width = c.Clip.Width;
        Upsample1 = factory.ConvTranspose(width, c.DecoderGuidanceDims[0], 2, 2);
        Upsample2 = factory.ConvTranspose(width, c.DecoderGuidanceDims[1], 4, 4);

        int h = c.Hidden, grid = c.ClipResolution / c.Clip.PatchSize;
        int window = Math.Min(c.Window, grid), shift = grid <= c.Window ? 0 : c.Window / 2;
        Window = window;
        SwinBlock Swin(int blockShift)
            => new(factory.LayerNorm(h, 1e-5), factory.Linear(h + c.AppearanceGuidance, h), factory.Linear(h + c.AppearanceGuidance, h),
                factory.Linear(h, h), factory.Linear(h, h), factory.LayerNorm(h, 1e-5), factory.Linear(h, 4 * h), factory.Linear(4 * h, h), blockShift);
        for (int i = 0; i < c.Layers; i++)
        {
            var first = Swin(0);
            var second = Swin(shift);
            var guidanceNorm = factory.LayerNorm(c.AppearanceGuidance, 1e-5);
            Aggregators.Add(new AggregatorLayer(first, second, guidanceNorm,
                new ClassAggregationLayer<T>(factory, h, c.TextGuidance, c.Heads, c.Pooling, c.PadLength)));
        }
        CostEmbedding = factory.Conv(c.Prompts, h, 7, 1, 3);
        GuidanceProjection = factory.Conv(textDim, c.AppearanceGuidance, 3, 1, 1);
        TextGuidanceProjection = factory.Linear(textDim, c.TextGuidance);
        for (int i = 0; i < 2; i++)
            DecoderGuidanceProjections.Add(factory.Conv(c.DecoderGuidanceDims[i], c.DecoderGuidanceProjDims[i], 3, 1, 1));
        int inputs = h;
        for (int i = 0; i < 2; i++)
        {
            Decoders.Add(new UpStage(factory.ConvTranspose(inputs, inputs - c.DecoderGuidanceProjDims[i], 2, 2),
                new GuidedDoubleConv<T>(factory, inputs, c.DecoderDims[i])));
            inputs = c.DecoderDims[i];
        }
        Head = factory.Conv(inputs, 1, 3, 1, 1);
    }

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _textDim;

    internal CatSegConfiguration Configuration { get; }

    internal int Window { get; }

    internal ClipVisionTransformer<T> Clip { get; }

    internal SpatialConvolutionLayer<T> Upsample1 { get; private set; }

    internal SpatialConvolutionLayer<T> Upsample2 { get; private set; }

    internal List<AggregatorLayer> Aggregators { get; } = new();

    internal ConvolutionalLayer<T> CostEmbedding { get; private set; }

    internal ConvolutionalLayer<T> GuidanceProjection { get; private set; }

    internal DenseLayer<T> TextGuidanceProjection { get; private set; }

    internal List<ConvolutionalLayer<T>> DecoderGuidanceProjections { get; } = new();

    internal List<UpStage> Decoders { get; } = new();

    internal ConvolutionalLayer<T> Head { get; private set; }

    /// <summary>The aggregator's and the guidance upsamplers' parameters (2,308,961 + 2,359,680 at the paper's
    /// configuration); the model adds the CLIP tower's.</summary>
    internal static long HeadParameterCount(CatSegConfiguration c, int textDim)
    {
        long width = c.Clip.Width, h = c.Hidden, a = c.AppearanceGuidance;
        long total = width * c.DecoderGuidanceDims[0] * 4 + c.DecoderGuidanceDims[0] + width * c.DecoderGuidanceDims[1] * 16 + c.DecoderGuidanceDims[1];
        long swin = 2 * h + 2 * ((h + a) * h + h) + 2 * (h * h + h) + 2 * h + (h * 4 * h + 4 * h) + (4 * h * h + h);
        total += c.Layers * (2 * swin + 2 * a + ClassAggregationLayer<T>.ParameterCount(c.Hidden, c.TextGuidance, c.PadLength));
        total += c.Prompts * h * 49 + h;
        total += textDim * a * 9 + a;
        total += textDim * c.TextGuidance + c.TextGuidance;
        for (int i = 0; i < 2; i++) total += c.DecoderGuidanceDims[i] * (long)c.DecoderGuidanceProjDims[i] * 9 + c.DecoderGuidanceProjDims[i];
        long inputs = h;
        for (int i = 0; i < 2; i++)
        {
            long upOut = inputs - c.DecoderGuidanceProjDims[i];
            total += inputs * upOut * 4 + upOut + GuidedDoubleConv<T>.ParameterCount((int)inputs, c.DecoderDims[i]);
            inputs = c.DecoderDims[i];
        }
        return total + inputs * 9 + 1;
    }

    /// <summary>
    /// Loads the network from a CAT-Seg checkpoint's state dict (KU-CVLAB/CAT-Seg): the CLIP image tower under
    /// <c>sem_seg_head.predictor.clip_model.visual.</c> (separate query, key and value weights), the guidance upsamplers
    /// <c>upsample1</c> and <c>upsample2</c>, and the aggregator under <c>sem_seg_head.predictor.transformer.</c>.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        const string visual = "sem_seg_head.predictor.clip_model.visual.";
        Clip.LoadTorchWeights(source, visual, i => $"{visual}transformer.resblocks.{i}.", visual, packedProjection: false);
        Upsample1.Load(source, "upsample1.weight", "upsample1.bias");
        Upsample2.Load(source, "upsample2.weight", "upsample2.bias");

        const string t = "sem_seg_head.predictor.transformer.";
        int h = c.Hidden, a = c.AppearanceGuidance;
        for (int i = 0; i < Aggregators.Count; i++)
        {
            var layer = Aggregators[i];
            string p = $"{t}layers.{i}.";
            LoadSwin(source, layer.First, p + "swin_block.block_1.");
            LoadSwin(source, layer.Second, p + "swin_block.block_2.");
            TorchParameters.LayerNorm(_engine, layer.GuidanceNorm, source, p + "swin_block.guidance_norm.weight", p + "swin_block.guidance_norm.bias");
            layer.Classes.LoadTorchWeights(source, p + "attention.");
        }
        TorchParameters.Conv2d(CostEmbedding, source, t + "conv1.weight", new[] { h, c.Prompts, 7, 7 }, t + "conv1.bias");
        TorchParameters.Conv2d(GuidanceProjection, source, t + "guidance_projection.0.weight", new[] { a, _textDim, 3, 3 },
            t + "guidance_projection.0.bias");
        TorchParameters.Linear(_engine, TextGuidanceProjection, _textDim, c.TextGuidance, source, t + "text_guidance_projection.0.weight",
            t + "text_guidance_projection.0.bias");
        for (int i = 0; i < DecoderGuidanceProjections.Count; i++)
            TorchParameters.Conv2d(DecoderGuidanceProjections[i], source, $"{t}decoder_guidance_projection.{i}.0.weight",
                new[] { c.DecoderGuidanceProjDims[i], c.DecoderGuidanceDims[i], 3, 3 }, $"{t}decoder_guidance_projection.{i}.0.bias");
        for (int i = 0; i < Decoders.Count; i++)
        {
            string p = $"{t}decoder{i + 1}.";
            Decoders[i].Up.Load(source, p + "up.weight", p + "up.bias");
            Decoders[i].Conv.LoadTorchWeights(source, p + "conv.double_conv.");
        }
        TorchParameters.Conv2d(Head, source, t + "head.weight", new[] { 1, c.DecoderDims[1], 3, 3 }, t + "head.bias");
    }

    // timm-style names of CAT-Seg's SwinTransformerBlock: norm1, attn.q/k/v/proj, norm2, mlp.fc1/fc2.
    private void LoadSwin(TorchTensorSource source, SwinBlock block, string prefix)
    {
        var c = Configuration;
        int h = c.Hidden, qk = h + c.AppearanceGuidance;
        TorchParameters.LayerNorm(_engine, block.Norm1, source, prefix + "norm1.weight", prefix + "norm1.bias");
        TorchParameters.Linear(_engine, block.Query, qk, h, source, prefix + "attn.q.weight", prefix + "attn.q.bias");
        TorchParameters.Linear(_engine, block.Key, qk, h, source, prefix + "attn.k.weight", prefix + "attn.k.bias");
        TorchParameters.Linear(_engine, block.Value, h, h, source, prefix + "attn.v.weight", prefix + "attn.v.bias");
        TorchParameters.Linear(_engine, block.Projection, h, h, source, prefix + "attn.proj.weight", prefix + "attn.proj.bias");
        TorchParameters.LayerNorm(_engine, block.Norm2, source, prefix + "norm2.weight", prefix + "norm2.bias");
        TorchParameters.Linear(_engine, block.Fc1, h, 4 * h, source, prefix + "mlp.fc1.weight", prefix + "mlp.fc1.bias");
        TorchParameters.Linear(_engine, block.Fc2, 4 * h, h, source, prefix + "mlp.fc2.weight", prefix + "mlp.fc2.bias");
    }

    /// <summary>The per-class logits <c>[B, T, H / 4, W / 4]</c> of images resized to the CLIP resolution, against
    /// normalized text embeddings <c>[T, P, D]</c>.</summary>
    internal Tensor<T> Forward(Tensor<T> images, Tensor<T> text)
    {
        var engine = AiDotNetEngine.Current;
        var c = Configuration;
        int b = images.Shape[0], width = c.Clip.Width, t = text.Shape[0];
        if (c.PadLength > 0 && t > c.PadLength && b > 1)
        {
            // CAT-Seg keeps each image's own pad_len highest-cost classes (topk per batch row), so the images run one by one.
            var perImage = new Tensor<T>[b];
            int[] size = { 1, images.Shape[1], images.Shape[2], images.Shape[3] };
            for (int i = 0; i < b; i++) perImage[i] = Forward(engine.TensorSlice(images, new[] { i, 0, 0, 0 }, size), text);
            return engine.TensorConcatenate(perImage, 0);
        }
        var clipInput = OpenVocabOps.Resize(images, c.ClipResolution, c.ClipResolution);
        var (tokens, gh, gw) = Clip.Embed(clipInput);
        var intermediate = new Tensor<T>[2];
        for (int i = 0; i < c.Clip.Layers; i++)
        {
            tokens = i == c.Clip.Layers - 1 ? Clip.DenseBlock(i, tokens) : Clip.RunBlock(i, tokens);
            int which = Array.IndexOf(c.GuidanceLayers, i);
            if (which >= 0) intermediate[which] = PatchMap(tokens, width, gh, gw);
        }
        var dense = Clip.Head(tokens);                                                                      // [B, 1 + L, D]
        var image = PatchMap(dense, dense.Shape[2], gh, gw);                                                // [B, D, h, w]
        var guidance4 = Upsample1.Forward(intermediate[0]);
        var guidance8 = Upsample2.Forward(intermediate[1]);

        // CAT-Seg keeps at most pad_len classes: those with the highest initial cost.
        Tensor<T>? slots = null;
        var classText = text;
        if (c.PadLength > 0 && t > c.PadLength)
        {
            // The choice reads the step's costs, so a compiled plan must choose again on every replay.
            int keep = c.PadLength;
            var choice = Training.CompiledStepHostValue<T>.Compute("CatSegTopClasses",
                new[] { CostVolume.Correlation(image, text) }, new[] { keep + t },
                (inputs, output) => FillTopClasses(inputs[0], keep, output));
            slots = engine.TensorNarrow(choice, 0, keep, t);
            classText = engine.Reshape(engine.TensorEmbeddingLookupFromFloatIndices(
                engine.Reshape(text, new[] { t, text.Length / t }), engine.TensorNarrow(choice, 0, 0, keep)),
                new[] { keep, text.Shape[1], text.Shape[2] });
        }
        int classes = classText.Shape[0];
        var cost = CostVolume.Correlation(image, classText);                                                // [B, T, P, h, w]
        var embedded = CostEmbedding.Forward(engine.Reshape(cost, new[] { b * classes, c.Prompts, gh, gw }));
        var x = engine.Reshape(embedded, new[] { b, classes, c.Hidden, gh, gw });

        var appearance = engine.ReLU(GuidanceProjection.Forward(image));                                    // [B, A, h, w]
        var decoderGuidance = new[]
        {
            engine.ReLU(DecoderGuidanceProjections[0].Forward(guidance4)),
            engine.ReLU(DecoderGuidanceProjections[1].Forward(guidance8)),
        };
        var textGuidance = engine.ReLU(OpenVocabOps.Rows(TextGuidanceProjection, CostVolume.MeanText(classText)));  // [T, G]
        var textGuidanceBatch = engine.TensorBroadcastTo(engine.Reshape(textGuidance, new[] { 1, classes, c.TextGuidance }),
            new[] { b, classes, c.TextGuidance });

        foreach (var layer in Aggregators)
        {
            x = SpatialAggregation(layer, x, appearance);
            x = layer.Classes.Forward(x, textGuidanceBatch);
        }

        var y = engine.Reshape(x, new[] { b * classes, c.Hidden, gh, gw });
        for (int i = 0; i < Decoders.Count; i++)
        {
            y = Decoders[i].Up.Forward(y);
            var g = decoderGuidance[i];
            var repeated = engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(g, new[] { b, 1, g.Shape[1], g.Shape[2], g.Shape[3] }),
                new[] { b, classes, g.Shape[1], g.Shape[2], g.Shape[3] }), new[] { b * classes, g.Shape[1], g.Shape[2], g.Shape[3] });
            y = Decoders[i].Conv.Forward(engine.TensorConcatenate(new[] { y, repeated }, 1));
        }
        var logits = Head.Forward(y);
        logits = engine.Reshape(logits, new[] { b, classes, logits.Shape[2], logits.Shape[3] });
        return slots is null ? logits : Scatter(logits, slots, t);
    }

    private static Tensor<T> PatchMap(Tensor<T> tokens, int channels, int gh, int gw)
    {
        var engine = AiDotNetEngine.Current;
        int b = tokens.Shape[0];
        var patches = engine.TensorSlice(tokens, new[] { 0, 1, 0 }, new[] { b, gh * gw, channels });
        return engine.Reshape(engine.TensorPermute(patches, new[] { 0, 2, 1 }), new[] { b, channels, gh, gw });
    }

    /// <summary>Two Swin blocks over every class's cost map, with the shared, LayerNorm'd appearance guidance.</summary>
    private Tensor<T> SpatialAggregation(AggregatorLayer layer, Tensor<T> x, Tensor<T> appearance)
    {
        var engine = AiDotNetEngine.Current;
        int b = x.Shape[0], t = x.Shape[1], ch = x.Shape[2], h = x.Shape[3], w = x.Shape[4], a = appearance.Shape[1];
        // [B, T, C, H, W] -> [(B T), H, W, C]; the guidance [B, A, H, W] -> [(B T), H, W, A].
        var maps = engine.TensorPermute(engine.Reshape(x, new[] { b * t, ch, h, w }), new[] { 0, 2, 3, 1 });
        var guidance = OpenVocabOps.Rows(layer.GuidanceNorm, engine.TensorPermute(appearance, new[] { 0, 2, 3, 1 }));
        guidance = engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(guidance, new[] { b, 1, h, w, a }), new[] { b, t, h, w, a }),
            new[] { b * t, h, w, a });
        maps = RunSwin(layer.First, maps, guidance);
        maps = RunSwin(layer.Second, maps, guidance);
        return engine.Reshape(engine.TensorPermute(maps, new[] { 0, 3, 1, 2 }), new[] { b, t, ch, h, w });
    }

    private Tensor<T> RunSwin(SwinBlock block, Tensor<T> x, Tensor<T> guidance)
    {
        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0], h = x.Shape[1], w = x.Shape[2], ch = x.Shape[3], ws = Window, shift = block.Shift;
        if (h % ws != 0 || w % ws != 0) throw new InvalidOperationException($"The {h}x{w} cost map does not tile into {ws}x{ws} windows.");
        var y = engine.TensorConcatenate(new[] { OpenVocabOps.Rows(block.Norm1, x), guidance }, 3);
        if (shift > 0) y = engine.TensorRoll(y, new[] { -shift, -shift }, new[] { 1, 2 });
        int windows = (h / ws) * (w / ws);
        var tokens = Partition(y, ws);                                                                       // [n * nW, ws², C + A]
        var values = engine.TensorSlice(tokens, new[] { 0, 0, 0 }, new[] { tokens.Shape[0], ws * ws, ch });
        Tensor<T>? mask = null;
        if (shift > 0)
        {
            var windowMask = ShiftMask(h, w, ws, shift);                                                     // [nW, ws², ws²]
            mask = engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(windowMask, new[] { 1, windows, 1, ws * ws, ws * ws }),
                new[] { n, windows, Configuration.Heads, ws * ws, ws * ws }), new[] { n * windows * Configuration.Heads, ws * ws, ws * ws });
        }
        var attended = OpenVocabOps.Attention(OpenVocabOps.Rows(block.Query, tokens), OpenVocabOps.Rows(block.Key, tokens),
            OpenVocabOps.Rows(block.Value, values), Configuration.Heads, mask);
        var merged = Reverse(OpenVocabOps.Rows(block.Projection, attended), ws, n, h, w);
        if (shift > 0) merged = engine.TensorRoll(merged, new[] { shift, shift }, new[] { 1, 2 });
        x = engine.TensorAdd(x, merged);
        var mlp = OpenVocabOps.Rows(block.Fc2, OpenVocabOps.Gelu(OpenVocabOps.Rows(block.Fc1, OpenVocabOps.Rows(block.Norm2, x))));
        return engine.TensorAdd(x, mlp);
    }

    private static Tensor<T> Partition(Tensor<T> x, int ws)
    {
        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0], h = x.Shape[1], w = x.Shape[2], c = x.Shape[3];
        var split = engine.Reshape(x, new[] { n, h / ws, ws, w / ws, ws, c });
        return engine.Reshape(engine.TensorPermute(split, new[] { 0, 1, 3, 2, 4, 5 }), new[] { n * (h / ws) * (w / ws), ws * ws, c });
    }

    private static Tensor<T> Reverse(Tensor<T> windows, int ws, int n, int h, int w)
    {
        var engine = AiDotNetEngine.Current;
        int c = windows.Shape[2];
        var split = engine.Reshape(windows, new[] { n, h / ws, w / ws, ws, ws, c });
        return engine.Reshape(engine.TensorPermute(split, new[] { 0, 1, 3, 2, 4, 5 }), new[] { n, h, w, c });
    }

    /// <summary>Swin's shifted-window mask: 0 within a region, -100 across regions, <c>[nW, ws², ws²]</c>.</summary>
    private static Tensor<T> ShiftMask(int h, int w, int ws, int shift)
    {
        var region = new int[h, w];
        int[] Bounds(int size) => new[] { 0, size - ws, size - shift, size };
        var hb = Bounds(h);
        var wb = Bounds(w);
        int count = 0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
            {
                for (int r = hb[i]; r < hb[i + 1]; r++)
                    for (int col = wb[j]; col < wb[j + 1]; col++) region[r, col] = count;
                count++;
            }
        int nh = h / ws, nw = w / ws, area = ws * ws;
        var values = new T[nh * nw * area * area];
        var minus = NumOps.FromDouble(-100.0);
        for (int wi = 0; wi < nh; wi++)
            for (int wj = 0; wj < nw; wj++)
            {
                int index = wi * nw + wj;
                for (int p = 0; p < area; p++)
                    for (int q = 0; q < area; q++)
                    {
                        int rp = region[wi * ws + p / ws, wj * ws + p % ws], rq = region[wi * ws + q / ws, wj * ws + q % ws];
                        values[(index * area + p) * area + q] = rp == rq ? NumOps.Zero : minus;
                    }
            }
        return new Tensor<T>(new[] { nh * nw, area, area }, new Vector<T>(values));
    }

    // The pad_len classes with the highest maximum cost over prompts and pixels (of one image: Forward splits batches).
    private static int[] TopClasses(Tensor<T> cost, int count)
    {
        var engine = AiDotNetEngine.Current;
        int b = cost.Shape[0], t = cost.Shape[1];
        var best = engine.ReduceMax(engine.Reshape(cost, new[] { b, t, cost.Length / (b * t) }), new[] { 2 }, false, out _);
        var values = best.Cast<double>().ToArray();
        var scores = new double[t];
        for (int i = 0; i < b; i++)
            for (int k = 0; k < t; k++) scores[k] += values[i * t + k];
        return Enumerable.Range(0, t).OrderByDescending(k => scores[k]).Take(count).OrderBy(k => k).ToArray();
    }

    // The kept classes in ascending order [count], then for every class its row among them, or count when it was dropped.
    private static void FillTopClasses(Tensor<T> cost, int count, Tensor<T> output)
    {
        var kept = TopClasses(cost, count);
        var values = Enumerable.Repeat((double)count, count + cost.Shape[1]).ToArray();
        for (int i = 0; i < count; i++)
        {
            values[i] = kept[i];
            values[count + kept[i]] = i;
        }
        new Tensor<double>(values, new[] { values.Length }).Cast<T>().AsSpan().CopyTo(output.AsWritableSpan());
    }

    // Every class's logits for one image: its kept row, or -100 where the class was dropped.
    private static Tensor<T> Scatter(Tensor<T> logits, Tensor<T> slots, int classes)
    {
        var engine = AiDotNetEngine.Current;
        int kept = logits.Shape[1], h = logits.Shape[2], w = logits.Shape[3];
        var rows = engine.TensorConcatenate(new[]
        {
            engine.Reshape(logits, new[] { kept, h * w }), Tensor<T>.CreateDefault(new[] { 1, h * w }, NumOps.FromDouble(-100.0)),
        }, 0);
        return engine.Reshape(engine.TensorEmbeddingLookupFromFloatIndices(rows, slots), new[] { 1, classes, h, w });
    }
}
