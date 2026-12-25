using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>SAN's configuration (MendelXu/SAN <c>san/config.py</c> with <c>san_clip_vit_res4_coco.yaml</c>: CLIP ViT-B/16 and
/// the <c>vit_w240n6d8_patch16</c> side adapter at 640 x 640).</summary>
internal sealed record SanConfiguration
{
    /// <summary>The frozen CLIP image tower.</summary>
    public ClipVisionTransformerConfiguration Clip { get; init; } = new();

    /// <summary>The CLIP blocks the feature extractor runs before the recognition head (<c>FEATURE_LAST_LAYER_IDX</c>, 9).</summary>
    public int FeatureLastLayer { get; init; } = 9;

    /// <summary>The CLIP input's scale relative to the image (<c>CLIP_RESOLUTION</c>, 0.5).</summary>
    public double ClipResolution { get; init; } = 0.5;

    /// <summary>The side adapter's width (240).</summary>
    public int SideWidth { get; init; } = 240;

    /// <summary>The side adapter's blocks (8).</summary>
    public int SideDepth { get; init; } = 8;

    /// <summary>The side adapter's heads (6).</summary>
    public int SideHeads { get; init; } = 6;

    /// <summary>The side adapter's patch side (16).</summary>
    public int SidePatchSize { get; init; } = 16;

    /// <summary>The image height the network runs at and the side adapter's positional embedding is learned for
    /// (<c>IMAGE_SIZE</c>, 640).</summary>
    public int ImageHeight { get; init; } = 640;

    /// <summary>The image width the network runs at (640).</summary>
    public int ImageWidth { get; init; } = 640;

    /// <summary>The mask queries (<c>NUM_QUERIES</c>, 100).</summary>
    public int Queries { get; init; } = 100;

    /// <summary>Which CLIP output fuses into which side-adapter block (<c>FUSION_MAP</c> "0->0", "3->1", "6->2", "9->3"), as
    /// (CLIP output, side block) pairs.</summary>
    public (int Clip, int Side)[] FusionMap { get; init; } = { (0, 0), (3, 1), (6, 2), (9, 3) };

    /// <summary>The side blocks whose outputs are decoded (<c>DEEP_SUPERVISION_IDXS</c>, 7 and 8); the last is the
    /// prediction, the others are supervised during training.</summary>
    public int[] DeepSupervision { get; init; } = { 7, 8 };

    /// <summary>The mask decoder's embedding and MLP widths (256).</summary>
    public int DecoderChannels { get; init; } = 256;

    /// <summary>The mask decoder's MLP depth (3).</summary>
    public int DecoderLayers { get; init; } = 3;
}

/// <summary>
/// SAN (Xu et al., CVPR 2023) as MendelXu/SAN builds it: a frozen CLIP ViT, a side adapter ViT fused with CLIP's
/// intermediate features that predicts mask proposals and attention biases, and CLIP's last blocks rerun as the
/// recognition head, whose [SOS] query tokens attend to the image only through the biases.
/// </summary>
/// <remarks>
/// <para><b>Feature extraction.</b> The image is resized by <c>CLIP_RESOLUTION</c> (0.5) for CLIP; the first 9 CLIP blocks
/// run and their outputs 0 (after <c>ln_pre</c>), 3, 6 and 9 are kept.</para>
/// <para><b>Side adapter.</b> A timm ViT (width 240, 8 blocks, 6 heads, LayerNorm eps 1e-6, exact GELU) without a class
/// token embeds 16 x 16 patches of the full image, prepends 100 learned queries with their own positional embedding, and
/// adds a CLIP output (channels-first LayerNorm, 1 x 1 convolution, bilinear resize) to its patch tokens before blocks 1,
/// 2 and 3 and before the first block; the positional embedding is added again after every block but the last. The
/// outputs of blocks 7 and 8 are decoded by the MLP mask decoder: three-layer MLPs give query embeddings, pixel
/// embeddings and per-head attention embeddings; the masks are their dot product, and the attention bias of each head
/// is the query embedding dotted with that head's map, rescaled by a learned <c>Linear(1, 1)</c>.</para>
/// <para><b>Recognition.</b> 100 [SOS] tokens (copies of CLIP's class token at block 9) join CLIP's tokens for its last
/// three blocks under an attention mask: every token gets -100 towards the [SOS] tokens except an [SOS] token towards
/// itself, the [SOS] tokens get -100 towards the class token, and towards the patch tokens they get the attention bias
/// (max-pooled to CLIP's grid). The [SOS] tokens after <c>ln_post</c> and the projection, L2-normalized, are each
/// mask's CLIP embedding; its class logits are the cosine to every class's text embedding and to a learned background
/// embedding, times the logit scale.</para>
/// <para><b>Inference.</b> <c>sum_q softmax(logits_q)[c] * sigmoid(mask_q)</c> with the masks resized to the image.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class SanNetwork<T> : ILayerAliasOwner<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "SAN");

    /// <summary>A timm ViT block (<c>Block</c>).</summary>
    internal sealed class SideBlock
    {
        internal SideBlock(LayerNormalizationLayer<T> norm1, DenseLayer<T> qkv, DenseLayer<T> projection, LayerNormalizationLayer<T> norm2,
            DenseLayer<T> fc1, DenseLayer<T> fc2)
        {
            Norm1 = norm1; Qkv = qkv; Projection = projection; Norm2 = norm2; Fc1 = fc1; Fc2 = fc2;
        }

        internal LayerNormalizationLayer<T> Norm1 { get; private set; }
        internal DenseLayer<T> Qkv { get; private set; }
        internal DenseLayer<T> Projection { get; private set; }
        internal LayerNormalizationLayer<T> Norm2 { get; private set; }
        internal DenseLayer<T> Fc1 { get; private set; }
        internal DenseLayer<T> Fc2 { get; private set; }
    }

    /// <summary>SAN's <c>AddFusion</c>: a channels-first LayerNorm and a 1 x 1 convolution.</summary>
    internal sealed class Fusion
    {
        internal Fusion(LayerNormalizationLayer<T> norm, ConvolutionalLayer<T> projection) { Norm = norm; Projection = projection; }

        internal LayerNormalizationLayer<T> Norm { get; private set; }
        internal ConvolutionalLayer<T> Projection { get; private set; }
    }

    /// <summary>The decoded masks <c>[B, Q, h, w]</c> and attention biases <c>[B, heads, Q, h, w]</c> of one side output.</summary>
    internal sealed record Decoded(Tensor<T> Masks, Tensor<T> AttentionBias);

    /// <summary>Builds the network; its layers are appended through <paramref name="factory"/>.</summary>
    internal SanNetwork(OpenVocabLayerFactory<T> factory, SanConfiguration configuration, int textDim)
    {
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.SideWidth % c.SideHeads != 0) throw new ArgumentException("The side adapter width must divide by its heads.", nameof(configuration));
        if (c.FeatureLastLayer < 1 || c.FeatureLastLayer >= c.Clip.Layers)
            throw new ArgumentException("The recognition head needs at least one CLIP block after the feature extractor.", nameof(configuration));
        if (c.FusionMap.Any(f => f.Clip < 0 || f.Clip > c.FeatureLastLayer || f.Side < 0 || f.Side > c.SideDepth))
            throw new ArgumentException("Every fusion must read an extracted CLIP output into an existing side block.", nameof(configuration));
        if (c.DeepSupervision.Length == 0 || c.DeepSupervision.Any(i => i < 1 || i > c.SideDepth))
            throw new ArgumentException("The decoded side outputs must name side blocks.", nameof(configuration));
        if (c.ImageHeight % c.SidePatchSize != 0 || c.ImageWidth % c.SidePatchSize != 0)
            throw new ArgumentException("The image size must be a multiple of the side adapter's patch.", nameof(configuration));
        Configuration = c;
        _constructionEngine = factory.Engine;
        if (textDim != c.Clip.OutputDim) throw new ArgumentException("The CLIP projection must map to the text embedding width.", nameof(textDim));

        Clip = new ClipVisionTransformer<T>(factory, c.Clip);

        int d = c.SideWidth, grid = (c.ImageHeight / c.SidePatchSize) * (c.ImageWidth / c.SidePatchSize);
        SidePatchEmbedding = factory.Conv(3, d, c.SidePatchSize, c.SidePatchSize, 0);
        SidePositions = factory.Table(grid * d, factory.Normal(0.02));
        for (int i = 0; i < c.SideDepth; i++)
        {
            SideBlocks.Add(new SideBlock(factory.LayerNorm(d, 1e-6), factory.Linear(d, 3 * d), factory.Linear(d, d),
                factory.LayerNorm(d, 1e-6), factory.Linear(d, 4 * d), factory.Linear(4 * d, d)));
        }
        QueryEmbedding = factory.Table(c.Queries * d, factory.Normal(0.02));
        QueryPositions = factory.Table(c.Queries * d, factory.Normal(0.02));
        foreach (var _ in c.FusionMap)
            Fusions.Add(new Fusion(factory.LayerNorm(c.Clip.Width, 1e-6), factory.Conv(c.Clip.Width, d, 1)));

        int e = c.DecoderChannels, heads = c.Clip.Heads;
        DenseLayer<T>[] Mlp(int outputs)
            => Enumerable.Range(0, c.DecoderLayers).Select(i => factory.Linear(i == 0 ? d : e, i == c.DecoderLayers - 1 ? outputs : e)).ToArray();
        ConvolutionalLayer<T>[] ConvMlp(int outputs)
            => Enumerable.Range(0, c.DecoderLayers).Select(i => factory.Conv(i == 0 ? d : e, i == c.DecoderLayers - 1 ? outputs : e, 1)).ToArray();
        QueryMlp.AddRange(Mlp(e));
        PixelMlp.AddRange(ConvMlp(e));
        AttentionMlp.AddRange(ConvMlp(e * heads));
        BiasScaling = factory.Linear(1, 1);
        BackgroundEmbedding = factory.Table(textDim, factory.Normal(1.0 / Math.Sqrt(textDim)));
    }

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal SanConfiguration Configuration { get; }

    internal ClipVisionTransformer<T> Clip { get; }

    internal ConvolutionalLayer<T> SidePatchEmbedding { get; private set; }

    internal BiasFreeLinearLayer<T> SidePositions { get; private set; }

    internal List<SideBlock> SideBlocks { get; } = new();

    internal BiasFreeLinearLayer<T> QueryEmbedding { get; private set; }

    internal BiasFreeLinearLayer<T> QueryPositions { get; private set; }

    internal List<Fusion> Fusions { get; } = new();

    internal List<DenseLayer<T>> QueryMlp { get; } = new();

    internal List<ConvolutionalLayer<T>> PixelMlp { get; } = new();

    internal List<ConvolutionalLayer<T>> AttentionMlp { get; } = new();

    internal DenseLayer<T> BiasScaling { get; private set; }

    internal BiasFreeLinearLayer<T> BackgroundEmbedding { get; private set; }

    /// <summary>The side adapter, fusion, mask decoder and background embedding's parameters (8,219,058 + 512 at the
    /// paper's configuration); the model adds the CLIP tower's.</summary>
    internal static long AdapterParameterCount(SanConfiguration c, int textDim)
    {
        long d = c.SideWidth, grid = (c.ImageHeight / c.SidePatchSize) * (long)(c.ImageWidth / c.SidePatchSize), e = c.DecoderChannels, w = c.Clip.Width;
        long block = 2 * d + (d * 3 * d + 3 * d) + (d * d + d) + 2 * d + (d * 4 * d + 4 * d) + (4 * d * d + d);
        long total = 3 * d * c.SidePatchSize * c.SidePatchSize + d + grid * d + c.SideDepth * block + 2 * c.Queries * d;
        total += c.FusionMap.Length * (2 * w + w * d + d);
        long Mlp(long outputs)
        {
            long sum = 0;
            for (int i = 0; i < c.DecoderLayers; i++)
            {
                long inputs = i == 0 ? d : e, outs = i == c.DecoderLayers - 1 ? outputs : e;
                sum += inputs * outs + outs;
            }
            return sum;
        }
        total += Mlp(e) + Mlp(e) + Mlp(e * c.Clip.Heads) + 2 + textDim;
        return total;
    }

    /// <summary>
    /// Loads the network from a SAN checkpoint's state dict (MendelXu/SAN): <c>clip_visual_extractor.</c> (the CLIP stem
    /// and the first <c>FEATURE_LAST_LAYER_IDX</c> blocks), <c>clip_rec_head.</c> (the remaining blocks, renumbered from
    /// 0, <c>ln_post</c> and <c>proj</c>), <c>side_adapter_network.</c> (the timm ViT without its class token, the
    /// queries, the fusion layers and the mask decoder) and <c>ov_classifier.bg_embed</c>.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        int f = c.FeatureLastLayer;
        Clip.LoadTorchWeights(source, "clip_visual_extractor.",
            i => i < f ? $"clip_visual_extractor.resblocks.{i}." : $"clip_rec_head.resblocks.{i - f}.", "clip_rec_head.", packedProjection: true);

        const string side = "side_adapter_network.";
        const string vit = side + "vit_model.";
        int d = c.SideWidth, grid = (c.ImageHeight / c.SidePatchSize) * (c.ImageWidth / c.SidePatchSize);
        TorchParameters.Conv2d(SidePatchEmbedding, source, vit + "patch_embed.proj.weight", new[] { d, 3, c.SidePatchSize, c.SidePatchSize },
            vit + "patch_embed.proj.bias");
        TorchParameters.Linear(SidePositions, 1, grid * d, source, vit + "pos_embed", new[] { 1, grid, d });
        for (int i = 0; i < SideBlocks.Count; i++)
        {
            var b = SideBlocks[i];
            string p = $"{vit}blocks.{i}.";
            TorchParameters.LayerNorm(_engine, b.Norm1, source, p + "norm1.weight", p + "norm1.bias");
            TorchParameters.Linear(_engine, b.Qkv, d, 3 * d, source, p + "attn.qkv.weight", p + "attn.qkv.bias");
            TorchParameters.Linear(_engine, b.Projection, d, d, source, p + "attn.proj.weight", p + "attn.proj.bias");
            TorchParameters.LayerNorm(_engine, b.Norm2, source, p + "norm2.weight", p + "norm2.bias");
            TorchParameters.Linear(_engine, b.Fc1, d, 4 * d, source, p + "mlp.fc1.weight", p + "mlp.fc1.bias");
            TorchParameters.Linear(_engine, b.Fc2, 4 * d, d, source, p + "mlp.fc2.weight", p + "mlp.fc2.bias");
        }
        TorchParameters.Linear(QueryEmbedding, 1, c.Queries * d, source, side + "query_embed", new[] { 1, c.Queries, d });
        TorchParameters.Linear(QueryPositions, 1, c.Queries * d, source, side + "query_pos_embed", new[] { 1, c.Queries, d });
        int width = c.Clip.Width;
        for (int i = 0; i < Fusions.Count; i++)
        {
            string p = $"{side}fusion_layers.layer_{c.FusionMap[i].Side}.input_proj.";
            TorchParameters.LayerNorm(_engine, Fusions[i].Norm, source, p + "0.weight", p + "0.bias");
            TorchParameters.Conv2d(Fusions[i].Projection, source, p + "1.weight", new[] { d, width, 1, 1 }, p + "1.bias");
        }

        const string decoder = side + "mask_decoder.";
        int e = c.DecoderChannels, layers = c.DecoderLayers;
        int Inputs(int i) => i == 0 ? d : e;
        for (int i = 0; i < layers; i++)
        {
            int outputs = e, attention = i == layers - 1 ? e * c.Clip.Heads : e;
            TorchParameters.Linear(_engine, QueryMlp[i], Inputs(i), outputs, source, $"{decoder}query_mlp.layers.{i}.weight", $"{decoder}query_mlp.layers.{i}.bias");
            TorchParameters.Conv2d(PixelMlp[i], source, $"{decoder}pix_mlp.layers.{i}.weight", new[] { outputs, Inputs(i), 1, 1 },
                $"{decoder}pix_mlp.layers.{i}.bias");
            TorchParameters.Conv2d(AttentionMlp[i], source, $"{decoder}attn_mlp.layers.{i}.weight", new[] { attention, Inputs(i), 1, 1 },
                $"{decoder}attn_mlp.layers.{i}.bias");
        }
        TorchParameters.Linear(_engine, BiasScaling, 1, 1, source, decoder + "bias_scaling.weight", decoder + "bias_scaling.bias");
        int textDim = c.Clip.OutputDim;
        TorchParameters.Linear(BackgroundEmbedding, 1, textDim, source, "ov_classifier.bg_embed", new[] { 1, textDim });
    }

    /// <summary>
    /// The decoded side outputs (masks and attention biases), in the order of <see cref="SanConfiguration.DeepSupervision"/>,
    /// with each one's class logits <c>[B, Q, K + 1]</c> against <paramref name="text"/> (normalized <c>[K, D]</c>);
    /// <paramref name="all"/> decodes every supervised output, otherwise only the last.
    /// </summary>
    internal List<(Tensor<T> Masks, Tensor<T> ClassLogits)> Forward(Tensor<T> images, Tensor<T> text, T logitScale, bool all)
    {
        var engine = AiDotNetEngine.Current;
        var c = Configuration;
        int b = images.Shape[0], height = images.Shape[2], width = images.Shape[3];
        int clipHeight = (int)Math.Floor(height * c.ClipResolution), clipWidth = (int)Math.Floor(width * c.ClipResolution);
        var clipInput = OpenVocabOps.Resize(images, clipHeight, clipWidth);

        // CLIP's feature extractor: outputs 0..FeatureLastLayer.
        var (tokens, gh, gw) = Clip.Embed(clipInput);
        var clipOutputs = new List<Tensor<T>> { tokens };
        for (int i = 0; i < c.FeatureLastLayer; i++)
        {
            tokens = Clip.RunBlock(i, tokens);
            clipOutputs.Add(tokens);
        }

        var sides = SideFeatures(images, clipOutputs, gh, gw);
        if (!all) sides = sides.Skip(sides.Count - 1).ToList();
        var classifier = Classifier(text, logitScale);
        var results = new List<(Tensor<T>, Tensor<T>)>();
        foreach (var (query, map) in sides)
        {
            var decoded = Decode(query, map);
            var embeddings = Recognize(clipOutputs[c.FeatureLastLayer], gh, gw, decoded.AttentionBias);       // [B, Q, D]
            var logits = engine.TensorMatMul(engine.Reshape(embeddings, new[] { b * c.Queries, embeddings.Shape[2] }),
                engine.TensorPermute(classifier, new[] { 1, 0 }));
            results.Add((decoded.Masks, engine.Reshape(logits, new[] { b, c.Queries, classifier.Shape[0] })));
        }
        return results;
    }

    /// <summary>The classifier rows: the class text embeddings and the learned background embedding, normalized and
    /// scaled, <c>[K + 1, D]</c>.</summary>
    private Tensor<T> Classifier(Tensor<T> text, T logitScale)
    {
        var engine = AiDotNetEngine.Current;
        int d = text.Shape[1];
        var rows = engine.TensorConcatenate(new[] { text, OpenVocabOps.Table(BackgroundEmbedding, 1, d) }, 0);
        return engine.TensorMultiplyScalar(OpenVocabOps.Normalize(rows, 1), logitScale);
    }

    /// <summary>The side adapter: every supervised block's queries <c>[B, Q, d]</c> and patch map <c>[B, d, h, w]</c>.</summary>
    private List<(Tensor<T> Query, Tensor<T> Map)> SideFeatures(Tensor<T> images, List<Tensor<T>> clipOutputs, int clipHeight, int clipWidth)
    {
        var engine = AiDotNetEngine.Current;
        var c = Configuration;
        int b = images.Shape[0], d = c.SideWidth, q = c.Queries;
        var map = SidePatchEmbedding.Forward(images);
        int h = map.Shape[2], w = map.Shape[3], l = h * w;
        var patches = engine.TensorPermute(engine.Reshape(map, new[] { b, d, l }), new[] { 0, 2, 1 });

        int gh = c.ImageHeight / c.SidePatchSize, gw = c.ImageWidth / c.SidePatchSize;
        var position = OpenVocabOps.Table(SidePositions, gh * gw, d);
        if (h != gh || w != gw)
        {
            var image = engine.Reshape(engine.TensorPermute(position, new[] { 1, 0 }), new[] { 1, d, gh, gw });
            var resized = engine.Interpolate(image, new[] { h, w }, InterpolateMode.Bicubic, false);
            position = engine.TensorPermute(engine.Reshape(resized, new[] { d, l }), new[] { 1, 0 });
        }
        var positions = engine.Reshape(engine.TensorConcatenate(new[] { OpenVocabOps.Table(QueryPositions, q, d), position }, 0),
            new[] { 1, q + l, d });
        var queries = engine.TensorBroadcastTo(OpenVocabOps.Table(QueryEmbedding, 1, q, d), new[] { b, q, d });
        var x = OpenVocabOps.AddBroadcast(engine.TensorConcatenate(new[] { queries, patches }, 1), positions);
        x = Fuse(0, x, clipOutputs, clipHeight, clipWidth, h, w);
        var outputs = new List<(Tensor<T>, Tensor<T>)>();
        for (int i = 1; i <= c.SideDepth; i++)
        {
            x = RunSideBlock(SideBlocks[i - 1], x);
            x = Fuse(i, x, clipOutputs, clipHeight, clipWidth, h, w);
            if (c.DeepSupervision.Contains(i))
            {
                var query = engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { b, q, d });
                var patchTokens = engine.TensorSlice(x, new[] { 0, q, 0 }, new[] { b, l, d });
                outputs.Add((query, engine.Reshape(engine.TensorPermute(patchTokens, new[] { 0, 2, 1 }), new[] { b, d, h, w })));
            }
            if (i < c.SideDepth) x = OpenVocabOps.AddBroadcast(x, positions);
        }
        return outputs;
    }

    private Tensor<T> Fuse(int sideIndex, Tensor<T> x, List<Tensor<T>> clipOutputs, int clipHeight, int clipWidth, int h, int w)
    {
        var c = Configuration;
        int which = Array.FindIndex(c.FusionMap, f => f.Side == sideIndex);
        if (which < 0) return x;
        var engine = AiDotNetEngine.Current;
        int b = x.Shape[0], q = c.Queries, d = c.SideWidth, l = h * w, width = c.Clip.Width;
        var tokens = clipOutputs[c.FusionMap[which].Clip];
        var patches = engine.TensorSlice(tokens, new[] { 0, 1, 0 }, new[] { b, clipHeight * clipWidth, width });
        var clipMap = engine.Reshape(engine.TensorPermute(patches, new[] { 0, 2, 1 }), new[] { b, width, clipHeight, clipWidth });
        var fusion = Fusions[which];
        var projected = OpenVocabOps.Resize(fusion.Projection.Forward(OpenVocabOps.Channels(fusion.Norm, clipMap)), h, w);
        var add = engine.TensorPermute(engine.Reshape(projected, new[] { b, d, l }), new[] { 0, 2, 1 });
        var queries = engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { b, q, d });
        var patchTokens = engine.TensorAdd(engine.TensorSlice(x, new[] { 0, q, 0 }, new[] { b, l, d }), add);
        return engine.TensorConcatenate(new[] { queries, patchTokens }, 1);
    }

    private Tensor<T> RunSideBlock(SideBlock block, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        int b = x.Shape[0], n = x.Shape[1], d = x.Shape[2];
        var qkv = OpenVocabOps.Rows(block.Qkv, OpenVocabOps.Rows(block.Norm1, x));                        // [B, N, 3d]
        var q = engine.TensorSlice(qkv, new[] { 0, 0, 0 }, new[] { b, n, d });
        var k = engine.TensorSlice(qkv, new[] { 0, 0, d }, new[] { b, n, d });
        var v = engine.TensorSlice(qkv, new[] { 0, 0, 2 * d }, new[] { b, n, d });
        x = engine.TensorAdd(x, OpenVocabOps.Rows(block.Projection, OpenVocabOps.Attention(q, k, v, Configuration.SideHeads)));
        var h = OpenVocabOps.Rows(block.Fc2, OpenVocabOps.Gelu(OpenVocabOps.Rows(block.Fc1, OpenVocabOps.Rows(block.Norm2, x))));
        return engine.TensorAdd(x, h);
    }

    /// <summary>SAN's <c>MLPMaskDecoder</c>.</summary>
    private Decoded Decode(Tensor<T> query, Tensor<T> map)
    {
        var engine = AiDotNetEngine.Current;
        var c = Configuration;
        int b = query.Shape[0], q = query.Shape[1], h = map.Shape[2], w = map.Shape[3], e = c.DecoderChannels, heads = c.Clip.Heads;
        var queryEmbedding = query;
        for (int i = 0; i < QueryMlp.Count; i++)
        {
            queryEmbedding = OpenVocabOps.Rows(QueryMlp[i], queryEmbedding);
            if (i < QueryMlp.Count - 1) queryEmbedding = engine.ReLU(queryEmbedding);
        }
        Tensor<T> ConvMlp(List<ConvolutionalLayer<T>> layers)
        {
            var x = map;
            for (int i = 0; i < layers.Count; i++)
            {
                x = layers[i].Forward(x);
                if (i < layers.Count - 1) x = engine.ReLU(x);
            }
            return x;
        }
        var pixels = engine.Reshape(ConvMlp(PixelMlp), new[] { b, e, h * w });
        var masks = engine.Reshape(engine.BatchMatMul(queryEmbedding, pixels), new[] { b, q, h, w });
        // attn: [B, heads * e, h, w] -> [B, heads, e, hw]; bias[b, n] = query [Q, e] x attn[n] [e, hw].
        var attention = engine.Reshape(ConvMlp(AttentionMlp), new[] { b * heads, e, h * w });
        var perHeadQuery = engine.Reshape(engine.TensorBroadcastTo(engine.Reshape(queryEmbedding, new[] { b, 1, q, e }), new[] { b, heads, q, e }),
            new[] { b * heads, q, e });
        var bias = engine.BatchMatMul(perHeadQuery, attention);                                                 // [B * heads, Q, hw]
        bias = engine.Reshape(OpenVocabOps.Rows(BiasScaling, engine.Reshape(bias, new[] { b * heads * q * h * w, 1 })),
            new[] { b, heads, q, h, w });
        return new Decoded(masks, bias);
    }

    /// <summary>SAN's <c>RecWithAttnbiasHead</c> (<c>sos_token_format = cls_token</c>, no cross attention, max-pooled
    /// biases): the normalized mask embeddings <c>[B, Q, D]</c>.</summary>
    private Tensor<T> Recognize(Tensor<T> clipTokens, int gh, int gw, Tensor<T> attentionBias)
    {
        var engine = AiDotNetEngine.Current;
        var c = Configuration;
        int b = clipTokens.Shape[0], width = c.Clip.Width, q = c.Queries, heads = c.Clip.Heads, l = gh * gw, n = q + 1 + l;
        var cls = engine.TensorSlice(clipTokens, new[] { 0, 0, 0 }, new[] { b, 1, width });
        var sos = engine.TensorBroadcastTo(cls, new[] { b, q, width });
        var x = engine.TensorConcatenate(new[] { sos, clipTokens }, 1);                                         // [B, Q + 1 + L, W]

        // The bias, max-pooled from the side grid to CLIP's (adaptive_max_pool2d).
        int sh = attentionBias.Shape[3], sw = attentionBias.Shape[4];
        var maps = engine.Reshape(attentionBias, new[] { b, heads * q, sh, sw });
        if (sh != gh || sw != gw) maps = AdaptiveMaxPool(maps, gh, gw);
        var patchBias = engine.Reshape(maps, new[] { b * heads, q, l });

        // The fixed part of the mask: -100 towards the [SOS] columns except the diagonal, and [SOS] -> class token.
        var fixedMask = new T[n * n];
        var minus = NumOps.FromDouble(-100.0);
        for (int r = 0; r < n; r++)
            for (int col = 0; col < q; col++) fixedMask[r * n + col] = r == col ? NumOps.Zero : minus;
        for (int r = 0; r < q; r++) fixedMask[r * n + q] = minus;
        var fixedTensor = new Tensor<T>(new[] { 1, n, n }, new Vector<T>(fixedMask));
        var sosRows = engine.TensorConcatenate(new[]
        {
            engine.TensorBroadcastTo(engine.TensorSlice(fixedTensor, new[] { 0, 0, 0 }, new[] { 1, q, q + 1 }), new[] { b * heads, q, q + 1 }),
            patchBias,
        }, 2);                                                                                                   // [B * heads, Q, N]
        var otherRows = engine.TensorBroadcastTo(engine.TensorSlice(fixedTensor, new[] { 0, q, 0 }, new[] { 1, n - q, n }), new[] { b * heads, n - q, n });
        var mask = engine.TensorConcatenate(new[] { sosRows, otherRows }, 1);

        for (int i = c.FeatureLastLayer; i < c.Clip.Layers; i++) x = Clip.RunBlock(i, x, mask);
        var tokens = engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { b, q, width });
        return OpenVocabOps.Normalize(Clip.Head(tokens), 2);
    }

    // F.adaptive_max_pool2d: output cell (i, j) takes the max over rows floor(i H / h) .. ceil((i + 1) H / h).
    private static Tensor<T> AdaptiveMaxPool(Tensor<T> x, int height, int width)
    {
        var engine = AiDotNetEngine.Current;
        int inH = x.Shape[2], inW = x.Shape[3];
        if (inH % height == 0 && inW % width == 0 && inH / height == inW / width)
            return engine.MaxPool2D(x, inH / height, inH / height, 0);
        var rows = new List<Tensor<T>>();
        for (int i = 0; i < height; i++)
        {
            int r0 = i * inH / height, r1 = ((i + 1) * inH + height - 1) / height;
            var cells = new List<Tensor<T>>();
            for (int j = 0; j < width; j++)
            {
                int c0 = j * inW / width, c1 = ((j + 1) * inW + width - 1) / width;
                var window = engine.TensorSlice(x, new[] { 0, 0, r0, c0 }, new[] { x.Shape[0], x.Shape[1], r1 - r0, c1 - c0 });
                cells.Add(engine.ReduceMax(engine.Reshape(window, new[] { x.Shape[0], x.Shape[1], (r1 - r0) * (c1 - c0) }), new[] { 2 }, true, out _));
            }
            rows.Add(engine.TensorConcatenate(cells.ToArray(), 2));
        }
        return engine.Reshape(engine.TensorConcatenate(rows.ToArray(), 2), new[] { x.Shape[0], x.Shape[1], height, width });
    }
}
