using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// The sizes of an EoMT network (tue-mps/eomt <c>models/eomt.py</c> over <c>models/vit.py</c>; defaults are the paper's
/// main model: DINOv2 ViT-L with 4 registers on 16-pixel patches at 640×640, 200 queries, the last 4 blocks see the
/// queries, COCO panoptic's 133 classes).
/// </summary>
internal sealed record EoMTConfiguration
{
    public int ImageHeight { get; init; } = 640;
    public int ImageWidth { get; init; } = 640;
    public int Channels { get; init; } = 3;
    public int PatchSize { get; init; } = 16;
    public int EmbedDim { get; init; } = 1024;
    public int Depth { get; init; } = 24;
    public int Heads { get; init; } = 16;
    public double MlpRatio { get; init; } = 4.0;

    /// <summary>DINOv2's register tokens (the <c>_reg4</c> backbones).</summary>
    public int RegisterTokens { get; init; } = 4;

    /// <summary>The learned queries (<c>num_q</c>, 200 for panoptic and instance segmentation).</summary>
    public int Queries { get; init; } = 200;

    /// <summary>The classes, without the no-object class the class head adds.</summary>
    public int Classes { get; init; } = 133;

    /// <summary>The last blocks that process the queries with the patch tokens (<c>num_blocks</c>, L2: 3 for ViT-S/B, 4
    /// for ViT-L).</summary>
    public int QueryBlocks { get; init; } = 4;

    /// <summary>LayerScale's initial value (DINOv2's 1e-5).</summary>
    public double LayerScaleInit { get; init; } = 1e-5;

    /// <summary>ImageNet's mean and std on 0..1 pixels (<c>models/vit.py</c>).</summary>
    public double[] PixelMean { get; init; } = { 0.485, 0.456, 0.406 };
    public double[] PixelStd { get; init; } = { 0.229, 0.224, 0.225 };

    public int GridHeight => ImageHeight / PatchSize;
    public int GridWidth => ImageWidth / PatchSize;
    public int MlpDim => (int)(EmbedDim * MlpRatio);

    /// <summary><c>max(1, int(log2(patch)) - 2)</c> ScaleBlocks bring the patch grid to stride 4 (two for 16-pixel
    /// patches).</summary>
    public int UpscaleBlocks
    {
        get
        {
            int log = 0;
            for (int p = PatchSize; p > 1; p >>= 1) log++;
            return Math.Max(1, log - 2);
        }
    }

    /// <summary>
    /// This configuration reduced by <paramref name="scale"/> (tests): the ViT width narrows and its blocks and query blocks
    /// shorten (the query blocks stay among the blocks); the head count, patch size and registers stay.
    /// </summary>
    public EoMTConfiguration Scaled(AiDotNet.ComputerVision.Segmentation.Common.ArchitectureScale scale) => this with
    {
        EmbedDim = scale.Narrow(EmbedDim),
        Depth = scale.Shallow(Depth),
        QueryBlocks = Math.Min(scale.Shallow(QueryBlocks), scale.Shallow(Depth)),
    };

    /// <summary>The published DINOv2 sizes with EoMT's L2 for each (the official <c>configs/dinov2/coco/panoptic</c>).</summary>
    public static EoMTConfiguration For(EoMTModelSize size) => size switch
    {
        EoMTModelSize.Small => new EoMTConfiguration { EmbedDim = 384, Depth = 12, Heads = 6, QueryBlocks = 3 },
        EoMTModelSize.Base => new EoMTConfiguration { EmbedDim = 768, Depth = 12, Heads = 12, QueryBlocks = 3 },
        EoMTModelSize.Large => new EoMTConfiguration(),
        _ => throw new NotSupportedException($"EoMT size {size} is not supported."),
    };
}

/// <summary>One EoMT prediction: mask logits <c>[B, Q, H/4, W/4]</c> and class logits <c>[B, Q, K + 1]</c> (no-object
/// last).</summary>
internal sealed record EoMTPrediction<T>(Tensor<T> MaskLogits, Tensor<T> ClassLogits);

/// <summary>
/// EoMT, the Encoder-only Mask Transformer (Kerssies et al., CVPR 2025, "Your ViT is Secretly an Image Segmentation
/// Model"), as the official code builds it (tue-mps/eomt <c>models/eomt.py</c>, <c>models/scale_block.py</c>, with timm's
/// DINOv2 ViT).
/// </summary>
/// <remarks>
/// <para><b>Encoder:</b> a plain ViT: a 16-pixel patch projection, an absolute position table on the patches, a class
/// token and four register tokens before them, and pre-norm blocks (LayerNorm, multi-head attention, LayerScale; LayerNorm,
/// GELU MLP, LayerScale) with a final LayerNorm.</para>
/// <para><b>Queries:</b> before the last L2 blocks, learned queries are prepended to the tokens, so those blocks process
/// queries and patches jointly. Before each of those blocks (training only) the current tokens are decoded by the mask
/// module and the queries' attention to the patch tokens is masked to their predicted masks; each query's mask is dropped
/// with the probability <c>1 - p</c>, where <c>p</c> is annealed from 1 to 0 during training, so inference runs unmasked
/// and only the final prediction is needed.</para>
/// <para><b>Mask module:</b> class logits from a linear layer on each query (K + 1 classes); mask logits from a 3-layer
/// GELU MLP on each query dotted with the patch tokens upscaled to stride 4 by ScaleBlocks (a 2×2 transposed convolution,
/// GELU, a 3×3 depthwise convolution and a channel LayerNorm).</para>
/// </remarks>
internal sealed class EoMTNetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public EoMTNetwork(IEngine engine, List<LayerBase<T>> layers, EoMTConfiguration configuration)
    {
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        if (c.EmbedDim % c.Heads != 0) throw new ArgumentException("The ViT width must divide by its head count.");
        if (c.QueryBlocks < 1 || c.QueryBlocks > c.Depth) throw new ArgumentException("The query blocks must be among the ViT's blocks.");
        if (c.GridHeight < 1 || c.GridWidth < 1) throw new ArgumentException("The image must hold at least one patch.");
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        LayerBase<T> OwnBase(LayerBase<T> layer) => Own(layer);
        DenseLayer<T> Linear(int outputs) => Own(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        BiasFreeLinearLayer<T> Values(int count) => Own(new BiasFreeLinearLayer<T>(1, count));
        LayerNormalizationLayer<T> Norm(int dim) => Own(new LayerNormalizationLayer<T>(dim, 1e-6));
        int d = c.EmbedDim;

        PatchProjection = Own(ConvolutionalLayer<T>.WithInputDepth(c.Channels, d, c.PatchSize, c.PatchSize, padding: 0,
            initializationStrategy: new Initialization.ZeroInitializationStrategy<T>()));
        ClassToken = Values(d);
        RegisterTokens = c.RegisterTokens > 0 ? Values(c.RegisterTokens * d) : null;
        PositionTable = Values(c.GridHeight * c.GridWidth * d);
        for (int i = 0; i < c.Depth; i++)
            Blocks.Add(new Block(Norm(d), Linear(3 * d), Linear(d), Values(d), Norm(d), Linear(c.MlpDim), Linear(d), Values(d)));
        FinalNorm = Norm(d);
        QueryTable = Values(c.Queries * d);
        ClassHead = Linear(c.Classes + 1);
        MaskHead = new[] { Linear(d), Linear(d), Linear(d) };
        for (int i = 0; i < c.UpscaleBlocks; i++)
            Upscale.Add(new ScaleBlock(new TransposedConvolution2x2<T>(engine, OwnBase, d, d),
                Own(ConvolutionalLayer<T>.WithInputDepth(d, d, 3, 1, padding: 1, groups: d,
                    initializationStrategy: new Initialization.ZeroInitializationStrategy<T>(), biasMode: BiasMode.Never)),
                Norm(d)));
    }

    /// <summary>A pre-norm ViT block with LayerScale.</summary>
    internal sealed record Block(LayerNormalizationLayer<T> Norm1, DenseLayer<T> Qkv, DenseLayer<T> Projection,
        BiasFreeLinearLayer<T> Scale1, LayerNormalizationLayer<T> Norm2, DenseLayer<T> Mlp1, DenseLayer<T> Mlp2,
        BiasFreeLinearLayer<T> Scale2);

    /// <summary>EoMT's ScaleBlock: 2×2 transposed convolution, GELU, 3×3 depthwise convolution, channel LayerNorm.</summary>
    internal sealed record ScaleBlock(TransposedConvolution2x2<T> Up, ConvolutionalLayer<T> Depthwise, LayerNormalizationLayer<T> Norm);

    public EoMTConfiguration Configuration { get; }
    public ConvolutionalLayer<T> PatchProjection { get; }
    public BiasFreeLinearLayer<T> ClassToken { get; }
    public BiasFreeLinearLayer<T>? RegisterTokens { get; }
    public BiasFreeLinearLayer<T> PositionTable { get; }
    public List<Block> Blocks { get; } = new();
    public LayerNormalizationLayer<T> FinalNorm { get; }
    public BiasFreeLinearLayer<T> QueryTable { get; }
    public DenseLayer<T> ClassHead { get; }
    public DenseLayer<T>[] MaskHead { get; }
    public List<ScaleBlock> Upscale { get; } = new();

    /// <summary>The tokens before the patches (the class token and the registers).</summary>
    private int PrefixTokens => 1 + Configuration.RegisterTokens;

    // ------------------------------------------------------------------ helpers

    private Tensor<T> Value(BiasFreeLinearLayer<T> holder)
        => holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    private Tensor<T> ChannelNorm(LayerNormalizationLayer<T> norm, Tensor<T> x)
        => _engine.TensorPermute(Rows(norm, _engine.TensorPermute(x, new[] { 0, 2, 3, 1 })), new[] { 0, 3, 1, 2 });

    private Tensor<T> Gelu(Tensor<T> x) => ActivationHelper.ExactGelu(x, _engine);

    /// <summary>A per-channel vector <c>[D]</c> broadcast over <c>[B, N, D]</c>.</summary>
    private Tensor<T> Scale(BiasFreeLinearLayer<T> holder, Tensor<T> x)
        => _engine.TensorMultiply(x, _engine.TensorBroadcastTo(_engine.Reshape(Value(holder), new[] { 1, 1, x.Shape[2] }), x.Shape.ToArray()));

    // ------------------------------------------------------------------ forward

    /// <summary>
    /// Runs EoMT on images <c>[B, C, H, W]</c> with pixel values in 0..1 (the official forward's <c>imgs / 255</c>).
    /// With <paramref name="maskProbabilities"/> (one per query block, the annealed <c>attn_mask_probs</c>), the
    /// training forward: every query block is preceded by a prediction that masks the queries' attention, and those
    /// predictions come before the final one (deep supervision). Without, inference: unmasked, the final prediction only.
    /// </summary>
    public List<EoMTPrediction<T>> Forward(Tensor<T> images, double[]? maskProbabilities = null, Random? random = null)
    {
        var c = Configuration;
        if (images.Rank != 4 || images.Shape[1] != c.Channels)
            throw new ArgumentException($"EoMT takes images [B, {c.Channels}, H, W].", nameof(images));
        if (maskProbabilities is not null && maskProbabilities.Length != c.QueryBlocks)
            throw new ArgumentException("Give one attention-mask probability per query block.", nameof(maskProbabilities));
        int b = images.Shape[0], ch = c.Channels, d = c.EmbedDim;
        var mean = new Tensor<double>(Enumerable.Range(0, ch).Select(i => c.PixelMean[i % c.PixelMean.Length]).ToArray(), new[] { 1, ch, 1, 1 }).Cast<T>();
        var scale = new Tensor<double>(Enumerable.Range(0, ch).Select(i => 1.0 / c.PixelStd[i % c.PixelStd.Length]).ToArray(), new[] { 1, ch, 1, 1 }).Cast<T>();
        var shape = images.Shape.ToArray();
        var x = _engine.TensorMultiply(_engine.TensorSubtract(images, _engine.TensorBroadcastTo(mean, shape)), _engine.TensorBroadcastTo(scale, shape));
        var patches = PatchProjection.Forward(x);                                                          // [B, D, gh, gw]
        int gh = patches.Shape[2], gw = patches.Shape[3];
        var tokens = _engine.Reshape(_engine.TensorPermute(patches, new[] { 0, 2, 3, 1 }), new[] { b, gh * gw, d });
        tokens = _engine.TensorAdd(tokens, _engine.TensorBroadcastTo(Positions(gh, gw), new[] { b, gh * gw, d }));
        var prefix = new List<Tensor<T>> { _engine.TensorBroadcastTo(_engine.Reshape(Value(ClassToken), new[] { 1, 1, d }), new[] { b, 1, d }) };
        if (RegisterTokens is not null)
            prefix.Add(_engine.TensorBroadcastTo(_engine.Reshape(Value(RegisterTokens), new[] { 1, c.RegisterTokens, d }), new[] { b, c.RegisterTokens, d }));
        prefix.Add(tokens);
        x = _engine.TensorConcatenate(prefix.ToArray(), 1);

        var predictions = new List<EoMTPrediction<T>>();
        int firstQueryBlock = c.Depth - c.QueryBlocks;
        // One fallback source for the whole pass, so the query blocks do not each replay the same draws.
        Random maskRandom = random ?? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0);
        for (int i = 0; i < Blocks.Count; i++)
        {
            if (i == firstQueryBlock)
                x = _engine.TensorConcatenate(new[] { _engine.TensorBroadcastTo(_engine.Reshape(Value(QueryTable), new[] { 1, c.Queries, d }), new[] { b, c.Queries, d }), x }, 1);
            Tensor<T>? blocked = null;
            if (maskProbabilities is not null && i >= firstQueryBlock)
            {
                var prediction = Predict(Rows(FinalNorm, x), gh, gw);
                predictions.Add(prediction);
                blocked = AttentionMask(prediction.MaskLogits, x.Shape[1], gh, gw, maskProbabilities[i - firstQueryBlock], maskRandom);
            }
            x = Run(Blocks[i], x, blocked);
        }
        predictions.Add(Predict(Rows(FinalNorm, x), gh, gw));
        return predictions;
    }

    /// <summary>The position table <c>[1, gh·gw, D]</c>, bicubically resized when the grid is not the configured one
    /// (timm's <c>resample_abs_pos_embed</c>).</summary>
    private Tensor<T> Positions(int gh, int gw)
    {
        var c = Configuration;
        int d = c.EmbedDim, h0 = c.GridHeight, w0 = c.GridWidth;
        var table = Value(PositionTable);
        if (gh == h0 && gw == w0) return _engine.Reshape(table, new[] { 1, gh * gw, d });
        var planes = _engine.TensorPermute(_engine.Reshape(table, new[] { 1, h0, w0, d }), new[] { 0, 3, 1, 2 });
        var resized = SpatialResampling.Apply(_engine, planes, SpatialResampling.Bicubic(h0, gh), SpatialResampling.Bicubic(w0, gw));
        return _engine.Reshape(_engine.TensorPermute(resized, new[] { 0, 2, 3, 1 }), new[] { 1, gh * gw, d });
    }

    private Tensor<T> Run(Block block, Tensor<T> x, Tensor<T>? blocked)
    {
        int d = Configuration.EmbedDim;
        var h = Rows(block.Norm1, x);
        var qkv = Rows(block.Qkv, h);
        int b = x.Shape[0], n = x.Shape[1];
        Tensor<T> Part(int i) => _engine.TensorSlice(qkv, new[] { 0, 0, i * d }, new[] { b, n, d });
        var attended = Common.Mask2FormerTransformerDecoder.Attend(Part(0), Part(1), Part(2), Configuration.Heads, blocked);
        x = _engine.TensorAdd(x, Scale(block.Scale1, Rows(block.Projection, attended)));
        var mlp = Rows(block.Mlp2, Gelu(Rows(block.Mlp1, Rows(block.Norm2, x))));
        return _engine.TensorAdd(x, Scale(block.Scale2, mlp));
    }

    /// <summary>The mask module (<c>EoMT._predict</c>) on normed tokens <c>[B, Q + prefix + gh·gw, D]</c>.</summary>
    private EoMTPrediction<T> Predict(Tensor<T> x, int gh, int gw)
    {
        var c = Configuration;
        int b = x.Shape[0], d = c.EmbedDim, q = c.Queries;
        var queries = _engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { b, q, d });
        var classLogits = Rows(ClassHead, queries);
        var patches = _engine.TensorSlice(x, new[] { 0, q + PrefixTokens, 0 }, new[] { b, gh * gw, d });
        var features = _engine.Reshape(_engine.TensorPermute(patches, new[] { 0, 2, 1 }), new[] { b, d, gh, gw });
        foreach (var block in Upscale)
            features = ChannelNorm(block.Norm, block.Depthwise.Forward(Gelu(block.Up.Forward(features))));
        var embedding = Rows(MaskHead[2], Gelu(Rows(MaskHead[1], Gelu(Rows(MaskHead[0], queries)))));
        int h = features.Shape[2], w = features.Shape[3];
        var masks = _engine.BatchMatMul(embedding, _engine.Reshape(features, new[] { b, d, h * w }));
        return new EoMTPrediction<T>(_engine.Reshape(masks, new[] { b, q, h, w }), classLogits);
    }

    /// <summary>
    /// <c>EoMT._attn_mask</c> as the blocked set <c>[B, N, N]</c> (1 = blocked): a query may not attend to a patch where
    /// its mask logits, bilinearly resized to the patch grid, are not positive; everything else is open; each query's
    /// restriction is lifted with probability <c>1 - <paramref name="probability"/></c>.
    /// </summary>
    private Tensor<T> AttentionMask(Tensor<T> maskLogits, int tokens, int gh, int gw, double probability, Random random)
    {
        var c = Configuration;
        int b = maskLogits.Shape[0], q = c.Queries, start = q + PrefixTokens, cells = gh * gw;
        Tensor<T> resized;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            resized = SpatialResampling.Resize(_engine, _engine.StopGradient(maskLogits), gh, gw);
        var logits = resized.Cast<double>().Contiguous().ToArray();
        var blocked = new double[b * tokens * tokens];
        for (int i = 0; i < b; i++)
            for (int k = 0; k < q; k++)
            {
                if (probability < 1 && random.NextDouble() > probability) continue;
                for (int p = 0; p < cells; p++)
                    if (!(logits[(i * q + k) * cells + p] > 0)) blocked[(i * tokens + k) * tokens + start + p] = 1.0;
            }
        return new Tensor<double>(blocked, new[] { b, tokens, tokens }).Cast<T>();
    }

    // ------------------------------------------------------------------ weights

    /// <summary>
    /// Loads an official EoMT state dict (tue-mps/eomt, the <c>network.</c> module's names): the timm backbone under
    /// <c>encoder.backbone.</c> (<c>patch_embed.proj</c>, <c>cls_token</c>, <c>reg_token</c>, <c>pos_embed</c>,
    /// <c>blocks.i</c> with <c>norm1</c>, <c>attn.qkv</c>, <c>attn.proj</c>, <c>ls1.gamma</c>, <c>norm2</c>,
    /// <c>mlp.fc1</c>, <c>mlp.fc2</c>, <c>ls2.gamma</c>, and <c>norm</c>), then <c>q</c>, <c>class_head</c>,
    /// <c>mask_head.0/2/4</c> and <c>upscale.i.conv1/conv2/norm</c>.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        var c = Configuration;
        int d = c.EmbedDim;
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> norm, string name) => TorchParameters.LayerNorm(_engine, norm, source, $"{name}.weight", $"{name}.bias");
        void Values(BiasFreeLinearLayer<T> holder, string name, int[] shape)
            => TorchParameters.Linear(holder, 1, shape.Aggregate(1, (a, b) => a * b), source, name, shape);
        const string v = "encoder.backbone.";
        TorchParameters.Conv2d(PatchProjection, source, $"{v}patch_embed.proj.weight", new[] { d, c.Channels, c.PatchSize, c.PatchSize }, $"{v}patch_embed.proj.bias");
        Values(ClassToken, $"{v}cls_token", new[] { 1, 1, d });
        if (RegisterTokens is not null) Values(RegisterTokens, $"{v}reg_token", new[] { 1, c.RegisterTokens, d });
        Values(PositionTable, $"{v}pos_embed", new[] { 1, c.GridHeight * c.GridWidth, d });
        for (int i = 0; i < Blocks.Count; i++)
        {
            var blk = Blocks[i];
            string n = $"{v}blocks.{i}";
            Norm(blk.Norm1, $"{n}.norm1");
            Linear(blk.Qkv, $"{n}.attn.qkv", d, 3 * d);
            Linear(blk.Projection, $"{n}.attn.proj", d, d);
            Values(blk.Scale1, $"{n}.ls1.gamma", new[] { d });
            Norm(blk.Norm2, $"{n}.norm2");
            Linear(blk.Mlp1, $"{n}.mlp.fc1", d, c.MlpDim);
            Linear(blk.Mlp2, $"{n}.mlp.fc2", c.MlpDim, d);
            Values(blk.Scale2, $"{n}.ls2.gamma", new[] { d });
        }
        Norm(FinalNorm, $"{v}norm");
        Values(QueryTable, "q.weight", new[] { c.Queries, d });
        Linear(ClassHead, "class_head", d, c.Classes + 1);
        for (int i = 0; i < 3; i++) Linear(MaskHead[i], $"mask_head.{2 * i}", d, d);
        for (int i = 0; i < Upscale.Count; i++)
        {
            Upscale[i].Up.Load(source, $"upscale.{i}.conv1.weight", $"upscale.{i}.conv1.bias");
            TorchParameters.Conv2d(Upscale[i].Depthwise, source, $"upscale.{i}.conv2.weight", new[] { d, 1, 3, 3 }, null);
            Norm(Upscale[i].Norm, $"upscale.{i}.norm");
        }
    }

    /// <summary>
    /// The reference initialization: timm's ViT (<c>init_weights</c>: linear weights truncated N(0, 0.02²) with zero
    /// bias, position table truncated N(0, 0.02²), class and register tokens N(0, 1e-6²), LayerScale 1e-5, LayerNorm 1
    /// and 0, PyTorch's default for the patch projection), and PyTorch's defaults for EoMT's own modules (U(±1/√fan-in)
    /// for the heads and convolutions, N(0, 1) queries, LayerNorm 1 and 0).
    /// </summary>
    public void InitializeLikeReference(Random random)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double TruncatedNormal(double std)
        {
            // timm's trunc_normal_(std): N(0, std²) cut to [−2, 2].
            while (true)
            {
                double value = Normal() * std;
                if (value >= -2 && value <= 2) return value;
            }
        }
        double layerScale = Configuration.LayerScaleInit;
        int fanIn = 1;
        LoadTorchWeights(TorchTensorSource.From((name, shape) =>
        {
            int count = shape.Aggregate(1, (x, y) => x * y);
            var values = new double[count];
            void Fill(Func<double> f) { for (int i = 0; i < count; i++) values[i] = f(); }
            bool backbone = name.StartsWith("encoder.backbone.", StringComparison.Ordinal);
            if (name.Contains("norm"))
            {
                if (name.EndsWith(".weight", StringComparison.Ordinal)) Fill(() => 1.0);
                return values;
            }
            if (name.Contains(".ls1.") || name.Contains(".ls2.")) { Fill(() => layerScale); return values; }
            if (name.EndsWith("cls_token", StringComparison.Ordinal) || name.EndsWith("reg_token", StringComparison.Ordinal)) { Fill(() => 1e-6 * Normal()); return values; }
            if (name.EndsWith("pos_embed", StringComparison.Ordinal)) { Fill(() => TruncatedNormal(0.02)); return values; }
            if (name == "q.weight") { Fill(Normal); return values; }
            if (backbone && !name.Contains("patch_embed"))
            {
                if (shape.Length == 2) Fill(() => TruncatedNormal(0.02));
                return values;
            }
            if (name.EndsWith(".weight", StringComparison.Ordinal))
            {
                // PyTorch's fan-in: in·k·k for a convolution (in per group), in for a linear layer, out·k·k for a
                // transposed convolution's [in, out, k, k] weight.
                fanIn = shape.Length == 2 ? shape[1] : shape[1] * shape[2] * shape[3];
            }
            double bound = 1.0 / Math.Sqrt(fanIn);
            Fill(() => (2 * random.NextDouble() - 1) * bound);
            return values;
        }));
    }
}
