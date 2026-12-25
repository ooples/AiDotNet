using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>The CLIP image transformer's configuration (OpenAI CLIP ViT-B/16 by default).</summary>
internal sealed record ClipVisionTransformerConfiguration
{
    /// <summary>The patch side (16).</summary>
    public int PatchSize { get; init; } = 16;

    /// <summary>The transformer width (768).</summary>
    public int Width { get; init; } = 768;

    /// <summary>The number of residual attention blocks (12).</summary>
    public int Layers { get; init; } = 12;

    /// <summary>The attention heads (12, width / 64).</summary>
    public int Heads { get; init; } = 12;

    /// <summary>The joint image-text embedding width the projection maps to (512).</summary>
    public int OutputDim { get; init; } = 512;

    /// <summary>The side of the patch grid the positional embedding is learned for (224 / 16 = 14).</summary>
    public int PositionGrid { get; init; } = 14;
}

/// <summary>
/// The image tower of CLIP (Radford et al. 2021) in the layout of OpenAI's <c>VisionTransformer</c> (and open_clip's,
/// which SAN loads): a bias-free patch convolution, a class embedding, a positional embedding (resized bicubically to
/// other grids), <c>ln_pre</c>, pre-norm residual attention blocks with QuickGELU MLPs, <c>ln_post</c> and a bias-free
/// projection.
/// </summary>
/// <remarks>
/// <para>SAN and CAT-Seg both run this tower: SAN splits it into a feature extractor (the first blocks) and a recognition
/// head that reruns the last blocks with mask-attention-biased query tokens; CAT-Seg takes dense embeddings from its
/// last block's value path (<see cref="DenseBlock"/>) and the patch tokens of two intermediate blocks.</para>
/// <para>The attention's packed <c>in_proj</c> is held as separate query, key and value projections (CAT-Seg fine-tunes
/// the query and value weights only).</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ClipVisionTransformer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>A residual attention block (<c>ResidualAttentionBlock</c>).</summary>
    internal sealed class Block
    {
        internal Block(LayerNormalizationLayer<T> norm1, DenseLayer<T> query, DenseLayer<T> key, DenseLayer<T> value, DenseLayer<T> output,
            LayerNormalizationLayer<T> norm2, DenseLayer<T> fc, DenseLayer<T> projection)
        {
            Norm1 = norm1; Query = query; Key = key; Value = value; Output = output; Norm2 = norm2; Fc = fc; Projection = projection;
        }

        internal LayerNormalizationLayer<T> Norm1 { get; private set; }
        internal DenseLayer<T> Query { get; private set; }
        internal DenseLayer<T> Key { get; private set; }
        internal DenseLayer<T> Value { get; private set; }
        internal DenseLayer<T> Output { get; private set; }
        internal LayerNormalizationLayer<T> Norm2 { get; private set; }
        internal DenseLayer<T> Fc { get; private set; }
        internal DenseLayer<T> Projection { get; private set; }
    }

    internal ClipVisionTransformer(OpenVocabLayerFactory<T> factory, ClipVisionTransformerConfiguration configuration)
    {
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.Width % c.Heads != 0) throw new ArgumentException("The CLIP width must divide by its head count.", nameof(configuration));
        if (c.Layers < 1 || c.PatchSize < 1 || c.PositionGrid < 1 || c.OutputDim < 1)
            throw new ArgumentException("The CLIP tower needs at least one block and positive sizes.", nameof(configuration));
        Configuration = c;
        _constructionEngine = factory.Engine;
        int w = c.Width;
        double scale = 1.0 / Math.Sqrt(w);
        PatchEmbedding = factory.Conv(3, w, c.PatchSize, c.PatchSize, 0, bias: false);
        ClassEmbedding = factory.Table(w, factory.Normal(scale));
        PositionalEmbedding = factory.Table((c.PositionGrid * c.PositionGrid + 1) * w, factory.Normal(scale));
        PreNorm = factory.LayerNorm(w, 1e-5);
        for (int i = 0; i < c.Layers; i++)
        {
            var norm1 = factory.LayerNorm(w, 1e-5);
            var q = factory.Linear(w, w);
            var k = factory.Linear(w, w);
            var v = factory.Linear(w, w);
            var o = factory.Linear(w, w);
            var norm2 = factory.LayerNorm(w, 1e-5);
            var fc = factory.Linear(w, 4 * w);
            var proj = factory.Linear(4 * w, w);
            Blocks.Add(new Block(norm1, q, k, v, o, norm2, fc, proj));
        }
        PostNorm = factory.LayerNorm(w, 1e-5);
        Projection = factory.LinearWithoutBias(w, c.OutputDim, scale);
    }

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal ClipVisionTransformerConfiguration Configuration { get; }

    internal ConvolutionalLayer<T> PatchEmbedding { get; private set; }

    internal BiasFreeLinearLayer<T> ClassEmbedding { get; private set; }

    internal BiasFreeLinearLayer<T> PositionalEmbedding { get; private set; }

    internal LayerNormalizationLayer<T> PreNorm { get; private set; }

    internal List<Block> Blocks { get; } = new();

    internal LayerNormalizationLayer<T> PostNorm { get; private set; }

    internal BiasFreeLinearLayer<T> Projection { get; private set; }

    /// <summary>The parameters this tower holds for <paramref name="c"/> (OpenAI ViT-B/16: 86,192,640).</summary>
    internal static long ParameterCount(ClipVisionTransformerConfiguration c)
    {
        long w = c.Width;
        long block = 2 * 2 * w + 4 * (w * w + w) + (w * 4 * w + 4 * w) + (4 * w * w + w);
        return 3L * w * c.PatchSize * c.PatchSize + w + (c.PositionGrid * (long)c.PositionGrid + 1) * w + 2 * w
            + c.Layers * block + 2 * w + w * c.OutputDim;
    }

    /// <summary>
    /// The class token and patch tokens of <c>[B, 3, H, W]</c> images after the positional embedding and <c>ln_pre</c>,
    /// <c>[B, 1 + h w, width]</c>, with the patch grid size.
    /// </summary>
    internal (Tensor<T> Tokens, int GridHeight, int GridWidth) Embed(Tensor<T> images)
    {
        var engine = AiDotNetEngine.Current;
        var c = Configuration;
        int b = images.Shape[0], w = c.Width;
        var map = PatchEmbedding.Forward(images);                                                    // [B, W, h, w]
        int gh = map.Shape[2], gw = map.Shape[3];
        var patches = engine.TensorPermute(engine.Reshape(map, new[] { b, w, gh * gw }), new[] { 0, 2, 1 });
        var cls = engine.TensorBroadcastTo(OpenVocabOps.Table(ClassEmbedding, 1, 1, w), new[] { b, 1, w });
        var tokens = engine.TensorConcatenate(new[] { cls, patches }, 1);
        var position = Positions(gh, gw);
        tokens = OpenVocabOps.AddBroadcast(tokens, engine.Reshape(position, new[] { 1, 1 + gh * gw, w }));
        return (OpenVocabOps.Rows(PreNorm, tokens), gh, gw);
    }

    /// <summary>The positional embedding <c>[1 + h w, width]</c>, its grid resized bicubically when it differs.</summary>
    internal Tensor<T> Positions(int gridHeight, int gridWidth)
    {
        var engine = AiDotNetEngine.Current;
        var c = Configuration;
        int g = c.PositionGrid, w = c.Width;
        var table = OpenVocabOps.Table(PositionalEmbedding, 1 + g * g, w);
        if (gridHeight == g && gridWidth == g) return table;
        var cls = engine.TensorSlice(table, new[] { 0, 0 }, new[] { 1, w });
        var grid = engine.TensorSlice(table, new[] { 1, 0 }, new[] { g * g, w });
        var image = engine.Reshape(engine.TensorPermute(grid, new[] { 1, 0 }), new[] { 1, w, g, g });
        var resized = engine.Interpolate(image, new[] { gridHeight, gridWidth }, InterpolateMode.Bicubic, false);
        var rows = engine.TensorPermute(engine.Reshape(resized, new[] { w, gridHeight * gridWidth }), new[] { 1, 0 });
        return engine.TensorConcatenate(new[] { cls, rows }, 0);
    }

    /// <summary>Block <paramref name="index"/> on tokens <c>[B, L, width]</c>, with an optional additive attention mask
    /// <c>[B * heads, L, L]</c>.</summary>
    internal Tensor<T> RunBlock(int index, Tensor<T> x, Tensor<T>? attentionBias = null)
    {
        var engine = AiDotNetEngine.Current;
        var block = Blocks[index];
        var y = OpenVocabOps.Rows(block.Norm1, x);
        var attended = OpenVocabOps.Attention(OpenVocabOps.Rows(block.Query, y), OpenVocabOps.Rows(block.Key, y),
            OpenVocabOps.Rows(block.Value, y), Configuration.Heads, attentionBias);
        x = engine.TensorAdd(x, OpenVocabOps.Rows(block.Output, attended));
        return engine.TensorAdd(x, Mlp(block, x));
    }

    /// <summary>
    /// CAT-Seg's <c>forward_dense</c> of the last block: the value path through the output projection, plus the class
    /// token, then the MLP residual: <c>v = W_o (W_v LN_1(x) + b_v) + b_o + x_cls; v + MLP(LN_2(v))</c>.
    /// </summary>
    internal Tensor<T> DenseBlock(int index, Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var block = Blocks[index];
        int b = x.Shape[0], l = x.Shape[1], w = x.Shape[2];
        var y = OpenVocabOps.Rows(block.Norm1, x);
        var v = OpenVocabOps.Rows(block.Output, OpenVocabOps.Rows(block.Value, y));
        var cls = engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { b, 1, w });
        v = engine.TensorAdd(v, engine.TensorBroadcastTo(cls, new[] { b, l, w }));
        return engine.TensorAdd(v, Mlp(block, v));
    }

    private static Tensor<T> Mlp(Block block, Tensor<T> x)
        => OpenVocabOps.Rows(block.Projection, OpenVocabOps.QuickGelu(OpenVocabOps.Rows(block.Fc, OpenVocabOps.Rows(block.Norm2, x))));

    /// <summary>Every layer of the tower.</summary>
    internal IEnumerable<LayerBase<T>> AllLayers()
    {
        yield return PatchEmbedding;
        yield return ClassEmbedding;
        yield return PositionalEmbedding;
        yield return PreNorm;
        foreach (var b in Blocks)
        {
            yield return b.Norm1; yield return b.Query; yield return b.Key; yield return b.Value; yield return b.Output;
            yield return b.Norm2; yield return b.Fc; yield return b.Projection;
        }
        yield return PostNorm;
        yield return Projection;
    }

    /// <summary>
    /// Loads the tower from a PyTorch state dict in the layout of OpenAI's <c>VisionTransformer</c>:
    /// <paramref name="stem"/> prefixes <c>conv1</c>, <c>class_embedding</c>, <c>positional_embedding</c> and
    /// <c>ln_pre</c>; <paramref name="block"/> gives block i's prefix (<c>ln_1</c>, <c>attn</c>, <c>ln_2</c>,
    /// <c>mlp.c_fc</c>, <c>mlp.c_proj</c>); <paramref name="head"/> prefixes <c>ln_post</c> and <c>proj</c>.
    /// </summary>
    /// <remarks>
    /// OpenAI's and open_clip's <c>nn.MultiheadAttention</c> (SAN) store the packed <c>in_proj_weight</c>
    /// (<paramref name="packedProjection"/>); CAT-Seg's attention keeps <c>q_proj_weight</c>, <c>k_proj_weight</c> and
    /// <c>v_proj_weight</c> apart. Both store the packed <c>in_proj_bias</c>.
    /// </remarks>
    internal void LoadTorchWeights(TorchTensorSource source, string stem, Func<int, string> block, string head, bool packedProjection)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (block is null) throw new ArgumentNullException(nameof(block));
        var c = Configuration;
        int w = c.Width, rows = c.PositionGrid * c.PositionGrid + 1;
        TorchParameters.Conv2d(PatchEmbedding, source, stem + "conv1.weight", new[] { w, 3, c.PatchSize, c.PatchSize }, null);
        TorchParameters.Linear(ClassEmbedding, 1, w, source, stem + "class_embedding", new[] { w });
        TorchParameters.Linear(PositionalEmbedding, 1, rows * w, source, stem + "positional_embedding", new[] { rows, w });
        TorchParameters.LayerNorm(_engine, PreNorm, source, stem + "ln_pre.weight", stem + "ln_pre.bias");
        string[] names = { "q", "k", "v" };
        for (int i = 0; i < Blocks.Count; i++)
        {
            var b = Blocks[i];
            string p = block(i);
            TorchParameters.LayerNorm(_engine, b.Norm1, source, p + "ln_1.weight", p + "ln_1.bias");
            double[] bias = source.Read(p + "attn.in_proj_bias", new[] { 3 * w });
            double[] packed = packedProjection ? source.Read(p + "attn.in_proj_weight", new[] { 3 * w, w }) : Array.Empty<double>();
            var projections = new[] { b.Query, b.Key, b.Value };
            for (int j = 0; j < 3; j++)
            {
                double[] weight = packedProjection
                    ? packed.Skip(j * w * w).Take(w * w).ToArray()
                    : source.Read(p + "attn." + names[j] + "_proj_weight", new[] { w, w });
                TorchParameters.Linear(_engine, projections[j], w, w, weight, bias.Skip(j * w).Take(w).ToArray());
            }
            TorchParameters.Linear(_engine, b.Output, w, w, source, p + "attn.out_proj.weight", p + "attn.out_proj.bias");
            TorchParameters.LayerNorm(_engine, b.Norm2, source, p + "ln_2.weight", p + "ln_2.bias");
            TorchParameters.Linear(_engine, b.Fc, w, 4 * w, source, p + "mlp.c_fc.weight", p + "mlp.c_fc.bias");
            TorchParameters.Linear(_engine, b.Projection, 4 * w, w, source, p + "mlp.c_proj.weight", p + "mlp.c_proj.bias");
        }
        TorchParameters.LayerNorm(_engine, PostNorm, source, head + "ln_post.weight", head + "ln_post.bias");
        // proj is a [width, output] parameter applied as x @ proj: the layer's own [in, out] layout.
        TorchParameters.Parameters(Projection, source, head + "proj", new[] { w, c.OutputDim });
    }

    /// <summary><c>ln_post</c> then the projection, on tokens <c>[..., width]</c>.</summary>
    internal Tensor<T> Head(Tensor<T> tokens) => OpenVocabOps.Rows(Projection, OpenVocabOps.Rows(PostNorm, tokens));
}
