using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Interactive;

/// <summary>SegGPT's network configuration (HuggingFace <c>SegGptConfig</c> defaults: the official SegGPT ViT-L).</summary>
internal sealed record SegGPTConfiguration
{
    /// <summary>The canvas height: the prompt over the query (896).</summary>
    public int ImageHeight { get; init; } = 896;

    /// <summary>The canvas width (448).</summary>
    public int ImageWidth { get; init; } = 448;

    /// <summary>The image and mask channels (3).</summary>
    public int Channels { get; init; } = 3;

    /// <summary>The patch side (16).</summary>
    public int PatchSize { get; init; } = 16;

    /// <summary>The ViT width (1024).</summary>
    public int Hidden { get; init; } = 1024;

    /// <summary>The ViT layers (24).</summary>
    public int Depth { get; init; } = 24;

    /// <summary>The attention heads (16).</summary>
    public int Heads { get; init; } = 16;

    /// <summary>The MLP width (4096).</summary>
    public int MlpDim { get; init; } = 4096;

    /// <summary>The position table's pretraining image size (224).</summary>
    public int PretrainImageSize { get; init; } = 224;

    /// <summary>The layer after which the two streams are averaged (2).</summary>
    public int MergeIndex { get; init; } = 2;

    /// <summary>The layers the decoder reads (5, 11, 17, 23).</summary>
    public int[] IntermediateIndices { get; init; } = { 5, 11, 17, 23 };

    /// <summary>The decoder width (64).</summary>
    public int DecoderHidden { get; init; } = 64;

    /// <summary>The stochastic-depth rate of the last layer (<c>drop_path_rate</c>, 0.1; linear from 0 over the layers).</summary>
    public double DropPath { get; init; } = 0.1;

    /// <summary>The LayerNorm ε (1e-6).</summary>
    public double LayerNormEpsilon { get; init; } = 1e-6;

    /// <summary>The patch grid's rows.</summary>
    public int GridHeight => ImageHeight / PatchSize;

    /// <summary>The patch grid's columns.</summary>
    public int GridWidth => ImageWidth / PatchSize;

    /// <summary>The pretraining position grid's side.</summary>
    public int PretrainGrid => PretrainImageSize / PatchSize;
}

/// <summary>
/// SegGPT (Wang et al., ICCV 2023) as baaivision/Painter's <c>SegGPT</c> and HuggingFace's
/// <c>SegGptForImageSegmentation</c> build it: a plain ViT over two canvases, the images (the prompt image stacked over
/// the query) and the masks (the prompt mask stacked over itself), whose second half of patches is replaced by a mask
/// token so the network paints the query's mask in context.
/// </summary>
/// <remarks>
/// <para>
/// <b>Embeddings.</b> One 16x16 stride-16 convolution embeds both canvases. The mask stream's patches from the middle of
/// the grid on (raster order, <c>bool_masked_pos</c>) become the learned mask token. Each stream adds its segment token
/// (input or prompt), the 224-pixel pretraining position table without its class-token row, bicubically resized
/// (<c>align_corners=False</c>) to the patch grid, and the instance type token. The two streams run as one batch of 2B.
/// </para>
/// <para>
/// <b>Encoder.</b> Pre-norm ViT layers (LayerNorm ε 1e-6, a biased qkv projection, global attention with decomposed
/// relative positions over the patch grid, exact GELU MLP, stochastic depth linear in the layer index). After layer
/// <c>merge_index</c> the two halves of the batch are averaged. The outputs of the intermediate layers, each through the
/// final LayerNorm, are concatenated on channels.
/// </para>
/// <para>
/// <b>Decoder.</b> A linear layer maps each token to a 16x16 patch of 64 channels, unpatchified to <c>[B, 64, H, W]</c>;
/// a 3x3 convolution, a channel LayerNorm, GELU and a 1x1 convolution give the 3-channel canvas whose second half is the
/// query's predicted mask.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class SegGPTNetwork<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "SegGPT");

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    /// <summary>A ViT layer (<c>SegGptLayer</c>).</summary>
    internal sealed record Block(LayerNormalizationLayer<T> NormBefore, DenseLayer<T> Qkv, DenseLayer<T> Projection,
        BiasFreeLinearLayer<T> RelativeHeight, BiasFreeLinearLayer<T> RelativeWidth, LayerNormalizationLayer<T> NormAfter,
        DenseLayer<T> Mlp1, DenseLayer<T> Mlp2, double DropPath);

    /// <summary>Builds the network; its layers are appended to <paramref name="layers"/>.</summary>
    internal SegGPTNetwork(IEngine engine, List<LayerBase<T>> layers, SegGPTConfiguration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.PatchSize <= 0 || c.ImageHeight <= 0 || c.ImageWidth <= 0 || c.ImageHeight % c.PatchSize != 0 || c.ImageWidth % c.PatchSize != 0)
            throw new ArgumentException($"SegGPT needs canvas sides that are positive multiples of the {c.PatchSize}-pixel patch, got {c.ImageHeight}x{c.ImageWidth}.", nameof(configuration));
        if (c.Hidden % c.Heads != 0) throw new ArgumentException("The width must divide by the head count.", nameof(configuration));
        if (c.PretrainImageSize % c.PatchSize != 0) throw new ArgumentException("The pretraining size must be a multiple of the patch.", nameof(configuration));
        if (c.MergeIndex < 0 || c.MergeIndex >= c.Depth) throw new ArgumentException("The merge index must name a layer.", nameof(configuration));
        if (c.IntermediateIndices.Length == 0 || c.IntermediateIndices.Any(i => i <= c.MergeIndex || i >= c.Depth))
            throw new ArgumentException("The intermediate layers must come after the merge index.", nameof(configuration));
        _constructionEngine = engine;
        Configuration = c;

        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        BiasFreeLinearLayer<T> Values(int count) => Add(new BiasFreeLinearLayer<T>(1, count));
        LayerNormalizationLayer<T> Norm(int dim) => Add(new LayerNormalizationLayer<T>(dim, c.LayerNormEpsilon));
        ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, int stride, int padding) => Add(
            ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, stride, padding: padding,
                initializationStrategy: new Initialization.ZeroInitializationStrategy<T>(), biasMode: Enums.BiasMode.Always));

        int d = c.Hidden, hd = d / c.Heads;
        MaskToken = Values(d);
        SegmentTokenInput = Values(d);
        SegmentTokenPrompt = Values(d);
        TypeTokenSemantic = Values(d);
        TypeTokenInstance = Values(d);
        PositionTable = Values(PositionRows * d);
        PatchProjection = Conv(c.Channels, d, c.PatchSize, c.PatchSize, 0);
        for (int i = 0; i < c.Depth; i++)
        {
            // torch.linspace(0, drop_path_rate, num_hidden_layers)[i]
            double dropPath = c.Depth == 1 ? 0.0 : c.DropPath * i / (c.Depth - 1);
            Blocks.Add(new Block(Norm(d), Linear(3 * d), Linear(d), Values((2 * c.GridHeight - 1) * hd), Values((2 * c.GridWidth - 1) * hd),
                Norm(d), Linear(c.MlpDim), Linear(d), dropPath));
        }
        EncoderNorm = Norm(d);
        DecoderEmbed = Linear(c.PatchSize * c.PatchSize * c.DecoderHidden);
        DecoderConv = Conv(c.DecoderHidden, c.DecoderHidden, 3, 1, 1);
        DecoderNorm = Norm(c.DecoderHidden);
        DecoderHead = Conv(c.DecoderHidden, c.Channels, 1, 1, 0);
    }

    /// <summary>The configuration.</summary>
    internal SegGPTConfiguration Configuration { get; }

    /// <summary>The position table's rows: a class token and the pretraining grid.</summary>
    internal int PositionRows => Configuration.PretrainGrid * Configuration.PretrainGrid + 1;

    internal BiasFreeLinearLayer<T> MaskToken { get; }

    internal BiasFreeLinearLayer<T> SegmentTokenInput { get; }

    internal BiasFreeLinearLayer<T> SegmentTokenPrompt { get; }

    /// <summary>The semantic type token: a parameter of the published model that its default (instance) embedding
    /// type does not read.</summary>
    internal BiasFreeLinearLayer<T> TypeTokenSemantic { get; }

    internal BiasFreeLinearLayer<T> TypeTokenInstance { get; }

    internal BiasFreeLinearLayer<T> PositionTable { get; }

    internal ConvolutionalLayer<T> PatchProjection { get; }

    internal List<Block> Blocks { get; } = new();

    internal LayerNormalizationLayer<T> EncoderNorm { get; }

    internal DenseLayer<T> DecoderEmbed { get; }

    internal ConvolutionalLayer<T> DecoderConv { get; }

    internal LayerNormalizationLayer<T> DecoderNorm { get; }

    internal ConvolutionalLayer<T> DecoderHead { get; }

    /// <summary>
    /// The predicted canvas <c>[B, 3, H, W]</c> of an image canvas and a mask canvas, both <c>[B, 3, H, W]</c> at the
    /// configured size. The mask canvas' masked patches (the second half of the grid) are never read.
    /// </summary>
    internal Tensor<T> Forward(Tensor<T> images, Tensor<T> masks, bool training, Random random)
    {
        var c = Configuration;
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (masks is null) throw new ArgumentNullException(nameof(masks));
        int[] expected = { images.Shape[0], c.Channels, c.ImageHeight, c.ImageWidth };
        if (images.Rank != 4 || !images.Shape.ToArray().SequenceEqual(expected))
            throw new ArgumentException($"Expected images [B, {c.Channels}, {c.ImageHeight}, {c.ImageWidth}], got [{string.Join(", ", images.Shape.ToArray())}].", nameof(images));
        if (masks.Rank != 4 || !masks.Shape.ToArray().SequenceEqual(expected))
            throw new ArgumentException($"Expected masks [{string.Join(", ", expected)}], got [{string.Join(", ", masks.Shape.ToArray())}].", nameof(masks));

        int b = images.Shape[0], gh = c.GridHeight, gw = c.GridWidth, d = c.Hidden;
        var full = new[] { b, gh, gw, d };
        // One patch embedding for both streams, as two calls of the same convolution.
        var embedded = ChannelsLast(PatchProjection.Forward(_engine.TensorConcatenate(new[] { images, masks }, 0)));    // [2B, gh, gw, D]
        var input = _engine.TensorSlice(embedded, new[] { 0, 0, 0, 0 }, full);
        var prompt = _engine.TensorSlice(embedded, new[] { b, 0, 0, 0 }, full);

        // prompt * (1 - w) + mask_token * w, w = 1 on the masked (second-half) patches.
        var (keep, masked) = MaskWeights(gh, gw);
        prompt = _engine.TensorAdd(
            _engine.TensorMultiply(prompt, _engine.TensorBroadcastTo(keep, full)),
            _engine.TensorMultiply(Token(MaskToken, full), _engine.TensorBroadcastTo(masked, full)));

        var positions = _engine.TensorBroadcastTo(Positions(), full);
        input = _engine.TensorAdd(input, Token(SegmentTokenInput, full));
        prompt = _engine.TensorAdd(prompt, Token(SegmentTokenPrompt, full));
        input = _engine.TensorAdd(input, positions);
        prompt = _engine.TensorAdd(prompt, positions);
        var type = Token(TypeTokenInstance, full);
        input = _engine.TensorAdd(input, type);
        prompt = _engine.TensorAdd(prompt, type);
        var x = _engine.TensorConcatenate(new[] { input, prompt }, 0);                                           // [2B, gh, gw, D]

        var features = new List<Tensor<T>>();
        for (int i = 0; i < Blocks.Count; i++)
        {
            x = RunBlock(Blocks[i], x, training, random);
            if (i == c.MergeIndex)
            {
                int half = x.Shape[0] / 2;
                var shape = new[] { half, gh, gw, d };
                x = _engine.TensorMultiplyScalar(_engine.TensorAdd(_engine.TensorSlice(x, new[] { 0, 0, 0, 0 }, shape),
                    _engine.TensorSlice(x, new[] { half, 0, 0, 0 }, shape)), NumOps.FromDouble(0.5));
            }
            if (c.IntermediateIndices.Contains(i)) features.Add(Rows(EncoderNorm, x));
        }

        var hidden = features.Count == 1 ? features[0] : _engine.TensorConcatenate(features.ToArray(), 3);       // [B, gh, gw, k·D]
        var patches = Rows(DecoderEmbed, hidden);                                                                // [B, gh, gw, p·p·dh]
        int p = c.PatchSize, dh = c.DecoderHidden;
        // _reshape_hidden_states: [B, gh, gw, p, p, dh] -> [B, dh, gh, p, gw, p] -> [B, dh, H, W].
        var y = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(patches, new[] { b, gh, gw, p, p, dh }), new[] { 0, 5, 1, 3, 2, 4 }),
            new[] { b, dh, gh * p, gw * p });
        y = ChannelNorm(DecoderNorm, DecoderConv.Forward(y));
        return DecoderHead.Forward(Gelu(y));
    }

    /// <summary>The weights <c>[1, gh, gw, 1]</c> that keep a mask-stream patch and that replace it by the mask token:
    /// the first <c>N/2</c> patches (raster order) are kept and the rest masked, HuggingFace's default
    /// <c>bool_masked_pos</c>.</summary>
    [AiDotNet.Attributes.ScalarKernel("Builds the constant patch-mask weights once per grid.")]
    private static (Tensor<T> Keep, Tensor<T> Masked) MaskWeights(int gh, int gw)
    {
        int n = gh * gw, visible = n / 2;
        var keep = new Tensor<T>(new[] { 1, gh, gw, 1 });
        var masked = new Tensor<T>(new[] { 1, gh, gw, 1 });
        for (int i = 0; i < n; i++)
        {
            keep[i] = i < visible ? NumOps.One : NumOps.Zero;
            masked[i] = i < visible ? NumOps.Zero : NumOps.One;
        }
        return (keep, masked);
    }

    /// <summary>Whether canvas pixel <c>(row, column)</c> lies in a masked patch (the loss averages over those).</summary>
    internal static bool IsMaskedPixel(int row, int column, int patchSize, int gridHeight, int gridWidth)
        => row / patchSize * gridWidth + column / patchSize >= gridHeight * gridWidth / 2;

    private Tensor<T> Value(BiasFreeLinearLayer<T> holder)
        => holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));

    private Tensor<T> Token(BiasFreeLinearLayer<T> holder, int[] shape)
        => _engine.TensorBroadcastTo(_engine.Reshape(Value(holder), new[] { 1, 1, 1, shape[3] }), shape);

    /// <summary>The absolute positions <c>[1, gh, gw, D]</c> (<c>interpolate_pos_encoding</c>).</summary>
    private Tensor<T> Positions()
    {
        var c = Configuration;
        int gh = c.GridHeight, gw = c.GridWidth, d = c.Hidden, p = c.PretrainGrid;
        var grid = _engine.TensorSlice(_engine.Reshape(Value(PositionTable), new[] { p * p + 1, d }), new[] { 1, 0 }, new[] { p * p, d });
        if (p == gh && p == gw) return _engine.Reshape(grid, new[] { 1, gh, gw, d });
        // F.interpolate(mode="bicubic", align_corners=False) of the [D, p, p] planes to [D, gh, gw].
        var planes = _engine.TensorPermute(_engine.Reshape(grid, new[] { 1, p, p, d }), new[] { 0, 3, 1, 2 });
        return ChannelsLast(SpatialResampling.Apply(_engine, planes, SpatialResampling.Bicubic(p, gh), SpatialResampling.Bicubic(p, gw)));
    }

    private Tensor<T> RunBlock(Block block, Tensor<T> x, bool training, Random random)
    {
        x = _engine.TensorAdd(x, DropPath(Attend(block, Rows(block.NormBefore, x)), block.DropPath, training, random));
        var h = Rows(block.Mlp2, Gelu(Rows(block.Mlp1, Rows(block.NormAfter, x))));
        return _engine.TensorAdd(x, DropPath(h, block.DropPath, training, random));
    }

    private Tensor<T> DropPath(Tensor<T> x, double rate, bool training, Random random)
    {
        if (!training || rate <= 0) return x;
        // A per-sample draw; a compiled training plan redraws it on every replay.
        var mask = AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(new[] { x.Shape[0], 1, 1, 1 }, random, rate);
        return _engine.TensorMultiply(x, _engine.TensorBroadcastTo(mask, x.Shape.ToArray()));
    }

    /// <summary>Global multi-head attention over a <c>[N, gh, gw, D]</c> grid with decomposed relative positions.</summary>
    private Tensor<T> Attend(Block block, Tensor<T> x)
    {
        var projected = Rows(block.Qkv, x);
        int n = x.Shape[0], gh = x.Shape[1], gw = x.Shape[2], d = x.Shape[3], heads = Configuration.Heads, hd = d / heads, tokens = gh * gw;
        var qkv = _engine.Reshape(projected, new[] { n, tokens, 3, heads, hd });
        qkv = _engine.Reshape(_engine.TensorPermute(qkv, new[] { 2, 0, 3, 1, 4 }), new[] { 3, n * heads, tokens, hd });
        Tensor<T> Part(int i) => _engine.Reshape(_engine.TensorSlice(qkv, new[] { i, 0, 0, 0 }, new[] { 1, n * heads, tokens, hd }),
            new[] { n * heads, tokens, hd });
        var q = Part(0);
        var k = Part(1);
        var v = Part(2);
        var scores = _engine.BatchMatMul(_engine.TensorMultiplyScalar(q, NumOps.FromDouble(1.0 / Math.Sqrt(hd))), _engine.TensorPermute(k, new[] { 0, 2, 1 }));
        scores = _engine.TensorAdd(scores, RelativeBias(block, q, n * heads, gh, gw, hd));
        var context = _engine.BatchMatMul(_engine.Softmax(scores, axis: 2), v);                                   // [N·h, T, hd]
        context = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(context, new[] { n, heads, gh, gw, hd }), new[] { 0, 2, 3, 1, 4 }),
            new[] { n, gh, gw, d });
        return Rows(block.Projection, context);
    }

    /// <summary>The decomposed relative-position terms (MViTv2) <c>[N·h, T, T]</c> of a rectangular grid:
    /// rel_h[b, i, j, k] = q[b, i, j]·R_h[i, k] and rel_w[b, i, j, l] = q[b, i, j]·R_w[j, l].</summary>
    private Tensor<T> RelativeBias(Block block, Tensor<T> q, int batch, int gh, int gw, int hd)
    {
        var rh = RelativeTable(block.RelativeHeight, gh, hd);                                                     // [gh, gh, hd]
        var rw = RelativeTable(block.RelativeWidth, gw, hd);                                                      // [gw, gw, hd]
        var qGrid = _engine.Reshape(q, new[] { batch, gh, gw, hd });
        var relH = _engine.BatchMatMul(
            _engine.Reshape(_engine.TensorPermute(qGrid, new[] { 1, 0, 2, 3 }), new[] { gh, batch * gw, hd }),
            _engine.TensorPermute(rh, new[] { 0, 2, 1 }));                                                        // [i, b·j, k]
        relH = _engine.TensorPermute(_engine.Reshape(relH, new[] { gh, batch, gw, gh }), new[] { 1, 0, 2, 3 });   // [b, i, j, k]
        var relW = _engine.BatchMatMul(
            _engine.Reshape(_engine.TensorPermute(qGrid, new[] { 2, 0, 1, 3 }), new[] { gw, batch * gh, hd }),
            _engine.TensorPermute(rw, new[] { 0, 2, 1 }));                                                        // [j, b·i, l]
        relW = _engine.TensorPermute(_engine.Reshape(relW, new[] { gw, batch, gh, gw }), new[] { 1, 2, 0, 3 });   // [b, i, j, l]
        var full = new[] { batch, gh, gw, gh, gw };
        var bias = _engine.TensorAdd(
            _engine.TensorBroadcastTo(_engine.Reshape(relH, new[] { batch, gh, gw, gh, 1 }), full),
            _engine.TensorBroadcastTo(_engine.Reshape(relW, new[] { batch, gh, gw, 1, gw }), full));
        return _engine.Reshape(bias, new[] { batch, gh * gw, gh * gw });
    }

    /// <summary><c>get_rel_pos</c> for equal query and key sizes (the table is sized from the grid, so no resize): row
    /// <c>q − k + S − 1</c> of the table, as <c>[S, S, hd]</c>, through a constant selection so gradients reach it.</summary>
    private Tensor<T> RelativeTable(BiasFreeLinearLayer<T> holder, int s, int hd)
    {
        int rows = 2 * s - 1;
        var table = _engine.Reshape(Value(holder), new[] { rows, hd });
        var ones = new double[s * s * rows];
        for (int q = 0; q < s; q++)
            for (int k = 0; k < s; k++) ones[(q * s + k) * rows + q - k + s - 1] = 1.0;
        var select = new Tensor<double>(ones, new[] { s * s, rows }).Cast<T>();
        return _engine.Reshape(_engine.TensorMatMul(select, table), new[] { s, s, hd });
    }

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    /// <summary>A LayerNorm over the channel axis of <c>[B, C, H, W]</c> (<c>SegGptLayerNorm</c>, channels_first).</summary>
    private Tensor<T> ChannelNorm(LayerNormalizationLayer<T> norm, Tensor<T> x)
        => _engine.TensorPermute(Rows(norm, ChannelsLast(x)), new[] { 0, 3, 1, 2 });

    private Tensor<T> ChannelsLast(Tensor<T> x) => _engine.TensorPermute(x, new[] { 0, 2, 3, 1 });

    private Tensor<T> Gelu(Tensor<T> x) => ActivationHelper.ExactGelu(x, _engine);

    /// <summary>
    /// Sizes every layer and sets HuggingFace's <c>_init_weights</c> values: linear and convolution weights, the position
    /// and relative-position tables N(0, 0.02²) (its truncation at ±2 never binds), the five tokens N(0, 0.02²), biases
    /// zero, LayerNorms one and zero.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One-time weight initialization from host random draws.")]
    internal void Initialize(Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        const double std = 0.02;
        var c = Configuration;
        double Draw() => std * Gaussian(random);
        static double Zero() => 0.0;
        void Holder(BiasFreeLinearLayer<T> holder, int count) => TorchParameters.Linear(holder, 1, count, Draw);
        void Dense(DenseLayer<T> layer, int inputs, int outputs) => TorchParameters.Linear(_engine, layer, inputs, outputs, Draw, Zero);
        void Convolution(ConvolutionalLayer<T> conv)
        {
            conv.MaterializeParameters();
            var filters = conv.GetFilters();
            var span = filters.AsWritableSpan();
            for (int i = 0; i < span.Length; i++) span[i] = NumOps.FromDouble(Draw());
            filters.IncrementVersion();
            _engine.InvalidatePersistentTensor(filters);
            var biases = conv.GetBiases();
            if (biases is not null)
            {
                biases.AsWritableSpan().Fill(NumOps.Zero);
                biases.IncrementVersion();
                _engine.InvalidatePersistentTensor(biases);
            }
        }

        int d = c.Hidden, hd = d / c.Heads;
        foreach (var token in new[] { MaskToken, SegmentTokenInput, SegmentTokenPrompt, TypeTokenSemantic, TypeTokenInstance }) Holder(token, d);
        Holder(PositionTable, PositionRows * d);
        Convolution(PatchProjection);
        foreach (var block in Blocks)
        {
            Holder(block.RelativeHeight, (2 * c.GridHeight - 1) * hd);
            Holder(block.RelativeWidth, (2 * c.GridWidth - 1) * hd);
            Dense(block.Qkv, d, 3 * d);
            Dense(block.Projection, d, d);
            Dense(block.Mlp1, d, c.MlpDim);
            Dense(block.Mlp2, c.MlpDim, d);
        }
        Dense(DecoderEmbed, d * c.IntermediateIndices.Length, c.PatchSize * c.PatchSize * c.DecoderHidden);
        Convolution(DecoderConv);
        Convolution(DecoderHead);
    }

    private static double Gaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    /// <summary>Loads a HuggingFace <c>SegGptForImageSegmentation</c> state dict (official checkpoint names converted by
    /// <c>convert_seggpt_to_hf.py</c>).</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        int d = c.Hidden, hd = d / c.Heads, p = c.PatchSize;
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> norm, string name) => TorchParameters.LayerNorm(_engine, norm, source, $"{name}.weight", $"{name}.bias");
        void Values(BiasFreeLinearLayer<T> holder, string name, int[] shape)
            => TorchParameters.Linear(holder, 1, shape.Aggregate(1, (a, b) => a * b), source, name, shape);

        const string e = "model.embeddings.";
        Values(MaskToken, e + "mask_token", new[] { 1, 1, 1, d });
        Values(SegmentTokenInput, e + "segment_token_input", new[] { 1, 1, 1, d });
        Values(SegmentTokenPrompt, e + "segment_token_prompt", new[] { 1, 1, 1, d });
        Values(TypeTokenSemantic, e + "type_token_semantic", new[] { 1, 1, 1, d });
        Values(TypeTokenInstance, e + "type_token_instance", new[] { 1, 1, 1, d });
        Values(PositionTable, e + "position_embeddings", new[] { 1, PositionRows, d });
        TorchParameters.Conv2d(PatchProjection, source, e + "patch_embeddings.projection.weight", new[] { d, c.Channels, p, p },
            e + "patch_embeddings.projection.bias");
        for (int i = 0; i < Blocks.Count; i++)
        {
            var b = Blocks[i];
            string n = $"model.encoder.layers.{i}.";
            Values(b.RelativeHeight, n + "attention.rel_pos_h", new[] { 2 * c.GridHeight - 1, hd });
            Values(b.RelativeWidth, n + "attention.rel_pos_w", new[] { 2 * c.GridWidth - 1, hd });
            Linear(b.Qkv, n + "attention.qkv", d, 3 * d);
            Linear(b.Projection, n + "attention.proj", d, d);
            Linear(b.Mlp1, n + "mlp.lin1", d, c.MlpDim);
            Linear(b.Mlp2, n + "mlp.lin2", c.MlpDim, d);
            Norm(b.NormBefore, n + "layernorm_before");
            Norm(b.NormAfter, n + "layernorm_after");
        }
        Norm(EncoderNorm, "model.encoder.layernorm");
        Linear(DecoderEmbed, "decoder.decoder_embed", d * c.IntermediateIndices.Length, p * p * c.DecoderHidden);
        TorchParameters.Conv2d(DecoderConv, source, "decoder.decoder_pred.conv.weight", new[] { c.DecoderHidden, c.DecoderHidden, 3, 3 },
            "decoder.decoder_pred.conv.bias");
        Norm(DecoderNorm, "decoder.decoder_pred.layernorm");
        TorchParameters.Conv2d(DecoderHead, source, "decoder.decoder_pred.head.weight", new[] { c.Channels, c.DecoderHidden, 1, 1 },
            "decoder.decoder_pred.head.bias");
    }
}
