using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>The image encoders a Segment Anything model can be built on.</summary>
internal enum SamEncoderKind
{
    /// <summary>SAM's ViT (facebookresearch/segment-anything <c>ImageEncoderViT</c>): windowed and global attention with
    /// decomposed relative positions. SAM, MedSAM and SlimSAM (whose pruned ViT only narrows the widths).</summary>
    ViT,

    /// <summary>EfficientSAM's plain ViT (yformer/EfficientSAM <c>ImageEncoderViT</c>): global attention everywhere, no
    /// relative positions, and the 224-pixel pretraining position table (with its class token) bicubically resized.</summary>
    PlainViT,

    /// <summary>MobileSAM's TinyViT (ChaoningZhang/MobileSAM <c>tiny_vit_sam.TinyViT</c>).</summary>
    TinyViT,

    /// <summary>EdgeSAM's RepViT (chongzhou96/EdgeSAM <c>rep_vit.RepViT</c> with <c>fuse=True</c>), or RepViT-SAM's
    /// (THU-MIG/RepViT <c>sam/repvit_sam/modeling/repvit.py</c>), as <see cref="RepViTConfiguration"/> selects.</summary>
    RepViT,

    /// <summary>Open-Vocabulary SAM's frozen CLIP ResNet and SAM2CLIP transformer neck (HarborYuan/ovsam
    /// <c>OpenCLIPBackbone</c> + <c>MultiLayerTransformerNeck</c>).</summary>
    OvSamClip,
}

/// <summary>TinyViT's stage widths, depths, heads and windows (MobileSAM's <c>build_sam_vit_t</c> defaults).</summary>
internal sealed record TinyViTConfiguration
{
    public int[] EmbedDims { get; init; } = { 64, 128, 160, 320 };
    public int[] Depths { get; init; } = { 2, 2, 6, 2 };
    public int[] Heads { get; init; } = { 2, 4, 5, 10 };
    public int[] WindowSizes { get; init; } = { 7, 7, 14, 7 };
    public double MlpRatio { get; init; } = 4.0;
    public double MbConvExpandRatio { get; init; } = 4.0;
    public int LocalConvSize { get; init; } = 3;
}

/// <summary>One RepViT block of a configuration table: kernel, expansion, output channels, squeeze-and-excitation,
/// the activation flag (GELU either way in the official code) and stride, as the official <c>cfgs</c> rows.</summary>
internal readonly record struct RepViTStage(int Kernel, int Expansion, int Channels, bool SqueezeExcite, bool HardSwish, int Stride);

/// <summary>
/// A RepViT image encoder's table and form: EdgeSAM's by default (the official <c>m1_cfgs</c>, branch-normalized token
/// mixers, and the fusion of the stride-16 and stride-32 stages), or RepViT-SAM's (<see cref="RepViTSam"/>).
/// </summary>
internal sealed record RepViTConfiguration
{
    /// <summary>
    /// RepViT-SAM's encoder (THU-MIG/RepViT <c>sam/repvit_sam/modeling/repvit.py</c>, <c>build_sam_repvit</c>): the
    /// <c>repvit</c> table (RepViT-M2.3's widths 80, 160, 320, 640 over 7, 8, 36 and 3 blocks), RepViT's token mixer
    /// (outer BatchNorm), the last downsampling block's depthwise convolution at stride 1 so the encoder ends at stride
    /// 16, and SAM's neck straight on the last stage (no fusion).
    /// </summary>
    public static RepViTConfiguration RepViTSam(RepViTStage[] stages) => new()
    {
        Stages = stages,
        Form = RepViTTokenMixerForm.OuterNormBiasFree,
        Fuse = false,
        KeepLastDownsampleResolution = true,
    };

    /// <summary>The official RepViT-SAM table (the <c>repvit</c> model's <c>cfgs</c>, RepViT-M2.3's widths and depths).</summary>
    public static readonly RepViTStage[] M2_3 = Stages4(new[] { 80, 160, 320, 640 }, new[] { 7, 8, 36, 3 });

    /// <summary>
    /// A four-stage table in the official tables' pattern: each stage after the first opens with a stride-2 block without
    /// squeeze-and-excitation, its other blocks alternate squeeze-and-excitation on and off starting with on, and its last
    /// block has none; the last two stages carry the (GELU either way) hard-swish flag. With widths 80, 160, 320, 640 and
    /// depths 7, 8, 36, 3 it is the official <c>repvit</c> (M2.3) table row for row.
    /// </summary>
    public static RepViTStage[] Stages4(int[] widths, int[] depths)
    {
        if (widths.Length != 4 || depths.Length != 4) throw new ArgumentException("RepViT has four stages.");
        var rows = new List<RepViTStage>();
        for (int s = 0; s < 4; s++)
        {
            for (int i = 0; i < depths[s]; i++)
            {
                bool opens = s > 0 && i == 0;
                int position = s > 0 ? i : i + 1;
                bool se = !opens && i < depths[s] - 1 && position % 2 == 1;
                rows.Add(new RepViTStage(3, 2, widths[s], se, s >= 2, opens ? 2 : 1));
            }
        }
        return rows.ToArray();
    }

    /// <summary>The official <c>m1_cfgs</c>.</summary>
    public static readonly RepViTStage[] M1 = Table(new[]
    {
        (3, 2, 48, 1, 0, 1), (3, 2, 48, 0, 0, 1), (3, 2, 48, 0, 0, 1),
        (3, 2, 96, 0, 0, 2), (3, 2, 96, 1, 0, 1), (3, 2, 96, 0, 0, 1), (3, 2, 96, 0, 0, 1),
        (3, 2, 192, 0, 1, 2), (3, 2, 192, 1, 1, 1), (3, 2, 192, 0, 1, 1), (3, 2, 192, 1, 1, 1), (3, 2, 192, 0, 1, 1),
        (3, 2, 192, 1, 1, 1), (3, 2, 192, 0, 1, 1), (3, 2, 192, 1, 1, 1), (3, 2, 192, 0, 1, 1), (3, 2, 192, 1, 1, 1),
        (3, 2, 192, 0, 1, 1), (3, 2, 192, 1, 1, 1), (3, 2, 192, 0, 1, 1), (3, 2, 192, 1, 1, 1), (3, 2, 192, 0, 1, 1),
        (3, 2, 192, 0, 1, 1),
        (3, 2, 384, 0, 1, 2), (3, 2, 384, 1, 1, 1), (3, 2, 384, 0, 1, 1),
    });

    public RepViTStage[] Stages { get; init; } = M1;

    /// <summary>The width of the two lateral convolutions that fuse the stride-16 and stride-32 stages.</summary>
    public int FuseChannels { get; init; } = 256;

    /// <summary>The blocks' token-mixer form (EdgeSAM: branch-normalized).</summary>
    public RepViTTokenMixerForm Form { get; init; } = RepViTTokenMixerForm.BranchNorm;

    /// <summary>Whether the stride-16 and upsampled stride-32 stages are fused before the neck (EdgeSAM); otherwise the neck
    /// reads the last stage.</summary>
    public bool Fuse { get; init; } = true;

    /// <summary>Whether the last downsampling block keeps its input resolution (RepViT-SAM).</summary>
    public bool KeepLastDownsampleResolution { get; init; }

    internal static RepViTStage[] Table((int K, int T, int C, int Se, int Hs, int S)[] rows)
        => rows.Select(r => new RepViTStage(r.K, r.T, r.C, r.Se != 0, r.Hs != 0, r.S)).ToArray();

    /// <summary>The official <c>_make_divisible(v, 8)</c>.</summary>
    internal static int MakeDivisible(double v, int divisor = 8)
    {
        int rounded = Math.Max(divisor, (int)(v + divisor / 2.0) / divisor * divisor);
        if (rounded < 0.9 * v) rounded += divisor;
        return rounded;
    }
}

/// <summary>
/// The image encoder of a Segment Anything model: <see cref="Encode"/> maps a preprocessed square batch
/// <c>[B, C, ImageSize, ImageSize]</c> to the embedding <c>[B, OutChannels, ImageSize/16, ImageSize/16]</c>, and every
/// encoder ends in SAM's neck (a 1×1 and a 3×3 convolution without bias, each followed by a channel LayerNorm).
/// </summary>
internal abstract class SamImageEncoder<T>
{
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static readonly Tensor<T> OneScalar = new(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }));
    private readonly IEngine _constructionEngine;
    protected IEngine Engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly Func<LayerBase<T>, LayerBase<T>> _own;

    protected SamImageEncoder(IEngine engine, Func<LayerBase<T>, LayerBase<T>> own, SamConfiguration configuration)
    {
        _constructionEngine = engine;
        _own = own;
        Configuration = configuration;
    }

    /// <summary>The encoder's configuration; structured pruning narrows its widths.</summary>
    public SamConfiguration Configuration { get; protected set; }

    /// <summary>The layers by depth for a layer-wise learning-rate decay: the embeddings, then each block. Empty for an
    /// encoder that is not a ViT.</summary>
    public virtual IReadOnlyList<IReadOnlyList<LayerBase<T>>> DepthGroups => Array.Empty<IReadOnlyList<LayerBase<T>>>();

    /// <summary>The embedding of a preprocessed batch.</summary>
    public abstract Tensor<T> Encode(Tensor<T> preprocessed);

    /// <summary>Loads the encoder's tensors from <paramref name="source"/> (names below <c>image_encoder.</c>).</summary>
    public abstract void Load(TorchTensorSource source);

    // ------------------------------------------------------------------ building blocks

    protected TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T> => (TLayer)_own(layer);

    protected DenseLayer<T> Linear(int outputs) => Own(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));

    protected BiasFreeLinearLayer<T> Values(int count) => Own(new BiasFreeLinearLayer<T>(1, count));

    protected LayerNormalizationLayer<T> Norm(int dim, double epsilon) => Own(new LayerNormalizationLayer<T>(dim, epsilon));

    protected ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, int stride, int padding, bool bias, int groups = 1) => Own(
        ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, stride, padding: padding,
            initializationStrategy: new Initialization.ZeroInitializationStrategy<T>(), groups: groups,
            biasMode: bias ? Enums.BiasMode.Auto : Enums.BiasMode.Never));

    /// <summary>The official <c>Conv2d_BN</c>: a bias-free convolution and a BatchNorm (ε 1e-5).</summary>
    protected ConvBatchNorm ConvBn(int inputs, int outputs, int kernel, int stride, int padding, int groups = 1)
        => new(Conv(inputs, outputs, kernel, stride, padding, bias: false, groups),
            Own(new BatchNormalizationLayer<T>(outputs, 1e-5, 0.9)), inputs / groups, kernel);

    /// <summary>A bias-free convolution followed by a BatchNorm, named <c>c</c> and <c>bn</c> as the official code names them.</summary>
    internal sealed record ConvBatchNorm(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T> Norm, int InputsPerGroup, int Kernel)
    {
        public Tensor<T> Forward(Tensor<T> x) => Norm.Forward(Conv.Forward(x));

        public void Load(TorchTensorSource source, string name)
        {
            TorchParameters.Conv2d(Conv, source, $"{name}.c.weight", new[] { Conv.OutputDepth, InputsPerGroup, Kernel, Kernel }, null);
            TorchParameters.BatchNorm(Norm, source, $"{name}.bn.", Conv.OutputDepth);
        }
    }

    // ------------------------------------------------------------------ tensor helpers

    protected Tensor<T> Value(BiasFreeLinearLayer<T> holder)
        => holder.Forward(OneScalar);

    /// <summary>A layer applied to the last axis of a tensor of any rank.</summary>
    protected Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(Engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return Engine.Reshape(y, shape);
    }

    /// <summary>A LayerNorm over the channel axis of <c>[B, C, H, W]</c> (the official LayerNorm2d).</summary>
    protected Tensor<T> ChannelNorm(LayerNormalizationLayer<T> norm, Tensor<T> x)
        => Engine.TensorPermute(Rows(norm, Engine.TensorPermute(x, new[] { 0, 2, 3, 1 })), new[] { 0, 3, 1, 2 });

    protected Tensor<T> Gelu(Tensor<T> x) => ActivationHelper.ExactGelu(x, Engine);

    /// <summary>[B, H, W, C] → [B, C, H, W].</summary>
    protected Tensor<T> ChannelsFirst(Tensor<T> x) => Engine.TensorPermute(x, new[] { 0, 3, 1, 2 });

    /// <summary>[B, C, H, W] → [B, H, W, C].</summary>
    protected Tensor<T> ChannelsLast(Tensor<T> x) => Engine.TensorPermute(x, new[] { 0, 2, 3, 1 });

    /// <summary>A SAM ViT block (windowed or global attention with decomposed relative positions, then the MLP) on a
    /// <c>[B, g, g, D]</c> grid; the SAM ViT encoder and OVSAM's SAM2CLIP neck run the same block.</summary>
    protected Tensor<T> RunViTBlock(SamViTImageEncoder<T>.EncoderBlock block, Tensor<T> x)
    {
        int b = x.Shape[0], g = x.Shape[1], d = x.Shape[3];
        var h = Rows(block.Norm1, x);
        int padded = g, size = g;
        if (block.Window > 0)
        {
            size = block.Window;
            padded = (g + size - 1) / size * size;
            if (padded > g)
            {
                h = Engine.TensorConcatenate(new[] { h, new Tensor<T>(new[] { b, g, padded - g, d }) }, 2);
                h = Engine.TensorConcatenate(new[] { h, new Tensor<T>(new[] { b, padded - g, padded, d }) }, 1);
            }
            int n = padded / size;
            h = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(h, new[] { b, n, size, n, size, d }), new[] { 0, 1, 3, 2, 4, 5 }),
                new[] { b * n * n, size, size, d });
        }
        h = ViTAttend(block, h);
        if (block.Window > 0)
        {
            int n = padded / size;
            h = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(h, new[] { b, n, n, size, size, d }), new[] { 0, 1, 3, 2, 4, 5 }),
                new[] { b, padded, padded, d });
            if (padded > g) h = Engine.TensorSlice(h, new[] { 0, 0, 0, 0 }, new[] { b, g, g, d });
        }
        x = Engine.TensorAdd(x, h);
        return Engine.TensorAdd(x, Rows(block.Mlp2, Gelu(Rows(block.Mlp1, Rows(block.Norm2, x)))));
    }

    /// <summary>Multi-head attention over a <c>[N, S, S, D]</c> grid with decomposed relative positions.</summary>
    private Tensor<T> ViTAttend(SamViTImageEncoder<T>.EncoderBlock block, Tensor<T> x)
    {
        // The attention width is the projection's (it equals the embedding width until structured pruning narrows the
        // heads).
        var projected = Rows(block.Qkv, x);
        int n = x.Shape[0], s = x.Shape[1], inner = projected.Shape[3] / 3, heads = Configuration.EncoderHeads, hd = inner / heads, tokens = s * s;
        var qkv = Engine.Reshape(projected, new[] { n, tokens, 3, heads, hd });
        qkv = Engine.Reshape(Engine.TensorPermute(qkv, new[] { 2, 0, 3, 1, 4 }), new[] { 3, n * heads, tokens, hd });
        Tensor<T> Part(int i) => Engine.Reshape(Engine.TensorSlice(qkv, new[] { i, 0, 0, 0 }, new[] { 1, n * heads, tokens, hd }),
            new[] { n * heads, tokens, hd });
        var q = Part(0);
        var k = Part(1);
        var v = Part(2);
        var scores = Engine.TensorMultiplyScalar(Engine.TensorMatMul(q, Engine.TensorPermute(k, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        if (block.RelativeHeight is not null && block.RelativeWidth is not null)
            scores = Engine.TensorAdd(scores, ViTRelativeBias(block.RelativeHeight, block.RelativeWidth, q, n * heads, s, hd));
        var context = Engine.TensorMatMul(Engine.Softmax(scores, axis: 2), v);                                 // [N·h, T, hd]
        context = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(context, new[] { n, heads, s, s, hd }), new[] { 0, 2, 3, 1, 4 }),
            new[] { n, s, s, inner });
        return Rows(block.Projection, context);
    }

    /// <summary>The decomposed relative-position terms (MViTv2) <c>[N·h, T, T]</c>: rel_h[b, i, j, k] = q[b, i, j]·R_h[i, k],
    /// rel_w likewise.</summary>
    private Tensor<T> ViTRelativeBias(BiasFreeLinearLayer<T> heightTable, BiasFreeLinearLayer<T> widthTable, Tensor<T> q, int batch, int s, int hd)
    {
        int tokens = s * s;
        var rh = ViTRelativeTable(heightTable, s, hd);                                                          // [S, S, hd]
        var rw = ViTRelativeTable(widthTable, s, hd);
        var qGrid = Engine.Reshape(q, new[] { batch, s, s, hd });
        var relH = Engine.TensorMatMul(
            Engine.Reshape(Engine.TensorPermute(qGrid, new[] { 1, 0, 2, 3 }), new[] { s, batch * s, hd }),
            Engine.TensorPermute(rh, new[] { 0, 2, 1 }));                                                     // [i, b·j, k_h]
        relH = Engine.TensorPermute(Engine.Reshape(relH, new[] { s, batch, s, s }), new[] { 1, 0, 2, 3 });   // [b, i, j, k_h]
        var relW = Engine.TensorMatMul(
            Engine.Reshape(Engine.TensorPermute(qGrid, new[] { 2, 0, 1, 3 }), new[] { s, batch * s, hd }),
            Engine.TensorPermute(rw, new[] { 0, 2, 1 }));                                                     // [w, b·i, k_w]
        relW = Engine.TensorPermute(Engine.Reshape(relW, new[] { s, batch, s, s }), new[] { 1, 2, 0, 3 });   // [b, i, j, k_w]
        var full = new[] { batch, s, s, s, s };
        var bias = Engine.TensorAdd(
            Engine.TensorBroadcastTo(Engine.Reshape(relH, new[] { batch, s, s, s, 1 }), full),
            Engine.TensorBroadcastTo(Engine.Reshape(relW, new[] { batch, s, s, 1, s }), full));
        return Engine.Reshape(bias, new[] { batch, tokens, tokens });
    }

    private const int RelativeSelectCacheClearThreshold = 32;
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<int, Tensor<T>> RelativeSelectCache = new();

    /// <summary>The official <c>get_rel_pos</c> for equal query and key sizes: row <c>q − k + S − 1</c> of the table, as
    /// <c>[S, S, hd]</c> (a constant selection of the learned rows, so gradients reach the table).</summary>
    private Tensor<T> ViTRelativeTable(BiasFreeLinearLayer<T> holder, int s, int hd)
    {
        var table = Engine.Reshape(Value(holder), new[] { 2 * s - 1, hd });
        if (RelativeSelectCache.Count > RelativeSelectCacheClearThreshold) RelativeSelectCache.Clear();
        var select = RelativeSelectCache.GetOrAdd(s, static size =>
        {
            int rows = 2 * size - 1;
            var ones = new double[size * size * rows];
            for (int q = 0; q < size; q++)
                for (int k = 0; k < size; k++) ones[(q * size + k) * rows + q - k + size - 1] = 1.0;
            return new Tensor<double>(ones, new[] { size * size, rows }).Cast<T>();
        });
        return Engine.Reshape(Engine.TensorMatMul(select, table), new[] { s, s, hd });
    }

    // ------------------------------------------------------------------ the neck every encoder ends in

    private ConvolutionalLayer<T>? _neckConv1, _neckConv2;
    private LayerNormalizationLayer<T>? _neckNorm1, _neckNorm2;
    private int _neckInputs;

    protected void BuildNeck(int inputs)
    {
        int o = Configuration.OutChannels;
        _neckInputs = inputs;
        _neckConv1 = Conv(inputs, o, 1, 1, 0, bias: false);
        _neckNorm1 = Norm(o, 1e-6);
        _neckConv2 = Conv(o, o, 3, 1, 1, bias: false);
        _neckNorm2 = Norm(o, 1e-6);
    }

    protected Tensor<T> Neck(Tensor<T> x)
    {
        var conv1 = _neckConv1 ?? throw new InvalidOperationException("The neck is not built.");
        var conv2 = _neckConv2 ?? throw new InvalidOperationException("The neck is not built.");
        var norm1 = _neckNorm1 ?? throw new InvalidOperationException("The neck is not built.");
        var norm2 = _neckNorm2 ?? throw new InvalidOperationException("The neck is not built.");
        return ChannelNorm(norm2, conv2.Forward(ChannelNorm(norm1, conv1.Forward(x))));
    }

    /// <summary>Keeps only the neck's input channels <paramref name="keep"/> lists (structured pruning of the encoder's
    /// output width).</summary>
    protected void SlimNeckInputs(int[] keep)
    {
        var conv1 = _neckConv1 ?? throw new InvalidOperationException("The neck is not built.");
        ((AiDotNet.Pruning.IChannelPrunableLayer<T>)conv1).SlimInputChannels(keep);
        _neckInputs = keep.Length;
    }

    /// <summary>The neck's first convolution, which reads the encoder's output width.</summary>
    protected ConvolutionalLayer<T> NeckInput => _neckConv1 ?? throw new InvalidOperationException("The neck is not built.");

    protected void LoadNeck(TorchTensorSource source)
    {
        var conv1 = _neckConv1 ?? throw new InvalidOperationException("The neck is not built.");
        var conv2 = _neckConv2 ?? throw new InvalidOperationException("The neck is not built.");
        var norm1 = _neckNorm1 ?? throw new InvalidOperationException("The neck is not built.");
        var norm2 = _neckNorm2 ?? throw new InvalidOperationException("The neck is not built.");
        int o = Configuration.OutChannels;
        TorchParameters.Conv2d(conv1, source, "neck.0.weight", new[] { o, _neckInputs, 1, 1 }, null);
        TorchParameters.LayerNorm(Engine, norm1, source, "neck.1.weight", "neck.1.bias");
        TorchParameters.Conv2d(conv2, source, "neck.2.weight", new[] { o, o, 3, 3 }, null);
        TorchParameters.LayerNorm(Engine, norm2, source, "neck.3.weight", "neck.3.bias");
    }
}

/// <summary>
/// SAM's ViT image encoder (<c>ImageEncoderViT</c>): 16-pixel patches with an absolute position table, then blocks that
/// attend within zero-padded windows or globally, each adding decomposed relative-position terms. With
/// <see cref="SamEncoderKind.PlainViT"/> it is EfficientSAM's encoder instead: every block attends globally without
/// relative positions, and the position table is the 224-pixel pretraining table whose class-token row is dropped and
/// whose grid is bicubically resized to the patch grid (<c>get_abs_pos</c>). SlimSAM's pruned ViT is SAM's with narrower
/// widths and its own MLP width (<see cref="SamConfiguration.EncoderMlpDim"/>).
/// </summary>
internal sealed partial class SamViTImageEncoder<T> : SamImageEncoder<T>
{
    private readonly bool _plain;
    private int _mlp;

    public SamViTImageEncoder(IEngine engine, Func<LayerBase<T>, LayerBase<T>> own, SamConfiguration c)
        : base(engine, own, c)
    {
        if (c.EncoderDim % c.EncoderHeads != 0) throw new ArgumentException("The encoder width must divide by its head count.");
        _plain = c.Encoder == SamEncoderKind.PlainViT;
        _mlp = c.EncoderMlpDim ?? (int)(c.EncoderDim * c.MlpRatio);
        int d = c.EncoderDim, grid = c.Grid, headDim = d / c.EncoderHeads;
        PatchProjection = Conv(c.Channels, d, c.PatchSize, c.PatchSize, 0, bias: true);
        PositionTable = Values(PositionRows * d);
        for (int i = 0; i < c.EncoderDepth; i++)
        {
            int window = _plain || c.GlobalAttention.Contains(i) ? 0 : c.WindowSize;
            int span = window == 0 ? grid : window;
            bool relative = c.RelativePositions && !_plain;
            Blocks.Add(new EncoderBlock(Norm(d, 1e-6), Linear(3 * d), Linear(d),
                relative ? Values((2 * span - 1) * headDim) : null, relative ? Values((2 * span - 1) * headDim) : null,
                Norm(d, 1e-6), Linear(_mlp), Linear(d), window, span));
        }
        BuildNeck(d);
    }

    /// <summary>A ViT block: norms, attention (with its relative-position tables) and MLP, and its window (0: global).</summary>
    internal sealed record EncoderBlock(LayerNormalizationLayer<T> Norm1, DenseLayer<T> Qkv, DenseLayer<T> Projection,
        BiasFreeLinearLayer<T>? RelativeHeight, BiasFreeLinearLayer<T>? RelativeWidth, LayerNormalizationLayer<T> Norm2,
        DenseLayer<T> Mlp1, DenseLayer<T> Mlp2, int Window, int Span);

    public ConvolutionalLayer<T> PatchProjection { get; }
    public BiasFreeLinearLayer<T> PositionTable { get; }
    public List<EncoderBlock> Blocks { get; } = new();

    /// <remarks>The neck is left out, so it trains at the full rate.</remarks>
    public override IReadOnlyList<IReadOnlyList<LayerBase<T>>> DepthGroups
    {
        get
        {
            var groups = new List<IReadOnlyList<LayerBase<T>>> { new LayerBase<T>[] { PatchProjection, PositionTable } };
            foreach (var block in Blocks)
            {
                var layers = new List<LayerBase<T>>
                    { block.Norm1, block.Qkv, block.Projection, block.Norm2, block.Mlp1, block.Mlp2 };
                if (block.RelativeHeight is not null) layers.Add(block.RelativeHeight);
                if (block.RelativeWidth is not null) layers.Add(block.RelativeWidth);
                groups.Add(layers);
            }

            return groups;
        }
    }

    /// <summary>The position table's rows: the patch grid (SAM), or the pretraining grid plus a class token (EfficientSAM).</summary>
    private int PositionRows => _plain ? PretrainGrid * PretrainGrid + 1 : Configuration.Grid * Configuration.Grid;

    private int PretrainGrid => Configuration.PositionPretrainSize / Configuration.PatchSize;

    public override Tensor<T> Encode(Tensor<T> preprocessed) => EncodeWithEarlyFeatures(preprocessed, early: false).Embedding;

    /// <summary>The embedding and, with <paramref name="early"/>, HQ-SAM's early-layer features <c>[B, D, g, g]</c>: the
    /// output of the first global-attention block (sam-hq's <c>interm_embeddings[0]</c>).</summary>
    internal (Tensor<T> Embedding, Tensor<T>? Early) EncodeWithEarlyFeatures(Tensor<T> preprocessed, bool early = true)
    {
        var c = Configuration;
        int b = preprocessed.Shape[0], g = c.Grid;
        var x = ChannelsLast(PatchProjection.Forward(preprocessed));                                       // [B, g, g, D]
        int d = x.Shape[3];
        x = Engine.TensorAdd(x, Engine.TensorBroadcastTo(Positions(), new[] { b, g, g, d }));
        Tensor<T>? first = null;
        foreach (var block in Blocks)
        {
            x = RunViTBlock(block, x);
            if (early && first is null && block.Window == 0) first = ChannelsFirst(x);
        }
        if (early && first is null) throw new InvalidOperationException("HQ-SAM reads the first global-attention block; the encoder has none.");
        return (Neck(ChannelsFirst(x)), first);
    }

    /// <summary>The absolute positions <c>[1, g, g, D]</c>.</summary>
    private Tensor<T> Positions()
    {
        int g = Configuration.Grid, d = PatchProjection.OutputDepth;
        var table = Value(PositionTable);
        if (!_plain) return Engine.Reshape(table, new[] { 1, g, g, d });
        int p = PretrainGrid;
        var grid = Engine.TensorSlice(Engine.Reshape(table, new[] { p * p + 1, d }), new[] { 1, 0 }, new[] { p * p, d });
        if (p == g) return Engine.Reshape(grid, new[] { 1, g, g, d });
        // get_abs_pos: F.interpolate(mode="bicubic", align_corners=False) of the [D, p, p] planes to [D, g, g].
        var planes = Engine.TensorPermute(Engine.Reshape(grid, new[] { 1, p, p, d }), new[] { 0, 3, 1, 2 });
        var resized = SpatialResampling.Apply(Engine, planes, SpatialResampling.Bicubic(p, g), SpatialResampling.Bicubic(p, g));
        return ChannelsLast(resized);
    }

    public override void Load(TorchTensorSource source)
    {
        var c = Configuration;
        int d = c.EncoderDim, hd = d / c.EncoderHeads;
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(Engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> norm, string name) => TorchParameters.LayerNorm(Engine, norm, source, $"{name}.weight", $"{name}.bias");
        void Values(BiasFreeLinearLayer<T> holder, string name, int[] shape)
            => TorchParameters.Linear(holder, 1, shape.Aggregate(1, (a, b) => a * b), source, name, shape);
        TorchParameters.Conv2d(PatchProjection, source, "patch_embed.proj.weight", new[] { d, c.Channels, c.PatchSize, c.PatchSize },
            "patch_embed.proj.bias");
        Values(PositionTable, "pos_embed", _plain ? new[] { 1, PositionRows, d } : new[] { 1, c.Grid, c.Grid, d });
        string lin1 = _plain ? "fc1" : "lin1", lin2 = _plain ? "fc2" : "lin2";
        for (int i = 0; i < Blocks.Count; i++)
        {
            var b = Blocks[i];
            string n = $"blocks.{i}";
            Norm(b.Norm1, $"{n}.norm1");
            Linear(b.Qkv, $"{n}.attn.qkv", d, 3 * d);
            Linear(b.Projection, $"{n}.attn.proj", d, d);
            if (b.RelativeHeight is not null) Values(b.RelativeHeight, $"{n}.attn.rel_pos_h", new[] { 2 * b.Span - 1, hd });
            if (b.RelativeWidth is not null) Values(b.RelativeWidth, $"{n}.attn.rel_pos_w", new[] { 2 * b.Span - 1, hd });
            Norm(b.Norm2, $"{n}.norm2");
            Linear(b.Mlp1, $"{n}.mlp.{lin1}", d, _mlp);
            Linear(b.Mlp2, $"{n}.mlp.{lin2}", _mlp, d);
        }
        LoadNeck(source);
    }
}

/// <summary>
/// MobileSAM's TinyViT image encoder (Wu et al. 2022, as <c>mobile_sam/modeling/tiny_vit_sam.py</c> builds it): a
/// convolutional stem of two stride-2 <c>Conv2d_BN</c>s; a first stage of MBConv blocks; then three stages of TinyViT
/// blocks (windowed attention with a learned bias per relative offset, a depthwise 3×3 convolution, and an MLP), each
/// stage entered through a patch-merging convolution. MobileSAM keeps the last merge at stride 1 so the embedding is at
/// stride 16, the grid SAM's decoder expects.
/// </summary>
internal sealed class TinyViTImageEncoder<T> : SamImageEncoder<T>
{
    private readonly TinyViTConfiguration _t;
    private readonly ConvBatchNorm _stem1, _stem2;
    private readonly List<(ConvBatchNorm Expand, ConvBatchNorm Depthwise, ConvBatchNorm Project)> _mbConvs = new();
    private readonly List<(ConvBatchNorm Conv1, ConvBatchNorm Conv2, ConvBatchNorm Conv3)> _merges = new();
    private readonly List<List<Block>> _stages = new();
    private readonly Dictionary<int, Tensor<int>> _biasIndices = new();

    /// <summary>A TinyViT block of one stage.</summary>
    private sealed record Block(LayerNormalizationLayer<T> AttentionNorm, DenseLayer<T> Qkv, DenseLayer<T> Projection,
        BiasFreeLinearLayer<T> Biases, int Offsets, ConvBatchNorm LocalConv, LayerNormalizationLayer<T> MlpNorm,
        DenseLayer<T> Fc1, DenseLayer<T> Fc2, int Dim, int Heads, int Window, int Hidden);

    public TinyViTImageEncoder(IEngine engine, Func<LayerBase<T>, LayerBase<T>> own, SamConfiguration c)
        : base(engine, own, c)
    {
        _t = c.TinyViT;
        var dims = _t.EmbedDims;
        if (dims.Length < 2 || _t.Depths.Length != dims.Length || _t.Heads.Length != dims.Length || _t.WindowSizes.Length != dims.Length)
            throw new ArgumentException("TinyViT needs one width, depth, head count and window per stage, and at least two stages.");
        _stem1 = ConvBn(c.Channels, dims[0] / 2, 3, 2, 1);
        _stem2 = ConvBn(dims[0] / 2, dims[0], 3, 2, 1);
        int hidden0 = (int)(dims[0] * _t.MbConvExpandRatio);
        for (int i = 0; i < _t.Depths[0]; i++)
            _mbConvs.Add((ConvBn(dims[0], hidden0, 1, 1, 0), ConvBn(hidden0, hidden0, 3, 1, 1, groups: hidden0), ConvBn(hidden0, dims[0], 1, 1, 0)));
        for (int s = 0; s < dims.Length - 1; s++)
        {
            // MobileSAM sets the last merge's stride to 1 (stride_c = 1 for its 320/448/576-wide last stages).
            int stride = s == dims.Length - 2 ? 1 : 2, o = dims[s + 1];
            _merges.Add((ConvBn(dims[s], o, 1, 1, 0), ConvBn(o, o, 3, stride, 1, groups: o), ConvBn(o, o, 1, 1, 0)));
        }
        for (int s = 1; s < dims.Length; s++)
        {
            int dim = dims[s], heads = _t.Heads[s], window = _t.WindowSizes[s], hidden = (int)(dim * _t.MlpRatio);
            if (dim % heads != 0) throw new ArgumentException("Each TinyViT stage's width must divide by its head count.");
            int offsets = Offsets(window).Count;
            var blocks = new List<Block>();
            for (int i = 0; i < _t.Depths[s]; i++)
                blocks.Add(new Block(Norm(dim, 1e-5), Linear(3 * dim), Linear(dim), Values(heads * offsets), offsets,
                    ConvBn(dim, dim, _t.LocalConvSize, 1, _t.LocalConvSize / 2, groups: dim), Norm(dim, 1e-5), Linear(hidden), Linear(dim),
                    dim, heads, window, hidden));
            _stages.Add(blocks);
        }
        BuildNeck(dims[^1]);
    }

    /// <summary>The official attention offsets of a window: (|Δy|, |Δx|) numbered in order of first appearance over the
    /// pairs of window points.</summary>
    private static (Dictionary<(int, int), int> Map, int[] Index) OffsetIndex(int window)
    {
        var map = new Dictionary<(int, int), int>();
        int n = window * window;
        var index = new int[n * n];
        for (int p1 = 0; p1 < n; p1++)
            for (int p2 = 0; p2 < n; p2++)
            {
                var offset = (Math.Abs(p1 / window - p2 / window), Math.Abs(p1 % window - p2 % window));
                if (!map.TryGetValue(offset, out int id)) map[offset] = id = map.Count;
                index[p1 * n + p2] = id;
            }
        return (map, index);
    }

    private static Dictionary<(int, int), int> Offsets(int window) => OffsetIndex(window).Map;

    private Tensor<int> BiasIndex(int window)
    {
        if (_biasIndices.TryGetValue(window, out var cached)) return cached;
        var index = OffsetIndex(window).Index;
        return _biasIndices[window] = new Tensor<int>(index, new[] { index.Length });
    }

    public override Tensor<T> Encode(Tensor<T> preprocessed)
    {
        var x = _stem2.Forward(Gelu(_stem1.Forward(preprocessed)));
        foreach (var (expand, depthwise, project) in _mbConvs)
            x = Gelu(Engine.TensorAdd(project.Forward(Gelu(depthwise.Forward(Gelu(expand.Forward(x))))), x));
        for (int s = 0; s < _stages.Count; s++)
        {
            var (conv1, conv2, conv3) = _merges[s];
            x = conv3.Forward(Gelu(conv2.Forward(Gelu(conv1.Forward(x)))));
            var tokens = ChannelsLast(x);                                                                // [B, H, W, C]
            foreach (var block in _stages[s]) tokens = Run(block, tokens);
            x = ChannelsFirst(tokens);
        }
        return Neck(x);
    }

    private Tensor<T> Run(Block block, Tensor<T> x)
    {
        int b = x.Shape[0], h = x.Shape[1], w = x.Shape[2], c = x.Shape[3], ws = block.Window;
        int ph = (h + ws - 1) / ws * ws, pw = (w + ws - 1) / ws * ws;
        var padded = x;
        if (pw > w) padded = Engine.TensorConcatenate(new[] { padded, new Tensor<T>(new[] { b, h, pw - w, c }) }, 2);
        if (ph > h) padded = Engine.TensorConcatenate(new[] { padded, new Tensor<T>(new[] { b, ph - h, pw, c }) }, 1);
        int nh = ph / ws, nw = pw / ws;
        var windows = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(padded, new[] { b, nh, ws, nw, ws, c }), new[] { 0, 1, 3, 2, 4, 5 }),
            new[] { b * nh * nw, ws * ws, c });
        var attended = Attend(block, windows);
        attended = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(attended, new[] { b, nh, nw, ws, ws, c }), new[] { 0, 1, 3, 2, 4, 5 }),
            new[] { b, ph, pw, c });
        if (ph > h || pw > w) attended = Engine.TensorSlice(attended, new[] { 0, 0, 0, 0 }, new[] { b, h, w, c });
        x = Engine.TensorAdd(x, attended);
        x = ChannelsLast(block.LocalConv.Forward(ChannelsFirst(x)));
        var mlp = Rows(block.Fc2, Gelu(Rows(block.Fc1, Rows(block.MlpNorm, x))));
        return Engine.TensorAdd(x, mlp);
    }

    /// <summary>The official TinyViT <c>Attention</c> on windows <c>[N, T, C]</c>: a LayerNorm, then per head a query, key
    /// and value read side by side from one projection, softmax(q·kᵀ/√d + bias[offset]) and the output projection.</summary>
    private Tensor<T> Attend(Block block, Tensor<T> x)
    {
        int n = x.Shape[0], t = x.Shape[1], heads = block.Heads, hd = block.Dim / heads;
        var qkv = Engine.Reshape(Rows(block.Qkv, Rows(block.AttentionNorm, x)), new[] { n, t, heads, 3, hd });
        qkv = Engine.TensorPermute(qkv, new[] { 3, 0, 2, 1, 4 });                                         // [3, N, h, T, hd]
        Tensor<T> Part(int i) => Engine.Reshape(Engine.TensorSlice(qkv, new[] { i, 0, 0, 0, 0 }, new[] { 1, n, heads, t, hd }),
            new[] { n * heads, t, hd });
        var q = Part(0);
        var k = Part(1);
        var v = Part(2);
        var scores = Engine.TensorMultiplyScalar(Engine.TensorMatMul(q, Engine.TensorPermute(k, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        var table = Engine.Reshape(Value(block.Biases), new[] { heads, block.Offsets });
        var bias = Engine.Reshape(Engine.TensorIndexSelect(table, BiasIndex(block.Window), 1), new[] { 1, heads, t, t });
        scores = Engine.TensorAdd(Engine.Reshape(scores, new[] { n, heads, t, t }), Engine.TensorBroadcastTo(bias, new[] { n, heads, t, t }));
        var context = Engine.TensorMatMul(Engine.Softmax(Engine.Reshape(scores, new[] { n * heads, t, t }), axis: 2), v);
        context = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(context, new[] { n, heads, t, hd }), new[] { 0, 2, 1, 3 }), new[] { n, t, block.Dim });
        return Rows(block.Projection, context);
    }

    public override void Load(TorchTensorSource source)
    {
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(Engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> norm, string name) => TorchParameters.LayerNorm(Engine, norm, source, $"{name}.weight", $"{name}.bias");
        _stem1.Load(source, "patch_embed.seq.0");
        _stem2.Load(source, "patch_embed.seq.2");
        for (int i = 0; i < _mbConvs.Count; i++)
        {
            _mbConvs[i].Expand.Load(source, $"layers.0.blocks.{i}.conv1");
            _mbConvs[i].Depthwise.Load(source, $"layers.0.blocks.{i}.conv2");
            _mbConvs[i].Project.Load(source, $"layers.0.blocks.{i}.conv3");
        }
        for (int s = 0; s < _merges.Count; s++)
        {
            _merges[s].Conv1.Load(source, $"layers.{s}.downsample.conv1");
            _merges[s].Conv2.Load(source, $"layers.{s}.downsample.conv2");
            _merges[s].Conv3.Load(source, $"layers.{s}.downsample.conv3");
        }
        for (int s = 0; s < _stages.Count; s++)
            for (int i = 0; i < _stages[s].Count; i++)
            {
                var b = _stages[s][i];
                string n = $"layers.{s + 1}.blocks.{i}";
                Norm(b.AttentionNorm, $"{n}.attn.norm");
                Linear(b.Qkv, $"{n}.attn.qkv", b.Dim, 3 * b.Dim);
                Linear(b.Projection, $"{n}.attn.proj", b.Dim, b.Dim);
                TorchParameters.Linear(b.Biases, 1, b.Heads * b.Offsets, source, $"{n}.attn.attention_biases", new[] { b.Heads, b.Offsets });
                b.LocalConv.Load(source, $"{n}.local_conv");
                Norm(b.MlpNorm, $"{n}.mlp.norm");
                Linear(b.Fc1, $"{n}.mlp.fc1", b.Dim, b.Hidden);
                Linear(b.Fc2, $"{n}.mlp.fc2", b.Hidden, b.Dim);
            }
        LoadNeck(source);
    }
}

/// <summary>
/// EdgeSAM's RepViT image encoder (Wang et al. 2023, as <c>edge_sam/modeling/rep_vit.py</c> builds it with
/// <c>fuse=True</c>): a stem of two stride-2 <c>Conv2d_BN</c>s, the RepViT blocks of the configuration table
/// (<see cref="RepViTBlockLayer{T}"/> in EdgeSAM's form, whose 1×1 depthwise branch has its own BatchNorm), and a fusion of
/// the stride-16 stage with the bicubically upsampled stride-32 stage through two 1×1 convolutions, before SAM's neck.
/// With <see cref="RepViTConfiguration.RepViTSam"/> it is RepViT-SAM's encoder instead: RepViT's blocks, the last
/// downsampling block at stride 1, and SAM's neck on the last stage.
/// </summary>
internal sealed class RepViTImageEncoder<T> : SamImageEncoder<T>
{
    private readonly ConvBatchNorm _stem1, _stem2;
    private readonly List<RepViTBlockLayer<T>> _blocks = new();
    private readonly int[] _stageEnds;
    private readonly ConvolutionalLayer<T>? _fuse2, _fuse3;
    private readonly int _channels2, _channels3;

    public RepViTImageEncoder(IEngine engine, Func<LayerBase<T>, LayerBase<T>> own, SamConfiguration c)
        : base(engine, own, c)
    {
        var stages = c.RepViT.Stages;
        int input = stages[0].Channels;
        _stem1 = ConvBn(c.Channels, input / 2, 3, 2, 1);
        _stem2 = ConvBn(input / 2, input, 3, 2, 1);
        var ends = new List<int>();
        int previous = stages[0].Channels;
        int lastDownsample = Array.FindLastIndex(stages, row => row.Stride == 2);
        for (int i = 0; i < stages.Length; i++)
        {
            var row = stages[i];
            int output = RepViTConfiguration.MakeDivisible(row.Channels);
            int hidden = RepViTConfiguration.MakeDivisible(input * row.Expansion);
            if (hidden != 2 * input) throw new ArgumentException("RepViT blocks expand to twice their input width.");
            if (row.Kernel != 3) throw new ArgumentException("RepViT blocks use 3×3 depthwise kernels.");
            if (row.Channels != previous)
            {
                ends.Add(i - 1);
                previous = row.Channels;
            }
            bool keep = c.RepViT.KeepLastDownsampleResolution && i == lastDownsample;
            var block = Own(new RepViTBlockLayer<T>(input, output, row.Stride, row.SqueezeExcite, c.RepViT.Form, keep));
            // Size every sublayer now (each convolution infers its input width), so loading has storage to fill.
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                block.Forward(new Tensor<T>(new[] { 1, input, 4, 4 }));
            _blocks.Add(block);
            input = output;
        }
        ends.Add(stages.Length - 1);
        _stageEnds = ends.ToArray();
        if (!c.RepViT.Fuse)
        {
            // RepViT-SAM: the neck reads the last block.
            BuildNeck(input);
            return;
        }
        if (ends.Count < 4) throw new ArgumentException("EdgeSAM's RepViT fuses its third and fourth stages; the table has fewer stages.");
        _channels2 = RepViTConfiguration.MakeDivisible(stages[_stageEnds[2]].Channels);
        _channels3 = RepViTConfiguration.MakeDivisible(stages[_stageEnds[3]].Channels);
        int fuse = c.RepViT.FuseChannels;
        _fuse2 = Conv(_channels2, fuse, 1, 1, 0, bias: false);
        _fuse3 = Conv(_channels3, fuse, 1, 1, 0, bias: false);
        BuildNeck(fuse);
    }

    public override Tensor<T> Encode(Tensor<T> preprocessed)
    {
        var x = _stem2.Forward(Gelu(_stem1.Forward(preprocessed)));
        if (_fuse2 is null || _fuse3 is null)
        {
            foreach (var block in _blocks) x = block.Forward(x);
            return Neck(x);
        }
        Tensor<T>? stage2 = null, stage3 = null;
        for (int i = 0; i < _blocks.Count; i++)
        {
            x = _blocks[i].Forward(x);
            if (i == _stageEnds[2]) stage2 = x;
            if (i == _stageEnds[3]) stage3 = x;
        }
        if (stage2 is null || stage3 is null) throw new InvalidOperationException("The fused stages were not reached.");
        var deep = _fuse3.Forward(stage3);
        // UpSampleLayer(factor=2, mode="bicubic"): F.interpolate(scale_factor=2, align_corners=False).
        deep = SpatialResampling.Apply(Engine, deep, SpatialResampling.Bicubic(deep.Shape[2], 2 * deep.Shape[2]),
            SpatialResampling.Bicubic(deep.Shape[3], 2 * deep.Shape[3]));
        return Neck(Engine.TensorAdd(_fuse2.Forward(stage2), deep));
    }

    public override void Load(TorchTensorSource source)
    {
        _stem1.Load(source, "features.0.0");
        _stem2.Load(source, "features.0.2");
        for (int i = 0; i < _blocks.Count; i++) _blocks[i].LoadTorchWeights(source, $"features.{i + 1}");
        if (_fuse2 is null || _fuse3 is null)
        {
            LoadNeck(source);
            return;
        }
        int fuse = Configuration.RepViT.FuseChannels;
        TorchParameters.Conv2d(_fuse2, source, "fuse_stage2.weight", new[] { fuse, _channels2, 1, 1 }, null);
        TorchParameters.Conv2d(_fuse3, source, "fuse_stage3.op_list.0.weight", new[] { fuse, _channels3, 1, 1 }, null);
        LoadNeck(source);
    }
}
