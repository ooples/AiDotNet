using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Mamba;

/// <summary>
/// A VMamba UperNet segmenter: the <c>Backbone_VSSM</c> settings and the mmseg heads of the official segmentation configs
/// (MzeroMiko/VMamba, segmentation/configs/vssm1/upernet_vssm_4xb4-160k_ade20k-512x512_{tiny,small,base}.py, on mmseg's
/// <c>upernet_swin</c> base).
/// </summary>
internal sealed record VMambaConfiguration
{
    public int Channels { get; init; } = 3;
    public int Classes { get; init; } = 150;

    /// <summary><c>dims</c>: the first stage's width; stage i is <c>dims · 2^i</c> wide.</summary>
    public int Dim { get; init; } = 96;

    /// <summary><c>depths</c>: VSS blocks per stage.</summary>
    public int[] Depths { get; init; } = { 2, 2, 8, 2 };

    /// <summary><c>ssm_ratio</c>: the SS2D inner width over the block width.</summary>
    public double SsmRatio { get; init; } = 1.0;

    /// <summary><c>ssm_d_state</c>.</summary>
    public int StateDim { get; init; } = 1;

    /// <summary><c>ssm_conv</c>: the depthwise convolution's kernel.</summary>
    public int ConvKernel { get; init; } = 3;

    public double MlpRatio { get; init; } = 4.0;

    /// <summary><c>drop_path_rate</c>, spread linearly over the blocks.</summary>
    public double DropPathRate { get; init; } = 0.2;

    /// <summary>The UperNet decode head's width (<c>channels</c>).</summary>
    public int HeadChannels { get; init; } = 512;

    /// <summary>The FCN auxiliary head's width.</summary>
    public int AuxiliaryChannels { get; init; } = 256;

    public int[] PoolScales { get; init; } = { 1, 2, 3, 6 };

    /// <summary>Both heads' <c>dropout_ratio</c>.</summary>
    public double HeadDropout { get; init; } = 0.1;

    /// <summary>The auxiliary head's loss weight.</summary>
    public double AuxiliaryWeight { get; init; } = 0.4;

    /// <summary>The stage the auxiliary head reads (<c>in_index</c>).</summary>
    public int AuxiliaryIndex { get; init; } = 2;

    public int Width(int stage) => Dim << stage;
    public int InnerDim(int stage) => (int)(SsmRatio * Width(stage));
    public int DtRank(int stage) => (int)Math.Ceiling(Width(stage) / 16.0);

    /// <summary>The official segmentation config for a size: VMamba-T (96, [2, 2, 8, 2], ratio 1, drop path 0.2),
    /// VMamba-S (96, [2, 2, 15, 2], ratio 2, 0.3) or VMamba-B (128, [2, 2, 15, 2], ratio 2, 0.6).</summary>
    public static VMambaConfiguration For(VMambaModelSize size, int channels, int classes, double headDropout) => size switch
    {
        VMambaModelSize.Tiny => new() { Channels = channels, Classes = classes, Dim = 96, Depths = new[] { 2, 2, 8, 2 }, SsmRatio = 1.0, DropPathRate = 0.2, HeadDropout = headDropout },
        VMambaModelSize.Small => new() { Channels = channels, Classes = classes, Dim = 96, Depths = new[] { 2, 2, 15, 2 }, SsmRatio = 2.0, DropPathRate = 0.3, HeadDropout = headDropout },
        VMambaModelSize.Base => new() { Channels = channels, Classes = classes, Dim = 128, Depths = new[] { 2, 2, 15, 2 }, SsmRatio = 2.0, DropPathRate = 0.6, HeadDropout = headDropout },
        _ => throw new ArgumentOutOfRangeException(nameof(size), size, "Unknown VMamba size."),
    };
}

/// <summary>
/// VMamba (Liu et al., NeurIPS 2024) for semantic segmentation, as the official repository builds it: the channel-first
/// <c>Backbone_VSSM</c> (<c>patchembed_version="v2"</c>, <c>downsample_version="v3"</c>, <c>norm_layer="ln2d"</c>,
/// <c>forward_type="v05_noz"</c>) with a LayerNorm on each stage's output, mmseg's <c>UPerHead</c> on the four stages and
/// its <c>FCNHead</c> on the third.
/// </summary>
/// <remarks>
/// <para>A VSS block is <c>x + DropPath(SS2D(LN(x)))</c> then <c>x + DropPath(MLP(LN(x)))</c>. SS2D (v05, no z gate):
/// a bias-free 1x1 input projection, a 3x3 depthwise convolution and SiLU, the 2D selective scan, a LayerNorm and a
/// bias-free 1x1 output projection. The 2D selective scan (cross-scan) runs one selective scan per direction over the
/// flattened map: row-major, column-major and both reversed, each with its own <c>x_proj</c>, <c>dt_proj</c>,
/// <c>A_log</c> and <c>D</c>; the four outputs are merged back onto the map and summed.</para>
/// <para>The stem (v2) is two stride-2 3x3 convolutions with a LayerNorm after each and GELU between; each downsampling
/// (v3) is a stride-2 3x3 convolution and a LayerNorm. The MLP is two 1x1 convolutions with exact GELU.</para>
/// </remarks>
internal sealed class VMambaNetwork<T> : ILayerAliasOwner<T>
{
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "VMamba");

    private const int Directions = 4;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal VMambaNetwork(IEngine engine, List<LayerBase<T>> layers, VMambaConfiguration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        Configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        var c = configuration;
        if (c.Depths is not { Length: 4 } || c.Depths.Any(d => d <= 0) || c.Dim < 2 || c.Dim % 2 != 0 || c.SsmRatio <= 0
            || c.StateDim <= 0 || c.ConvKernel <= 0 || c.Channels <= 0 || c.Classes <= 0)
            throw new ArgumentException("VMamba needs four positive stage depths, an even positive width and positive SSM sizes.",
                nameof(configuration));
        _constructionEngine = engine;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, int stride, bool bias, int groups = 1)
            => Own(ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, stride, padding: kernel / 2, groups: groups,
                biasMode: bias ? BiasMode.Always : BiasMode.Never));
        Norm2d Norm(int channels) => new(Own(new LayerNormalizationLayer<T>(channels, 1e-5)));
        BiasFreeLinearLayer<T> Values(int count) => Own(new BiasFreeLinearLayer<T>(1, count));

        _gelu = Own(new ActivationLayer<T>((IActivationFunction<T>)new ExactGELUActivation<T>()));
        int d0 = c.Dim;
        StemConv1 = Conv(c.Channels, d0 / 2, 3, 2, bias: true);
        StemNorm1 = Norm(d0 / 2);
        StemConv2 = Conv(d0 / 2, d0, 3, 2, bias: true);
        StemNorm2 = Norm(d0);

        int total = c.Depths.Sum(), index = 0;
        for (int s = 0; s < 4; s++)
        {
            int d = c.Width(s), inner = c.InnerDim(s), rank = c.DtRank(s), n = c.StateDim;
            int hidden = (int)(d * c.MlpRatio);
            var blocks = new VssBlock[c.Depths[s]];
            for (int b = 0; b < blocks.Length; b++, index++)
            {
                var norm = Norm(d);
                var inProj = Conv(d, inner, 1, 1, bias: false);
                var depthwise = Conv(inner, inner, c.ConvKernel, 1, bias: false, groups: inner);
                var directions = new ScanDirection[Directions];
                for (int k = 0; k < Directions; k++)
                    directions[k] = new ScanDirection(Own(new BiasFreeLinearLayer<T>(inner, rank + 2 * n)),
                        Own(new BiasFreeLinearLayer<T>(rank, inner)), Values(inner), Values(inner * n), Values(inner));
                var outNorm = Norm(inner);
                var outProj = Conv(inner, d, 1, 1, bias: false);
                var norm2 = Norm(d);
                var fc1 = Conv(d, hidden, 1, 1, bias: true);
                var fc2 = Conv(hidden, d, 1, 1, bias: true);
                double rate = total > 1 ? c.DropPathRate * index / (total - 1) : 0.0;
                blocks[b] = new VssBlock(norm, new SS2D(inProj, depthwise, directions, outNorm, outProj), norm2, fc1, fc2, rate);
            }
            var outputNorm = Norm(d);
            Downsample? down = null;
            if (s < 3)
            {
                var conv = Conv(d, c.Width(s + 1), 3, 2, bias: true);
                down = new Downsample(conv, Norm(c.Width(s + 1)));
            }
            Stages.Add(new Stage(blocks, outputNorm, down));
        }

        Head = new UPerNetHead<T>(engine, layers, Enumerable.Range(0, 4).Select(c.Width).ToArray(), c.HeadChannels, c.Classes,
            c.PoolScales, c.HeadDropout);
        Auxiliary = new FcnHead<T>(engine, layers, c.Width(c.AuxiliaryIndex), c.AuxiliaryChannels, c.Classes, c.HeadDropout);
    }

    private readonly LayerBase<T> _gelu;

    internal VMambaConfiguration Configuration { get; }
    internal ConvolutionalLayer<T> StemConv1 { get; private set; }
    internal Norm2d StemNorm1 { get; }
    internal ConvolutionalLayer<T> StemConv2 { get; private set; }
    internal Norm2d StemNorm2 { get; }
    internal List<Stage> Stages { get; } = new();
    internal UPerNetHead<T> Head { get; }
    internal FcnHead<T> Auxiliary { get; }

    /// <summary>
    /// The decode head's class logits at 1/4 of the image <c>[B, C, H, W]</c>, and with <paramref name="withAuxiliary"/>
    /// the auxiliary head's at 1/16.
    /// </summary>
    internal (Tensor<T> Logits, Tensor<T>? Auxiliary) Forward(Tensor<T> images, bool training, Random random, bool withAuxiliary)
    {
        var features = Features(images, training, random);
        var logits = Head.Forward(features, training, random);
        var auxiliary = withAuxiliary ? Auxiliary.Forward(features[Configuration.AuxiliaryIndex], training, random) : null;
        return (logits, auxiliary);
    }

    /// <summary>The four normalized stage outputs (<c>Backbone_VSSM.forward</c>), at 1/4, 1/8, 1/16 and 1/32.</summary>
    internal List<Tensor<T>> Features(Tensor<T> images, bool training, Random random)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (images.Rank != 4) throw new ArgumentException($"Expected images [B, C, H, W], got rank {images.Rank}.", nameof(images));
        var x = StemNorm1.Forward(_engine, StemConv1.Forward(images));
        x = StemNorm2.Forward(_engine, StemConv2.Forward(_gelu.Forward(x)));
        var outputs = new List<Tensor<T>>();
        foreach (var stage in Stages)
        {
            foreach (var block in stage.Blocks) x = Block(block, x, training, random);
            outputs.Add(stage.OutputNorm.Forward(_engine, x));
            if (stage.Down is { } down) x = down.Norm.Forward(_engine, down.Conv.Forward(x));
        }
        return outputs;
    }

    private Tensor<T> Block(VssBlock block, Tensor<T> x, bool training, Random random)
    {
        x = _engine.TensorAdd(x, DropPath(Mixer(block.Mixer, block.Norm.Forward(_engine, x)), block.DropPathRate, training, random));
        var mlp = block.Fc2.Forward(_gelu.Forward(block.Fc1.Forward(block.Norm2.Forward(_engine, x))));
        return _engine.TensorAdd(x, DropPath(mlp, block.DropPathRate, training, random));
    }

    // SS2D.forwardv2 with forward_type "v05_noz".
    private Tensor<T> Mixer(SS2D op, Tensor<T> x)
    {
        var e = _engine;
        var u = e.TensorSiLU(op.Depthwise.Forward(op.InProjection.Forward(x)));            // [B, D, H, W]
        int batch = u.Shape[0], inner = u.Shape[1], height = u.Shape[2], width = u.Shape[3], length = height * width;
        // CrossScan: row-major, column-major, and both reversed.
        var rows = e.Reshape(u, new[] { batch, inner, length });
        var columns = e.Reshape(e.TensorPermute(u, new[] { 0, 1, 3, 2 }), new[] { batch, inner, length });
        var sequences = new[] { rows, columns, e.TensorFlip(rows, new[] { 2 }), e.TensorFlip(columns, new[] { 2 }) };
        var ys = new Tensor<T>[Directions];
        for (int k = 0; k < Directions; k++) ys[k] = Scan(op.Directions[k], sequences[k]);
        // CrossMerge: undo each direction's order and sum.
        var y = e.TensorAdd(ys[0], e.TensorFlip(ys[2], new[] { 2 }));
        var yColumns = e.TensorAdd(ys[1], e.TensorFlip(ys[3], new[] { 2 }));
        yColumns = e.TensorPermute(e.Reshape(yColumns, new[] { batch, inner, width, height }), new[] { 0, 1, 3, 2 });
        y = e.TensorAdd(e.Reshape(y, new[] { batch, inner, height, width }), yColumns);
        return op.OutProjection.Forward(op.OutNorm.Forward(e, y));
    }

    // One direction's selective scan over xs [B, D, L] (selective_scan with delta_softplus and D), returned as [B, D, L].
    private Tensor<T> Scan(ScanDirection direction, Tensor<T> sequence)
    {
        var e = _engine;
        var c = Configuration;
        int batch = sequence.Shape[0], inner = sequence.Shape[1], length = sequence.Shape[2], n = c.StateDim;
        var u = e.TensorPermute(sequence, new[] { 0, 2, 1 });                                // [B, L, D]
        var projected = Project(direction.XProjection, u);                                    // [B, L, R + 2N]
        int rank = projected.Shape[2] - 2 * n;
        var dt = e.TensorSlice(projected, new[] { 0, 0, 0 }, new[] { batch, length, rank });
        var bInput = e.TensorSlice(projected, new[] { 0, 0, rank }, new[] { batch, length, n });
        var cInput = e.TensorSlice(projected, new[] { 0, 0, rank + n }, new[] { batch, length, n });
        var shape = new[] { batch, length, inner };
        var delta = e.Softplus(e.TensorAdd(Project(direction.DtProjection, dt),
            e.TensorBroadcastTo(e.Reshape(Value(direction.DtBias), new[] { 1, 1, inner }), shape)));
        var y = e.MambaSelectiveScanForward(u, delta, e.Reshape(Value(direction.ALog), new[] { inner, n }), bInput, cInput,
            e.Reshape(Value(direction.Skip), new[] { inner }));
        return e.TensorPermute(y, new[] { 0, 2, 1 });
    }

    private Tensor<T> Project(BiasFreeLinearLayer<T> projection, Tensor<T> x)
    {
        int batch = x.Shape[0], tokens = x.Shape[1];
        var y = projection.Forward(_engine.Reshape(x, new[] { batch * tokens, x.Shape[2] }));
        return _engine.Reshape(y, new[] { batch, tokens, y.Shape[1] });
    }

    private static Tensor<T> Value(BiasFreeLinearLayer<T> holder)
        => holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));

    private Tensor<T> DropPath(Tensor<T> x, double rate, bool training, Random random)
    {
        if (!training || rate <= 0) return x;
        var shape = x.Shape.ToArray();
        // A per-step draw, so a compiled training plan redraws it on every replay.
        var mask = AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(new[] { shape[0], 1, 1, 1 }, random, rate);
        return _engine.TensorMultiply(x, _engine.TensorBroadcastTo(mask, shape));
    }

    /// <summary>
    /// The reference's initialization: <c>Linear2d</c> projections (the 1x1 input, output and MLP convolutions) from
    /// N(0, 0.02²) with zero biases, LayerNorms at 1 and 0, the other convolutions at <c>nn.Conv2d</c>'s default (uniform
    /// within ±1/√fan-in, bias too), <c>x_proj</c> at <c>nn.Linear</c>'s default, and <c>mamba_init</c>'s dt projection
    /// (uniform within ±1/√rank, biases the inverse softplus of a log-uniform step in [1e-3, 0.1]), <c>A_log</c> = log(1..N)
    /// and <c>D</c> = 1; the heads as mmseg initializes them.
    /// </summary>
    internal void InitializeLikeReference(Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        var c = Configuration;
        foreach (var conv in new[] { StemConv1, StemConv2 }.Concat(Stages.Select(s => s.Down?.Conv).OfType<ConvolutionalLayer<T>>()))
            TorchDefault(conv, random);
        for (int s = 0; s < Stages.Count; s++)
        {
            int inner = c.InnerDim(s), rank = c.DtRank(s), n = c.StateDim;
            foreach (var block in Stages[s].Blocks)
            {
                var op = block.Mixer;
                Gaussian(op.InProjection, random);
                Gaussian(op.OutProjection, random);
                Gaussian(block.Fc1, random);
                Gaussian(block.Fc2, random);
                TorchDefault(op.Depthwise, random);
                foreach (var direction in op.Directions)
                {
                    double xBound = 1.0 / Math.Sqrt(inner), dtBound = 1.0 / Math.Sqrt(rank);
                    TorchParameters.Linear(direction.XProjection, inner, rank + 2 * n, Uniform(random, (rank + 2 * n) * inner, xBound));
                    TorchParameters.Linear(direction.DtProjection, rank, inner, Uniform(random, inner * rank, dtBound));
                    var bias = new double[inner];
                    for (int i = 0; i < inner; i++)
                    {
                        double dt = Math.Max(Math.Exp(random.NextDouble() * (Math.Log(0.1) - Math.Log(1e-3)) + Math.Log(1e-3)), 1e-4);
                        bias[i] = dt + Math.Log(-ExpM1(-dt));
                    }
                    TorchParameters.Linear(direction.DtBias, 1, inner, bias);
                    var aLog = new double[inner * n];
                    for (int i = 0; i < inner; i++)
                        for (int j = 0; j < n; j++) aLog[i * n + j] = Math.Log(j + 1);
                    TorchParameters.Linear(direction.ALog, 1, inner * n, aLog);
                    TorchParameters.Linear(direction.Skip, 1, inner, Enumerable.Repeat(1.0, inner).ToArray());
                }
            }
        }
        Head.Initialize(random);
        Auxiliary.Initialize(random);
    }

    /// <summary>
    /// Loads an official VMamba UperNet state dict: <c>backbone.*</c> (<c>Backbone_VSSM</c>: <c>patch_embed</c>,
    /// <c>layers.{i}.blocks.{j}</c>, <c>layers.{i}.downsample</c>, <c>outnorm{i}</c>), <c>decode_head.*</c> (mmseg
    /// <c>UPerHead</c>) and <c>auxiliary_head.*</c> (<c>FCNHead</c>). Each SS2D's stacked per-direction tensors
    /// (<c>x_proj_weight [K, R + 2N, D]</c>, <c>dt_projs_weight [K, D, R]</c>, <c>dt_projs_bias [K, D]</c>,
    /// <c>A_logs [K·D, N]</c>, <c>Ds [K·D]</c>) are split across the four scan directions.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        LoadConv(StemConv1, source, "backbone.patch_embed.0", bias: true);
        LoadNorm(StemNorm1, source, "backbone.patch_embed.2");
        LoadConv(StemConv2, source, "backbone.patch_embed.5", bias: true);
        LoadNorm(StemNorm2, source, "backbone.patch_embed.7");
        for (int s = 0; s < Stages.Count; s++)
        {
            int d = c.Width(s), inner = c.InnerDim(s), rank = c.DtRank(s), n = c.StateDim, width = rank + 2 * n;
            var stage = Stages[s];
            for (int b = 0; b < stage.Blocks.Length; b++)
            {
                string name = $"backbone.layers.{s}.blocks.{b}";
                var block = stage.Blocks[b];
                var op = block.Mixer;
                LoadNorm(block.Norm, source, name + ".norm");
                LoadLinear2d(op.InProjection, source, name + ".op.in_proj", bias: false);
                LoadConv(op.Depthwise, source, name + ".op.conv2d", bias: false);
                double[] xProj = source.Read(name + ".op.x_proj_weight", new[] { Directions, width, inner });
                double[] dtWeight = source.Read(name + ".op.dt_projs_weight", new[] { Directions, inner, rank });
                double[] dtBias = source.Read(name + ".op.dt_projs_bias", new[] { Directions, inner });
                double[] aLogs = source.Read(name + ".op.A_logs", new[] { Directions * inner, n });
                double[] ds = source.Read(name + ".op.Ds", new[] { Directions * inner });
                for (int k = 0; k < Directions; k++)
                {
                    var direction = op.Directions[k];
                    TorchParameters.Linear(direction.XProjection, inner, width, Slice(xProj, k, width * inner));
                    TorchParameters.Linear(direction.DtProjection, rank, inner, Slice(dtWeight, k, inner * rank));
                    TorchParameters.Linear(direction.DtBias, 1, inner, Slice(dtBias, k, inner));
                    TorchParameters.Linear(direction.ALog, 1, inner * n, Slice(aLogs, k, inner * n));
                    TorchParameters.Linear(direction.Skip, 1, inner, Slice(ds, k, inner));
                }
                LoadNorm(op.OutNorm, source, name + ".op.out_norm");
                LoadLinear2d(op.OutProjection, source, name + ".op.out_proj", bias: false);
                LoadNorm(block.Norm2, source, name + ".norm2");
                LoadLinear2d(block.Fc1, source, name + ".mlp.fc1", bias: true);
                LoadLinear2d(block.Fc2, source, name + ".mlp.fc2", bias: true);
            }
            LoadNorm(stage.OutputNorm, source, $"backbone.outnorm{s}");
            if (stage.Down is { } down)
            {
                LoadConv(down.Conv, source, $"backbone.layers.{s}.downsample.1", bias: true);
                LoadNorm(down.Norm, source, $"backbone.layers.{s}.downsample.3");
            }
        }
        Head.Load(source, "decode_head");
        Auxiliary.Load(source, "auxiliary_head");
    }

    private static double[] Slice(double[] values, int index, int count)
    {
        var slice = new double[count];
        Array.Copy(values, (long)index * count, slice, 0, count);
        return slice;
    }

    private static void LoadConv(ConvolutionalLayer<T> conv, AiDotNet.ModelLoading.TorchTensorSource source, string name, bool bias)
        => TorchParameters.Conv2d(conv, source, name + ".weight",
            new[] { conv.OutputDepth, conv.InputDepth / conv.Groups, conv.KernelSize, conv.KernelSize }, bias ? name + ".bias" : null);

    // Linear2d: an nn.Linear weight [out, in] applied as a 1x1 convolution.
    private static void LoadLinear2d(ConvolutionalLayer<T> conv, AiDotNet.ModelLoading.TorchTensorSource source, string name, bool bias)
        => TorchParameters.Conv2d(conv, source, name + ".weight", new[] { conv.OutputDepth, conv.InputDepth }, bias ? name + ".bias" : null);

    private void LoadNorm(Norm2d norm, AiDotNet.ModelLoading.TorchTensorSource source, string name)
        => TorchParameters.LayerNorm(_engine, norm.Norm, source, name + ".weight", name + ".bias");

    // expm1 without loss of precision for small arguments (dt is at least 1e-4).
    private static double ExpM1(double x) => Math.Abs(x) < 1e-5 ? x + x * x / 2 + x * x * x / 6 : Math.Exp(x) - 1;

    private static double[] Uniform(Random random, int count, double bound)
    {
        var v = new double[count];
        for (int i = 0; i < count; i++) v[i] = (2 * random.NextDouble() - 1) * bound;
        return v;
    }

    private static void Gaussian(ConvolutionalLayer<T> conv, Random random)
    {
        int k = conv.KernelSize, weights = conv.OutputDepth * conv.InputDepth / conv.Groups * k * k;
        var values = TorchParameters.Gaussian<double>(random, weights, 0.02).ToArray();
        if (conv.GetBiases() is not null) values = values.Concat(new double[conv.OutputDepth]).ToArray();
        conv.SetParameters(new Vector<T>(values.Select(NumOps.FromDouble).ToArray()));
    }

    private static void TorchDefault(ConvolutionalLayer<T> conv, Random random)
    {
        int k = conv.KernelSize, fanIn = conv.InputDepth / conv.Groups * k * k, weights = conv.OutputDepth * fanIn;
        bool bias = conv.GetBiases() is not null;
        var values = Uniform(random, weights + (bias ? conv.OutputDepth : 0), 1.0 / Math.Sqrt(fanIn));
        conv.SetParameters(new Vector<T>(values.Select(NumOps.FromDouble).ToArray()));
    }

    /// <summary>
    /// The trainable parameters of the official model with this configuration: <c>Backbone_VSSM</c> (its classifier
    /// deleted, an output LayerNorm per stage), mmseg's <c>UPerHead</c> and <c>FCNHead</c> (ConvModules: bias-free
    /// convolution and batch norm; a 1x1 <c>conv_seg</c> with bias).
    /// </summary>
    internal static long ParameterCount(VMambaConfiguration c)
    {
        long ConvP(long i, long o, long k, bool bias, long groups = 1) => i / groups * o * k * k + (bias ? o : 0);
        long Ln(long ch) => 2 * ch;
        long ConvModule(long i, long o, long k) => ConvP(i, o, k, false) + 2 * o;
        long d0 = c.Dim;
        long total = ConvP(c.Channels, d0 / 2, 3, true) + Ln(d0 / 2) + ConvP(d0 / 2, d0, 3, true) + Ln(d0);
        for (int s = 0; s < 4; s++)
        {
            long d = c.Width(s), inner = c.InnerDim(s), rank = c.DtRank(s), n = c.StateDim, hidden = (long)(d * c.MlpRatio);
            long ss2d = d * inner + ConvP(inner, inner, c.ConvKernel, false, inner)
                + Directions * ((rank + 2 * n) * inner + inner * rank + inner + inner * n + inner)
                + Ln(inner) + inner * d;
            long block = Ln(d) + ss2d + Ln(d) + ConvP(d, hidden, 1, true) + ConvP(hidden, d, 1, true);
            total += c.Depths[s] * block + Ln(d);
            if (s < 3) total += ConvP(d, c.Width(s + 1), 3, true) + Ln(c.Width(s + 1));
        }
        long ch = c.HeadChannels, last = c.Width(3);
        total += c.PoolScales.Length * ConvModule(last, ch, 1) + ConvModule(last + c.PoolScales.Length * ch, ch, 3);
        for (int s = 0; s < 3; s++) total += ConvModule(c.Width(s), ch, 1) + ConvModule(ch, ch, 3);
        total += ConvModule(4 * ch, ch, 3) + ConvP(ch, c.Classes, 1, true);
        total += ConvModule(c.Width(c.AuxiliaryIndex), c.AuxiliaryChannels, 3) + ConvP(c.AuxiliaryChannels, c.Classes, 1, true);
        return total;
    }

    // LayerNorm2d: a LayerNorm over the channels of a [B, C, H, W] map.
    internal sealed class Norm2d
    {
        internal Norm2d(LayerNormalizationLayer<T> norm) => Norm = norm;

        internal LayerNormalizationLayer<T> Norm { get; private set; }

        internal Tensor<T> Forward(IEngine engine, Tensor<T> x)
        {
            int b = x.Shape[0], ch = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
            var rows = engine.Reshape(engine.TensorPermute(x, new[] { 0, 2, 3, 1 }), new[] { b * h * w, ch });
            return engine.TensorPermute(engine.Reshape(Norm.Forward(rows), new[] { b, h, w, ch }), new[] { 0, 3, 1, 2 });
        }
    }

    internal sealed record ScanDirection(BiasFreeLinearLayer<T> XProjection, BiasFreeLinearLayer<T> DtProjection,
        BiasFreeLinearLayer<T> DtBias, BiasFreeLinearLayer<T> ALog, BiasFreeLinearLayer<T> Skip);

    internal sealed record SS2D(ConvolutionalLayer<T> InProjection, ConvolutionalLayer<T> Depthwise, ScanDirection[] Directions,
        Norm2d OutNorm, ConvolutionalLayer<T> OutProjection);

    internal sealed record VssBlock(Norm2d Norm, SS2D Mixer, Norm2d Norm2, ConvolutionalLayer<T> Fc1, ConvolutionalLayer<T> Fc2,
        double DropPathRate);

    internal sealed record Downsample(ConvolutionalLayer<T> Conv, Norm2d Norm);

    internal sealed record Stage(VssBlock[] Blocks, Norm2d OutputNorm, Downsample? Down);
}
