using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// The widths and depths of a PIDNet, as <c>get_seg_model</c> in the official repository (XuJiacong/PIDNet,
/// models/pidnet.py) passes them to <c>PIDNet(m, n, num_classes, planes, ppm_planes, head_planes)</c>.
/// </summary>
internal sealed record PIDNetConfiguration
{
    /// <summary>Image channels (the reference's stem takes RGB).</summary>
    public int Channels { get; init; } = 3;

    /// <summary>Segmentation classes (19 for Cityscapes).</summary>
    public int Classes { get; init; } = 19;

    /// <summary>The base width: the stem and the first stage are this wide, and every later width is a multiple of it.</summary>
    public int Planes { get; init; } = 32;

    /// <summary><c>m</c>: basic blocks in the I branch's first two stages and in each P-branch stage. With 2, the D branch
    /// is the light one (a bottleneck stage, PAPPM and Light-Bag); otherwise it uses basic blocks, DAPPM and Bag.</summary>
    public int M { get; init; } = 2;

    /// <summary><c>n</c>: basic blocks in the I branch's third and fourth stages.</summary>
    public int N { get; init; } = 3;

    /// <summary>The width of each pyramid-pooling branch.</summary>
    public int PpmPlanes { get; init; } = 96;

    /// <summary>The hidden width of the two class heads.</summary>
    public int HeadPlanes { get; init; } = 128;

    /// <summary>The configuration the official <c>get_seg_model</c> builds for a model name: PIDNet-S, -M or -L.</summary>
    public static PIDNetConfiguration For(PIDNetModelSize size, int channels, int classes) => size switch
    {
        PIDNetModelSize.Small => new() { Channels = channels, Classes = classes, Planes = 32, M = 2, N = 3, PpmPlanes = 96, HeadPlanes = 128 },
        PIDNetModelSize.Medium => new() { Channels = channels, Classes = classes, Planes = 64, M = 2, N = 3, PpmPlanes = 96, HeadPlanes = 128 },
        PIDNetModelSize.Large => new() { Channels = channels, Classes = classes, Planes = 64, M = 3, N = 4, PpmPlanes = 112, HeadPlanes = 256 },
        _ => throw new ArgumentOutOfRangeException(nameof(size), size, "Unknown PIDNet size."),
    };
}

/// <summary>
/// PIDNet (Xu, Xiong and Bhattacharyya, CVPR 2023) as the official <c>models/pidnet.py</c> and
/// <c>models/model_utils.py</c> build it: the I branch (a ResNet-style stem and basic-block stages to 1/32, a bottleneck
/// stage to 1/64 and PAPPM or DAPPM pyramid pooling), the P branch (basic blocks at 1/8 that take the I branch's context
/// through two pixel-attention-guided fusions, <c>PagFM</c>), the D branch (boundary detail at 1/8, fed the I branch's
/// differences), the boundary-attention-guided fusion of the three (<c>Light_Bag</c> or <c>Bag</c>) and the class head,
/// plus the two training heads (<c>seghead_p</c> on the P branch, <c>seghead_d</c> for the boundary map).
/// </summary>
/// <remarks>
/// <para>Every convolution and batch norm of the reference is a layer here, with the same shape and the same bias
/// (the stem's two convolutions and the heads' last convolutions have one; every other convolution is followed by
/// batch norm and has none). Batch norm has the reference's momentum 0.1 and ε 1e-5.</para>
/// <para>One generalization: the reference resizes the I branch's maps to <c>input // 8</c>, which equals the P branch's
/// size only for sides divisible by 8 (it fails on others). This resizes them to the P branch's actual size, the same
/// map for every input the reference accepts.</para>
/// </remarks>
internal sealed class PIDNetNetwork<T> : ILayerAliasOwner<T>
{
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "PIDNet");

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<ConvolutionalLayer<T>> _convolutions = new();
    private readonly List<BatchNormalizationLayer<T>> _norms = new();

    // I branch.
    private readonly ConvolutionalLayer<T> _stem1, _stem2;
    private readonly BatchNormalizationLayer<T> _stemNorm1, _stemNorm2;
    private readonly Block[] _layer1, _layer2, _layer3, _layer4, _layer5;
    // P branch.
    private readonly ConvNorm _compression3, _compression4;
    private readonly PagFM _pag3, _pag4;
    private readonly Block[] _layer3P, _layer4P, _layer5P;
    // D branch.
    private readonly Block _layer3D;
    private readonly Block[] _layer4D, _layer5D;
    private readonly ConvNorm _diff3, _diff4;
    private readonly PyramidPooling _spp;
    private readonly Fusion _dfm;
    // Heads.
    private readonly SegmentHead _headP, _headD, _final;

    internal PIDNetNetwork(IEngine engine, List<LayerBase<T>> layers, PIDNetConfiguration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        Configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        var c = configuration;
        if (c.Channels <= 0 || c.Classes <= 0 || c.Planes <= 0 || c.M <= 0 || c.N <= 0 || c.PpmPlanes <= 0 || c.HeadPlanes <= 0)
            throw new ArgumentOutOfRangeException(nameof(configuration), "Every PIDNet width and depth must be positive.");
        _constructionEngine = engine;
        int p = c.Planes;

        _stem1 = Conv(layers, c.Channels, p, 3, stride: 2, bias: true);
        _stemNorm1 = Norm(layers, p);
        _stem2 = Conv(layers, p, p, 3, stride: 2, bias: true);
        _stemNorm2 = Norm(layers, p);
        _layer1 = MakeLayer(layers, false, p, p, c.M);
        _layer2 = MakeLayer(layers, false, p, 2 * p, c.M, stride: 2);
        _layer3 = MakeLayer(layers, false, 2 * p, 4 * p, c.N, stride: 2);
        _layer4 = MakeLayer(layers, false, 4 * p, 8 * p, c.N, stride: 2);
        _layer5 = MakeLayer(layers, true, 8 * p, 8 * p, 2, stride: 2);

        _compression3 = ConvNormOf(layers, 4 * p, 2 * p, 1);
        _compression4 = ConvNormOf(layers, 8 * p, 2 * p, 1);
        _pag3 = new PagFM(ConvNormOf(layers, 2 * p, p, 1), ConvNormOf(layers, 2 * p, p, 1));
        _pag4 = new PagFM(ConvNormOf(layers, 2 * p, p, 1), ConvNormOf(layers, 2 * p, p, 1));
        _layer3P = MakeLayer(layers, false, 2 * p, 2 * p, c.M);
        _layer4P = MakeLayer(layers, false, 2 * p, 2 * p, c.M);
        _layer5P = MakeLayer(layers, true, 2 * p, 2 * p, 1);

        if (c.M == 2)
        {
            _layer3D = MakeSingle(layers, false, 2 * p, p);
            _layer4D = MakeLayer(layers, true, p, p, 1);
            _diff3 = ConvNormOf(layers, 4 * p, p, 3);
            _diff4 = ConvNormOf(layers, 8 * p, 2 * p, 3);
            _spp = PyramidPooling.Parallel(this, layers, 16 * p, c.PpmPlanes, 4 * p);
            _dfm = new LightBag(ConvNormOf(layers, 4 * p, 4 * p, 1), ConvNormOf(layers, 4 * p, 4 * p, 1));
        }
        else
        {
            _layer3D = MakeSingle(layers, false, 2 * p, 2 * p);
            _layer4D = new[] { MakeSingle(layers, false, 2 * p, 2 * p) };
            _diff3 = ConvNormOf(layers, 4 * p, 2 * p, 3);
            _diff4 = ConvNormOf(layers, 8 * p, 2 * p, 3);
            _spp = PyramidPooling.Deep(this, layers, 16 * p, c.PpmPlanes, 4 * p);
            _dfm = new Bag(NormReluConvOf(layers, 4 * p, 4 * p, 3));
        }
        _layer5D = MakeLayer(layers, true, 2 * p, 2 * p, 1);

        _headP = HeadOf(layers, 2 * p, c.HeadPlanes, c.Classes);
        _headD = HeadOf(layers, 2 * p, p, 1);
        _final = HeadOf(layers, 4 * p, c.HeadPlanes, c.Classes);
    }

    internal PIDNetConfiguration Configuration { get; }

    /// <summary>
    /// Runs the network on images <c>[B, C, H, W]</c>. <c>Main</c> is the class logits at 1/8 of the image
    /// (<c>x_</c> of the reference's forward); with <paramref name="withAuxiliary"/> the training heads' outputs are
    /// returned too: the P branch's class logits after the first fusion and the one-channel boundary logits, both at 1/8.
    /// </summary>
    internal (Tensor<T> Main, Tensor<T>? Detail, Tensor<T>? Boundary) Forward(Tensor<T> images, bool withAuxiliary)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (images.Rank != 4) throw new ArgumentException($"Expected images [B, C, H, W], got rank {images.Rank}.", nameof(images));
        var e = _engine;
        var x = e.ReLU(_stemNorm1.Forward(_stem1.Forward(images)));
        x = e.ReLU(_stemNorm2.Forward(_stem2.Forward(x)));
        x = Run(_layer1, x);
        x = e.ReLU(Run(_layer2, e.ReLU(x)));
        var xP = Run(_layer3P, x);
        var xD = _layer3D.Forward(e, x);
        int h = xP.Shape[2], w = xP.Shape[3];

        x = e.ReLU(Run(_layer3, x));
        xP = _pag3.Forward(e, xP, _compression3.Forward(e, x));
        xD = e.TensorAdd(xD, SpatialResampling.Resize(e, _diff3.Forward(e, x), h, w));
        // The reference's ReLU works in place, so the training heads read the rectified P and D maps, not the maps before it.
        xP = e.ReLU(xP);
        var tempP = xP;

        x = e.ReLU(Run(_layer4, x));
        xP = Run(_layer4P, xP);
        xD = Run(_layer4D, e.ReLU(xD));
        xP = _pag4.Forward(e, xP, _compression4.Forward(e, x));
        xD = e.TensorAdd(xD, SpatialResampling.Resize(e, _diff4.Forward(e, x), h, w));
        xD = e.ReLU(xD);
        var tempD = xD;

        xP = Run(_layer5P, e.ReLU(xP));
        xD = Run(_layer5D, xD);
        x = SpatialResampling.Resize(e, _spp.Forward(e, Run(_layer5, x)), h, w);

        var main = _final.Forward(e, _dfm.Forward(e, xP, x, xD));
        return withAuxiliary ? (main, _headP.Forward(e, tempP), _headD.Forward(e, tempD)) : (main, null, null);
    }

    private Tensor<T> Run(Block[] blocks, Tensor<T> x)
    {
        foreach (var block in blocks) x = block.Forward(_engine, x);
        return x;
    }

    /// <summary>
    /// The reference's initialization: Kaiming-normal convolution weights (fan-out, ReLU gain), batch-norm weights 1 and
    /// biases 0; the convolution biases keep <c>nn.Conv2d</c>'s default, uniform within ±1/√fan-in.
    /// </summary>
    internal void InitializeLikeReference(Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        var numOps = MathHelper.GetNumericOperations<T>();
        foreach (var conv in _convolutions)
        {
            int k = conv.KernelSize, outputs = conv.OutputDepth, fanIn = conv.InputDepth / conv.Groups * k * k;
            var weights = TorchParameters.Gaussian<double>(random, outputs * fanIn, Math.Sqrt(2.0 / (outputs * k * k))).ToArray();
            double bound = 1.0 / Math.Sqrt(fanIn);
            var values = conv.GetBiases() is null
                ? weights
                : weights.Concat(Enumerable.Range(0, outputs).Select(_ => (2 * random.NextDouble() - 1) * bound)).ToArray();
            conv.SetParameters(new Vector<T>(values.Select(numOps.FromDouble).ToArray()));
        }
        foreach (var norm in _norms)
        {
            int n = norm.GetGamma().Length;
            TorchParameters.BatchNorm(norm, Enumerable.Repeat(1.0, n).ToArray(), new double[n], new double[n], Enumerable.Repeat(1.0, n).ToArray());
        }
    }

    /// <summary>
    /// Loads the official PIDNet's state dict (<c>models/pidnet.py</c> names: <c>conv1.0</c>, <c>layer3_.1.bn2</c>,
    /// <c>spp.scale_process.2</c>, ...) into this network: every convolution and batch norm, running statistics included.
    /// The training heads (<c>seghead_p</c>, <c>seghead_d</c>) are read too, so a <c>get_pred_model</c> checkpoint, which
    /// has none, needs a source that supplies them.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        LoadConv(_stem1, source, "conv1.0", bias: true);
        LoadNorm(_stemNorm1, source, "conv1.1");
        LoadConv(_stem2, source, "conv1.3", bias: true);
        LoadNorm(_stemNorm2, source, "conv1.4");
        LoadLayer(_layer1, source, "layer1");
        LoadLayer(_layer2, source, "layer2");
        LoadLayer(_layer3, source, "layer3");
        LoadLayer(_layer4, source, "layer4");
        LoadLayer(_layer5, source, "layer5");
        _compression3.Load(source, "compression3");
        _compression4.Load(source, "compression4");
        _pag3.Load(source, "pag3");
        _pag4.Load(source, "pag4");
        LoadLayer(_layer3P, source, "layer3_");
        LoadLayer(_layer4P, source, "layer4_");
        LoadLayer(_layer5P, source, "layer5_");
        _layer3D.Load(source, "layer3_d");
        // With m = 2 layer4_d is _make_layer's Sequential (layer4_d.0); otherwise _make_single_layer's lone block.
        if (Configuration.M == 2) LoadLayer(_layer4D, source, "layer4_d");
        else _layer4D[0].Load(source, "layer4_d");
        _diff3.Load(source, "diff3");
        _diff4.Load(source, "diff4");
        _spp.Load(source, "spp");
        _dfm.Load(source, "dfm");
        LoadLayer(_layer5D, source, "layer5_d");
        _headP.Load(source, "seghead_p");
        _headD.Load(source, "seghead_d");
        _final.Load(source, "final_layer");
    }

    private static void LoadLayer(Block[] blocks, AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        for (int i = 0; i < blocks.Length; i++) blocks[i].Load(source, $"{name}.{i}");
    }

    private static void LoadConv(ConvolutionalLayer<T> conv, AiDotNet.ModelLoading.TorchTensorSource source, string name, bool bias = false)
        => TorchParameters.Conv2d(conv, source, name + ".weight",
            new[] { conv.OutputDepth, conv.InputDepth / conv.Groups, conv.KernelSize, conv.KernelSize }, bias ? name + ".bias" : null);

    private static void LoadNorm(BatchNormalizationLayer<T> norm, AiDotNet.ModelLoading.TorchTensorSource source, string name)
        => TorchParameters.BatchNorm(norm, source, name + ".", norm.GetGamma().Length);

    // ------------------------------------------------------------------ construction

    private ConvolutionalLayer<T> Conv(List<LayerBase<T>> layers, int inputs, int outputs, int kernel, int stride = 1, bool bias = false,
        int groups = 1)
    {
        var conv = ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, stride, padding: kernel / 2, groups: groups,
            biasMode: bias ? BiasMode.Always : BiasMode.Never);
        layers.Add(conv);
        _convolutions.Add(conv);
        return conv;
    }

    private BatchNormalizationLayer<T> Norm(List<LayerBase<T>> layers, int channels)
    {
        var norm = new BatchNormalizationLayer<T>(channels, 1e-5, 0.9);
        layers.Add(norm);
        _norms.Add(norm);
        return norm;
    }

    private ConvNorm ConvNormOf(List<LayerBase<T>> layers, int inputs, int outputs, int kernel, int stride = 1)
        => new(Conv(layers, inputs, outputs, kernel, stride), Norm(layers, outputs));

    private NormReluConv NormReluConvOf(List<LayerBase<T>> layers, int inputs, int outputs, int kernel, int groups = 1)
    {
        var norm = Norm(layers, inputs);
        return new NormReluConv(norm, Conv(layers, inputs, outputs, kernel, groups: groups));
    }

    private SegmentHead HeadOf(List<LayerBase<T>> layers, int inputs, int hidden, int outputs)
    {
        var norm1 = Norm(layers, inputs);
        var conv1 = Conv(layers, inputs, hidden, 3);
        var norm2 = Norm(layers, hidden);
        return new SegmentHead(norm1, conv1, norm2, Conv(layers, hidden, outputs, 1, bias: true));
    }

    private Block NewBlock(List<LayerBase<T>> layers, bool bottleneck, int inputs, int planes, int stride, bool noRelu)
    {
        int expansion = bottleneck ? 2 : 1;
        Block block;
        if (bottleneck)
        {
            var c1 = ConvNormOf(layers, inputs, planes, 1);
            var c2 = ConvNormOf(layers, planes, planes, 3, stride);
            block = new Block(new[] { c1, c2, ConvNormOf(layers, planes, planes * expansion, 1) }, noRelu);
        }
        else
        {
            var c1 = ConvNormOf(layers, inputs, planes, 3, stride);
            block = new Block(new[] { c1, ConvNormOf(layers, planes, planes, 3) }, noRelu);
        }
        if (stride != 1 || inputs != planes * expansion) block.Downsample = ConvNormOf(layers, inputs, planes * expansion, 1, stride);
        return block;
    }

    // _make_layer: the first block takes the block type's default no_relu (False for BasicBlock, True for Bottleneck),
    // the last of several has no ReLU, the ones between have it.
    private Block[] MakeLayer(List<LayerBase<T>> layers, bool bottleneck, int inputs, int planes, int count, int stride = 1)
    {
        var blocks = new Block[count];
        blocks[0] = NewBlock(layers, bottleneck, inputs, planes, stride, noRelu: bottleneck);
        int expanded = planes * (bottleneck ? 2 : 1);
        for (int i = 1; i < count; i++) blocks[i] = NewBlock(layers, bottleneck, expanded, planes, 1, noRelu: i == count - 1);
        return blocks;
    }

    // _make_single_layer: one block without the final ReLU.
    private Block MakeSingle(List<LayerBase<T>> layers, bool bottleneck, int inputs, int planes)
        => NewBlock(layers, bottleneck, inputs, planes, 1, noRelu: true);

    // ------------------------------------------------------------------ parameter count

    /// <summary>
    /// The trainable parameters of the reference <c>PIDNet</c> with this configuration, counted from its constructor
    /// (each convolution's weights and bias, each batch norm's weight and bias): with the two training heads
    /// (<c>augment=True</c>, as <c>get_seg_model</c> builds it) or without them (<c>get_pred_model</c>, the published
    /// counts).
    /// </summary>
    internal static long ParameterCount(PIDNetConfiguration c, bool withTrainingHeads = true)
    {
        long Conv(long i, long o, long k, bool bias = false, long groups = 1) => i / groups * o * k * k + (bias ? o : 0);
        long Bn(long ch) => 2 * ch;
        long ConvBn(long i, long o, long k) => Conv(i, o, k) + Bn(o);
        long Block(bool bottleneck, long i, long planes, int stride)
        {
            long e = bottleneck ? 2 : 1;
            long body = bottleneck
                ? ConvBn(i, planes, 1) + ConvBn(planes, planes, 3) + ConvBn(planes, 2 * planes, 1)
                : ConvBn(i, planes, 3) + ConvBn(planes, planes, 3);
            return body + (stride != 1 || i != planes * e ? ConvBn(i, planes * e, 1) : 0);
        }
        long Layer(bool bottleneck, long i, long planes, int count, int stride = 1)
        {
            long total = Block(bottleneck, i, planes, stride);
            for (int b = 1; b < count; b++) total += Block(bottleneck, planes * (bottleneck ? 2 : 1), planes, 1);
            return total;
        }
        long NormReluConv(long i, long o, long k, long groups = 1) => Bn(i) + Conv(i, o, k, groups: groups);
        long Head(long i, long hidden, long o) => Bn(i) + Conv(i, hidden, 3) + Bn(hidden) + Conv(hidden, o, 1, bias: true);

        long p = c.Planes, b = c.PpmPlanes;
        long total = Conv(c.Channels, p, 3, bias: true) + Bn(p) + Conv(p, p, 3, bias: true) + Bn(p);
        total += Layer(false, p, p, c.M) + Layer(false, p, 2 * p, c.M, 2) + Layer(false, 2 * p, 4 * p, c.N, 2)
            + Layer(false, 4 * p, 8 * p, c.N, 2) + Layer(true, 8 * p, 8 * p, 2, 2);
        total += ConvBn(4 * p, 2 * p, 1) + ConvBn(8 * p, 2 * p, 1) + 2 * (ConvBn(2 * p, p, 1) + ConvBn(2 * p, p, 1));
        total += Layer(false, 2 * p, 2 * p, c.M) + Layer(false, 2 * p, 2 * p, c.M) + Layer(true, 2 * p, 2 * p, 1);
        long in16 = 16 * p, out4 = 4 * p;
        long pyramid = 5 * NormReluConv(in16, b, 1) + NormReluConv(5 * b, out4, 1) + NormReluConv(in16, out4, 1);
        if (c.M == 2)
        {
            total += Block(false, 2 * p, p, 1) + Layer(true, p, p, 1) + ConvBn(4 * p, p, 3) + ConvBn(8 * p, 2 * p, 3);
            total += pyramid + NormReluConv(4 * b, 4 * b, 3, groups: 4) + 2 * ConvBn(4 * p, 4 * p, 1);
        }
        else
        {
            total += Block(false, 2 * p, 2 * p, 1) + Block(false, 2 * p, 2 * p, 1) + ConvBn(4 * p, 2 * p, 3) + ConvBn(8 * p, 2 * p, 3);
            total += pyramid + 4 * NormReluConv(b, b, 3) + NormReluConv(4 * p, 4 * p, 3);
        }
        total += Layer(true, 2 * p, 2 * p, 1);
        total += Head(4 * p, c.HeadPlanes, c.Classes);
        if (withTrainingHeads) total += Head(2 * p, c.HeadPlanes, c.Classes) + Head(2 * p, p, 1);
        return total;
    }

    // ------------------------------------------------------------------ blocks

    private sealed class ConvNorm
    {
        internal ConvNorm(ConvolutionalLayer<T> conv, BatchNormalizationLayer<T> norm)
        {
            Conv = conv;
            Norm = norm;
        }

        internal ConvolutionalLayer<T> Conv { get; private set; }
        internal BatchNormalizationLayer<T> Norm { get; private set; }

        internal Tensor<T> Forward(IEngine engine, Tensor<T> x) => Norm.Forward(Conv.Forward(x));

        // nn.Sequential(conv, BN): name.0 and name.1.
        internal void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name) => Load(source, name + ".0", name + ".1");

        internal void Load(AiDotNet.ModelLoading.TorchTensorSource source, string convName, string normName)
        {
            LoadConv(Conv, source, convName);
            LoadNorm(Norm, source, normName);
        }
    }

    // BN -> ReLU -> conv (the pyramid pooling modules' and Bag's sequences).
    private sealed class NormReluConv
    {
        internal NormReluConv(BatchNormalizationLayer<T> norm, ConvolutionalLayer<T> conv)
        {
            Norm = norm;
            Conv = conv;
        }

        internal BatchNormalizationLayer<T> Norm { get; private set; }
        internal ConvolutionalLayer<T> Conv { get; private set; }

        internal Tensor<T> Forward(IEngine engine, Tensor<T> x) => Conv.Forward(engine.ReLU(Norm.Forward(x)));

        // nn.Sequential([pool,] BN, ReLU, conv): the norm at index first and the convolution two after it.
        internal void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name, int first = 0)
        {
            LoadNorm(Norm, source, $"{name}.{first}");
            LoadConv(Conv, source, $"{name}.{first + 2}");
        }
    }

    // BasicBlock (two 3x3 conv-BN pairs) or Bottleneck (1x1, 3x3, 1x1 with expansion 2): ReLU between the pairs, the
    // residual (through the 1x1 conv-BN downsample when the shape changes) added, then ReLU unless no_relu.
    private sealed class Block
    {
        internal Block(ConvNorm[] body, bool noRelu)
        {
            Body = body;
            NoRelu = noRelu;
        }

        internal ConvNorm[] Body { get; }
        internal ConvNorm? Downsample { get; set; }
        internal bool NoRelu { get; }

        internal Tensor<T> Forward(IEngine engine, Tensor<T> x)
        {
            var y = x;
            for (int i = 0; i < Body.Length; i++)
            {
                y = Body[i].Forward(engine, y);
                if (i < Body.Length - 1) y = engine.ReLU(y);
            }
            y = engine.TensorAdd(y, Downsample is null ? x : Downsample.Forward(engine, x));
            return NoRelu ? y : engine.ReLU(y);
        }

        // BasicBlock / Bottleneck: conv1, bn1, conv2, bn2[, conv3, bn3] and downsample.0, downsample.1.
        internal void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name)
        {
            for (int i = 0; i < Body.Length; i++) Body[i].Load(source, $"{name}.conv{i + 1}", $"{name}.bn{i + 1}");
            Downsample?.Load(source, name + ".downsample");
        }
    }

    // segmenthead: BN, ReLU, 3x3 conv, BN, ReLU, 1x1 conv with bias.
    private sealed class SegmentHead
    {
        internal SegmentHead(BatchNormalizationLayer<T> norm1, ConvolutionalLayer<T> conv1, BatchNormalizationLayer<T> norm2,
            ConvolutionalLayer<T> conv2)
        {
            Norm1 = norm1;
            Conv1 = conv1;
            Norm2 = norm2;
            Conv2 = conv2;
        }

        internal BatchNormalizationLayer<T> Norm1 { get; private set; }
        internal ConvolutionalLayer<T> Conv1 { get; private set; }
        internal BatchNormalizationLayer<T> Norm2 { get; private set; }
        internal ConvolutionalLayer<T> Conv2 { get; private set; }

        internal Tensor<T> Forward(IEngine engine, Tensor<T> x)
            => Conv2.Forward(engine.ReLU(Norm2.Forward(Conv1.Forward(engine.ReLU(Norm1.Forward(x))))));

        internal void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name)
        {
            LoadNorm(Norm1, source, name + ".bn1");
            LoadConv(Conv1, source, name + ".conv1");
            LoadNorm(Norm2, source, name + ".bn2");
            LoadConv(Conv2, source, name + ".conv2", bias: true);
        }
    }

    // PagFM: σ(Σ_c f_x(x) · up(f_y(y))) blends the P-branch map x with the upsampled I-branch map y.
    private sealed class PagFM
    {
        internal PagFM(ConvNorm fX, ConvNorm fY)
        {
            FX = fX;
            FY = fY;
        }

        internal ConvNorm FX { get; }
        internal ConvNorm FY { get; }

        internal Tensor<T> Forward(IEngine engine, Tensor<T> x, Tensor<T> y)
        {
            int h = x.Shape[2], w = x.Shape[3];
            var query = SpatialResampling.Resize(engine, FY.Forward(engine, y), h, w);
            var key = FX.Forward(engine, x);
            var similarity = engine.Sigmoid(engine.ReduceSum(engine.TensorMultiply(key, query), new[] { 1 }, true));
            var shape = x.Shape.ToArray();
            var s = engine.TensorBroadcastTo(similarity, shape);
            var upsampled = SpatialResampling.Resize(engine, y, h, w);
            return engine.TensorAdd(x, engine.TensorMultiply(s, engine.TensorSubtract(upsampled, x)));
        }

        internal void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name)
        {
            FX.Load(source, name + ".f_x");
            FY.Load(source, name + ".f_y");
        }
    }

    private abstract class Fusion
    {
        internal abstract Tensor<T> Forward(IEngine engine, Tensor<T> p, Tensor<T> i, Tensor<T> d);

        internal abstract void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name);
    }

    // Light_Bag: conv_p((1 − σ(d))·i + p) + conv_i(i + σ(d)·p).
    private sealed class LightBag : Fusion
    {
        internal LightBag(ConvNorm convP, ConvNorm convI)
        {
            ConvP = convP;
            ConvI = convI;
        }

        internal ConvNorm ConvP { get; }
        internal ConvNorm ConvI { get; }

        internal override Tensor<T> Forward(IEngine engine, Tensor<T> p, Tensor<T> i, Tensor<T> d)
        {
            var edge = engine.Sigmoid(d);
            var pAdd = ConvP.Forward(engine, engine.TensorAdd(engine.TensorSubtract(i, engine.TensorMultiply(edge, i)), p));
            var iAdd = ConvI.Forward(engine, engine.TensorAdd(i, engine.TensorMultiply(edge, p)));
            return engine.TensorAdd(pAdd, iAdd);
        }

        internal override void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name)
        {
            ConvP.Load(source, name + ".conv_p");
            ConvI.Load(source, name + ".conv_i");
        }
    }

    // Bag: conv(σ(d)·p + (1 − σ(d))·i) through BN, ReLU and a 3x3 convolution.
    private sealed class Bag : Fusion
    {
        internal Bag(NormReluConv conv) => Conv = conv;

        internal NormReluConv Conv { get; }

        internal override Tensor<T> Forward(IEngine engine, Tensor<T> p, Tensor<T> i, Tensor<T> d)
        {
            var edge = engine.Sigmoid(d);
            return Conv.Forward(engine, engine.TensorAdd(i, engine.TensorMultiply(edge, engine.TensorSubtract(p, i))));
        }

        // conv = Sequential(BN, ReLU, 3x3 conv).
        internal override void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name) => Conv.Load(source, name + ".conv");
    }

    // PAPPM (parallel: the four pooled branches, each plus scale0, go through one grouped 3x3 convolution) and DAPPM
    // (deep: each pooled branch plus the previous branch's output goes through its own 3x3 convolution). Pools are
    // AvgPool2d(5, 2, 2), (9, 4, 4), (17, 8, 8) with count_include_pad and a global average.
    private sealed class PyramidPooling
    {
        private static readonly (int Kernel, int Stride, int Padding)[] Pools = { (5, 2, 2), (9, 4, 4), (17, 8, 8) };

        private PyramidPooling(NormReluConv[] scales, NormReluConv[] process, NormReluConv compression, NormReluConv shortcut, bool parallel)
        {
            Scales = scales;
            Process = process;
            Compression = compression;
            Shortcut = shortcut;
            IsParallel = parallel;
        }

        internal NormReluConv[] Scales { get; }
        internal NormReluConv[] Process { get; }
        internal NormReluConv Compression { get; }
        internal NormReluConv Shortcut { get; }
        internal bool IsParallel { get; }

        internal static PyramidPooling Parallel(PIDNetNetwork<T> owner, List<LayerBase<T>> layers, int inputs, int branch, int outputs)
        {
            var scales = Enumerable.Range(0, 5).Select(_ => owner.NormReluConvOf(layers, inputs, branch, 1)).ToArray();
            var process = new[] { owner.NormReluConvOf(layers, 4 * branch, 4 * branch, 3, groups: 4) };
            var compression = owner.NormReluConvOf(layers, 5 * branch, outputs, 1);
            return new PyramidPooling(scales, process, compression, owner.NormReluConvOf(layers, inputs, outputs, 1), true);
        }

        internal static PyramidPooling Deep(PIDNetNetwork<T> owner, List<LayerBase<T>> layers, int inputs, int branch, int outputs)
        {
            var scales = Enumerable.Range(0, 5).Select(_ => owner.NormReluConvOf(layers, inputs, branch, 1)).ToArray();
            var process = Enumerable.Range(0, 4).Select(_ => owner.NormReluConvOf(layers, branch, branch, 3)).ToArray();
            var compression = owner.NormReluConvOf(layers, 5 * branch, outputs, 1);
            return new PyramidPooling(scales, process, compression, owner.NormReluConvOf(layers, inputs, outputs, 1), false);
        }

        // scale0 = Sequential(BN, ReLU, conv); scale1..4 = Sequential(pool, BN, ReLU, conv); PAPPM's scale_process and
        // DAPPM's process1..4, compression and shortcut = Sequential(BN, ReLU, conv).
        internal void Load(AiDotNet.ModelLoading.TorchTensorSource source, string name)
        {
            Scales[0].Load(source, name + ".scale0");
            for (int s = 1; s < Scales.Length; s++) Scales[s].Load(source, $"{name}.scale{s}", first: 1);
            if (IsParallel) Process[0].Load(source, name + ".scale_process");
            else for (int k = 0; k < Process.Length; k++) Process[k].Load(source, $"{name}.process{k + 1}");
            Compression.Load(source, name + ".compression");
            Shortcut.Load(source, name + ".shortcut");
        }

        // Scales[0] is scale0 (no pooling); Scales[1..4] are scale1..scale4.
        internal Tensor<T> Forward(IEngine engine, Tensor<T> x)
        {
            int h = x.Shape[2], w = x.Shape[3];
            Tensor<T> Pooled(int s)
            {
                var pooled = s < 4
                    ? engine.AvgPool2D(x, Pools[s - 1].Kernel, Pools[s - 1].Stride, Pools[s - 1].Padding, true)
                    : SpatialResampling.AdaptiveAveragePool(engine, x, 1);
                return SpatialResampling.Resize(engine, Scales[s].Forward(engine, pooled), h, w);
            }
            var x0 = Scales[0].Forward(engine, x);
            var parts = new List<Tensor<T>> { x0 };
            if (IsParallel)
            {
                var scaled = new Tensor<T>[4];
                for (int s = 1; s <= 4; s++) scaled[s - 1] = engine.TensorAdd(Pooled(s), x0);
                parts.Add(Process[0].Forward(engine, engine.TensorConcatenate(scaled, 1)));
            }
            else
            {
                for (int s = 1; s <= 4; s++) parts.Add(Process[s - 1].Forward(engine, engine.TensorAdd(Pooled(s), parts[s - 1])));
            }
            return engine.TensorAdd(Compression.Forward(engine, engine.TensorConcatenate(parts.ToArray(), 1)), Shortcut.Forward(engine, x));
        }
    }
}
