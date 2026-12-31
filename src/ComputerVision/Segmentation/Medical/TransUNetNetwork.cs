using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>TransUNet's network configuration (Beckschen/TransUNet <c>vit_seg_configs.py</c>, R50-ViT-B_16 by default).</summary>
internal sealed record TransUNetConfiguration
{
    /// <summary>The image height (a multiple of 16).</summary>
    public int ImageHeight { get; init; } = 224;

    /// <summary>The image width (a multiple of 16).</summary>
    public int ImageWidth { get; init; } = 224;

    /// <summary>The ResNet root's input channels; a one-channel image is repeated to these three, as the reference does.</summary>
    public int InputChannels { get; init; } = 3;

    /// <summary>The ResNetV2 base width (64 at width factor 1).</summary>
    public int ResNetWidth { get; init; } = 64;

    /// <summary>Units per ResNetV2 block (R50's first three stages: 3, 4, 9).</summary>
    public int[] BlockUnits { get; init; } = { 3, 4, 9 };

    /// <summary>The transformer width (768 for ViT-B, 1024 for ViT-L).</summary>
    public int Hidden { get; init; } = 768;

    /// <summary>Transformer layers (12 for ViT-B, 24 for ViT-L).</summary>
    public int Depth { get; init; } = 12;

    /// <summary>Attention heads (12 for ViT-B, 16 for ViT-L).</summary>
    public int Heads { get; init; } = 12;

    /// <summary>The MLP width (3072 for ViT-B, 4096 for ViT-L).</summary>
    public int MlpDim { get; init; } = 3072;

    /// <summary>The embedding and MLP dropout (<c>dropout_rate</c>, 0.1).</summary>
    public double DropRate { get; init; } = 0.1;

    /// <summary>The decoder widths (256, 128, 64, 16).</summary>
    public int[] DecoderChannels { get; init; } = { 256, 128, 64, 16 };

    /// <summary>The decoder's first convolution width (<c>head_channels</c>, 512).</summary>
    public int HeadChannels { get; init; } = 512;

    /// <summary>How many of the CNN's feature maps the decoder concatenates (<c>n_skip</c>, 3).</summary>
    public int SkipCount { get; init; } = 3;

    /// <summary>The output classes.</summary>
    public int Classes { get; init; } = 9;

    /// <summary>The R50-ViT-B_16 configuration at the given image size.</summary>
    internal static TransUNetConfiguration Base(int height, int width, int classes, double dropRate)
        => new() { ImageHeight = height, ImageWidth = width, Classes = classes, DropRate = dropRate };

    /// <summary>The R50-ViT-L_16 configuration at the given image size.</summary>
    internal static TransUNetConfiguration Large(int height, int width, int classes, double dropRate)
        => new() { ImageHeight = height, ImageWidth = width, Classes = classes, DropRate = dropRate, Hidden = 1024, Depth = 24, Heads = 16, MlpDim = 4096 };
}

/// <summary>
/// TransUNet (Chen et al. 2021) as Beckschen/TransUNet's <c>VisionTransformer</c> builds it for the hybrid encoders:
/// a ResNetV2 stem, a ViT over its stride-16 map, and the cascaded upsampler with CNN skip connections.
/// </summary>
/// <remarks>
/// <para>
/// <b>Encoder.</b> The ResNetV2 (pre-activation BiT layout with weight-standardized convolutions and GroupNorm) runs its
/// root (7x7 stride-2 convolution, GroupNorm, ReLU), a 3x3 stride-2 max pool without padding and three blocks of
/// bottleneck units. The root's output and the outputs of the first two blocks are kept as skips; a block output one or
/// two pixels short of H/4 or H/8 (the unpadded pool) is zero-padded at the bottom and right, as the reference does. A
/// 1x1 convolution (the patch embedding, since the patch grid equals the stride-16 map) projects the last block to the
/// transformer width, a learned position embedding is added, and the pre-norm transformer (separate query, key and
/// value projections, exact GELU, LayerNorm ε 1e-6) ends with a LayerNorm.
/// </para>
/// <para>
/// <b>Decoder.</b> The tokens are reshaped to the stride-16 map; a 3x3 convolution with BatchNorm and ReLU gives 512
/// channels; four blocks each upsample by two (bilinear, <c>align_corners=True</c>), concatenate the skip of that
/// resolution (the last block has none) and apply two 3x3 convolution, BatchNorm, ReLU units; a 3x3 convolution gives
/// the class logits at the image's resolution.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class TransUNetNetwork<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    /// <remarks>A restore or clone that replaces the model's layers repoints this graph at them, so prediction runs the
    /// restored weights; a saved model of another configuration (another layer count) is rejected.</remarks>
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "TransUNet");

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static readonly Tensor<T> OneScalar = new(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }));
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    /// <summary>A pre-activation bottleneck unit (<c>PreActBottleneck</c>).</summary>
    internal sealed record Unit(WeightStandardizedConvolutionLayer<T> Conv1, GroupNormalizationLayer<T> Norm1,
        WeightStandardizedConvolutionLayer<T> Conv2, GroupNormalizationLayer<T> Norm2,
        WeightStandardizedConvolutionLayer<T> Conv3, GroupNormalizationLayer<T> Norm3,
        WeightStandardizedConvolutionLayer<T>? Downsample, GroupNormalizationLayer<T>? ProjectionNorm);

    /// <summary>A transformer layer (<c>Block</c>).</summary>
    internal sealed record Block(LayerNormalizationLayer<T> AttentionNorm, DenseLayer<T> Query, DenseLayer<T> Key,
        DenseLayer<T> Value, DenseLayer<T> Out, LayerNormalizationLayer<T> FfnNorm, DenseLayer<T> Fc1, DenseLayer<T> Fc2,
        DropoutLayer<T> Dropout1, DropoutLayer<T> Dropout2);

    /// <summary>A convolution, BatchNorm and ReLU (<c>Conv2dReLU</c>).</summary>
    internal sealed record ConvUnit(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T> Norm);

    // A class rather than a value tuple, so the layer-alias rebinding reaches its layers.
    internal sealed record DecoderBlock(ConvUnit First, ConvUnit Second);

    /// <summary>Builds the network; its layers are appended to <paramref name="layers"/>.</summary>
    internal TransUNetNetwork(IEngine engine, List<LayerBase<T>> layers, TransUNetConfiguration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.ImageHeight <= 0 || c.ImageWidth <= 0 || c.ImageHeight % 16 != 0 || c.ImageWidth % 16 != 0)
            throw new ArgumentException($"TransUNet needs image sides that are positive multiples of 16, got {c.ImageHeight}x{c.ImageWidth}.", nameof(configuration));
        if (c.Hidden % c.Heads != 0) throw new ArgumentException("The transformer width must divide by the head count.", nameof(configuration));
        if (c.BlockUnits.Length != 3 || c.BlockUnits.Any(u => u < 1))
            throw new ArgumentException("The hybrid ResNetV2 has three blocks of at least one unit.", nameof(configuration));
        if (c.DecoderChannels.Length != 4) throw new ArgumentException("The cascaded upsampler has four blocks.", nameof(configuration));
        if (c.SkipCount < 0 || c.SkipCount > 3) throw new ArgumentException("At most three skips exist.", nameof(configuration));
        if (c.Classes <= 0) throw new ArgumentException("At least one class is needed.", nameof(configuration));
        _constructionEngine = engine;
        Configuration = c;

        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        WeightStandardizedConvolutionLayer<T> Std(int inputs, int outputs, int kernel, int stride, int padding)
            => Add(new WeightStandardizedConvolutionLayer<T>(inputs, outputs, kernel, stride, padding));
        GroupNormalizationLayer<T> Group(int groups, int channels, double epsilon) => Add(new GroupNormalizationLayer<T>(groups, channels, epsilon));
        DenseLayer<T> Linear(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        ConvUnit ConvRelu(int inputs, int outputs)
            => new(Add(ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, 3, 1, padding: 1, biasMode: Enums.BiasMode.Never)),
                Add(new BatchNormalizationLayer<T>(outputs, 1e-5, 0.9)));

        int width = c.ResNetWidth;
        RootConvolution = Std(c.InputChannels, width, 7, 2, 3);
        RootNorm = Group(32, width, 1e-6);
        int cin = width;
        for (int b = 0; b < 3; b++)
        {
            int cout = width * 4 << b, cmid = width << b;
            var units = new List<Unit>();
            for (int u = 0; u < c.BlockUnits[b]; u++)
            {
                int stride = u == 0 && b > 0 ? 2 : 1;
                int unitIn = u == 0 ? cin : cout;
                bool project = stride != 1 || unitIn != cout;
                var conv1 = Std(unitIn, cmid, 1, 1, 0);
                var norm1 = Group(32, cmid, 1e-6);
                var conv2 = Std(cmid, cmid, 3, stride, 1);
                var norm2 = Group(32, cmid, 1e-6);
                var conv3 = Std(cmid, cout, 1, 1, 0);
                var norm3 = Group(32, cout, 1e-6);
                // gn_proj is nn.GroupNorm(cout, cout): one channel per group, PyTorch's default ε 1e-5.
                units.Add(new Unit(conv1, norm1, conv2, norm2, conv3, norm3,
                    project ? Std(unitIn, cout, 1, stride, 0) : null, project ? Group(cout, cout, 1e-5) : null));
            }
            Blocks.Add(units);
            cin = cout;
        }

        PatchEmbedding = Add(ConvolutionalLayer<T>.WithInputDepth(cin, c.Hidden, 1, 1, padding: 0, biasMode: Enums.BiasMode.Always));
        PositionTable = Add(new BiasFreeLinearLayer<T>(1, Patches * c.Hidden));
        EmbeddingDropout = Add(new DropoutLayer<T>(c.DropRate));
        for (int i = 0; i < c.Depth; i++)
        {
            var attentionNorm = Add(new LayerNormalizationLayer<T>(c.Hidden, 1e-6));
            var q = Linear(c.Hidden);
            var k = Linear(c.Hidden);
            var v = Linear(c.Hidden);
            var o = Linear(c.Hidden);
            var ffnNorm = Add(new LayerNormalizationLayer<T>(c.Hidden, 1e-6));
            var fc1 = Linear(c.MlpDim);
            var fc2 = Linear(c.Hidden);
            Layers.Add(new Block(attentionNorm, q, k, v, o, ffnNorm, fc1, fc2,
                Add(new DropoutLayer<T>(c.DropRate)), Add(new DropoutLayer<T>(c.DropRate))));
        }
        EncoderNorm = Add(new LayerNormalizationLayer<T>(c.Hidden, 1e-6));

        ConvMore = ConvRelu(c.Hidden, c.HeadChannels);
        var skips = SkipChannels;
        int decoderIn = c.HeadChannels;
        for (int i = 0; i < 4; i++)
        {
            int outputs = c.DecoderChannels[i];
            DecoderBlocks.Add(new DecoderBlock(ConvRelu(decoderIn + skips[i], outputs), ConvRelu(outputs, outputs)));
            decoderIn = outputs;
        }
        Head = Add(ConvolutionalLayer<T>.WithInputDepth(decoderIn, c.Classes, 3, 1, padding: 1, biasMode: Enums.BiasMode.Always));
    }

    /// <summary>The configuration.</summary>
    internal TransUNetConfiguration Configuration { get; }

    /// <summary>The stride-16 patch grid's cell count.</summary>
    internal int Patches => Configuration.ImageHeight / 16 * (Configuration.ImageWidth / 16);

    /// <summary>The channels the decoder blocks concatenate: the second and first ResNet blocks' widths, the root's, then
    /// none (the reference zeroes the skips past <c>n_skip</c>).</summary>
    internal int[] SkipChannels
    {
        get
        {
            int w = Configuration.ResNetWidth;
            var all = new[] { w * 8, w * 4, w, 0 };
            return all.Select((channels, i) => i < Configuration.SkipCount ? channels : 0).ToArray();
        }
    }

    internal WeightStandardizedConvolutionLayer<T> RootConvolution { get; }

    internal GroupNormalizationLayer<T> RootNorm { get; }

    internal List<List<Unit>> Blocks { get; } = new();

    internal ConvolutionalLayer<T> PatchEmbedding { get; }

    internal BiasFreeLinearLayer<T> PositionTable { get; }

    internal DropoutLayer<T> EmbeddingDropout { get; }

    internal List<Block> Layers { get; } = new();

    internal LayerNormalizationLayer<T> EncoderNorm { get; }

    internal ConvUnit ConvMore { get; }

    internal List<DecoderBlock> DecoderBlocks { get; } = new();

    internal ConvolutionalLayer<T> Head { get; }

    /// <summary>The class logits <c>[B, classes, H, W]</c> of images <c>[B, C, H, W]</c> at the configured size.</summary>
    internal Tensor<T> Forward(Tensor<T> images)
    {
        var c = Configuration;
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (images.Rank != 4 || images.Shape[2] != c.ImageHeight || images.Shape[3] != c.ImageWidth)
            throw new ArgumentException($"Expected images [B, C, {c.ImageHeight}, {c.ImageWidth}], got [{string.Join(", ", images.Shape.ToArray())}].", nameof(images));
        int batch = images.Shape[0];
        var x = images;
        if (x.Shape[1] == 1 && c.InputChannels != 1)
            x = _engine.TensorConcatenate(Enumerable.Repeat(x, c.InputChannels).ToArray(), 1);    // x.repeat(1, 3, 1, 1)
        if (x.Shape[1] != c.InputChannels)
            throw new ArgumentException($"Expected {c.InputChannels} channels (or one), got {images.Shape[1]}.", nameof(images));

        var features = new List<Tensor<T>>();
        x = _engine.ReLU(RootNorm.Forward(RootConvolution.Forward(x)));
        features.Add(x);
        x = _engine.MaxPool2D(x, 3, 2, 0);
        for (int b = 0; b < 3; b++)
        {
            foreach (var unit in Blocks[b]) x = RunUnit(unit, x);
            if (b == 2) break;
            features.Add(PadTo(x, c.ImageHeight / 4 / (b + 1), c.ImageWidth / 4 / (b + 1)));
        }

        int gh = c.ImageHeight / 16, gw = c.ImageWidth / 16, d = c.Hidden;
        var map = PatchEmbedding.Forward(x);                                                            // [B, D, gh, gw]
        var tokens = _engine.TensorPermute(_engine.Reshape(map, new[] { batch, d, gh * gw }), new[] { 0, 2, 1 });
        var position = _engine.Reshape(PositionTable.Forward(OneScalar),
            new[] { 1, gh * gw, d });
        tokens = EmbeddingDropout.Forward(_engine.TensorAdd(tokens, _engine.TensorBroadcastTo(position, tokens.Shape.ToArray())));
        foreach (var block in Layers) tokens = RunBlock(block, tokens);
        tokens = Rows(EncoderNorm, tokens);

        var y = _engine.Reshape(_engine.TensorPermute(tokens, new[] { 0, 2, 1 }), new[] { batch, d, gh, gw });
        y = RunConv(ConvMore, y);
        for (int i = 0; i < 4; i++)
        {
            y = _engine.Interpolate(y, new[] { 2 * y.Shape[2], 2 * y.Shape[3] }, InterpolateMode.Bilinear, true);
            if (i < c.SkipCount) y = _engine.TensorConcatenate(new[] { y, features[2 - i] }, 1);
            y = RunConv(DecoderBlocks[i].Second, RunConv(DecoderBlocks[i].First, y));
        }
        return Head.Forward(y);
    }

    private Tensor<T> RunUnit(Unit unit, Tensor<T> x)
    {
        var residual = unit.Downsample is null || unit.ProjectionNorm is null ? x : unit.ProjectionNorm.Forward(unit.Downsample.Forward(x));
        var y = _engine.ReLU(unit.Norm1.Forward(unit.Conv1.Forward(x)));
        y = _engine.ReLU(unit.Norm2.Forward(unit.Conv2.Forward(y)));
        y = unit.Norm3.Forward(unit.Conv3.Forward(y));
        return _engine.ReLU(_engine.TensorAdd(residual, y));
    }

    // The reference zero-pads a map one or two pixels short of its nominal size (the unpadded max pool) at the bottom and right.
    private Tensor<T> PadTo(Tensor<T> x, int height, int width)
    {
        int b = x.Shape[0], ch = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        if (h > height || w > width || height - h >= 3 || width - w >= 3)
            throw new InvalidOperationException($"The feature map {h}x{w} cannot be padded to {height}x{width}.");
        if (w < width) x = _engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { b, ch, h, width - w }) }, 3);
        if (h < height) x = _engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { b, ch, height - h, width }) }, 2);
        return x;
    }

    private Tensor<T> RunConv(ConvUnit unit, Tensor<T> x) => _engine.ReLU(unit.Norm.Forward(unit.Conv.Forward(x)));

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    private Tensor<T> RunBlock(Block block, Tensor<T> x)
    {
        x = _engine.TensorAdd(x, Attend(block, Rows(block.AttentionNorm, x)));
        var h = Rows(block.Fc1, Rows(block.FfnNorm, x));
        h = block.Dropout1.Forward(ActivationHelper.ExactGelu(h, _engine));
        h = block.Dropout2.Forward(Rows(block.Fc2, h));
        return _engine.TensorAdd(x, h);
    }

    private Tensor<T> Attend(Block block, Tensor<T> x)
    {
        int b = x.Shape[0], n = x.Shape[1], d = x.Shape[2], heads = Configuration.Heads, hd = d / heads;
        Tensor<T> Split(DenseLayer<T> projection)
            => _engine.Reshape(_engine.TensorPermute(_engine.Reshape(Rows(projection, x), new[] { b, n, heads, hd }), new[] { 0, 2, 1, 3 }),
                new[] { b * heads, n, hd });
        var q = Split(block.Query);
        var k = Split(block.Key);
        var v = Split(block.Value);
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(q, _engine.TensorPermute(k, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        var context = _engine.BatchMatMul(_engine.Softmax(scores, axis: 2), v);
        context = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(context, new[] { b, heads, n, hd }), new[] { 0, 2, 1, 3 }), new[] { b, n, d });
        return Rows(block.Out, context);
    }

    /// <summary>Sizes every lazily shaped layer and sets the reference's initial values where they differ from the
    /// layers' own: a zero position embedding and the MLP's Xavier-uniform weights with near-zero biases.</summary>
    internal void Initialize(Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        var c = Configuration;
        TorchParameters.Linear(PositionTable, 1, Patches * c.Hidden, new double[Patches * c.Hidden]);
        Func<double> Xavier(int inputs, int outputs)
        {
            double bound = Math.Sqrt(6.0 / (inputs + outputs));
            return () => (2 * random.NextDouble() - 1) * bound;
        }
        double Small() => 1e-6 * Gaussian(random);
        foreach (var block in Layers)
        {
            foreach (var projection in new[] { block.Query, block.Key, block.Value, block.Out })
                using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                    projection.Forward(new Tensor<T>(new[] { 1, c.Hidden }));
            TorchParameters.Linear(_engine, block.Fc1, c.Hidden, c.MlpDim, Xavier(c.Hidden, c.MlpDim), Small);
            TorchParameters.Linear(_engine, block.Fc2, c.MlpDim, c.Hidden, Xavier(c.MlpDim, c.Hidden), Small);
        }
    }

    private static double Gaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    /// <summary>Loads a Beckschen/TransUNet <c>VisionTransformer</c> state dict.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        const string hybrid = "transformer.embeddings.hybrid_model.";
        RootConvolution.Load(source, hybrid + "root.conv.weight");
        RootNorm.LoadAffine(source, hybrid + "root.gn.weight", hybrid + "root.gn.bias");
        for (int b = 0; b < 3; b++)
            for (int u = 0; u < Blocks[b].Count; u++)
            {
                var unit = Blocks[b][u];
                string p = $"{hybrid}body.block{b + 1}.unit{u + 1}.";
                unit.Conv1.Load(source, p + "conv1.weight");
                unit.Conv2.Load(source, p + "conv2.weight");
                unit.Conv3.Load(source, p + "conv3.weight");
                unit.Norm1.LoadAffine(source, p + "gn1.weight", p + "gn1.bias");
                unit.Norm2.LoadAffine(source, p + "gn2.weight", p + "gn2.bias");
                unit.Norm3.LoadAffine(source, p + "gn3.weight", p + "gn3.bias");
                unit.Downsample?.Load(source, p + "downsample.weight");
                unit.ProjectionNorm?.LoadAffine(source, p + "gn_proj.weight", p + "gn_proj.bias");
            }

        int d = c.Hidden;
        TorchParameters.Conv2d(PatchEmbedding, source, "transformer.embeddings.patch_embeddings.weight",
            new[] { d, PatchEmbedding.InputDepth, 1, 1 }, "transformer.embeddings.patch_embeddings.bias");
        TorchParameters.Linear(PositionTable, 1, Patches * d, source, "transformer.embeddings.position_embeddings", new[] { 1, Patches, d });
        for (int i = 0; i < Layers.Count; i++)
        {
            var block = Layers[i];
            string p = $"transformer.encoder.layer.{i}.";
            TorchParameters.LayerNorm(_engine, block.AttentionNorm, source, p + "attention_norm.weight", p + "attention_norm.bias");
            TorchParameters.LayerNorm(_engine, block.FfnNorm, source, p + "ffn_norm.weight", p + "ffn_norm.bias");
            TorchParameters.Linear(_engine, block.Query, d, d, source, p + "attn.query.weight", p + "attn.query.bias");
            TorchParameters.Linear(_engine, block.Key, d, d, source, p + "attn.key.weight", p + "attn.key.bias");
            TorchParameters.Linear(_engine, block.Value, d, d, source, p + "attn.value.weight", p + "attn.value.bias");
            TorchParameters.Linear(_engine, block.Out, d, d, source, p + "attn.out.weight", p + "attn.out.bias");
            TorchParameters.Linear(_engine, block.Fc1, d, c.MlpDim, source, p + "ffn.fc1.weight", p + "ffn.fc1.bias");
            TorchParameters.Linear(_engine, block.Fc2, c.MlpDim, d, source, p + "ffn.fc2.weight", p + "ffn.fc2.bias");
        }
        TorchParameters.LayerNorm(_engine, EncoderNorm, source, "transformer.encoder.encoder_norm.weight", "transformer.encoder.encoder_norm.bias");

        LoadConvUnit(ConvMore, source, "decoder.conv_more.");
        for (int i = 0; i < DecoderBlocks.Count; i++)
        {
            LoadConvUnit(DecoderBlocks[i].First, source, $"decoder.blocks.{i}.conv1.");
            LoadConvUnit(DecoderBlocks[i].Second, source, $"decoder.blocks.{i}.conv2.");
        }
        TorchParameters.Conv2d(Head, source, "segmentation_head.0.weight", new[] { c.Classes, Head.InputDepth, 3, 3 }, "segmentation_head.0.bias");
    }

    private static void LoadConvUnit(ConvUnit unit, TorchTensorSource source, string prefix)
    {
        TorchParameters.Conv2d(unit.Conv, source, prefix + "0.weight", new[] { unit.Conv.OutputDepth, unit.Conv.InputDepth, 3, 3 }, null);
        TorchParameters.BatchNorm(unit.Norm, source, prefix + "1.", unit.Conv.OutputDepth);
    }
}
