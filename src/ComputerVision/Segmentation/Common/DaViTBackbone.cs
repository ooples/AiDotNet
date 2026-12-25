using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// DaViT's multi-scale configuration as microsoft/X-Decoder (v2.0) builds it: <c>modeling/vision/backbone/davit.py</c>
/// (<c>D2DaViT</c>) with the settings of <c>configs/xdecoder/davitd3_unicl_lang.yaml</c>. The defaults are that file's
/// DaViT-d3: patch kernels 7/2/2/2, strides 4/2/2/2, paddings 3/0/0/0, a LayerNorm after the first patch convolution and
/// before the others, widths 128/256/512/1024, depths 1/1/9/1, heads and channel groups 4/8/16/32, window 7 (the code's
/// default; the config sets none), MLP ratio 4, stochastic depth 0.3.
/// </summary>
internal sealed record DaViTConfiguration
{
    /// <summary>The input image channels.</summary>
    public int InputChannels { get; init; } = 3;

    /// <summary>Stage widths (<c>DIM_EMBED</c>).</summary>
    public int[] EmbedDims { get; init; } = { 128, 256, 512, 1024 };

    /// <summary>Spatial-and-channel block pairs per stage (<c>DEPTHS</c>).</summary>
    public int[] Depths { get; init; } = { 1, 1, 9, 1 };

    /// <summary>Spatial (window) attention heads per stage (<c>NUM_HEADS</c>).</summary>
    public int[] Heads { get; init; } = { 4, 8, 16, 32 };

    /// <summary>Channel attention groups per stage (<c>NUM_GROUPS</c>).</summary>
    public int[] Groups { get; init; } = { 4, 8, 16, 32 };

    /// <summary>Patch-embedding convolution kernels (<c>PATCH_SIZE</c>).</summary>
    public int[] PatchSizes { get; init; } = { 7, 2, 2, 2 };

    /// <summary>Patch-embedding strides (<c>PATCH_STRIDE</c>).</summary>
    public int[] PatchStrides { get; init; } = { 4, 2, 2, 2 };

    /// <summary>Patch-embedding paddings (<c>PATCH_PADDING</c>).</summary>
    public int[] PatchPaddings { get; init; } = { 3, 0, 0, 0 };

    /// <summary>Whether each patch embedding normalizes its input channels before the convolution (<c>PATCH_PRENORM</c>)
    /// rather than its output channels after it.</summary>
    public bool[] PatchPreNorm { get; init; } = { false, true, true, true };

    /// <summary>The spatial attention window (<c>WINDOW_SIZE</c>, 7).</summary>
    public int WindowSize { get; init; } = 7;

    /// <summary>The MLP width over the block width (4).</summary>
    public double MlpRatio { get; init; } = 4.0;

    /// <summary>The stochastic-depth rate (<c>DROP_PATH_RATE</c>, 0.3): sub-block <c>i</c> of the <c>2·sum(depths)</c>
    /// spatial and channel blocks drops each sample's attention and MLP branches with probability
    /// <c>rate · i / (2·sum(depths) − 1)</c>, in training only.</summary>
    public double DropPathRate { get; init; } = 0.3;

    /// <summary>The backbone's parameters, counted as <see cref="DaViTBackbone{T}"/> builds them (no output norms or
    /// classifier, as <c>D2DaViT</c>).</summary>
    public long ParameterCount()
    {
        long total = 0;
        for (int s = 0; s < 4; s++)
        {
            long d = EmbedDims[s], input = s == 0 ? InputChannels : EmbedDims[s - 1], k = PatchSizes[s], hidden = (long)(d * MlpRatio);
            total += k * k * input * d + d + 2 * (PatchPreNorm[s] ? input : d);                 // ConvEmbed: conv + LayerNorm
            long subBlock = 2 * (9 * d + d)                                                     // conv1, conv2 (depthwise 3×3)
                + 2 * (2 * d)                                                                   // the two pre-norms
                + d * 3 * d + 3 * d + d * d + d                                                 // qkv, proj
                + d * hidden + hidden + hidden * d + d;                                         // fc1, fc2
            total += Depths[s] * 2 * subBlock;                                                  // spatial + channel block
        }
        return total;
    }
}

/// <summary>
/// DaViT (Ding et al., "DaViT: Dual Attention Vision Transformers", ECCV 2022) as X-Decoder's multi-scale backbone
/// (microsoft/X-Decoder v2.0 <c>modeling/vision/backbone/davit.py</c>, <c>D2DaViT</c>), emitting res2..res5.
/// </summary>
/// <remarks>
/// <para>Each of the four stages starts with a strided convolutional patch embedding and its LayerNorm, then runs its
/// pairs of a spatial (window attention) block and a channel (group attention) block, the shared
/// <see cref="DaViTBlocks"/> that Florence-2's <see cref="DaViTLayer{T}"/> also runs. Every stage's output is a res map,
/// unnormalized. MLPs use the exact (erf) GELU. Linear weights are initialized with a truncated normal (std 0.02),
/// convolution weights with a normal (std 0.02), biases with zero (<c>DaViT._init_weights</c>); stochastic depth follows
/// <see cref="DaViTConfiguration.DropPathRate"/> in training only, with masks drawn from the seeded generator the
/// backbone was built with. No official X-Decoder Base (DaViT-d3) checkpoint was released.</para>
/// </remarks>
internal sealed class DaViTBackbone<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly Random _random;

    /// <summary>A spatial or channel block: its depthwise position convolutions, pre-norms, attention and MLP.</summary>
    internal sealed record Block(ConvolutionalLayer<T> Conv1, LayerNormalizationLayer<T> Norm1, DenseLayer<T> Qkv, DenseLayer<T> Proj,
        ConvolutionalLayer<T> Conv2, LayerNormalizationLayer<T> Norm2, DenseLayer<T> Fc1, DenseLayer<T> Fc2, double DropPath);

    /// <summary>A patch embedding: a convolution and a LayerNorm over its input (pre-norm) or output channels.</summary>
    internal sealed record PatchEmbedding(ConvolutionalLayer<T> Conv, LayerNormalizationLayer<T> Norm, bool PreNorm);

    /// <summary>Builds the backbone; its layers are added through <paramref name="add"/>.</summary>
    internal DaViTBackbone(IEngine engine, Func<LayerBase<T>, LayerBase<T>> add, DaViTConfiguration configuration, Random random)
    {
        _constructionEngine = engine ?? throw new ArgumentNullException(nameof(engine));
        if (add is null) throw new ArgumentNullException(nameof(add));
        var c = Configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        _random = random ?? throw new ArgumentNullException(nameof(random));
        int[][] perStage = { c.EmbedDims, c.Depths, c.Heads, c.Groups, c.PatchSizes, c.PatchStrides, c.PatchPaddings };
        if (perStage.Any(a => a is null || a.Length != 4) || c.PatchPreNorm is null || c.PatchPreNorm.Length != 4)
            throw new ArgumentException("DaViT has four stages: every per-stage setting has four entries.", nameof(configuration));
        if (c.Depths.Any(d => d < 1) || c.PatchSizes.Any(k => k < 1) || c.PatchStrides.Any(k => k < 1) || c.PatchPaddings.Any(p => p < 0))
            throw new ArgumentException("DaViT's depths, kernels and strides are positive and its paddings non-negative.", nameof(configuration));
        for (int s = 0; s < 4; s++)
            if (c.Heads[s] < 1 || c.Groups[s] < 1 || c.EmbedDims[s] % c.Heads[s] != 0 || c.EmbedDims[s] % c.Groups[s] != 0)
                throw new ArgumentException($"DaViT stage {s}'s width must be a positive multiple of its heads and groups.", nameof(configuration));
        if (c.InputChannels < 1 || c.WindowSize < 1 || double.IsNaN(c.MlpRatio) || c.MlpRatio <= 0)
            throw new ArgumentException("DaViT needs positive input channels, window and MLP ratio.", nameof(configuration));
        if (double.IsNaN(c.DropPathRate) || c.DropPathRate < 0 || c.DropPathRate >= 1)
            throw new ArgumentException("DaViT's stochastic-depth rate is a fraction in [0, 1).", nameof(configuration));

        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T> => (TLayer)add(layer);
        ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, int stride, int padding, int groups = 1)
        {
            var conv = Add(ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, stride, padding: padding, groups: groups,
                biasMode: Enums.BiasMode.Always));
            // nn.init.normal_(std=0.02) for every convolution weight, zero bias (DaViT._init_weights).
            int weights = outputs * (inputs / groups) * kernel * kernel;
            var values = TorchParameters.Gaussian<T>(random, weights, 0.02).ToArray()
                .Concat(Enumerable.Repeat(MathHelper.GetNumericOperations<T>().Zero, outputs)).ToArray();
            conv.MaterializeParameters();
            conv.SetParameters(new Vector<T>(values));
            return conv;
        }
        LayerNormalizationLayer<T> Norm(int dim) => Add(new LayerNormalizationLayer<T>(dim, 1e-5));
        DenseLayer<T> Linear(int inputs, int outputs)
        {
            var layer = Add(new DenseLayer<T>(outputs));
            // timm's trunc_normal_(std=0.02) for every linear weight, zero bias (DaViT._init_weights).
            TorchParameters.Linear(engine, layer, inputs, outputs, () => FocalNetBackbone<T>.TruncatedNormal(random, 0.02), () => 0.0);
            return layer;
        }

        // torch.linspace(0, drop_path_rate, sum(depths) * 2): spatial block j of a stage takes entry offset + 2j, its
        // channel block offset + 2j + 1.
        int subBlocks = 2 * c.Depths.Sum(), offset = 0;
        double Rate(int index) => subBlocks > 1 ? c.DropPathRate * index / (subBlocks - 1) : 0.0;
        for (int s = 0; s < 4; s++)
        {
            int d = c.EmbedDims[s], input = s == 0 ? c.InputChannels : c.EmbedDims[s - 1], hidden = (int)(d * c.MlpRatio);
            Embeddings.Add(new PatchEmbedding(Conv(input, d, c.PatchSizes[s], c.PatchStrides[s], c.PatchPaddings[s]),
                Norm(c.PatchPreNorm[s] ? input : d), c.PatchPreNorm[s]));
            var pairs = new List<(Block Spatial, Block Channel)>();
            for (int j = 0; j < c.Depths[s]; j++)
            {
                Block SubBlock(double rate) => new(Conv(d, d, 3, 1, 1, groups: d), Norm(d), Linear(d, 3 * d), Linear(d, d),
                    Conv(d, d, 3, 1, 1, groups: d), Norm(d), Linear(d, hidden), Linear(hidden, d), rate);
                var spatial = SubBlock(Rate(offset + 2 * j));
                pairs.Add((spatial, SubBlock(Rate(offset + 2 * j + 1))));
            }
            Stages.Add(pairs);
            offset += 2 * c.Depths[s];
        }
    }

    internal DaViTConfiguration Configuration { get; }

    internal List<PatchEmbedding> Embeddings { get; } = new();

    internal List<List<(Block Spatial, Block Channel)>> Stages { get; } = new();

    /// <summary>
    /// Loads the official <c>DaViT</c> state dict (<c>davit.py</c> names under <paramref name="prefix"/>, e.g.
    /// <c>backbone.</c>): <c>convs.{s}.proj</c>/<c>.norm</c> and
    /// <c>blocks.{s}.{j}.spatial_block</c>/<c>channel_block</c> with <c>conv1.fn.dw</c>, <c>window_attn</c> or
    /// <c>channel_attn</c> (<c>.norm</c>, <c>.fn.qkv</c>, <c>.fn.proj</c>), <c>conv2.fn.dw</c> and <c>ffn</c>
    /// (<c>.norm</c>, <c>.fn.net.fc1</c>, <c>.fn.net.fc2</c>).
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        void Conv(ConvolutionalLayer<T> conv, string name, int outputs, int inputsPerGroup, int kernel)
            => TorchParameters.Conv2d(conv, source, name + ".weight", new[] { outputs, inputsPerGroup, kernel, kernel }, name + ".bias");
        void Norm(LayerNormalizationLayer<T> norm, string name)
            => TorchParameters.LayerNorm(_engine, norm, source, name + ".weight", name + ".bias");
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, name + ".weight", name + ".bias");

        for (int s = 0; s < 4; s++)
        {
            int d = c.EmbedDims[s], input = s == 0 ? c.InputChannels : c.EmbedDims[s - 1], hidden = (int)(d * c.MlpRatio);
            Conv(Embeddings[s].Conv, $"{prefix}convs.{s}.proj", d, input, c.PatchSizes[s]);
            Norm(Embeddings[s].Norm, $"{prefix}convs.{s}.norm");
            for (int j = 0; j < Stages[s].Count; j++)
            {
                void Load(Block block, string kind, string attention)
                {
                    string p = $"{prefix}blocks.{s}.{j}.{kind}.";
                    Conv(block.Conv1, p + "conv1.fn.dw", d, 1, 3);
                    Norm(block.Norm1, p + attention + ".norm");
                    Linear(block.Qkv, p + attention + ".fn.qkv", d, 3 * d);
                    Linear(block.Proj, p + attention + ".fn.proj", d, d);
                    Conv(block.Conv2, p + "conv2.fn.dw", d, 1, 3);
                    Norm(block.Norm2, p + "ffn.norm");
                    Linear(block.Fc1, p + "ffn.fn.net.fc1", d, hidden);
                    Linear(block.Fc2, p + "ffn.fn.net.fc2", hidden, d);
                }
                Load(Stages[s][j].Spatial, "spatial_block", "window_attn");
                Load(Stages[s][j].Channel, "channel_block", "channel_attn");
            }
        }
    }

    /// <summary>The four stage outputs <c>[B, C_s, H_s, W_s]</c> (res2 to res5) of images <c>[B, C, H, W]</c>.</summary>
    internal List<Tensor<T>> Forward(Tensor<T> images)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (images.Rank != 4 || images.Shape[1] != Configuration.InputChannels)
            throw new ArgumentException($"DaViT expects images [B, {Configuration.InputChannels}, H, W].", nameof(images));
        // The shared blocks run one image at a time; the stage outputs are stacked back over the batch.
        int batch = images.Shape[0], h = images.Shape[2], w = images.Shape[3];
        var perImage = new List<Tensor<T>>[4];
        for (int s = 0; s < 4; s++) perImage[s] = new List<Tensor<T>>(batch);
        for (int b = 0; b < batch; b++)
        {
            var outputs = ForwardImage(_engine.TensorSlice(images, new[] { b, 0, 0, 0 }, new[] { 1, Configuration.InputChannels, h, w }));
            for (int s = 0; s < 4; s++) perImage[s].Add(outputs[s]);
        }
        return perImage.Select(maps => batch == 1 ? maps[0] : _engine.TensorConcatenate(maps.ToArray(), 0)).ToList();
    }

    private List<Tensor<T>> ForwardImage(Tensor<T> x)
    {
        var c = Configuration;
        var outputs = new List<Tensor<T>>(4);
        for (int s = 0; s < 4; s++)
        {
            var embedding = Embeddings[s];
            if (embedding.PreNorm) x = DaViTBlocks.ChannelNorm(_engine, embedding.Norm, x);
            x = embedding.Conv.Forward(x);
            if (!embedding.PreNorm) x = DaViTBlocks.ChannelNorm(_engine, embedding.Norm, x);
            foreach (var (spatial, channel) in Stages[s])
            {
                int heads = c.Heads[s], groups = c.Groups[s];
                x = RunBlock(spatial, x, (t, h, w) => DaViTBlocks.WindowAttention(_engine, spatial.Qkv, spatial.Proj, t, h, w, heads, c.WindowSize));
                x = RunBlock(channel, x, (t, _, _) => DaViTBlocks.ChannelAttention(_engine, channel.Qkv, channel.Proj, t, groups));
            }
            outputs.Add(x);
        }
        return outputs;
    }

    private Tensor<T> RunBlock(Block block, Tensor<T> x, Func<Tensor<T>, int, int, Tensor<T>> attention)
    {
        bool training = block.Norm1.InTrainingMode;
        return DaViTBlocks.Block(_engine, x, block.Conv1, block.Norm1, attention, block.Conv2, block.Norm2,
            t => block.Fc2.Forward(ActivationHelper.ExactGelu(block.Fc1.Forward(t), _engine)),
            t => DropPath(t, block.DropPath, training));
    }

    /// <summary>timm's <c>DropPath</c> on one image's branch: kept with probability <c>1 − rate</c> and scaled by
    /// <c>1 / (1 − rate)</c>, drawn from the model's seeded generator; the identity outside training.</summary>
    private Tensor<T> DropPath(Tensor<T> x, double rate, bool training)
    {
        if (!training || rate <= 0) return x;
        var mask = AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(new[] { 1, 1 }, _random, rate);
        return _engine.TensorMultiply(x, _engine.TensorBroadcastTo(mask, x.Shape.ToArray()));
    }
}

/// <summary>The shared <see cref="DaViTBackbone{T}"/> as a res2..res5 backbone; its layers join the owner's list.</summary>
internal sealed class DaViTMultiScaleBackbone<T> : IMultiScaleBackbone<T>
{
    public DaViTMultiScaleBackbone(IEngine engine, List<LayerBase<T>> layers, MultiScaleBackboneConfiguration c, Random random)
    {
        var davit = c.DaViTConfiguration ?? throw new ArgumentException("A DaViT backbone needs its configuration.", nameof(c));
        LayerBase<T> Own(LayerBase<T> layer)
        {
            layers.Add(layer);
            return layer;
        }
        Network = new DaViTBackbone<T>(engine, Own, davit, random);
        Channels = c.Channels;
    }

    public DaViTBackbone<T> Network { get; }

    public IReadOnlyList<int> Channels { get; }

    public List<Tensor<T>> Forward(Tensor<T> image) => Network.Forward(image);
}
