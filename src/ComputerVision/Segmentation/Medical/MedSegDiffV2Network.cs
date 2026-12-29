using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>MedSegDiff-V2's network configuration (the official repository's <c>create_model</c> and README).</summary>
internal sealed record MedSegDiffV2Configuration
{
    /// <summary>Image channels (3 for ISIC, 4 MRI sequences for BraTS).</summary>
    public int ImageChannels { get; init; } = 3;

    /// <summary>Mask channels: the noisy-mask channels the U-Net reads and the calibration channels the highway predicts
    /// (1, the released binary setting).</summary>
    public int MaskChannels { get; init; } = 1;

    /// <summary>The base width (<c>--num_channels 128</c>).</summary>
    public int ModelChannels { get; init; } = 128;

    /// <summary>Width multipliers per level (<c>(1, 1, 2, 2, 4, 4)</c> at 256 x 256).</summary>
    public int[] ChannelMultipliers { get; init; } = { 1, 1, 2, 2, 4, 4 };

    /// <summary>Residual blocks per level (<c>--num_res_blocks 2</c>).</summary>
    public int ResBlocks { get; init; } = 2;

    /// <summary>The downsampling rates with self-attention (<c>image_size // 16</c> for <c>--attention_resolutions 16</c>).</summary>
    public int[] AttentionRates { get; init; } = { 16 };

    /// <summary>Attention heads (<c>--num_heads 1</c>).</summary>
    public int Heads { get; init; } = 1;

    /// <summary>FiLM-style scale and shift from the timestep (<c>--use_scale_shift_norm False</c>).</summary>
    public bool UseScaleShiftNorm { get; init; }

    /// <summary>Dropout inside the residual blocks (0).</summary>
    public double Dropout { get; init; }

    /// <summary>Channel dropout in the image-only encoder and bottleneck (0.5).</summary>
    public double HighwayDropoutRate { get; init; } = 0.5;

    /// <summary>Max-pooling stages of the highway U-Net (<c>Generic_UNet(..., num_pool=5)</c>).</summary>
    internal const int HighwayPools = 5;

    /// <summary>The highway's widest stage (<c>Generic_UNet.MAX_FILTERS_2D</c>).</summary>
    internal const int HighwayMaxFeatures = 480;

    /// <summary>The highway's base width: a quarter of <see cref="ModelChannels"/> (32 at 128), so its anchors
    /// (base + base + 2 base channels) match the first block's width.</summary>
    internal int HighwayFeatures => ModelChannels / 4;

    /// <summary>What every spatial side must be a multiple of: the highway's 2^5 and the U-Net's downsamplings.</summary>
    internal int Divisor => Math.Max(1 << HighwayPools, 1 << (ChannelMultipliers.Length - 1));
}

/// <summary>
/// MedSegDiff-V2 (Wu et al. 2024) as the official repository (KidsWithTokens/MedSegDiff) builds it by default:
/// <c>UNetModel_newpreview</c>, a guided-diffusion U-Net over the image and the noisy mask, with an nnU-Net-style highway.
/// </summary>
/// <remarks>
/// <para>
/// <b>Denoiser.</b> The timestep's sinusoidal embedding passes a linear-SiLU-linear MLP to four times the base width. A 3x3
/// convolution embeds [image, noisy mask]; each level stacks residual blocks (GroupNorm(32)-SiLU-conv, the timestep
/// added, or applied as scale and shift, GroupNorm-SiLU-dropout-zero-initialized conv, a 1x1 skip when the width changes)
/// with self-attention (legacy QKV head order) at the configured rates and a stride-2 convolution between levels; a
/// residual-attention-residual middle; decoder blocks over the concatenated skips with nearest upsampling and a 3x3
/// convolution between levels; GroupNorm-SiLU and a zero-initialized 3x3 convolution give the noise and the variance
/// interpolation per mask channel.
/// </para>
/// <para>
/// <b>Highway.</b> <c>Generic_UNet(image channels, base, mask channels, 5, anchor_out=True, upscale_logits=True)</c>:
/// stages of two (convolution, channel dropout 0.5, batch norm, LeakyReLU 0.01) blocks with max pooling, a two-block
/// bottleneck, bilinear-upsampling decoder stages; the sigmoid of a bias-free 1x1 convolution is the calibration map. The
/// last two non-final decoder outputs, bilinearly upsampled to the input size and concatenated as (a, a, b), are added,
/// without gradient, to the first block's features.
/// </para>
/// <para>
/// The paper's SS-Former and uncertain spatial attention are not in the repository's default model; this is the model the
/// authors' scripts train and sample.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class MedSegDiffV2Network<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<(LayerBase<T> Layer, string Weight, string? Bias, int[] Shape, InitKind Kind)> _parameters = new();

    private enum InitKind
    {
        // PyTorch's default: weight and bias uniform with bound 1 / sqrt(fan_in).
        Default,
        // zero_module.
        Zero,
        // InitWeights_He(1e-2): kaiming normal with negative slope 0.01, zero bias.
        He,
    }

    /// <summary>A residual block (<c>ResBlock</c>).</summary>
    internal sealed record ResBlock(GroupNormalizationLayer<T> InNorm, SpatialConvolutionLayer<T> InConv, DenseLayer<T> Embedding,
        GroupNormalizationLayer<T> OutNorm, DropoutLayer<T> Drop, SpatialConvolutionLayer<T> OutConv, SpatialConvolutionLayer<T>? Skip,
        int OutChannels);

    /// <summary>A self-attention block (<c>AttentionBlock</c> with <c>QKVAttentionLegacy</c>).</summary>
    internal sealed record AttentionBlock(GroupNormalizationLayer<T> Norm, SpatialConvolutionLayer<T> Qkv, SpatialConvolutionLayer<T> Proj, int Heads);

    /// <summary>One <c>TimestepEmbedSequential</c>: a residual block with optional attention and upsampling, or a downsampling.</summary>
    internal sealed record Block(ResBlock? Res, AttentionBlock? Attention, SpatialConvolutionLayer<T>? Down, SpatialConvolutionLayer<T>? Up);

    /// <summary>A highway <c>ConvDropoutNormNonlin</c>; the dropout masks channels.</summary>
    internal sealed record HighwayConv(SpatialConvolutionLayer<T> Conv, DropoutLayer<T>? ChannelDrop, BatchNormalizationLayer<T> Norm);

    /// <summary>Builds the network; its layers are appended to <paramref name="layers"/>.</summary>
    internal MedSegDiffV2Network(IEngine engine, List<LayerBase<T>> layers, MedSegDiffV2Configuration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.ImageChannels <= 0 || c.MaskChannels <= 0)
            throw new ArgumentException("The image and mask channels must be positive.", nameof(configuration));
        if (c.ModelChannels <= 0 || c.ModelChannels % 32 != 0)
            throw new ArgumentException("The model width must be a positive multiple of 32 (GroupNorm's 32 groups).", nameof(configuration));
        if (c.ChannelMultipliers.Length == 0 || c.ChannelMultipliers[0] != 1 || c.ChannelMultipliers.Any(m => m <= 0))
            throw new ArgumentException("The channel multipliers must be positive and start at 1 (the output block reads the base width).", nameof(configuration));
        if (c.ResBlocks <= 0) throw new ArgumentException("Each level needs at least one residual block.", nameof(configuration));
        if (c.Heads <= 0) throw new ArgumentException("The attention needs at least one head.", nameof(configuration));
        if (!(c.Dropout >= 0 && c.Dropout < 1)) throw new ArgumentException("The dropout must be in [0, 1).", nameof(configuration));
        if (!(c.HighwayDropoutRate >= 0 && c.HighwayDropoutRate < 1))
            throw new ArgumentException("The highway dropout must be in [0, 1).", nameof(configuration));
        _constructionEngine = engine;
        Configuration = c;
        Layers = layers;

        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        SpatialConvolutionLayer<T> Conv(string name, int inputs, int outputs, int kernel, int stride, int padding, InitKind kind,
            bool bias = true, int[]? storedShape = null)
        {
            var conv = Add(new SpatialConvolutionLayer<T>(2, inputs, outputs, kernel, stride, padding, bias));
            _parameters.Add((conv, name + ".weight", bias ? name + ".bias" : null, storedShape ?? conv.Weight.Shape.ToArray(), kind));
            return conv;
        }
        DenseLayer<T> Linear(string name, int inputs, int outputs)
        {
            var dense = Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
            _parameters.Add((dense, name + ".weight", name + ".bias", new[] { outputs, inputs }, InitKind.Default));
            return dense;
        }
        GroupNormalizationLayer<T> Norm(string name, int channels)
        {
            var norm = Add(new GroupNormalizationLayer<T>(32, channels, 1e-5));
            _norms.Add((norm, name));
            return norm;
        }
        ResBlock Res(string name, int channels, int outputs)
        {
            var inNorm = Norm(name + ".in_layers.0", channels);
            var inConv = Conv(name + ".in_layers.2", channels, outputs, 3, 1, 1, InitKind.Default);
            var embedding = Linear(name + ".emb_layers.1", 4 * c.ModelChannels, c.UseScaleShiftNorm ? 2 * outputs : outputs);
            var outNorm = Norm(name + ".out_layers.0", outputs);
            var drop = Add(new DropoutLayer<T>(c.Dropout));
            var outConv = Conv(name + ".out_layers.3", outputs, outputs, 3, 1, 1, InitKind.Zero);
            var skip = outputs == channels ? null : Conv(name + ".skip_connection", channels, outputs, 1, 1, 0, InitKind.Default);
            return new ResBlock(inNorm, inConv, embedding, outNorm, drop, outConv, skip, outputs);
        }
        AttentionBlock Attention(string name, int channels)
        {
            if (channels % c.Heads != 0)
                throw new ArgumentException($"A {channels}-channel attention block does not divide into {c.Heads} heads.", nameof(configuration));
            return new AttentionBlock(Norm(name + ".norm", channels),
                Conv(name + ".qkv", channels, 3 * channels, 1, 1, 0, InitKind.Default, storedShape: new[] { 3 * channels, channels, 1 }),
                Conv(name + ".proj_out", channels, channels, 1, 1, 0, InitKind.Zero, storedShape: new[] { channels, channels, 1 }),
                c.Heads);
        }

        // ---- the highway: Generic_UNet(image channels, base, mask channels, 5, anchor_out=True, upscale_logits=True).
        HighwayConv HighwayBlock(string name, int inputs, int outputs, bool dropout)
        {
            var conv = Conv(name + ".conv", inputs, outputs, 3, 1, 1, InitKind.He);
            // Keep the same layer slots at rate zero so existing checkpoints remain compatible.
            var drop = dropout ? Add(new DropoutLayer<T>(c.HighwayDropoutRate)) : null;
            var norm = Add(new BatchNormalizationLayer<T>(outputs, 1e-5));
            _batchNorms.Add((norm, name + ".instnorm.", outputs));
            return new HighwayConv(conv, drop, norm);
        }
        var features = new int[MedSegDiffV2Configuration.HighwayPools + 1];
        for (int d = 0; d <= MedSegDiffV2Configuration.HighwayPools; d++)
            features[d] = Math.Min(c.HighwayFeatures << d, MedSegDiffV2Configuration.HighwayMaxFeatures);
        int input = c.ImageChannels;
        for (int d = 0; d < MedSegDiffV2Configuration.HighwayPools; d++)
        {
            string p = $"hwm.conv_blocks_context.{d}.blocks.";
            HighwayContext.Add(new List<HighwayConv> { HighwayBlock(p + "0", input, features[d], true), HighwayBlock(p + "1", features[d], features[d], true) });
            input = features[d];
        }
        int last = MedSegDiffV2Configuration.HighwayPools;
        HighwayContext.Add(new List<HighwayConv>
        {
            HighwayBlock($"hwm.conv_blocks_context.{last}.0.blocks.0", input, features[last], true),
            HighwayBlock($"hwm.conv_blocks_context.{last}.1.blocks.0", features[last], input, true),
        });
        for (int u = 0; u < MedSegDiffV2Configuration.HighwayPools; u++)
        {
            int skip = features[last - 1 - u];
            int next = u < last - 1 ? features[last - 2 - u] : skip;
            HighwayLocalization.Add(new List<HighwayConv>
            {
                HighwayBlock($"hwm.conv_blocks_localization.{u}.0.blocks.0", 2 * skip, skip, false),
                HighwayBlock($"hwm.conv_blocks_localization.{u}.1.blocks.0", skip, next, false),
            });
        }
        HighwaySegmentation = Conv("hwm.seg_outputs.0", features[0], c.MaskChannels, 1, 1, 0, InitKind.He, bias: false);

        // ---- the denoiser: UNetModel_newpreview.
        int mc = c.ModelChannels, embedWidth = 4 * mc;
        TimeEmbed1 = Linear("time_embed.0", mc, embedWidth);
        TimeEmbed2 = Linear("time_embed.2", embedWidth, embedWidth);
        InputConv = Conv("input_blocks.0.0", c.ImageChannels + c.MaskChannels, mc, 3, 1, 1, InitKind.Default);
        var chans = new Stack<int>();
        chans.Push(mc);
        int ch = mc, ds = 1, index = 1;
        for (int level = 0; level < c.ChannelMultipliers.Length; level++)
        {
            for (int r = 0; r < c.ResBlocks; r++, index++)
            {
                var res = Res($"input_blocks.{index}.0", ch, c.ChannelMultipliers[level] * mc);
                ch = res.OutChannels;
                var attention = c.AttentionRates.Contains(ds) ? Attention($"input_blocks.{index}.1", ch) : null;
                InputBlocks.Add(new Block(res, attention, null, null));
                chans.Push(ch);
            }
            if (level == c.ChannelMultipliers.Length - 1) continue;
            InputBlocks.Add(new Block(null, null, Conv($"input_blocks.{index}.0.op", ch, ch, 3, 2, 1, InitKind.Default), null));
            index++;
            chans.Push(ch);
            ds *= 2;
        }
        MiddleFirst = Res("middle_block.0", ch, ch);
        MiddleAttention = Attention("middle_block.1", ch);
        MiddleSecond = Res("middle_block.2", ch, ch);
        index = 0;
        for (int level = c.ChannelMultipliers.Length - 1; level >= 0; level--)
        {
            for (int i = 0; i <= c.ResBlocks; i++, index++)
            {
                var res = Res($"output_blocks.{index}.0", ch + chans.Pop(), mc * c.ChannelMultipliers[level]);
                ch = res.OutChannels;
                var attention = c.AttentionRates.Contains(ds) ? Attention($"output_blocks.{index}.1", ch) : null;
                SpatialConvolutionLayer<T>? up = null;
                if (level > 0 && i == c.ResBlocks)
                {
                    up = Conv($"output_blocks.{index}.{(attention is null ? 1 : 2)}.conv", ch, ch, 3, 1, 1, InitKind.Default);
                    ds /= 2;
                }
                OutputBlocks.Add(new Block(res, attention, null, up));
            }
        }
        OutNorm = Norm("out.0", ch);
        OutConv = Conv("out.2", mc, 2 * c.MaskChannels, 3, 1, 1, InitKind.Zero);
    }

    private readonly List<(GroupNormalizationLayer<T> Norm, string Name)> _norms = new();
    private readonly List<(BatchNormalizationLayer<T> Norm, string Prefix, int Channels)> _batchNorms = new();

    /// <summary>The configuration.</summary>
    internal MedSegDiffV2Configuration Configuration { get; private set; }

    /// <summary>The saved layers supply their rates. Keep the network description in step with them.</summary>
    internal void RestoreDropoutRates(double residual, double highway)
        => Configuration = Configuration with { Dropout = residual, HighwayDropoutRate = highway };

    /// <summary>Every layer, in construction order.</summary>
    internal IReadOnlyList<LayerBase<T>> Layers { get; }

    internal List<List<HighwayConv>> HighwayContext { get; } = new();

    internal List<List<HighwayConv>> HighwayLocalization { get; } = new();

    internal SpatialConvolutionLayer<T> HighwaySegmentation { get; }

    internal DenseLayer<T> TimeEmbed1 { get; }

    internal DenseLayer<T> TimeEmbed2 { get; }

    internal SpatialConvolutionLayer<T> InputConv { get; }

    internal List<Block> InputBlocks { get; } = new();

    internal ResBlock MiddleFirst { get; }

    internal AttentionBlock MiddleAttention { get; }

    internal ResBlock MiddleSecond { get; }

    internal List<Block> OutputBlocks { get; } = new();

    internal GroupNormalizationLayer<T> OutNorm { get; }

    internal SpatialConvolutionLayer<T> OutConv { get; }

    /// <summary>
    /// The denoiser's output <c>[B, 2 · mask channels, H, W]</c> (noise, then the variance interpolation) and the
    /// highway's calibration map <c>[B, mask channels, H, W]</c>.
    /// </summary>
    /// <param name="input">[image, noisy mask] <c>[B, image + mask channels, H, W]</c>, sides multiples of
    /// <see cref="MedSegDiffV2Configuration.Divisor"/>.</param>
    /// <param name="timestepEmbedding">The sinusoidal timestep embedding <c>[B, model channels]</c>.</param>
    /// <param name="anchor">The highway's anchor of the input's image (<see cref="Anchor"/>), or null to run the highway.
    /// The highway reads only the image, so a reverse diffusion computes it once; the calibration is then null.</param>
    internal (Tensor<T> Output, Tensor<T>? Calibration) Forward(Tensor<T> input, Tensor<T> timestepEmbedding, Tensor<T>? anchor = null)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (timestepEmbedding is null) throw new ArgumentNullException(nameof(timestepEmbedding));
        var c = Configuration;
        if (input.Rank != 4 || input.Shape[1] != c.ImageChannels + c.MaskChannels)
            throw new ArgumentException($"Expected [B, {c.ImageChannels + c.MaskChannels}, H, W], got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        if (input.Shape[2] % c.Divisor != 0 || input.Shape[3] % c.Divisor != 0)
            throw new ArgumentException($"Both sides must be multiples of {c.Divisor}, got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Shape[0], height = input.Shape[2], width = input.Shape[3];

        var emb = TimeEmbed2.Forward(_engine.Swish(TimeEmbed1.Forward(timestepEmbedding)));
        var image = _engine.TensorSlice(input, new int[4], new[] { batch, c.ImageChannels, height, width });
        Tensor<T>? calibration = null;
        if (anchor is null) (anchor, calibration) = Highway(image);

        var skips = new Stack<Tensor<T>>();
        var h = _engine.TensorAdd(InputConv.Forward(input), _engine.StopGradient(anchor));
        skips.Push(h);
        foreach (var block in InputBlocks)
        {
            h = RunBlock(block, h, emb);
            skips.Push(h);
        }
        h = RunRes(MiddleSecond, RunAttention(MiddleAttention, RunRes(MiddleFirst, h, emb)), emb);
        foreach (var block in OutputBlocks)
            h = RunBlock(block, _engine.TensorConcatenate(new[] { h, skips.Pop() }, 1), emb);
        return (OutConv.Forward(_engine.Swish(OutNorm.Forward(h))), calibration);
    }

    private Tensor<T> RunBlock(Block block, Tensor<T> h, Tensor<T> emb)
    {
        if (block.Down is not null) return block.Down.Forward(h);
        if (block.Res is not null) h = RunRes(block.Res, h, emb);
        if (block.Attention is not null) h = RunAttention(block.Attention, h);
        if (block.Up is not null)
            h = block.Up.Forward(_engine.Interpolate(h, new[] { 2 * h.Shape[2], 2 * h.Shape[3] }, InterpolateMode.Nearest));
        return h;
    }

    private Tensor<T> RunRes(ResBlock block, Tensor<T> x, Tensor<T> emb)
    {
        var h = block.InConv.Forward(_engine.Swish(block.InNorm.Forward(x)));
        var shape = h.Shape.ToArray();
        var e = block.Embedding.Forward(_engine.Swish(emb));
        e = _engine.Reshape(e, new[] { e.Shape[0], e.Shape[1], 1, 1 });
        if (Configuration.UseScaleShiftNorm)
        {
            int n = block.OutChannels, b = e.Shape[0];
            var scale = _engine.TensorBroadcastTo(_engine.TensorSlice(e, new[] { 0, 0, 0, 0 }, new[] { b, n, 1, 1 }), shape);
            var shift = _engine.TensorBroadcastTo(_engine.TensorSlice(e, new[] { 0, n, 0, 0 }, new[] { b, n, 1, 1 }), shape);
            h = block.OutNorm.Forward(h);
            h = _engine.TensorAdd(_engine.TensorAdd(h, _engine.TensorMultiply(h, scale)), shift);
        }
        else
        {
            h = block.OutNorm.Forward(_engine.TensorAdd(h, _engine.TensorBroadcastTo(e, shape)));
        }
        h = block.OutConv.Forward(block.Drop.Forward(_engine.Swish(h)));
        return _engine.TensorAdd(block.Skip is null ? x : block.Skip.Forward(x), h);
    }

    // AttentionBlock with QKVAttentionLegacy: heads split before q, k, v; q and k each scaled by ch^(-1/4).
    private Tensor<T> RunAttention(AttentionBlock block, Tensor<T> x)
    {
        int batch = x.Shape[0], channels = x.Shape[1], tokens = x.Shape[2] * x.Shape[3], heads = block.Heads, ch = channels / heads;
        var qkv = _engine.Reshape(block.Qkv.Forward(block.Norm.Forward(x)), new[] { batch * heads, 3 * ch, tokens });
        var scale = NumOps.FromDouble(1.0 / Math.Sqrt(Math.Sqrt(ch)));
        Tensor<T> Part(int index) => _engine.TensorSlice(qkv, new[] { 0, index * ch, 0 }, new[] { batch * heads, ch, tokens });
        var q = _engine.TensorMultiplyScalar(Part(0), scale);
        var k = _engine.TensorMultiplyScalar(Part(1), scale);
        var weights = _engine.Softmax(_engine.BatchMatMul(_engine.TensorPermute(q, new[] { 0, 2, 1 }), k), axis: 2);
        var attended = _engine.BatchMatMul(Part(2), _engine.TensorPermute(weights, new[] { 0, 2, 1 }));
        var h = block.Proj.Forward(_engine.Reshape(attended, x.Shape.ToArray()));
        return _engine.TensorAdd(x, h);
    }

    // Generic_UNet.forward with anchor_out: the calibration map and cat(anch[0], anch[0], anch[1]).
    /// <summary>The highway's anchor of <paramref name="image"/> <c>[B, image channels, H, W]</c>, which
    /// <see cref="Forward"/> adds to the first block whatever the timestep and noisy mask.</summary>
    internal Tensor<T> Anchor(Tensor<T> image) => Highway(image).Anchor;

    private (Tensor<T> Anchor, Tensor<T> Calibration) Highway(Tensor<T> image)
    {
        var skips = new List<Tensor<T>>();
        var x = image;
        for (int d = 0; d < MedSegDiffV2Configuration.HighwayPools; d++)
        {
            x = RunHighway(HighwayContext[d], x);
            skips.Add(x);
            x = _engine.MaxPool2D(x, 2, 2, 0);
        }
        x = RunHighway(HighwayContext[MedSegDiffV2Configuration.HighwayPools], x);
        var anchors = new List<Tensor<T>>();
        for (int u = 0; u < MedSegDiffV2Configuration.HighwayPools; u++)
        {
            x = Upsample(x, 2);
            x = _engine.TensorConcatenate(new[] { x, skips[skips.Count - 1 - u] }, 1);
            x = RunHighway(HighwayLocalization[u], x);
            anchors.Add(x);
        }
        var calibration = _engine.TensorSigmoid(HighwaySegmentation.Forward(x));
        // anch = (up2(u = 3), up4(u = 2), up8(u = 1), up16(u = 0)); the model reads the first two.
        var first = Upsample(anchors[MedSegDiffV2Configuration.HighwayPools - 2], 2);
        var second = Upsample(anchors[MedSegDiffV2Configuration.HighwayPools - 3], 4);
        return (_engine.TensorConcatenate(new[] { first, first, second }, 1), calibration);
    }

    private Tensor<T> Upsample(Tensor<T> x, int factor)
        => _engine.Interpolate(x, new[] { factor * x.Shape[2], factor * x.Shape[3] }, InterpolateMode.Bilinear, false);

    private Tensor<T> RunHighway(List<HighwayConv> blocks, Tensor<T> x)
    {
        foreach (var block in blocks)
        {
            x = block.Conv.Forward(x);
            if (block.ChannelDrop is not null && Configuration.HighwayDropoutRate > 0)
            {
                // nn.Dropout2d: one keep-or-drop draw per (sample, channel), scaled by 1 / (1 - p); identity in evaluation.
                var mask = block.ChannelDrop.Forward(OnesLike(x.Shape[0], x.Shape[1]));
                x = _engine.TensorMultiply(x, _engine.TensorBroadcastTo(mask, x.Shape.ToArray()));
            }
            x = _engine.LeakyReLU(block.Norm.Forward(x), NumOps.FromDouble(0.01));
        }
        return x;
    }

    private static Tensor<T> OnesLike(int batch, int channels)
    {
        var ones = new double[batch * channels];
        for (int i = 0; i < ones.Length; i++) ones[i] = 1.0;
        return new Tensor<double>(ones, new[] { batch, channels, 1, 1 }).Cast<T>();
    }

    /// <summary>Sets the official initialization: PyTorch's default for the denoiser's convolutions and linear maps,
    /// zeros for its <c>zero_module</c> convolutions, <c>InitWeights_He(1e-2)</c> for the highway's.</summary>
    internal void Initialize(Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        foreach (var (layer, weight, bias, shape, kind) in _parameters)
        {
            int fanIn = shape.Skip(1).Aggregate(1, (a, b) => a * b);
            var source = TorchTensorSource.From((string name, int[] s) =>
            {
                int count = s.Aggregate(1, (a, b) => a * b);
                var values = new double[count];
                bool isBias = name == bias;
                if (kind == InitKind.Zero || (kind == InitKind.He && isBias)) return values;
                double bound = 1.0 / Math.Sqrt(fanIn), std = Math.Sqrt(2.0 / (1 + 0.01 * 0.01)) / Math.Sqrt(fanIn);
                for (int i = 0; i < count; i++)
                    values[i] = kind == InitKind.He ? std * Gaussian(random) : bound * (2 * random.NextDouble() - 1);
                return values;
            });
            Load(layer, source, weight, bias, shape);
        }
    }

    private static double Gaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private void Load(LayerBase<T> layer, TorchTensorSource source, string weight, string? bias, int[] shape)
    {
        if (layer is SpatialConvolutionLayer<T> conv) conv.Load(source, weight, bias, shape);
        else if (layer is DenseLayer<T> dense) TorchParameters.Linear(_engine, dense, shape[1], shape[0], source, weight, bias);
    }

    /// <summary>Loads an official <c>UNetModel_newpreview.state_dict()</c> (highway under <c>hwm.</c>).</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        foreach (var (layer, weight, bias, shape, _) in _parameters) Load(layer, source, weight, bias, shape);
        foreach (var (norm, name) in _norms) norm.LoadAffine(source, name + ".weight", name + ".bias");
        foreach (var (norm, prefix, channels) in _batchNorms) TorchParameters.BatchNorm(norm, source, prefix, channels);
    }
}
