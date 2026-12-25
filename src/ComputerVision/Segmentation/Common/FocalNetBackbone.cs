using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// FocalNet's configuration (Yang et al. 2022) as X-Decoder's code base builds it for SEEM and BiomedParse
/// (<c>modeling/vision/backbone/focal.py</c> and <c>focal_dw.py</c>): overlapped convolutional patch embeddings, post-norm
/// blocks with layer scale and the modulator divided by the level count.
/// </summary>
internal sealed record FocalNetConfiguration
{
    /// <summary>The input image channels.</summary>
    public int InputChannels { get; init; } = 3;

    /// <summary>The first stage's width (96 for Focal-T, 192 for Focal-L); stage <c>i</c> is <c>2^i</c> times wider.</summary>
    public int EmbedDim { get; init; } = 96;

    /// <summary>Blocks per stage (Focal-T 2, 2, 6, 2; Focal-L 2, 2, 18, 2).</summary>
    public int[] Depths { get; init; } = { 2, 2, 6, 2 };

    /// <summary>Focal levels in every stage (<c>FOCAL_LEVELS</c>: 3 in SEEM's Focal-T, 4 in BiomedParse's Focal-L).</summary>
    public int FocalLevel { get; init; } = 3;

    /// <summary>The first level's depthwise kernel (<c>FOCAL_WINDOWS</c>, 3); level <c>k</c> uses <c>2k + 3</c>.</summary>
    public int FocalWindow { get; init; } = 3;

    /// <summary>The MLP width over the block width (4).</summary>
    public double MlpRatio { get; init; } = 4.0;

    /// <summary>Whether each block adds a depthwise 3×3 convolution before its modulation and before its MLP
    /// (<c>focal_dw.py</c>, SEEM's backbone; BiomedParse's <c>focal.py</c> has none).</summary>
    public bool DepthwiseResidual { get; init; } = true;

    /// <summary>The layer-scale initial value (<c>layerscale_value</c>, 1e-4).</summary>
    public double LayerScale { get; init; } = 1e-4;

    /// <summary>The dropout rate (<c>drop_rate</c>, 0): applied, in training only, after the patch embedding
    /// (<c>pos_drop</c>), after each modulation's projection (<c>proj_drop</c>) and after the MLP's activation and output
    /// (<c>Mlp.drop</c>). Zero adds no dropout layer.</summary>
    public double DropRate { get; init; }

    /// <summary>The stochastic-depth rate (<c>drop_path_rate</c>; 0.3 in X-Decoder's and SEEM's configs, 0 here by default):
    /// block <c>i</c> of <c>N</c> drops each sample's modulation and MLP branches with probability
    /// <c>rate · i / (N − 1)</c> (<c>torch.linspace(0, drop_path_rate, sum(depths))</c>), in training only.</summary>
    public double DropPathRate { get; init; }

    /// <summary>The channels of stage <paramref name="stage"/>.</summary>
    public int StageChannels(int stage) => StageWidths?[stage] ?? EmbedDim << stage;

    /// <summary>Custom stage widths, or null for the reference's <c>E, 2E, 4E, 8E</c>; the first is the embedding
    /// width.</summary>
    public int[]? StageWidths { get; init; }

    /// <summary>SEEM's Focal-T (<c>focalt_unicl_lang_v1.yaml</c>: <c>focal_dw</c>, 96, [2, 2, 6, 2], levels 3).</summary>
    public static FocalNetConfiguration SeemTiny() => new();

    /// <summary>Focal-L as SEEM (<c>focall_unicl_lang_v1.yaml</c>) and BiomedParse (<c>biomedparse_inference.yaml</c>) build it:
    /// <c>focal</c>, 192, [2, 2, 18, 2], levels 4.</summary>
    public static FocalNetConfiguration Large() => new() { EmbedDim = 192, Depths = new[] { 2, 2, 18, 2 }, FocalLevel = 4, DepthwiseResidual = false };

    /// <summary>The kernel of focal level <paramref name="level"/> (<c>focal_factor · k + focal_window</c>).</summary>
    public int Kernel(int level) => 2 * level + FocalWindow;

    /// <summary>The backbone's parameters, counted as <see cref="FocalNetBackbone{T}"/> builds them.</summary>
    public long ParameterCount()
    {
        long e = StageChannels(0), total = InputChannels * e * 49 + e + 2 * e;                                   // stem conv + LN
        for (int s = 0; s < 4; s++)
        {
            long d = StageChannels(s), hidden = (long)(d * MlpRatio), gates = FocalLevel + 1;
            long block = 2 * (2 * d)                                                                      // norm1, norm2
                + d * (2 * d + gates) + 2 * d + gates                                                     // f
                + Enumerable.Range(0, FocalLevel).Sum(k => (long)Kernel(k) * Kernel(k) * d)              // focal_layers
                + d * d + d + d * d + d                                                                   // h, proj
                + d * hidden + hidden + hidden * d + d                                                    // mlp
                + 2 * d;                                                                                  // gamma_1, gamma_2
            if (DepthwiseResidual) block += 2 * (9 * d + d);                                              // dw1, dw2
            total += Depths[s] * block + 2 * d;                                                           // + norm{s}
            long next = s < 3 ? StageChannels(s + 1) : 0;
            if (s < 3) total += d * next * 9 + next + 2 * next;                                           // downsample conv + LN
        }
        return total;
    }
}

/// <summary>
/// FocalNet (Yang et al., "Focal Modulation Networks", NeurIPS 2022), the backbone of X-Decoder, SEEM and BiomedParse.
/// </summary>
/// <remarks>
/// <para>A 7×7 stride-4 convolution and LayerNorm embed the image; four stages of focal modulation blocks follow, a 3×3
/// stride-2 convolution and LayerNorm doubling the width between them, and each stage's output is LayerNormed. A focal
/// modulation projects the tokens to a query, a context and <c>L + 1</c> gates; the context runs through <c>L</c>
/// depthwise convolutions (kernels 3, 5, 7, ...) with GELU, each level's output gated and summed, plus the gated GELU of
/// the last level's global average; the sum, divided by <c>L + 1</c>, is mixed by a 1×1 convolution and multiplies the
/// query; a linear projection follows. Blocks are post-norm with layer scale:
/// <c>x = LN1(x + γ1·M(x))</c> then <c>x = LN2(x + γ2·MLP(x))</c> with <c>focal_dw.py</c>'s depthwise residual convolutions
/// before each (SEEM), or <c>x = x + γ1·LN1(M(x))</c> then <c>x = x + γ2·LN2(MLP(x))</c> (<c>focal.py</c>,
/// BiomedParse). Dropout (<c>drop_rate</c>) follows <see cref="FocalNetConfiguration.DropRate"/>; stochastic depth
/// (<c>drop_path_rate</c>, a linear schedule over the blocks) follows <see cref="FocalNetConfiguration.DropPathRate"/>, in
/// training only, with masks drawn from the seeded generator the backbone was built with.</para>
/// </remarks>
internal sealed class FocalNetBackbone<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly DropoutLayer<T>? _dropout;
    private readonly Random _random;
    private readonly Dictionary<Block, double> _dropPath = new();

    /// <summary>A focal modulation block.</summary>
    internal sealed record Block(ConvolutionalLayer<T>? Dw1, LayerNormalizationLayer<T> Norm1, DenseLayer<T> F, List<ConvolutionalLayer<T>> FocalLayers,
        ConvolutionalLayer<T> H, DenseLayer<T> Proj, ConvolutionalLayer<T>? Dw2, LayerNormalizationLayer<T> Norm2, DenseLayer<T> Fc1, DenseLayer<T> Fc2,
        BiasFreeLinearLayer<T> Gamma1, BiasFreeLinearLayer<T> Gamma2);

    /// <summary>A patch embedding: a convolution and a LayerNorm over its channels.</summary>
    internal sealed record PatchEmbedding(ConvolutionalLayer<T> Conv, LayerNormalizationLayer<T> Norm);

    /// <summary>Builds the backbone; its layers are added through <paramref name="add"/>.</summary>
    internal FocalNetBackbone(IEngine engine, Func<LayerBase<T>, LayerBase<T>> add, FocalNetConfiguration configuration, Random random)
    {
        _constructionEngine = engine;
        var c = Configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.Depths.Length != 4 || c.Depths.Any(d => d < 1)) throw new ArgumentException("FocalNet has four stages of at least one block.", nameof(configuration));
        if (c.StageWidths is { } widths && (widths.Length != 4 || widths.Any(w => w < 1)))
            throw new ArgumentException("FocalNet has four positive stage widths.", nameof(configuration));
        if (c.EmbedDim < 1 || c.FocalLevel < 1) throw new ArgumentException("FocalNet needs a positive width and at least one focal level.", nameof(configuration));
        if (double.IsNaN(c.DropRate) || c.DropRate < 0 || c.DropRate >= 1)
            throw new ArgumentException("FocalNet's dropout rate is a fraction in [0, 1).", nameof(configuration));
        if (double.IsNaN(c.DropPathRate) || c.DropPathRate < 0 || c.DropPathRate >= 1)
            throw new ArgumentException("FocalNet's stochastic-depth rate is a fraction in [0, 1).", nameof(configuration));
        _random = random ?? throw new ArgumentNullException(nameof(random));
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T> => (TLayer)add(layer);
        ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, int stride, int padding, bool bias, int groups = 1)
            => Add(ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, stride, padding: padding, groups: groups,
                biasMode: bias ? Enums.BiasMode.Always : Enums.BiasMode.Never));
        LayerNormalizationLayer<T> Norm(int dim) => Add(new LayerNormalizationLayer<T>(dim, 1e-5));
        DenseLayer<T> Linear(int inputs, int outputs)
        {
            var layer = Add(new DenseLayer<T>(outputs));
            // timm's trunc_normal_(std=0.02) for every linear weight, zero bias (FocalNet._init_weights).
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(engine, layer, inputs, outputs, () => TruncatedNormal(random, 0.02), () => 0.0);
            return layer;
        }
        BiasFreeLinearLayer<T> Scale(int dim)
        {
            var holder = Add(new BiasFreeLinearLayer<T>(1, dim));
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(holder, 1, dim, () => c.LayerScale);
            return holder;
        }

        int e = c.StageChannels(0);
        // One registered dropout layer serves every site; it is the identity outside training mode.
        _dropout = c.DropRate > 0 ? Add(new DropoutLayer<T>(c.DropRate)) : null;
        // focal.py pads the 7×7 stem by 2, focal_dw.py by 3; on sides that are multiples of 32 both give H/4.
        Stem = new PatchEmbedding(Conv(c.InputChannels, e, 7, 4, c.DepthwiseResidual ? 3 : 2, bias: true), Norm(e));
        int totalBlocks = c.Depths.Sum(), blockIndex = 0;
        for (int s = 0; s < 4; s++)
        {
            int d = c.StageChannels(s), hidden = (int)(d * c.MlpRatio);
            var blocks = new List<Block>();
            for (int i = 0; i < c.Depths[s]; i++)
            {
                var dw1 = c.DepthwiseResidual ? Conv(d, d, 3, 1, 1, bias: true, groups: d) : null;
                var norm1 = Norm(d);
                var f = Linear(d, 2 * d + c.FocalLevel + 1);
                var focal = new List<ConvolutionalLayer<T>>();
                for (int k = 0; k < c.FocalLevel; k++) focal.Add(Conv(d, d, c.Kernel(k), 1, c.Kernel(k) / 2, bias: false, groups: d));
                var h = Conv(d, d, 1, 1, 0, bias: true);
                var proj = Linear(d, d);
                var dw2 = c.DepthwiseResidual ? Conv(d, d, 3, 1, 1, bias: true, groups: d) : null;
                var norm2 = Norm(d);
                var block = new Block(dw1, norm1, f, focal, h, proj, dw2, norm2, Linear(d, hidden), Linear(hidden, d), Scale(d), Scale(d));
                blocks.Add(block);
                // torch.linspace(0, drop_path_rate, sum(depths)).
                _dropPath[block] = totalBlocks > 1 ? c.DropPathRate * blockIndex / (totalBlocks - 1) : 0.0;
                blockIndex++;
            }
            Stages.Add(blocks);
            OutputNorms.Add(Norm(d));
            if (s < 3)
            {
                int next = c.StageChannels(s + 1);
                Downsamples.Add(new PatchEmbedding(Conv(d, next, 3, 2, 1, bias: true), Norm(next)));
            }
        }
    }

    internal FocalNetConfiguration Configuration { get; }

    internal PatchEmbedding Stem { get; }

    internal List<List<Block>> Stages { get; } = new();

    internal List<PatchEmbedding> Downsamples { get; } = new();

    internal List<LayerNormalizationLayer<T>> OutputNorms { get; } = new();

    /// <summary>
    /// Loads X-Decoder's <c>D2FocalNet</c> state dict (<c>focal.py</c> / <c>focal_dw.py</c> names under
    /// <paramref name="prefix"/>, e.g. <c>backbone.</c>): <c>patch_embed</c>, <c>layers.{s}.blocks.{i}</c>,
    /// <c>layers.{s}.downsample</c> and <c>norm{s}</c>.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        var c = Configuration;
        void Conv(ConvolutionalLayer<T> conv, string name, int outputs, int inputsPerGroup, int kernel, bool bias)
            => TorchParameters.Conv2d(conv, source, name + ".weight", new[] { outputs, inputsPerGroup, kernel, kernel }, bias ? name + ".bias" : null);
        void Norm(LayerNormalizationLayer<T> norm, string name)
            => TorchParameters.LayerNorm(_engine, norm, source, name + ".weight", name + ".bias");
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, name + ".weight", name + ".bias");

        int e = c.StageChannels(0);
        Conv(Stem.Conv, prefix + "patch_embed.proj", e, c.InputChannels, 7, bias: true);
        Norm(Stem.Norm, prefix + "patch_embed.norm");
        for (int s = 0; s < 4; s++)
        {
            int d = c.StageChannels(s), hidden = (int)(d * c.MlpRatio);
            for (int i = 0; i < Stages[s].Count; i++)
            {
                var block = Stages[s][i];
                string p = $"{prefix}layers.{s}.blocks.{i}.";
                if (block.Dw1 is not null) Conv(block.Dw1, p + "dw1", d, 1, 3, bias: true);
                if (block.Dw2 is not null) Conv(block.Dw2, p + "dw2", d, 1, 3, bias: true);
                Norm(block.Norm1, p + "norm1");
                Norm(block.Norm2, p + "norm2");
                Linear(block.F, p + "modulation.f", d, 2 * d + c.FocalLevel + 1);
                for (int k = 0; k < c.FocalLevel; k++)
                    Conv(block.FocalLayers[k], $"{p}modulation.focal_layers.{k}.0", d, 1, c.Kernel(k), bias: false);
                Conv(block.H, p + "modulation.h", d, d, 1, bias: true);
                Linear(block.Proj, p + "modulation.proj", d, d);
                Linear(block.Fc1, p + "mlp.fc1", d, hidden);
                Linear(block.Fc2, p + "mlp.fc2", hidden, d);
                TorchParameters.Linear(block.Gamma1, 1, d, source, p + "gamma_1", new[] { d });
                TorchParameters.Linear(block.Gamma2, 1, d, source, p + "gamma_2", new[] { d });
            }
            Norm(OutputNorms[s], $"{prefix}norm{s}");
            if (s < 3)
            {
                Conv(Downsamples[s].Conv, $"{prefix}layers.{s}.downsample.proj", c.StageChannels(s + 1), d, 3, bias: true);
                Norm(Downsamples[s].Norm, $"{prefix}layers.{s}.downsample.norm");
            }
        }
    }

    internal static double TruncatedNormal(Random random, double std)
    {
        while (true)
        {
            double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
            double v = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2) * std;
            if (v >= -2 && v <= 2) return v;
        }
    }

    /// <summary>The four stage outputs <c>[B, 2^i·E, H/2^(i+2), W/2^(i+2)]</c> (res2 to res5) of images <c>[B, C, H, W]</c>.</summary>
    internal List<Tensor<T>> Forward(Tensor<T> images)
    {
        var x = Drop(ChannelNorm(Stem.Norm, Stem.Conv.Forward(images)));
        var outputs = new List<Tensor<T>>(4);
        for (int s = 0; s < 4; s++)
        {
            foreach (var block in Stages[s]) x = RunBlock(block, x);
            outputs.Add(ChannelNorm(OutputNorms[s], x));
            if (s < 3) x = ChannelNorm(Downsamples[s].Norm, Downsamples[s].Conv.Forward(x));
        }
        return outputs;
    }

    private Tensor<T> RunBlock(Block block, Tensor<T> x)
    {
        // Stochastic depth on both residual branches (drop_path(gamma · branch)), in training only.
        double rate = _dropPath.TryGetValue(block, out var r) ? r : 0.0;
        bool training = block.Norm1.InTrainingMode;
        if (block.Dw1 is not null) x = _engine.TensorAdd(x, block.Dw1.Forward(x));
        var shortcut = x;
        var modulated = Modulate(block, x);
        if (block.Dw2 is not null)
        {
            x = ChannelNorm(block.Norm1, _engine.TensorAdd(shortcut, DropPath(Scaled(block.Gamma1, modulated), rate, training)));
            x = _engine.TensorAdd(x, block.Dw2.Forward(x));
            x = _engine.TensorAdd(x, DropPath(Scaled(block.Gamma2, Mlp(block, x)), rate, training));
            return ChannelNorm(block.Norm2, x);
        }
        x = _engine.TensorAdd(shortcut, DropPath(Scaled(block.Gamma1, ChannelNorm(block.Norm1, modulated)), rate, training));
        return _engine.TensorAdd(x, DropPath(Scaled(block.Gamma2, ChannelNorm(block.Norm2, Mlp(block, x))), rate, training));
    }

    /// <summary>timm's <c>DropPath</c>: each sample's branch kept with probability <c>1 − rate</c> and scaled by
    /// <c>1 / (1 − rate)</c>, drawn from the model's seeded generator; the identity outside training.</summary>
    private Tensor<T> DropPath(Tensor<T> x, double rate, bool training)
    {
        if (!training || rate <= 0) return x;
        var mask = AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(new[] { x.Shape[0], 1, 1, 1 }, _random, rate);
        return _engine.TensorMultiply(x, _engine.TensorBroadcastTo(mask, x.Shape.ToArray()));
    }

    private Tensor<T> Modulate(Block block, Tensor<T> x)
    {
        int b = x.Shape[0], d = x.Shape[1], h = x.Shape[2], w = x.Shape[3], levels = Configuration.FocalLevel;
        var projected = Channelwise(block.F, x);                                                          // [B, 2d + L + 1, H, W]
        Tensor<T> Channels(int start, int count) => _engine.TensorSlice(projected, new[] { 0, start, 0, 0 }, new[] { b, count, h, w });
        var q = Channels(0, d);
        var context = Channels(d, d);
        Tensor<T>? gatedSum = null;
        for (int l = 0; l < levels; l++)
        {
            context = ActivationHelper.ExactGelu(block.FocalLayers[l].Forward(context), _engine);
            var gated = _engine.TensorMultiply(context, _engine.TensorBroadcastTo(Channels(2 * d + l, 1), context.Shape.ToArray()));
            gatedSum = gatedSum is null ? gated : _engine.TensorAdd(gatedSum, gated);
        }
        var all = gatedSum ?? throw new InvalidOperationException("A focal modulation has at least one level.");
        var shape = new[] { b, d, h, w };
        var global = ActivationHelper.ExactGelu(_engine.ReduceMean(context, new[] { 2, 3 }, true), _engine);  // [B, d, 1, 1]
        all = _engine.TensorAdd(all, _engine.TensorMultiply(_engine.TensorBroadcastTo(global, shape),
            _engine.TensorBroadcastTo(Channels(2 * d + levels, 1), shape)));
        all = _engine.TensorMultiplyScalar(all, NumOps.FromDouble(1.0 / (levels + 1)));                  // scaling_modulator
        return Drop(Channelwise(block.Proj, _engine.TensorMultiply(q, block.H.Forward(all))));
    }

    private Tensor<T> Mlp(Block block, Tensor<T> x)
        => Drop(Channelwise(block.Fc2, Drop(ActivationHelper.ExactGelu(Channelwise(block.Fc1, x), _engine))));

    /// <summary>The configured dropout (identity when the rate is zero or the layer is not training).</summary>
    private Tensor<T> Drop(Tensor<T> x) => _dropout is null ? x : _dropout.Forward(x);

    private Tensor<T> Scaled(BiasFreeLinearLayer<T> gamma, Tensor<T> x)
    {
        var scale = gamma.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));
        return _engine.TensorMultiply(x, _engine.TensorBroadcastTo(_engine.Reshape(scale, new[] { 1, x.Shape[1], 1, 1 }), x.Shape.ToArray()));
    }

    /// <summary>A per-pixel layer (linear or LayerNorm) on the channels of <c>[B, C, H, W]</c>.</summary>
    internal Tensor<T> Channelwise(LayerBase<T> layer, Tensor<T> x)
    {
        int b = x.Shape[0], ch = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        var rows = _engine.Reshape(_engine.TensorPermute(x, new[] { 0, 2, 3, 1 }), new[] { b * h * w, ch });
        var y = layer.Forward(rows);
        return _engine.TensorPermute(_engine.Reshape(y, new[] { b, h, w, y.Shape[1] }), new[] { 0, 3, 1, 2 });
    }

    private Tensor<T> ChannelNorm(LayerNormalizationLayer<T> norm, Tensor<T> x) => Channelwise(norm, x);
}
