using AiDotNet.TextToSpeech.Latest;
using AiDotNet.Helpers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks;

/// <summary>The shape of a large EfficientViT; the defaults are EfficientViT-L1's.</summary>
internal sealed record EfficientVitConfiguration
{
    public int Channels { get; init; } = 3;

    /// <summary>Channels of the stem and of each stage.</summary>
    public int[] Widths { get; init; } = { 32, 64, 128, 256, 512 };

    /// <summary>Residual blocks of the stem, and blocks after each stage's downsampling one.</summary>
    public int[] Depths { get; init; } = { 1, 1, 1, 6, 6 };

    /// <summary>Channels per head of the linear attention.</summary>
    public int HeadDim { get; init; } = 32;

    public double NormEpsilon { get; init; } = 1e-7;

    /// <summary>The stages (1 to 4) whose feature maps are returned: strides 8, 16 and 32.</summary>
    public int[] OutStages { get; init; } = { 2, 3, 4 };
}

/// <summary>An image backbone that returns a feature map per scale, finest first.</summary>
internal interface IImagePyramid<T>
{
    /// <summary>Channels of each returned feature map.</summary>
    int[] OutChannels { get; }

    /// <summary>Whether training behaviour (stochastic depth, batch statistics) is active.</summary>
    bool Training { get; set; }

    /// <summary>The feature maps <c>[B, C, H, W]</c> of images <c>[B, 3, H, W]</c>.</summary>
    List<Tensor<T>> Forward(Tensor<T> images);

    /// <summary>Seeds the stochastic-depth draws, where the backbone has any.</summary>
    void SeedDropPath(Random random);

    /// <summary>Loads the reference implementation's state dict.</summary>
    void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix);
}

/// <summary>
/// The large EfficientViT backbone (Cai et al. 2023, "EfficientViT: Lightweight Multi-Scale Attention for High-Resolution
/// Dense Prediction") as timm's port of the official code computes it: a stem and two stages of fused inverted
/// bottlenecks, a stage of inverted bottlenecks, and a stage alternating ReLU linear attention over multi-scale tokens
/// with inverted bottlenecks. Activations are the tanh GELU.
/// </summary>
internal sealed class EfficientVitNetwork<T> : IImagePyramid<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private const double AttentionEpsilon = 1e-5;
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<LayerBase<T>> _layers;
    private readonly List<ConvNorm> _stem = new();
    private readonly List<List<Block>> _stages = new();
    private bool _training;

    private sealed record ConvNorm(ConvolutionalLayer<T> Conv, BatchNormalizationLayer<T>? Norm, bool Activate, string Name);

    private sealed record Attention(ConvNorm Qkv, ConvolutionalLayer<T> Depthwise, ConvolutionalLayer<T> Pointwise, ConvNorm Project, string Name);

    /// <summary>An optional residual attention, then a chain of convolutions, residual except where the stage downsamples.</summary>
    private sealed record Block(Attention? Attention, ConvNorm[] Convolutions, bool Residual);

    public EfficientVitNetwork(IEngine engine, List<LayerBase<T>> layers, EfficientVitConfiguration configuration)
    {
        _constructionEngine = engine;
        _layers = layers;
        Configuration = configuration;
        var c = configuration;
        if (c.Widths.Length != c.Depths.Length || c.Widths.Length < 2)
            throw new ArgumentException("One depth per width: the stem's, then each stage's.", nameof(configuration));
        if (c.Depths.Any(depth => depth < 0))
            throw new ArgumentException("Backbone depths must be non-negative.", nameof(configuration));
        if (c.OutStages.Length == 0 || c.OutStages.Any(s => s < 1 || s >= c.Widths.Length))
            throw new ArgumentException($"The returned stages must be between 1 and {c.Widths.Length - 1}.", nameof(configuration));
        if (c.HeadDim <= 0 || c.Widths[c.Widths.Length - 1] < c.HeadDim)
            throw new ArgumentException("The attention stage must be at least one head wide.", nameof(configuration));

        int width = c.Widths[0];
        _stem.Add(Convolve(c.Channels, width, 3, 2, 1, true, true, "stem.in_conv"));
        for (int i = 0; i < c.Depths[0]; i++)
        {
            _stem.Add(Convolve(width, width, 3, 1, 1, true, true, $"stem.res{i}.main.conv1"));
            _stem.Add(Convolve(width, width, 3, 1, 1, true, false, $"stem.res{i}.main.conv2"));
        }

        for (int stage = 0; stage < c.Widths.Length - 1; stage++)
        {
            bool attention = stage >= 3, separable = stage >= 2;
            int inputs = c.Widths[stage], outputs = c.Widths[stage + 1];
            var blocks = new List<Block>
            {
                new(null, Bottleneck(inputs, outputs, 2, attention ? 24 : 16, separable, attention || separable, $"stages.{stage}.blocks.0.main"), false),
            };
            for (int i = 1; i <= c.Depths[stage + 1]; i++)
            {
                string name = $"stages.{stage}.blocks.{i}";
                blocks.Add(attention
                    ? new Block(Attend(outputs, $"{name}.context_module.main"),
                        Bottleneck(outputs, outputs, 1, 6, true, true, $"{name}.local_module.main"), true)
                    : new Block(null, Bottleneck(outputs, outputs, 1, 4, separable, separable, $"{name}.main"), true));
            }
            _stages.Add(blocks);
        }
    }

    public EfficientVitConfiguration Configuration { get; }

    /// <inheritdoc/>
    public int[] OutChannels => Configuration.OutStages.Select(s => Configuration.Widths[s]).ToArray();

    /// <inheritdoc/>
    public bool Training
    {
        get => _training;
        set
        {
            _training = value;
            foreach (var norm in _norms) norm.SetTrainingMode(value);
        }
    }

    private readonly List<BatchNormalizationLayer<T>> _norms = new();

    /// <inheritdoc/>
    public void SeedDropPath(Random random)
    {
        // The backbone has no stochastic depth.
    }

    private ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, int stride, int groups, bool bias)
    {
        var conv = ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, stride, padding: kernel / 2, groups: groups,
            biasMode: bias ? BiasMode.Always : BiasMode.Never);
        _layers.Add(conv);
        return conv;
    }

    // A convolution has a bias exactly where the reference leaves out its batch norm.
    private ConvNorm Convolve(int inputs, int outputs, int kernel, int stride, int groups, bool norm, bool activate, string name)
    {
        var conv = Conv(inputs, outputs, kernel, stride, groups, !norm);
        BatchNormalizationLayer<T>? normalization = null;
        if (norm)
        {
            normalization = new BatchNormalizationLayer<T>(outputs, Configuration.NormEpsilon, 0.9);
            _layers.Add(normalization);
            _norms.Add(normalization);
        }
        return new ConvNorm(conv, normalization, activate, name);
    }

    // MBConv (expand, depthwise, project) when separable, else FusedMBConv (3x3 expand, project).
    private ConvNorm[] Bottleneck(int inputs, int outputs, int stride, int expansion, bool separable, bool fewerNorms, string name)
    {
        int middle = inputs * expansion;
        return separable
            ? new[]
            {
                Convolve(inputs, middle, 1, 1, 1, !fewerNorms, true, $"{name}.inverted_conv"),
                Convolve(middle, middle, 3, stride, middle, !fewerNorms, true, $"{name}.depth_conv"),
                Convolve(middle, outputs, 1, 1, 1, true, false, $"{name}.point_conv"),
            }
            : new[]
            {
                Convolve(inputs, middle, 3, stride, 1, !fewerNorms, true, $"{name}.spatial_conv"),
                Convolve(middle, outputs, 1, 1, 1, true, false, $"{name}.point_conv"),
            };
    }

    private Attention Attend(int width, string name)
    {
        int heads = width / Configuration.HeadDim, total = heads * Configuration.HeadDim;
        var qkv = new ConvNorm(Conv(width, 3 * total, 1, 1, 1, false), null, false, $"{name}.qkv");
        return new Attention(qkv, Conv(3 * total, 3 * total, 5, 1, 3 * total, false), Conv(3 * total, 3 * total, 1, 1, 3 * heads, false),
            Convolve(2 * total, width, 1, 1, 1, true, false, $"{name}.proj"), name);
    }

    private Tensor<T> Run(ConvNorm block, Tensor<T> x)
    {
        x = block.Conv.Forward(x);
        if (block.Norm is not null) x = block.Norm.Forward(x);
        return block.Activate ? IndexTtsOps.NewGelu(_engine, x) : x;
    }

    private Tensor<T> Run(Attention a, Tensor<T> x)
    {
        int b = x.Shape[0], h = x.Shape[2], w = x.Shape[3], n = h * w, d = Configuration.HeadDim;
        var qkv = Run(a.Qkv, x);
        var scales = _engine.TensorConcatenate(new[] { qkv, a.Pointwise.Forward(a.Depthwise.Forward(qkv)) }, 1);
        int heads = scales.Shape[1] / (3 * d);
        // [B, heads, 3·d, N]: each head's query, key and value channels in turn.
        var split = _engine.Reshape(scales, new[] { b, heads, 3, d, n });
        Tensor<T> Part(int i) => _engine.Reshape(_engine.TensorSlice(split, new[] { 0, 0, i, 0, 0 }, new[] { b, heads, 1, d, n }), new[] { b * heads, d, n });
        var q = _engine.TensorPermute(_engine.ReLU(Part(0)), new[] { 0, 2, 1 });                                  // [B·h, N, d]
        var k = _engine.ReLU(Part(1));                                                                          // [B·h, d, N]
        var v = _engine.TensorPermute(Part(2), new[] { 0, 2, 1 });                                                // [B·h, N, d]
        // q (kᵀ v) / (q Σk + ε): linear in the token count.
        var numerator = _engine.BatchMatMul(q, _engine.BatchMatMul(k, v));
        var denominator = _engine.TensorAddScalar(_engine.BatchMatMul(q, _engine.ReduceSum(k, new[] { 2 }, keepDims: true)),
            NumOps.FromDouble(AttentionEpsilon));
        var attended = _engine.TensorDivide(numerator, _engine.TensorBroadcastTo(denominator, new[] { b * heads, n, d }));
        return Run(a.Project, _engine.Reshape(_engine.TensorPermute(attended, new[] { 0, 2, 1 }), new[] { b, heads * d, h, w }));
    }

    /// <inheritdoc/>
    public List<Tensor<T>> Forward(Tensor<T> images)
    {
        var x = Run(_stem[0], images);
        for (int i = 1; i < _stem.Count; i += 2) x = _engine.TensorAdd(x, Run(_stem[i + 1], Run(_stem[i], x)));
        var outputs = new List<Tensor<T>>();
        for (int stage = 0; stage < _stages.Count; stage++)
        {
            foreach (var block in _stages[stage])
            {
                if (block.Attention is not null) x = _engine.TensorAdd(x, Run(block.Attention, x));
                var y = x;
                foreach (var convolution in block.Convolutions) y = Run(convolution, y);
                x = block.Residual ? _engine.TensorAdd(x, y) : y;
            }
            if (Array.IndexOf(Configuration.OutStages, stage + 1) >= 0) outputs.Add(x);
        }
        return outputs;
    }

    /// <summary>Loads a state dict with timm's names (<c>efficientvit_l1</c>).</summary>
    public void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        void Weights(ConvolutionalLayer<T> conv, string name, bool bias) => TorchParameters.Conv2d(conv, source, $"{prefix}{name}.weight",
            new[] { conv.OutputDepth, conv.InputDepth / conv.Groups, conv.KernelSize, conv.KernelSize }, bias ? $"{prefix}{name}.bias" : null);
        void Load(ConvNorm block)
        {
            Weights(block.Conv, $"{block.Name}.conv", block.Norm is null && !block.Name.EndsWith(".qkv", StringComparison.Ordinal));
            if (block.Norm is not null) TorchParameters.BatchNorm(block.Norm, source, $"{prefix}{block.Name}.norm.", block.Conv.OutputDepth);
        }
        foreach (var block in _stem) Load(block);
        foreach (var stage in _stages)
            foreach (var block in stage)
            {
                if (block.Attention is { } attention)
                {
                    Load(attention.Qkv);
                    Weights(attention.Depthwise, $"{attention.Name}.aggreg.0.0", false);
                    Weights(attention.Pointwise, $"{attention.Name}.aggreg.0.1", false);
                    Load(attention.Project);
                }
                foreach (var convolution in block.Convolutions) Load(convolution);
            }
    }
}
