using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// Shared plumbing of the training-free segmenters (DiffCut, DiffSeg): host copies of detached values, and the mapping of a per-image set of discovered segments onto the model's fixed class axis.
/// </summary>
internal static class ParameterFreeSegmentation
{
    /// <summary>The logit given to class channels beyond the discovered segments: below every segment score.</summary>
    public const double UnusedChannelLogit = -2.0;

    [AiDotNet.Attributes.ScalarKernel("Host copy of detached values for the non-differentiable partition step.")]
    public static double[] Host<T>(Tensor<T> x)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var values = x.ToArray();
        var result = new double[values.Length];
        for (int i = 0; i < values.Length; i++) result[i] = ops.ToDouble(values[i]);
        return result;
    }

    [AiDotNet.Attributes.ScalarKernel("Builds a constant tensor from host values computed by the partition step.")]
    public static Tensor<T> Constant<T>(int[] shape, double[] values)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var data = new T[values.Length];
        for (int i = 0; i < values.Length; i++) data[i] = ops.FromDouble(values[i]);
        return new Tensor<T>(shape, new Vector<T>(data));
    }

    /// <summary>
    /// Places <paramref name="segments"/> <c>[K, H, W]</c> on a <paramref name="classes"/>-channel axis
    /// <c>[1, classes, H, W]</c>: segment k on channel k; channels past the last segment get
    /// <see cref="UnusedChannelLogit"/>, and segments past the last channel are dropped.
    /// </summary>
    public static Tensor<T> ToClassChannels<T>(IEngine engine, Tensor<T> segments, int classes, double unusedChannelLogit = UnusedChannelLogit)
    {
        int k = segments.Shape[0], h = segments.Shape[1], w = segments.Shape[2];
        if (k > classes) segments = engine.TensorSlice(segments, new[] { 0, 0, 0 }, new[] { classes, h, w });
        else if (k < classes)
        {
            var filler = new double[(classes - k) * h * w];
            for (int i = 0; i < filler.Length; i++) filler[i] = unusedChannelLogit;
            segments = engine.TensorConcatenate(new[] { segments, Constant<T>(new[] { classes - k, h, w }, filler) }, 0);
        }
        return engine.Reshape(segments, new[] { 1, classes, h, w });
    }
}

/// <summary>
/// The sizes of DiffSeg's network (Tian et al., CVPR 2024; google/diffseg). The defaults are the reference's: the
/// Stable Diffusion v1.4 VAE encoder and U-Net (<c>CompVis/stable-diffusion-v1-4</c>) at 512x512, timestep 300, the
/// empty prompt, a 16x16 anchor grid, KL thresholds 0.9, 0.9, 0.9 and k-means refinement.
/// </summary>
internal sealed record DiffSegConfiguration
{
    public int ImageSize { get; init; } = 512;
    public int VaeBase { get; init; } = 128;
    public int[] VaeMultipliers { get; init; } = { 1, 2, 4, 4 };
    public int LatentChannels { get; init; } = 4;
    /// <summary>The SD v1 VAE's <c>scaling_factor</c>.</summary>
    public double VaeScaling { get; init; } = 0.18215;
    public int BaseChannels { get; init; } = 320;
    /// <summary>The U-Net levels' width multipliers; every level but the last holds transformers (SD v1.x).</summary>
    public int[] ChannelMultipliers { get; init; } = { 1, 2, 4, 4 };
    public int LayersPerBlock { get; init; } = 2;
    public int HeadCount { get; init; } = 8;
    public int ContextDim { get; init; } = 768;
    public int ContextTokens { get; init; } = 77;
    public int Timestep { get; init; } = 300;
    public double[] KlThresholds { get; init; } = { 0.9, 0.9, 0.9 };
    public int AnchorsPerSide { get; init; } = 16;
    public bool Refine { get; init; } = true;

    public int TimeDim => 4 * BaseChannels;
    public int VaeStride => 1 << (VaeMultipliers.Length - 1);
    public int LatentSize => ImageSize / VaeStride;
    public int Channels(int level) => BaseChannels * ChannelMultipliers[level];
    public bool HasAttention(int level) => level < ChannelMultipliers.Length - 1;
}

/// <summary>
/// DiffSeg's network: the Stable Diffusion VAE encoder and the full SD U-Net (down, middle and up blocks), built from the
/// library's U-Net blocks (<see cref="DiffusionResBlock{T}"/>, <see cref="UNetTransformer2DLayer{T}"/>,
/// <see cref="UNetUpsample2DLayer{T}"/>) in diffusers' <c>UNet2DConditionModel</c> order, with a tap on every
/// transformer's self-attention (<c>attn1</c>) that reads its head-averaged attention probabilities.
/// </summary>
/// <remarks>
/// The reference (<c>third_party/keras_cv/diffusion_model.py</c>) encodes the image to the latent mean times 0.18215,
/// runs the U-Net once at timestep 300 on the un-noised latent with the empty prompt's context, and averages each
/// resolution's self-attention maps over heads and over its transformers. The tap holds no parameters: it reads the
/// layer's input through <see cref="LayerBase{T}.ForwardTap"/> and recomputes <c>softmax(QKᵀ/√d)</c> with the layer's own
/// projections, so the U-Net classes are used unchanged.
/// </remarks>
internal sealed class DiffSegNetwork<T> : ILayerAliasOwner<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<(DenseLayer<T> Layer, int Inputs, int Outputs)> _linears = new();

    internal sealed record DownBlock(List<DiffusionResBlock<T>> Resnets, List<UNetTransformer2DLayer<T>> Attentions, ConvolutionalLayer<T>? Downsample);

    internal sealed record UpBlock(List<DiffusionResBlock<T>> Resnets, List<UNetTransformer2DLayer<T>> Attentions, UNetUpsample2DLayer<T>? Upsample);

    public DiffSegNetwork(IEngine engine, List<LayerBase<T>> layers, DiffSegConfiguration configuration)
    {
        Validate(configuration);
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int inputs, int outputs, IActivationFunction<T> activation)
        {
            var layer = Add(new DenseLayer<T>(outputs, activation));
            _linears.Add((layer, inputs, outputs));
            return layer;
        }
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        int levels = c.ChannelMultipliers.Length;
        Vae = Add(new VAEEncoder<T>(3, c.LatentChannels, c.VaeBase, c.VaeMultipliers, 2, 32, c.ImageSize));
        ConvIn = Add(ConvolutionalLayer<T>.WithInputDepth(c.LatentChannels, c.BaseChannels, 3, 1, 1, identity));
        TimeMlp1 = Linear(c.BaseChannels, c.TimeDim, new SiLUActivation<T>());
        TimeMlp2 = Linear(c.TimeDim, c.TimeDim, identity);
        int previous = c.BaseChannels, size = c.LatentSize;
        var skips = new List<int> { previous };
        for (int level = 0; level < levels; level++)
        {
            int channels = c.Channels(level);
            var resnets = new List<DiffusionResBlock<T>>();
            var attentions = new List<UNetTransformer2DLayer<T>>();
            for (int i = 0; i < c.LayersPerBlock; i++)
            {
                resnets.Add(Add(new DiffusionResBlock<T>(previous, channels, size, c.TimeDim)));
                previous = channels;
                if (c.HasAttention(level)) attentions.Add(Add(new UNetTransformer2DLayer<T>(channels, c.ContextDim, c.HeadCount)));
                skips.Add(channels);
            }
            ConvolutionalLayer<T>? downsample = null;
            if (level < levels - 1)
            {
                downsample = Add(ConvolutionalLayer<T>.WithInputDepth(channels, channels, 3, 2, 1, identity));
                size /= 2;
                skips.Add(channels);
            }
            Down.Add(new DownBlock(resnets, attentions, downsample));
        }
        MidResnet1 = Add(new DiffusionResBlock<T>(previous, previous, size, c.TimeDim));
        MidAttention = Add(new UNetTransformer2DLayer<T>(previous, c.ContextDim, c.HeadCount));
        MidResnet2 = Add(new DiffusionResBlock<T>(previous, previous, size, c.TimeDim));
        for (int level = levels - 1; level >= 0; level--)
        {
            int channels = c.Channels(level);
            var resnets = new List<DiffusionResBlock<T>>();
            var attentions = new List<UNetTransformer2DLayer<T>>();
            for (int i = 0; i <= c.LayersPerBlock; i++)
            {
                int skip = skips[skips.Count - 1];
                skips.RemoveAt(skips.Count - 1);
                resnets.Add(Add(new DiffusionResBlock<T>(previous + skip, channels, size, c.TimeDim)));
                previous = channels;
                if (c.HasAttention(level)) attentions.Add(Add(new UNetTransformer2DLayer<T>(channels, c.ContextDim, c.HeadCount)));
            }
            UNetUpsample2DLayer<T>? upsample = null;
            if (level > 0)
            {
                upsample = Add(new UNetUpsample2DLayer<T>(channels));
                size *= 2;
            }
            Up.Add(new UpBlock(resnets, attentions, upsample));
        }
        // The last up block's width, which is the first multiplier's.
        OutNorm = Add(new GroupNormalizationLayer<T>(DiffusionResBlock<T>.ComputeNumGroups(previous, 32), previous, 1e-5));
        OutConv = Add(ConvolutionalLayer<T>.WithInputDepth(previous, c.LatentChannels, 3, 1, 1, identity));
        NullPrompt = new Tensor<T>(new[] { 1, c.ContextTokens * c.ContextDim });
    }

    public DiffSegConfiguration Configuration { get; private set; }

    /// <summary>
    /// Applies a restored configuration to this network: the timestep, the KL thresholds, the anchor grid and the
    /// refinement take the new values, while the layers and their weights stay as they are.
    /// </summary>
    /// <exception cref="InvalidOperationException">The configuration describes a different network shape.</exception>
    public void Reconfigure(DiffSegConfiguration configuration)
    {
        Validate(configuration);
        var c = Configuration;
        if (configuration.ImageSize != c.ImageSize || configuration.VaeBase != c.VaeBase || configuration.LatentChannels != c.LatentChannels
            || !configuration.VaeMultipliers.SequenceEqual(c.VaeMultipliers) || configuration.BaseChannels != c.BaseChannels
            || !configuration.ChannelMultipliers.SequenceEqual(c.ChannelMultipliers) || configuration.LayersPerBlock != c.LayersPerBlock
            || configuration.HeadCount != c.HeadCount || configuration.ContextDim != c.ContextDim || configuration.ContextTokens != c.ContextTokens)
            throw new InvalidOperationException("The restored DiffSeg configuration describes a different network shape than this instance's layers.");
        Configuration = configuration;
    }

    public VAEEncoder<T> Vae { get; }

    public ConvolutionalLayer<T> ConvIn { get; }

    public DenseLayer<T> TimeMlp1 { get; }

    public DenseLayer<T> TimeMlp2 { get; }

    public List<DownBlock> Down { get; } = new();

    public DiffusionResBlock<T> MidResnet1 { get; }

    public UNetTransformer2DLayer<T> MidAttention { get; }

    public DiffusionResBlock<T> MidResnet2 { get; }

    public List<UpBlock> Up { get; } = new();

    public GroupNormalizationLayer<T> OutNorm { get; }

    public ConvolutionalLayer<T> OutConv { get; }

    /// <summary>
    /// The empty prompt's CLIP ViT-L/14 text embeddings, flattened <c>[ContextTokens * ContextDim]</c>: a constant of
    /// the released text encoder, held as model state (zeros until a checkpoint provides it).
    /// </summary>
    public Tensor<T> NullPrompt { get; private set; }

    /// <summary>Replaces <see cref="NullPrompt"/>.</summary>
    internal void SetNullPrompt(Vector<double> values)
    {
        if (values.Length != NullPrompt.Length)
            throw new ArgumentException($"The empty prompt's embeddings hold {NullPrompt.Length} values, not {values.Length}.", nameof(values));
        NullPrompt = new Tensor<double>(values.ToArray(), NullPrompt.Shape.ToArray()).Cast<T>();
    }

    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previous, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacement)
        => LayerAliasGraph.RebindFixedGraph(this, previous, replacement, "DiffSegNetwork");

    /// <summary>PyTorch's default initialization of the time-embedding projections; the rest initialize themselves.</summary>
    public void Initialize(Random random)
    {
        foreach (var (layer, inputs, outputs) in _linears) TwoWayTransformer<T>.InitializeLinear(_engine, layer, inputs, outputs, random);
    }

    /// <summary>Every transformer, in forward order.</summary>
    private IEnumerable<UNetTransformer2DLayer<T>> Transformers() =>
        Down.SelectMany(b => b.Attentions).Concat(new[] { MidAttention }).Concat(Up.SelectMany(b => b.Attentions));

    /// <summary>
    /// The self-attention maps of images <c>[B, 3, H, W]</c> in [0, 1]: one <c>[B, N, N]</c> per resolution (finest first,
    /// N = side²), each the mean over its transformers and heads of <c>softmax(QKᵀ/√d)</c> (rows are queries).
    /// </summary>
    public List<Tensor<T>> AttentionMaps(Tensor<T> images)
    {
        var c = Configuration;
        int b = images.Shape[0];
        var x = images.Shape[2] == c.ImageSize && images.Shape[3] == c.ImageSize
            ? images
            : _engine.Interpolate(images, new[] { c.ImageSize, c.ImageSize }, InterpolateMode.Bilinear, false);
        x = _engine.TensorAddScalar(_engine.TensorMultiplyScalar(x, NumOps.FromDouble(2)), NumOps.FromDouble(-1));
        var latent = _engine.TensorMultiplyScalar(Vae.EncodeWithDistribution(x).Mean, NumOps.FromDouble(c.VaeScaling));
        var context = _engine.Reshape(NullPrompt, new[] { 1, c.ContextTokens, c.ContextDim });
        // diffusers' time_proj (flip_sin_to_cos, shift 0), then time_embedding.
        var time = TimeMlp2.Forward(TimeMlp1.Forward(SdxlAddConditions<T>.FourierEmbed(
            new Tensor<double>(new double[] { c.Timestep }, new[] { 1 }).Cast<T>(), c.BaseChannels)));
        if (b > 1)
        {
            time = _engine.TensorBroadcastTo(time, new[] { b, c.TimeDim });
            context = _engine.TensorBroadcastTo(context, new[] { b, c.ContextTokens, c.ContextDim });
        }

        // attn1 of each transformer block: every other attention sub-layer, self before cross.
        var taps = new List<(DiffusionAttentionLayer<T> Layer, List<Tensor<T>> Inputs)>();
        foreach (var transformer in Transformers())
        {
            var attentions = transformer.GetSubLayers().OfType<DiffusionAttentionLayer<T>>().ToList();
            for (int i = 0; i < attentions.Count; i += 2)
            {
                var inputs = new List<Tensor<T>>();
                attentions[i].ForwardTap = (input, _) => inputs.Add(input);
                taps.Add((attentions[i], inputs));
            }
        }
        try
        {
            RunUNet(latent, time, context);
        }
        finally
        {
            foreach (var (layer, _) in taps) layer.ForwardTap = null;
        }

        var sums = new SortedDictionary<int, (Tensor<T> Sum, int Count)>(Comparer<int>.Create((p, q) => q.CompareTo(p)));
        foreach (var (layer, inputs) in taps)
            foreach (var input in inputs)
            {
                var probabilities = Probabilities(layer, input);
                int n = probabilities.Shape[1];
                sums[n] = sums.TryGetValue(n, out var entry)
                    ? (_engine.TensorAdd(entry.Sum, probabilities), entry.Count + 1)
                    : (probabilities, 1);
            }
        return sums.Values.Select(e => _engine.TensorMultiplyScalar(e.Sum, NumOps.FromDouble(1.0 / e.Count))).ToList();
    }

    /// <summary>The U-Net's forward (<c>UNet2DConditionModel.forward</c>); returns the predicted noise.</summary>
    private Tensor<T> RunUNet(Tensor<T> latent, Tensor<T> time, Tensor<T> context)
    {
        var h = ConvIn.Forward(latent);
        var skips = new List<Tensor<T>> { h };
        foreach (var block in Down)
        {
            for (int i = 0; i < block.Resnets.Count; i++)
            {
                h = block.Resnets[i].Forward(h, time);
                if (block.Attentions.Count > 0) h = block.Attentions[i].Forward(h, context);
                skips.Add(h);
            }
            if (block.Downsample is not null)
            {
                h = block.Downsample.Forward(h);
                skips.Add(h);
            }
        }
        h = MidResnet2.Forward(MidAttention.Forward(MidResnet1.Forward(h, time), context), time);
        foreach (var block in Up)
        {
            for (int i = 0; i < block.Resnets.Count; i++)
            {
                var skip = skips[skips.Count - 1];
                skips.RemoveAt(skips.Count - 1);
                h = block.Resnets[i].Forward(_engine.TensorConcatenate(new[] { h, skip }, 1), time);
                if (block.Attentions.Count > 0) h = block.Attentions[i].Forward(h, context);
            }
            if (block.Upsample is not null) h = block.Upsample.Forward(h);
        }
        return OutConv.Forward(_engine.Swish(OutNorm.Forward(h)));
    }

    /// <summary>The head-averaged attention probabilities <c>[B, N, N]</c> of a self-attention layer on its input <c>[B, N, C]</c>.</summary>
    private Tensor<T> Probabilities(DiffusionAttentionLayer<T> layer, Tensor<T> input)
    {
        var weights = layer.GetTrainableParameters();
        int b = input.Shape[0], n = input.Shape[1], width = input.Shape[2], heads = layer.HeadCount, d = width / heads;
        Tensor<T> Heads(Tensor<T> projection) => _engine.Reshape(
            _engine.TensorPermute(_engine.Reshape(projection, new[] { b, n, heads, d }), new[] { 0, 2, 1, 3 }).Contiguous(),
            new[] { b * heads, n, d });
        var q = Heads(_engine.TensorMatMul(input, weights[0]));
        var k = Heads(_engine.TensorMatMul(input, weights[1]));
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(q, _engine.TensorPermute(k, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(d)));
        var probabilities = _engine.Reshape(_engine.Softmax(scores, 2), new[] { b, heads, n, n });
        return _engine.TensorMultiplyScalar(_engine.ReduceSum(probabilities, new[] { 1 }, false), NumOps.FromDouble(1.0 / heads));
    }

    /// <summary>Validates a configuration.</summary>
    internal static void Validate(DiffSegConfiguration c)
    {
        if (c.ChannelMultipliers.Length < 2 || c.ChannelMultipliers.Any(m => m <= 0))
            throw new ArgumentException("DiffSeg's U-Net needs at least two levels with positive width multipliers.");
        for (int l = 0; l < c.ChannelMultipliers.Length; l++)
        {
            if (c.Channels(l) % 32 != 0) throw new ArgumentException("U-Net widths must be multiples of 32 (GroupNorm).");
            if (c.Channels(l) % c.HeadCount != 0) throw new ArgumentException("U-Net widths must divide by the head count.");
        }
        if (c.BaseChannels <= 0 || c.HeadCount <= 0 || c.LayersPerBlock <= 0 || c.ContextDim <= 0 || c.ContextTokens <= 0)
            throw new ArgumentException("DiffSeg's U-Net sizes must be positive.");
        if (c.VaeBase <= 0 || c.VaeBase % 32 != 0) throw new ArgumentException("The VAE width must be a positive multiple of 32.");
        if (c.ImageSize <= 0 || c.ImageSize % (c.VaeStride << (c.ChannelMultipliers.Length - 1)) != 0)
            throw new ArgumentException("The image side must divide by the VAE and U-Net strides.");
        if (c.Timestep < 0 || c.Timestep > 999) throw new ArgumentException("The timestep must lie in [0, 999].");
        if (c.KlThresholds is null || c.KlThresholds.Length == 0 || c.KlThresholds.Any(t => !(t > 0)))
            throw new ArgumentException("Give at least one positive KL threshold.");
        if (c.AnchorsPerSide <= 0) throw new ArgumentException("The anchor grid needs at least one point per side.");
    }

    /// <summary>The SD U-Net's parameters (<c>UNet2DConditionModel</c>; SD v1.4: 859,520,964).</summary>
    public static long UNetParameterCount(DiffSegConfiguration c)
    {
        long t = c.TimeDim, ctx = c.ContextDim;
        long Res(long i, long o) => 2 * i + i * o * 9 + o + t * o + o + 2 * o + o * o * 9 + o + (i != o ? i * o + o : 0);
        long Block(long ch) => 2 * ch + 3 * ch * ch + ch * ch + ch + 2 * ch + ch * ch + 2 * ctx * ch + ch * ch + ch
            + 2 * ch + ch * 8 * ch + 8 * ch + 4 * ch * ch + ch;
        long Transformer(long ch) => 2 * ch + ch * ch + ch + Block(ch) + ch * ch + ch;
        long c0 = c.BaseChannels;
        long total = c.LatentChannels * c0 * 9 + c0 + c0 * t + t + t * t + t;
        int levels = c.ChannelMultipliers.Length;
        long previous = c0;
        var skips = new List<long> { c0 };
        for (int l = 0; l < levels; l++)
        {
            long ch = c.Channels(l);
            for (int i = 0; i < c.LayersPerBlock; i++)
            {
                total += Res(previous, ch) + (c.HasAttention(l) ? Transformer(ch) : 0);
                previous = ch;
                skips.Add(ch);
            }
            if (l < levels - 1)
            {
                total += ch * ch * 9 + ch;
                skips.Add(ch);
            }
        }
        total += 2 * Res(previous, previous) + Transformer(previous);
        for (int l = levels - 1; l >= 0; l--)
        {
            long ch = c.Channels(l);
            for (int i = 0; i <= c.LayersPerBlock; i++)
            {
                long skip = skips[skips.Count - 1];
                skips.RemoveAt(skips.Count - 1);
                total += Res(previous + skip, ch) + (c.HasAttention(l) ? Transformer(ch) : 0);
                previous = ch;
            }
            if (l > 0) total += ch * ch * 9 + ch;
        }
        return total + 2 * previous + previous * c.LatentChannels * 9 + c.LatentChannels;
    }

    /// <summary>The VAE encoder's parameters, <c>quant_conv</c> included (SD v1.4: 34,163,664).</summary>
    public static long VaeParameterCount(DiffSegConfiguration c) => DiffCutNetwork<T>.VaeParameterCount(new DiffCutConfiguration
    {
        VaeBase = c.VaeBase,
        VaeMultipliers = c.VaeMultipliers,
        LatentChannels = c.LatentChannels,
    });

    public static long ParameterCount(DiffSegConfiguration c) => VaeParameterCount(c) + UNetParameterCount(c);
}

/// <summary>
/// DiffSeg's segmentation of the U-Net's self-attention maps (google/diffseg <c>segmentor.py</c>): the maps of every
/// resolution aggregated onto the finest grid (key axes bilinearly upsampled and renormalized, query axes tiled,
/// weighted by √tokens), iteratively merged from a grid of anchors by symmetric KL divergence, refined by k-means
/// initialized at the merged maps, upsampled to the input resolution and read by non-maximum suppression (argmax over the
/// maps). The output is the log of the upsampled maps: the argmax is the reference's, and as logits they are the
/// per-pixel log-probabilities the maps are.
/// </summary>
/// <remarks>It holds no parameters; merging and k-means run on host values, as the reference runs them in NumPy.</remarks>
internal static class DiffSegAttentionMerging
{
    public const int AnchorsPerSide = 16;
    public static readonly double[] KlThresholds = { 0.9, 0.9, 0.9 };

    /// <summary>Added to the maps before the log; unused class channels sit below log of it.</summary>
    public const double MapFloor = 1e-12;

    /// <summary>
    /// Maps <c>[B, classes, height, width]</c> from the attention maps (one <c>[B, N, N]</c> per resolution, finest
    /// first).
    /// </summary>
    public static Tensor<T> Forward<T>(IEngine engine, IReadOnlyList<Tensor<T>> attention, int classes, int height, int width,
        double[]? thresholds = null, int anchorsPerSide = AnchorsPerSide, bool refine = true)
    {
        int b = attention[0].Shape[0];
        var outputs = new Tensor<T>[b];
        for (int i = 0; i < b; i++)
        {
            var aggregated = Aggregate(engine, attention, i, out int side);
            int n = side * side;
            var weights = MergeWeights(ParameterFreeSegmentation.Host(aggregated), side, side, refine, out int k, thresholds, anchorsPerSide);
            var maps = engine.TensorMatMul(ParameterFreeSegmentation.Constant<T>(new[] { k, n }, weights), aggregated);
            var upsampled = SpatialResampling.Resize(engine, engine.Reshape(maps, new[] { 1, k, side, side }), height, width);
            var logMaps = engine.TensorLog(engine.TensorAddScalar(upsampled, MathHelper.GetNumericOperations<T>().FromDouble(MapFloor)));
            outputs[i] = ParameterFreeSegmentation.ToClassChannels(engine, engine.Reshape(logMaps, new[] { k, height, width }), classes,
                Math.Log(MapFloor) - 1);
        }
        return b == 1 ? outputs[0] : engine.TensorConcatenate(outputs, 0);
    }

    /// <summary>The aggregated attention <c>[N, N]</c> of one image on the finest grid (rows are queries).</summary>
    internal static Tensor<T> Aggregate<T>(IEngine engine, IReadOnlyList<Tensor<T>> attention, int item, out int side)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        static int Side(Tensor<T> map) => (int)Math.Round(Math.Sqrt(map.Shape[1]));
        side = Side(attention[0]);
        int n = side * side;
        // get_weight_rato: proportional to each resolution's side.
        double denominator = attention.Sum(a => (double)Side(a));
        Tensor<T>? total = null;
        foreach (var map in attention)
        {
            int s = Side(map), ns = s * s;
            if (ns != map.Shape[1] || side % s != 0) throw new InvalidOperationException("DiffSeg's attention grids must be square and divide the finest grid.");
            var probabilities = engine.Reshape(engine.TensorSlice(map, new[] { item, 0, 0 }, new[] { 1, ns, ns }), new[] { ns, 1, s, s });
            var keys = engine.Reshape(SpatialResampling.Resize(engine, probabilities, side, side), new[] { ns, n });
            keys = engine.TensorDivide(keys, engine.TensorBroadcastTo(engine.ReduceSum(keys, new[] { 1 }, true), new[] { ns, n }));
            var tiled = engine.Reshape(keys, new[] { s, s, n });
            if (side / s > 1)
            {
                tiled = engine.TensorRepeatInterleave(tiled, side / s, 0);
                tiled = engine.TensorRepeatInterleave(tiled, side / s, 1);
            }
            var weighted = engine.TensorMultiplyScalar(engine.Reshape(tiled, new[] { n, n }), ops.FromDouble(s / denominator));
            total = total is null ? weighted : engine.TensorAdd(total, weighted);
        }
        return total ?? throw new ArgumentException("DiffSeg needs at least one attention map.", nameof(attention));
    }

    /// <summary>
    /// The rows <c>[K, N]</c> that combine the attention maps into the K final segment maps: iterative merging, then
    /// (with <paramref name="refine"/>) k-means membership averages.
    /// </summary>
    internal static double[] MergeWeights(double[] attention, int h, int w, bool refine, out int count,
        double[]? thresholds = null, int anchorsPerSide = AnchorsPerSide)
    {
        thresholds ??= KlThresholds;
        int n = h * w;
        var logs = attention.Select(v => Math.Log(Math.Max(v, 1e-300))).ToArray();

        // The anchor grid: num_points evenly spaced indices per axis, centered (generate_sampling_grid).
        int[] Axis(int side)
        {
            int points = Math.Min(anchorsPerSide, side);
            if (points <= 1) return new[] { 0 };
            int segment = (side - 1) / (points - 1), length = segment * (points - 1), start = (side - 1 - length) / 2;
            return Enumerable.Range(0, points).Select(i => (int)(start + (double)length * i / (points - 1))).ToArray();
        }
        var anchors = (from x in Axis(h) from y in Axis(w) select x * w + y).ToList();

        // Rows of the current weights W [K, N] and their maps P = W · attention [K, N].
        var weights = new List<double[]>();
        foreach (int anchor in anchors)
        {
            var row = new double[n];
            int members = 0;
            for (int j = 0; j < n; j++)
                if (KL(attention, logs, anchor * n, attention, logs, j * n, n) < thresholds[0]) { row[j] = 1; members++; }
            for (int j = 0; j < n; j++) row[j] /= members;
            weights.Add(row);
        }
        var maps = weights.Select(row => Combine(row, attention, n)).ToList();

        for (int iteration = 1; iteration < thresholds.Length; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            var mapLogs = maps.Select(m => m.Select(v => Math.Log(Math.Max(v, 1e-300))).ToArray()).ToList();
            var matched = new HashSet<int>();
            var nextWeights = new List<double[]>();
            var nextMaps = new List<double[]>();
            for (int i = 0; i < maps.Count; i++)
            {
                if (matched.Contains(i)) continue;
                matched.Add(i);
                var members = Enumerable.Range(0, maps.Count)
                    .Where(j => KL(maps[i], mapLogs[i], 0, maps[j], mapLogs[j], 0, n) < thresholds[iteration]).ToList();
                if (members.Count == 0) continue;
                foreach (int j in members) matched.Add(j);
                var row = new double[n];
                var map = new double[n];
                foreach (int j in members)
                    for (int t = 0; t < n; t++)
                    {
                        row[t] += weights[j][t] / members.Count;
                        map[t] += maps[j][t] / members.Count;
                    }
                nextWeights.Add(row);
                nextMaps.Add(map);
            }
            weights = nextWeights;
            maps = nextMaps;
        }

        if (refine) weights = KMeansMembership(attention, n, maps);
        count = weights.Count;
        return weights.SelectMany(r => r).ToArray();
    }

    // Lloyd's k-means of the N attention maps from the merged maps; each final map averages its cluster's members.
    private static List<double[]> KMeansMembership(double[] attention, int n, List<double[]> initial)
    {
        int k = initial.Count;
        var centers = initial.Select(c => c.ToArray()).ToList();
        var labels = new int[n];
        for (int iteration = 0; iteration < 300; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            bool changed = iteration == 0;
            for (int p = 0; p < n; p++)
            {
                int best = 0;
                double bestDistance = double.PositiveInfinity;
                for (int c = 0; c < k; c++)
                {
                    double distance = 0;
                    for (int t = 0; t < n; t++)
                    {
                        double d = attention[p * n + t] - centers[c][t];
                        distance += d * d;
                    }
                    if (distance < bestDistance) { bestDistance = distance; best = c; }
                }
                if (labels[p] != best) { labels[p] = best; changed = true; }
            }
            if (!changed) break;
            for (int c = 0; c < k; c++)
            {
                var members = Enumerable.Range(0, n).Where(p => labels[p] == c).ToList();
                if (members.Count == 0) continue;
                var center = new double[n];
                foreach (int p in members)
                    for (int t = 0; t < n; t++) center[t] += attention[p * n + t] / members.Count;
                centers[c] = center;
            }
        }
        var rows = new List<double[]>();
        for (int c = 0; c < k; c++)
        {
            int size = labels.Count(l => l == c);
            if (size == 0) continue;
            var row = new double[n];
            for (int p = 0; p < n; p++) if (labels[p] == c) row[p] = 1.0 / size;
            rows.Add(row);
        }
        return rows;
    }

    private static double[] Combine(double[] row, double[] attention, int n)
    {
        var map = new double[n];
        for (int j = 0; j < n; j++)
        {
            if (row[j] == 0) continue;
            for (int t = 0; t < n; t++) map[t] += row[j] * attention[j * n + t];
        }
        return map;
    }

    // The symmetric KL divergence of the reference: ½Σ x(log x − log y) − ½Σ y(log x − log y).
    private static double KL(double[] x, double[] logX, int xOffset, double[] y, double[] logY, int yOffset, int n)
    {
        double sum = 0;
        for (int t = 0; t < n; t++)
            sum += (x[xOffset + t] - y[yOffset + t]) * (logX[xOffset + t] - logY[yOffset + t]);
        return sum / 2;
    }
}
