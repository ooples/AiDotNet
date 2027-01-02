using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>The sizes of a Segment Anything model (the official <c>build_sam</c>; defaults are ViT-B).</summary>
internal sealed record SamConfiguration
{
    public int ImageSize { get; init; } = 1024;
    public int PatchSize { get; init; } = 16;
    public int Channels { get; init; } = 3;
    public int EncoderDim { get; init; } = 768;
    public int EncoderDepth { get; init; } = 12;
    public int EncoderHeads { get; init; } = 12;
    public double MlpRatio { get; init; } = 4.0;
    public int WindowSize { get; init; } = 14;

    /// <summary>Decomposed relative-position terms in the encoder's attention (the released models use them).</summary>
    public bool RelativePositions { get; init; } = true;

    /// <summary>The blocks that attend globally; the others attend within windows.</summary>
    public int[] GlobalAttention { get; init; } = { 2, 5, 8, 11 };

    public int OutChannels { get; init; } = 256;
    public int MaskInChannels { get; init; } = 16;
    public int DecoderDepth { get; init; } = 2;
    public int DecoderHeads { get; init; } = 8;
    public int DecoderMlp { get; init; } = 2048;
    public int AttentionDownsample { get; init; } = 2;
    public int MultimaskOutputs { get; init; } = 3;
    public int IouHidden { get; init; } = 256;
    public int IouDepth { get; init; } = 3;
    public double[] PixelMean { get; init; } = { 123.675, 116.28, 103.53 };
    public double[] PixelStd { get; init; } = { 58.395, 57.12, 57.375 };

    /// <summary>The image encoder (SAM's ViT by default).</summary>
    public SamEncoderKind Encoder { get; init; } = SamEncoderKind.ViT;

    /// <summary>The ViT's MLP width when it is not <see cref="MlpRatio"/> times the width (SlimSAM's pruned MLPs).</summary>
    public int? EncoderMlpDim { get; init; }

    /// <summary>The pretraining image size whose position table <see cref="SamEncoderKind.PlainViT"/> resizes (224).</summary>
    public int PositionPretrainSize { get; init; } = 224;

    /// <summary>The TinyViT encoder's stages (<see cref="SamEncoderKind.TinyViT"/>).</summary>
    public TinyViTConfiguration TinyViT { get; init; } = new();

    /// <summary>The RepViT encoder's blocks (<see cref="SamEncoderKind.RepViT"/>).</summary>
    public RepViTConfiguration RepViT { get; init; } = new();

    /// <summary>Open-Vocabulary SAM's CLIP backbone and SAM2CLIP neck (<see cref="SamEncoderKind.OvSamClip"/>).</summary>
    public AiDotNet.ComputerVision.Segmentation.OpenVocabulary.OvSamEncoderConfiguration OvSam { get; init; } = new();

    /// <summary>Whether the decoder has SAM's IoU token and IoU head. Open-Vocabulary SAM's decoder (<c>with_iou=False</c>)
    /// has neither: its first output token is the label token instead.</summary>
    public bool IouPrediction { get; init; } = true;

    /// <summary>The prompt encoder and mask decoder variant (SAM's by default).</summary>
    public SamDecoderStyle DecoderStyle { get; init; } = SamDecoderStyle.Sam;

    /// <summary>
    /// HQ-SAM's mask decoder (SysCV/sam-hq <c>MaskDecoderHQ</c>): SAM's decoder plus the HQ output token, its 3-layer
    /// MLP, and the global-local fusion of the first global-attention block's ViT features with the final embedding
    /// (<see cref="SamNetwork{T}.HighQuality"/>). Needs SAM's ViT encoder.
    /// </summary>
    public bool HighQuality { get; init; }

    /// <summary>EfficientSAM's prompt length: its points (a box being two) are padded with invalid points, or cut, to this
    /// many (<c>decoder_max_num_input_points</c>, 6).</summary>
    public int MaxPromptPoints { get; init; } = 6;

    /// <summary>The image embedding's side (the patch grid).</summary>
    public int Grid => ImageSize / PatchSize;

    /// <summary>The prompt and decoder width (the image embedding's channels).</summary>
    public int PromptDim => OutChannels;

    public int MaskTokens => MultimaskOutputs + 1;

    /// <summary>ViT-B, ViT-L and ViT-H as <c>sam_model_registry</c> builds them.</summary>
    public static SamConfiguration For(SAMModelSize size) => size switch
    {
        SAMModelSize.ViTBase => new SamConfiguration(),
        SAMModelSize.ViTLarge => new SamConfiguration { EncoderDim = 1024, EncoderDepth = 24, EncoderHeads = 16, GlobalAttention = new[] { 5, 11, 17, 23 } },
        SAMModelSize.ViTHuge => new SamConfiguration { EncoderDim = 1280, EncoderDepth = 32, EncoderHeads = 16, GlobalAttention = new[] { 7, 15, 23, 31 } },
        _ => throw new NotSupportedException($"SAM size {size} is not supported."),
    };

    /// <summary>The ViT with <paramref name="depth"/> blocks, its global-attention blocks moved to the same relative depths
    /// (block g of D to the last of the first (g + 1)·depth/D blocks), so the first global block, HQ-SAM's early feature,
    /// stays.</summary>
    public SamConfiguration WithEncoderDepth(int depth)
    {
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth), "The ViT has at least one block.");
        var global = GlobalAttention.Select(g => Math.Max(0, (g + 1) * depth / EncoderDepth - 1)).Distinct().ToArray();
        return this with { EncoderDepth = depth, GlobalAttention = global };
    }

    /// <summary>The ViT <paramref name="width"/> times narrower (a multiple of its unchanged head count) and
    /// <paramref name="depth"/> times shallower: the selected size's configuration in proportion, so the sizes stay distinct
    /// in a small build.</summary>
    public SamConfiguration WithEncoderScaledDown(int width, int depth)
    {
        if (width <= 0 || depth <= 0) throw new ArgumentOutOfRangeException(nameof(width), "The scale divisors are positive.");
        return WithEncoderDepth(Math.Max(1, EncoderDepth / depth)) with
        {
            EncoderDim = Math.Max(1, EncoderDim / width / EncoderHeads) * EncoderHeads,
        };
    }
}

/// <summary>The prompt encoder and mask decoder variants built on SAM's design.</summary>
internal enum SamDecoderStyle
{
    /// <summary>SAM's (facebookresearch/segment-anything), shared by MobileSAM, EdgeSAM, SlimSAM and MedSAM.</summary>
    Sam,

    /// <summary>
    /// EfficientSAM's (yformer/EfficientSAM <c>efficient_sam_decoder</c>): prompts are points only (a box is two points
    /// labeled 2 and 3, padding is an "invalid point" labeled −1, a negative point adds no learned embedding), padded or cut
    /// to <see cref="SamConfiguration.MaxPromptPoints"/>; no mask prompt and no dense embedding; GELU throughout the
    /// decoder; the two-way blocks' self-attention adds the query positions to the values too and keeps its residual in
    /// the first block; the first upscaling is normalized by <c>GroupNorm(1, C)</c>.
    /// </summary>
    EfficientSam,
}

/// <summary>
/// Segment Anything (Kirillov et al. 2023) as the official code (facebookresearch/segment-anything) builds it.
/// </summary>
/// <remarks>
/// <para><b>Image encoder:</b> an MAE ViT on 16-pixel patches with an absolute position table; most blocks attend
/// within 14×14 windows (zero-padding the grid to whole windows) and a few attend globally, each adding decomposed
/// relative-position terms; a neck of a 1×1 and a 3×3 convolution, each followed by a channel LayerNorm, gives the
/// 256-channel embedding. The other encoders the SAM family is built on (<see cref="SamEncoderKind"/>: EfficientSAM's
/// plain ViT, MobileSAM's TinyViT, EdgeSAM's RepViT; SlimSAM's pruned ViT is SAM's with narrower widths) give an
/// embedding of the same size.</para>
/// <para><b>Prompt encoder:</b> points and box corners are encoded by random Fourier features of their normalized
/// coordinates plus a learned embedding per kind; a mask prompt is downscaled by two stride-2 convolutions; without
/// one, a learned "no mask" embedding fills the grid.</para>
/// <para><b>Mask decoder:</b> an IoU token and four mask tokens join the prompt tokens in a two-way transformer
/// (token self-attention, token-to-image and image-to-token cross-attention at half width); the image embedding is
/// upscaled 4× by two transposed convolutions, and each mask token's hypernetwork MLP gives the weights of one mask;
/// an MLP on the IoU token predicts each mask's quality.</para>
/// </remarks>
internal sealed class SamNetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<LayerBase<T>> _owned = new();

    public SamNetwork(IEngine engine, List<LayerBase<T>> layers, SamConfiguration configuration)
    {
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        if (c.PromptDim % c.DecoderHeads != 0)
            throw new ArgumentException("The prompt width must divide by the decoder's head count.");
        if (c.ImageSize % c.PatchSize != 0)
            throw new ArgumentException($"The encoder size {c.ImageSize} must be a multiple of the {c.PatchSize}-pixel patch.");
        LayerBase<T> Own(LayerBase<T> layer)
        {
            layers.Add(layer);
            _owned.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int outputs) => (DenseLayer<T>)Own(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        BiasFreeLinearLayer<T> Values(int count) => (BiasFreeLinearLayer<T>)Own(new BiasFreeLinearLayer<T>(1, count));
        // Every channel LayerNorm (LayerNorm2d) uses ε = 1e-6; the two-way transformer's are nn.LayerNorm with PyTorch's
        // default 1e-5.
        LayerNormalizationLayer<T> Norm(int dim) => (LayerNormalizationLayer<T>)Own(new LayerNormalizationLayer<T>(dim, 1e-6));
        LayerNormalizationLayer<T> DecoderNorm(int dim) => (LayerNormalizationLayer<T>)Own(new LayerNormalizationLayer<T>(dim, 1e-5));
        ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, int stride, bool bias) => (ConvolutionalLayer<T>)Own(
            ConvolutionalLayer<T>.WithInputDepth(inputs, outputs, kernel, stride, padding: kernel == 3 ? 1 : 0,
                initializationStrategy: new Initialization.ZeroInitializationStrategy<T>(),
                biasMode: bias ? Enums.BiasMode.Auto : Enums.BiasMode.Never));
        Attention Attend(int dim, int heads, int downsample)
            => new(Linear(dim / downsample), Linear(dim / downsample), Linear(dim / downsample), Linear(dim), heads);

        ImageEncoder = c.Encoder switch
        {
            SamEncoderKind.ViT or SamEncoderKind.PlainViT => new SamViTImageEncoder<T>(engine, Own, c),
            SamEncoderKind.TinyViT => new TinyViTImageEncoder<T>(engine, Own, c),
            SamEncoderKind.RepViT => new RepViTImageEncoder<T>(engine, Own, c),
            SamEncoderKind.OvSamClip => new AiDotNet.ComputerVision.Segmentation.OpenVocabulary.OvSamImageEncoder<T>(engine, Own, c),
            _ => throw new NotSupportedException($"Image encoder {c.Encoder} is not supported."),
        };

        int p = c.PromptDim;
        bool efficient = c.DecoderStyle == SamDecoderStyle.EfficientSam;
        // SAM: negative, positive, box top-left and box bottom-right; EfficientSAM: positive, top-left, bottom-right.
        for (int i = 0; i < (efficient ? 3 : 4); i++) PointEmbeddings.Add(Values(p));
        NotAPoint = Values(p);
        if (!efficient)
        {
            NoMask = Values(p);
            MaskConv1 = Conv(1, c.MaskInChannels / 4, 2, 2, bias: true);
            MaskNorm1 = Norm(c.MaskInChannels / 4);
            MaskConv2 = Conv(c.MaskInChannels / 4, c.MaskInChannels, 2, 2, bias: true);
            MaskNorm2 = Norm(c.MaskInChannels);
            MaskConv3 = Conv(c.MaskInChannels, p, 1, 1, bias: true);
        }
        _gaussian = new double[2, p / 2];
        _gaussianTensor = new Tensor<T>(new[] { 2, p / 2 });

        IouToken = Values(p);
        MaskTokenTable = Values(c.MaskTokens * p);
        for (int i = 0; i < c.DecoderDepth; i++)
            TwoWayBlocks.Add(new TwoWayBlock(Attend(p, c.DecoderHeads, 1), DecoderNorm(p), Attend(p, c.DecoderHeads, c.AttentionDownsample), DecoderNorm(p),
                Linear(c.DecoderMlp), Linear(p), DecoderNorm(p), DecoderNorm(p), Attend(p, c.DecoderHeads, c.AttentionDownsample), SkipFirstPositional: i == 0));
        FinalAttention = Attend(p, c.DecoderHeads, c.AttentionDownsample);
        FinalNorm = DecoderNorm(p);
        Upscale1 = new TransposedConvolution2x2<T>(engine, Own, p, p / 4);
        if (efficient)
        {
            UpscaleGroupScale = Values(p / 4);
            UpscaleGroupShift = Values(p / 4);
        }
        else UpscaleNorm = Norm(p / 4);
        Upscale2 = new TransposedConvolution2x2<T>(engine, Own, p / 4, p / 8);
        for (int i = 0; i < c.MaskTokens; i++) Hypernetworks.Add(new[] { Linear(p), Linear(p), Linear(p / 8) });
        var iou = new List<DenseLayer<T>>();
        if (c.IouPrediction)
        {
            for (int i = 0; i < c.IouDepth - 1; i++) iou.Add(Linear(c.IouHidden));
            iou.Add(Linear(c.MaskTokens));
        }
        IouHead = iou.ToArray();
        if (c.HighQuality)
        {
            if (c.Encoder != SamEncoderKind.ViT || efficient)
                throw new ArgumentException("HQ-SAM's decoder extends SAM's decoder over SAM's ViT encoder.");
            HighQuality = new HighQualityParts(Values(p), new[] { Linear(p), Linear(p), Linear(p / 8) },
                new TransposedConvolution2x2<T>(engine, Own, c.EncoderDim, p), Norm(p), new TransposedConvolution2x2<T>(engine, Own, p, p / 8),
                new TransposedConvolution2x2<T>(engine, Own, p, p / 4), Norm(p / 4), new TransposedConvolution2x2<T>(engine, Own, p / 4, p / 8),
                Conv(p / 8, p / 4, 3, 1, bias: true), Norm(p / 4), Conv(p / 4, p / 8, 3, 1, bias: true));
        }
    }

    /// <summary>
    /// HQ-SAM's additions to SAM's mask decoder (SysCV/sam-hq <c>MaskDecoderHQ</c>): the HQ output token and its 3-layer
    /// MLP (<c>hf_token</c>, <c>hf_mlp</c>); the early ViT features compressed by two transposed convolutions
    /// (<c>compress_vit_feat</c>: ViT width → 256 → 32, LayerNorm and GELU between); the final embedding upscaled likewise
    /// (<c>embedding_encoder</c>: 256 → 64 → 32); and the 3×3 convolutions that refine the decoder's upscaled mask features
    /// (<c>embedding_maskfeature</c>: 32 → 64 → 32) before the fused features are added.
    /// </summary>
    internal sealed record HighQualityParts(BiasFreeLinearLayer<T> Token, DenseLayer<T>[] Mlp,
        TransposedConvolution2x2<T> Compress1, LayerNormalizationLayer<T> CompressNorm, TransposedConvolution2x2<T> Compress2,
        TransposedConvolution2x2<T> Embedding1, LayerNormalizationLayer<T> EmbeddingNorm, TransposedConvolution2x2<T> Embedding2,
        ConvolutionalLayer<T> MaskFeature1, LayerNormalizationLayer<T> MaskFeatureNorm, ConvolutionalLayer<T> MaskFeature2)
    {
        /// <summary>The layers holding these parameters: everything sam-hq's training updates (<c>MaskDecoderHQ</c> sets
        /// <c>requires_grad = False</c> on SAM's decoder, and SAM's encoders run under <c>no_grad</c>).</summary>
        public IEnumerable<AiDotNet.Interfaces.ILayer<T>> Layers()
        {
            yield return Token;
            foreach (var layer in Mlp) yield return layer;
            foreach (var conv in new[] { Compress1, Compress2, Embedding1, Embedding2 })
            {
                yield return conv.Weight;
                yield return conv.Bias;
            }
            yield return CompressNorm;
            yield return EmbeddingNorm;
            yield return MaskFeature1;
            yield return MaskFeatureNorm;
            yield return MaskFeature2;
        }
    }

    /// <summary>HQ-SAM's decoder additions, or null for SAM's decoder.</summary>
    public HighQualityParts? HighQuality { get; }

    /// <summary>The parameters sam-hq's training updates: those of <see cref="HighQuality"/>'s layers (none without them).</summary>
    public IReadOnlyList<Tensor<T>> HighQualityParameters()
        => HighQuality is { } hq ? AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(hq.Layers().ToList(), -1) : Array.Empty<Tensor<T>>();

    /// <summary>An attention block's projections (the cross-attentions project to half width) and head count.</summary>
    internal sealed record Attention(DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output, int Heads);

    /// <summary>A two-way attention block.</summary>
    internal sealed record TwoWayBlock(Attention SelfAttention, LayerNormalizationLayer<T> Norm1, Attention TokenToImage,
        LayerNormalizationLayer<T> Norm2, DenseLayer<T> Mlp1, DenseLayer<T> Mlp2, LayerNormalizationLayer<T> Norm3,
        LayerNormalizationLayer<T> Norm4, Attention ImageToToken, bool SkipFirstPositional);

    public SamConfiguration Configuration { get; }

    /// <summary>The image encoder.</summary>
    public SamImageEncoder<T> ImageEncoder { get; }

    public List<BiasFreeLinearLayer<T>> PointEmbeddings { get; } = new();

    /// <summary>SAM's "not a point" padding embedding; EfficientSAM's invalid-point embedding.</summary>
    public BiasFreeLinearLayer<T> NotAPoint { get; }
    public BiasFreeLinearLayer<T>? NoMask { get; }
    public ConvolutionalLayer<T>? MaskConv1 { get; }
    public LayerNormalizationLayer<T>? MaskNorm1 { get; }
    public ConvolutionalLayer<T>? MaskConv2 { get; }
    public LayerNormalizationLayer<T>? MaskNorm2 { get; }
    public ConvolutionalLayer<T>? MaskConv3 { get; }
    public BiasFreeLinearLayer<T> IouToken { get; }
    public BiasFreeLinearLayer<T> MaskTokenTable { get; }
    public List<TwoWayBlock> TwoWayBlocks { get; } = new();
    public Attention FinalAttention { get; }
    public LayerNormalizationLayer<T> FinalNorm { get; }
    public TransposedConvolution2x2<T> Upscale1 { get; }
    public LayerNormalizationLayer<T>? UpscaleNorm { get; }
    public BiasFreeLinearLayer<T>? UpscaleGroupScale { get; }
    public BiasFreeLinearLayer<T>? UpscaleGroupShift { get; }
    public TransposedConvolution2x2<T> Upscale2 { get; }
    public List<DenseLayer<T>[]> Hypernetworks { get; } = new();
    public DenseLayer<T>[] IouHead { get; }

    /// <summary>Whether the prompt encoder takes a mask prompt (SAM's does; EfficientSAM's does not).</summary>
    public bool AcceptsMaskPrompts => Configuration.DecoderStyle == SamDecoderStyle.Sam;

    private bool Efficient => Configuration.DecoderStyle == SamDecoderStyle.EfficientSam;

    /// <summary>The random Fourier matrix <c>[2, PromptDim/2]</c> of the position encoding: a fixed buffer.</summary>
    private readonly double[,] _gaussian;
    private readonly Tensor<T> _gaussianTensor;
    private Tensor<T>? _densePositionalCache;
    private int _pixelNormChannels;
    private Tensor<T>? _pixelMeanCache;
    private Tensor<T>? _pixelScaleCache;
    private static readonly Tensor<T> OneScalar = new(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }));

    /// <summary>The layers this network added to its owner's list, in order.</summary>
    public IReadOnlyList<LayerBase<T>> OwnedLayers => _owned;

    /// <summary>Captures the first call to each registered layer during prediction, using the same indices as
    /// the named activations. Unused prompt branches and nested layers have no entry.</summary>
    internal Dictionary<int, Tensor<T>> ObserveLayerActivations(Action predict)
    {
        var indices = new Dictionary<ILayer<T>, int>(ReferenceEqualityComparer<ILayer<T>>.Instance);
        for (int i = 0; i < _owned.Count; i++) indices.Add(_owned[i], i);

        using var trace = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<T>();
        predict();
        var activations = new Dictionary<int, Tensor<T>>();
        foreach (var (layer, _, output) in trace.Calls)
            if (indices.TryGetValue(layer, out int index) && !activations.ContainsKey(index))
                activations.Add(index, output.Clone());
        return activations;
    }

    // ------------------------------------------------------------------ helpers

    private Tensor<T> Value(BiasFreeLinearLayer<T> holder)
        => holder.Forward(OneScalar);

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    /// <summary>A LayerNorm over the channel axis of <c>[B, C, H, W]</c> (the official LayerNorm2d).</summary>
    private Tensor<T> ChannelNorm(LayerNormalizationLayer<T> norm, Tensor<T> x)
        => _engine.TensorPermute(Rows(norm, _engine.TensorPermute(x, new[] { 0, 2, 3, 1 })), new[] { 0, 3, 1, 2 });

    /// <summary><c>nn.GroupNorm(1, C)</c> (ε 1e-5) on <c>[B, C, H, W]</c>: each sample normalized over all its channels
    /// and pixels, then scaled and shifted per channel.</summary>
    private Tensor<T> GroupNormOne(BiasFreeLinearLayer<T> scale, BiasFreeLinearLayer<T> shift, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        var axes = new[] { 1, 2, 3 };
        var centered = _engine.TensorSubtract(x, _engine.TensorBroadcastTo(_engine.ReduceMean(x, axes, true), shape));
        var variance = _engine.ReduceMean(_engine.TensorMultiply(centered, centered), axes, true);
        var normalized = _engine.TensorDivide(centered,
            _engine.TensorBroadcastTo(_engine.TensorSqrt(_engine.TensorAddScalar(variance, NumOps.FromDouble(1e-5))), shape));
        var perChannel = new[] { 1, shape[1], 1, 1 };
        return _engine.TensorAdd(_engine.TensorMultiply(normalized, _engine.TensorBroadcastTo(_engine.Reshape(Value(scale), perChannel), shape)),
            _engine.TensorBroadcastTo(_engine.Reshape(Value(shift), perChannel), shape));
    }

    private Tensor<T> Gelu(Tensor<T> x) => ActivationHelper.ExactGelu(x, _engine);

    /// <summary>The decoder's activation: ReLU in SAM's MLPs, GELU in EfficientSAM's.</summary>
    private Tensor<T> Activation(Tensor<T> x) => Efficient ? Gelu(x) : _engine.ReLU(x);

    // ------------------------------------------------------------------ image encoder

    /// <summary>The official <c>Sam.preprocess</c>: normalize by the pixel mean and std, then zero-pad the bottom and
    /// right to the square encoder size. <paramref name="image"/> is <c>[B, C, h, w]</c> with h, w ≤ ImageSize.</summary>
    public Tensor<T> Preprocess(Tensor<T> image)
    {
        var c = Configuration;
        int b = image.Shape[0], ch = image.Shape[1], h = image.Shape[2], w = image.Shape[3];
        if (h > c.ImageSize || w > c.ImageSize)
            throw new ArgumentException($"SAM encodes images up to {c.ImageSize} pixels a side; resize the longest side to {c.ImageSize} first.");
        if (_pixelMeanCache is null || _pixelScaleCache is null || _pixelNormChannels != ch)
        {
            var mean = new Tensor<T>(new[] { 1, ch, 1, 1 });
            var scale = new Tensor<T>(new[] { 1, ch, 1, 1 });
            for (int i = 0; i < ch; i++)
            {
                mean[i] = NumOps.FromDouble(c.PixelMean[i % c.PixelMean.Length]);
                scale[i] = NumOps.FromDouble(1.0 / c.PixelStd[i % c.PixelStd.Length]);
            }
            _pixelMeanCache = mean;
            _pixelScaleCache = scale;
            _pixelNormChannels = ch;
        }
        var shape = image.Shape.ToArray();
        var x = _engine.TensorMultiply(_engine.TensorSubtract(image, _engine.TensorBroadcastTo(_pixelMeanCache, shape)), _engine.TensorBroadcastTo(_pixelScaleCache, shape));
        if (w < c.ImageSize) x = _engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { b, ch, h, c.ImageSize - w }) }, 3);
        if (h < c.ImageSize) x = _engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { b, ch, c.ImageSize - h, c.ImageSize }) }, 2);
        return x;
    }

    /// <summary>The image embedding <c>[B, OutChannels, Grid, Grid]</c> of a preprocessed batch. With HQ-SAM's decoder
    /// the first global-attention block's ViT features follow the embedding's channels (<c>[B, OutChannels +
    /// EncoderDim, Grid, Grid]</c>), so the cached embedding carries everything the decoder reads.</summary>
    public Tensor<T> EncodeImage(Tensor<T> preprocessed)
    {
        Tensor<T> embedding;
        Tensor<T>? early = null;
        if (HighQuality is not null && ImageEncoder is SamViTImageEncoder<T> vit) (embedding, early) = vit.EncodeWithEarlyFeatures(preprocessed);
        else embedding = ImageEncoder.Encode(preprocessed);
        // The image embedding is the feature SAM-family distillation matches (MobileSAM, EdgeSAM, SlimSAM).
        KnowledgeDistillation.DistillationFeatureTap<T>.Record("image_encoder", embedding);
        return early is null ? embedding : _engine.TensorConcatenate(new[] { embedding, early }, 1);
    }

    // ------------------------------------------------------------------ prompt encoder

    /// <summary>The random Fourier features <c>[sin, cos](2π·(2c − 1)·G)</c> of normalized coordinates (x, y).</summary>
    private double[] Fourier(double x, double y)
    {
        int half = Configuration.PromptDim / 2;
        var f = new double[2 * half];
        double cx = 2 * x - 1, cy = 2 * y - 1;
        for (int j = 0; j < half; j++)
        {
            double a = 2 * Math.PI * (cx * _gaussian[0, j] + cy * _gaussian[1, j]);
            f[j] = Math.Sin(a);
            f[half + j] = Math.Cos(a);
        }
        return f;
    }

    /// <summary>The dense position encoding <c>[1, PromptDim, Grid, Grid]</c> of the embedding grid (pixel centres).</summary>
    public Tensor<T> DensePositional()
    {
        if (_densePositionalCache is not null) return _densePositionalCache;
        int g = Configuration.Grid, p = Configuration.PromptDim;
        var flat = new double[p * g * g];
        for (int i = 0; i < g; i++)
            for (int j = 0; j < g; j++)
            {
                var f = Fourier((j + 0.5) / g, (i + 0.5) / g);
                for (int k = 0; k < p; k++) flat[(k * g + i) * g + j] = f[k];
            }
        var pe = new Tensor<double>(flat, new[] { 1, p, g, g }).Cast<T>();
        _densePositionalCache = pe;
        return pe;
    }

    /// <summary>
    /// The sparse prompt embeddings <c>[N, tokens, PromptDim]</c> and the dense ones <c>[N, PromptDim, Grid, Grid]</c>
    /// for N prompts: points <c>[N, k, 2]</c> (x, y in the encoder frame) with labels <c>[N, k]</c> (1 positive,
    /// 0 negative, −1 learned padding, −2 absent training slot), boxes <c>[N, 4]</c> (x0, y0, x1, y1), and low-resolution mask logits
    /// <c>[N, 1, 4·Grid, 4·Grid]</c>.
    /// </summary>
    public (Tensor<T> Sparse, Tensor<T> Dense) EncodePrompts(Tensor<T>? points, Tensor<T>? labels, Tensor<T>? boxes, Tensor<T>? masks)
    {
        if (Efficient) return EncodeEfficientPrompts(points, labels, boxes, masks);
        var c = Configuration;
        int p = c.PromptDim, g = c.Grid;
        int n = points?.Shape[0] ?? boxes?.Shape[0] ?? masks?.Shape[0] ?? 1;
        var parts = new List<Tensor<T>>();
        if (points is not null && labels is not null)
        {
            if (boxes is null)
            {
                points = _engine.TensorConcatenate(new[] { points, new Tensor<T>(new[] { n, 1, 2 }) }, 1);
                labels = _engine.TensorConcatenate(new[] { labels, Tensor<T>.CreateDefault(new[] { n, 1 }, NumOps.FromDouble(-1)) }, 1);
            }
            int count = points.Shape[1];
            var rounded = _engine.TensorRound(labels);
            var notPoint = _engine.TensorEquals(rounded, NumOps.FromDouble(-1));
            var positive = _engine.TensorEquals(rounded, NumOps.One);
            var valid = _engine.ScalarMinusTensor(NumOps.One, _engine.TensorEquals(rounded, NumOps.FromDouble(-2)));
            var negative = _engine.TensorSubtract(_engine.TensorSubtract(valid, notPoint), positive);
            var shape = new[] { n, count, p };
            Tensor<T> Expand(Tensor<T> x) => _engine.TensorBroadcastTo(_engine.Reshape(x, new[] { n, count, 1 }), shape);
            Tensor<T> Kind(Tensor<T> mask, BiasFreeLinearLayer<T> embedding) => _engine.TensorMultiply(
                Expand(mask), _engine.TensorBroadcastTo(_engine.Reshape(Value(embedding), new[] { 1, 1, p }), shape));
            var hasCoordinates = _engine.TensorSubtract(valid, notPoint);
            var coordinateValidity = _engine.TensorBroadcastTo(_engine.Reshape(hasCoordinates, new[] { n, count, 1 }), points.Shape.ToArray());
            var safePoints = _engine.TensorWhere(coordinateValidity, points, new Tensor<T>(points.Shape.ToArray()));
            var fourier = _engine.TensorMultiply(FourierCoordinates(safePoints), Expand(hasCoordinates));
            var embedded = _engine.TensorAdd(fourier, Kind(notPoint, NotAPoint));
            embedded = _engine.TensorAdd(embedded, Kind(negative, PointEmbeddings[0]));
            parts.Add(_engine.TensorAdd(embedded, Kind(positive, PointEmbeddings[1])));
        }
        if (boxes is not null)
        {
            var corners = FourierCoordinates(_engine.Reshape(boxes, new[] { n, 2, 2 }));
            var cornerEmbeddings = _engine.TensorConcatenate(new[]
            {
                _engine.Reshape(Value(PointEmbeddings[2]), new[] { 1, 1, p }), _engine.Reshape(Value(PointEmbeddings[3]), new[] { 1, 1, p }),
            }, 1);
            parts.Add(_engine.TensorAdd(corners, _engine.TensorBroadcastTo(cornerEmbeddings, new[] { n, 2, p })));
        }
        var sparse = parts.Count == 0 ? new Tensor<T>(new[] { n, 0, p }) : parts.Count == 1 ? parts[0] : _engine.TensorConcatenate(parts.ToArray(), 1);
        Tensor<T> dense;
        if (masks is not null)
        {
            var conv1 = MaskConv1 ?? throw new InvalidOperationException("The mask prompt encoder is not built.");
            var conv2 = MaskConv2 ?? throw new InvalidOperationException("The mask prompt encoder is not built.");
            var conv3 = MaskConv3 ?? throw new InvalidOperationException("The mask prompt encoder is not built.");
            var norm1 = MaskNorm1 ?? throw new InvalidOperationException("The mask prompt encoder is not built.");
            var norm2 = MaskNorm2 ?? throw new InvalidOperationException("The mask prompt encoder is not built.");
            var m = Gelu(ChannelNorm(norm1, conv1.Forward(masks)));
            m = Gelu(ChannelNorm(norm2, conv2.Forward(m)));
            dense = conv3.Forward(m);
        }
        else
        {
            var noMask = NoMask ?? throw new InvalidOperationException("The no-mask embedding is not built.");
            dense = _engine.TensorBroadcastTo(_engine.Reshape(Value(noMask), new[] { 1, p, 1, 1 }), new[] { n, p, g, g });
        }
        return (sparse, dense);
    }

    /// <summary>
    /// EfficientSAM's prompts (<c>EfficientSam.predict_masks</c> and <c>PromptEncoder._embed_points</c>): the points, then
    /// a box as two points labeled 2 (top-left) and 3 (bottom-right), padded with invalid points (coordinates −1, label
    /// −1) or cut to <see cref="SamConfiguration.MaxPromptPoints"/>; each is the Fourier feature of its pixel centre plus
    /// the learned embedding of its label (an invalid point's, a positive point's, or a box corner's; a negative point
    /// adds none). Training's absent slots (label −2) are left to <see cref="SparsePromptValidity"/>, and are the first cut
    /// when the prompts exceed the length. There is no mask
    /// prompt (a given one is not used) and no dense embedding, so the dense result is zero.
    /// </summary>
    private (Tensor<T> Sparse, Tensor<T> Dense) EncodeEfficientPrompts(Tensor<T>? points, Tensor<T>? labels, Tensor<T>? boxes, Tensor<T>? masks)
    {
        var c = Configuration;
        int p = c.PromptDim, g = c.Grid, max = c.MaxPromptPoints;
        int n = points?.Shape[0] ?? boxes?.Shape[0] ?? masks?.Shape[0] ?? 1;
        var (coordinates, kinds) = EfficientPromptPoints(points, labels, boxes, n);
        var shape = new[] { n, max, p };
        Tensor<T> Kind(double label, BiasFreeLinearLayer<T> embedding) => _engine.TensorMultiply(
            _engine.TensorBroadcastTo(_engine.Reshape(_engine.TensorEquals(kinds, NumOps.FromDouble(label)), new[] { n, max, 1 }), shape),
            _engine.TensorBroadcastTo(_engine.Reshape(Value(embedding), new[] { 1, 1, p }), shape));
        var embedded = _engine.TensorAdd(FourierCoordinates(coordinates), Kind(-1, NotAPoint));
        embedded = _engine.TensorAdd(embedded, Kind(1, PointEmbeddings[0]));
        embedded = _engine.TensorAdd(embedded, Kind(2, PointEmbeddings[1]));
        embedded = _engine.TensorAdd(embedded, Kind(3, PointEmbeddings[2]));
        return (embedded, new Tensor<T>(new[] { n, p, g, g }));
    }

    /// <summary>EfficientSAM's prompt points <c>[N, MaxPromptPoints, 2]</c> and their rounded labels <c>[N, MaxPromptPoints]</c>.</summary>
    private (Tensor<T> Coordinates, Tensor<T> Labels) EfficientPromptPoints(Tensor<T>? points, Tensor<T>? labels, Tensor<T>? boxes, int n)
    {
        int max = Configuration.MaxPromptPoints;
        var coordinateParts = new List<Tensor<T>>();
        var labelParts = new List<Tensor<T>>();
        if (points is not null && labels is not null)
        {
            coordinateParts.Add(points);
            labelParts.Add(_engine.TensorRound(labels));
        }
        if (boxes is not null)
        {
            coordinateParts.Add(_engine.Reshape(boxes, new[] { n, 2, 2 }));
            // EfficientSAM labels a box's corners 2 (top-left) and 3 (bottom-right).
            var cornerLabels = new double[2 * n];
            for (int i = 0; i < n; i++)
            {
                cornerLabels[2 * i] = 2.0;
                cornerLabels[2 * i + 1] = 3.0;
            }
            labelParts.Add(new Tensor<double>(cornerLabels, new[] { n, 2 }).Cast<T>());
        }
        int count = coordinateParts.Sum(t => t.Shape[1]);
        if (count < max)
        {
            coordinateParts.Add(Tensor<T>.CreateDefault(new[] { n, max - count, 2 }, NumOps.FromDouble(-1)));
            labelParts.Add(Tensor<T>.CreateDefault(new[] { n, max - count }, NumOps.FromDouble(-1)));
        }
        var coordinates = coordinateParts.Count == 1 ? coordinateParts[0] : _engine.TensorConcatenate(coordinateParts.ToArray(), 1);
        var kinds = labelParts.Count == 1 ? labelParts[0] : _engine.TensorConcatenate(labelParts.ToArray(), 1);
        if (count > max)
        {
            // Cut to the prompt length keeping the given prompts (points, both box corners, and -1 padding) ahead of
            // training's absent -2 slots, so absent corrections never evict a corner; the validity mask packs the same way.
            var order = PromptPackingOrder(labels, boxes is not null, n);
            coordinates = Packed(coordinates, order, max);
            kinds = Packed(kinds, order, max);
        }
        return (coordinates, kinds);
    }

    /// <summary>
    /// For each prompt set, the order of its entries (the points, then a box's two corners) with training's absent slots
    /// (label −2) moved after the rest, each group kept in its order.
    /// </summary>
    private int[][] PromptPackingOrder(Tensor<T>? labels, bool hasBox, int n)
    {
        int given = labels?.Shape[1] ?? 0, count = given + (hasBox ? 2 : 0);
        var values = labels is null ? Array.Empty<double>() : labels.Contiguous().Cast<double>().ToArray();
        var order = new int[n][];
        for (int i = 0; i < n; i++)
        {
            var present = new List<int>(count);
            var absent = new List<int>();
            for (int k = 0; k < count; k++)
            {
                bool isAbsent = k < given && Math.Round(values[i * given + k]) == -2.0;
                (isAbsent ? absent : present).Add(k);
            }
            present.AddRange(absent);
            order[i] = present.ToArray();
        }
        return order;
    }

    /// <summary>The first <paramref name="max"/> entries of <paramref name="x"/> (<c>[N, count]</c> or
    /// <c>[N, count, d]</c>) in each prompt set's <paramref name="order"/>, gathered by slices so gradients reach the
    /// entries kept and an absent slot's coordinates (which may be NaN) never mix into another entry.</summary>
    private Tensor<T> Packed(Tensor<T> x, int[][] order, int max)
    {
        int n = x.Shape[0];
        bool flat = x.Rank == 2;
        int d = flat ? 0 : x.Shape[2];
        var sets = new Tensor<T>[n];
        for (int i = 0; i < n; i++)
        {
            var entries = new Tensor<T>[max];
            for (int j = 0; j < max; j++)
                entries[j] = flat
                    ? _engine.TensorSlice(x, new[] { i, order[i][j] }, new[] { 1, 1 })
                    : _engine.TensorSlice(x, new[] { i, order[i][j], 0 }, new[] { 1, 1, d });
            sets[i] = max == 1 ? entries[0] : _engine.TensorConcatenate(entries, 1);
        }
        return n == 1 ? sets[0] : _engine.TensorConcatenate(sets, 0);
    }

    private Tensor<T> FourierCoordinates(Tensor<T> coordinates)
    {
        int n = coordinates.Shape[0], count = coordinates.Shape[1], half = Configuration.PromptDim / 2;
        var normalized = _engine.TensorSubtractScalar(_engine.TensorMultiplyScalar(
            _engine.TensorDivideScalar(_engine.TensorAddScalar(coordinates, NumOps.FromDouble(0.5)),
                NumOps.FromDouble(Configuration.ImageSize)), NumOps.FromDouble(2)), NumOps.One);
        // The projection always has exactly two terms. A matrix product can round those terms
        // differently in eager and compiled execution. Even one sign change downstream can change
        // which error pixel is sampled for the next prompt. Use the same two products and sum in both.
        var xy = _engine.Reshape(normalized, new[] { n * count, 2 });
        var shape = new[] { n * count, half };
        Tensor<T> Term(int axis) => _engine.TensorMultiply(
            _engine.TensorBroadcastTo(_engine.TensorSlice(xy, new[] { 0, axis }, new[] { n * count, 1 }), shape),
            _engine.TensorBroadcastTo(_engine.TensorSlice(_gaussianTensor, new[] { axis, 0 }, new[] { 1, half }), shape));
        var angles = _engine.TensorMultiplyScalar(_engine.TensorAdd(Term(0), Term(1)), NumOps.FromDouble(2 * Math.PI));
        return _engine.Reshape(_engine.TensorConcatenate(new[] { _engine.TensorSin(angles), _engine.TensorCos(angles) }, 1),
            new[] { n, count, 2 * half });
    }

    /// <summary>Training-only -2 slots are absent prompts; -1 remains SAM's learned not-a-point token.</summary>
    internal Tensor<T>? SparsePromptValidity(Tensor<T>? labels, bool hasBox)
    {
        if (labels is null) return null;
        int n = labels.Shape[0];
        var valid = _engine.ScalarMinusTensor(NumOps.One, _engine.TensorEquals(_engine.TensorRound(labels), NumOps.FromDouble(-2)));
        if (Efficient)
        {
            // The points, the box's two corners, and the padding, cut to the prompt length as the prompts are.
            int max = Configuration.MaxPromptPoints, count = labels.Shape[1] + (hasBox ? 2 : 0);
            var parts = new List<Tensor<T>> { valid };
            if (hasBox) parts.Add(Tensor<T>.CreateDefault(new[] { n, 2 }, NumOps.One));
            if (count < max) parts.Add(Tensor<T>.CreateDefault(new[] { n, max - count }, NumOps.One));
            var all = parts.Count == 1 ? valid : _engine.TensorConcatenate(parts.ToArray(), 1);
            return count > max ? Packed(all, PromptPackingOrder(labels, hasBox, n), max) : all;
        }
        return _engine.TensorConcatenate(new[] { valid,
            Tensor<T>.CreateDefault(new[] { n, hasBox ? 2 : 1 }, NumOps.One) }, 1);
    }
    // ------------------------------------------------------------------ mask decoder

    private Tensor<T> Attend(Attention attention, Tensor<T> q, Tensor<T> k, Tensor<T> v, Tensor<T>? keyValidity = null)
    {
        int n = q.Shape[0], tq = q.Shape[1], tk = k.Shape[1];
        var qp = Rows(attention.Query, q);
        int inner = qp.Shape[2], heads = attention.Heads, hd = inner / heads;
        Tensor<T> Heads(Tensor<T> x, int t) => _engine.Reshape(_engine.TensorPermute(_engine.Reshape(x, new[] { n, t, heads, hd }), new[] { 0, 2, 1, 3 }),
            new[] { n * heads, t, hd });
        var scores = _engine.TensorMultiplyScalar(_engine.TensorMatMul(Heads(qp, tq), _engine.TensorPermute(Heads(Rows(attention.Key, k), tk), new[] { 0, 2, 1 })),
            NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        if (keyValidity is not null)
        {
            var validity = _engine.TensorBroadcastTo(_engine.Reshape(keyValidity, new[] { n, 1, 1, tk }), new[] { n, heads, tq, tk });
            validity = _engine.Reshape(validity, new[] { n * heads, tq, tk });
            scores = _engine.TensorWhere(validity, scores,
                Tensor<T>.CreateDefault(scores.Shape.ToArray(), NumOps.FromDouble(double.NegativeInfinity)));
        }
        var context = _engine.TensorMatMul(_engine.Softmax(scores, axis: 2), Heads(Rows(attention.Value, v), tk));
        context = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(context, new[] { n, heads, tq, hd }), new[] { 0, 2, 1, 3 }), new[] { n, tq, inner });
        return Rows(attention.Output, context);
    }

    /// <summary>
    /// The mask logits <c>[N, masks, 4·Grid, 4·Grid]</c> and IoU predictions <c>[N, masks]</c> for N prompts on one image
    /// embedding <c>[1, OutChannels, Grid, Grid]</c>: the three ambiguity-aware masks with
    /// <paramref name="multimask"/>, else the single one; every mask token's mask (the single one first) with
    /// <paramref name="allMasks"/> (EdgeSAM's <c>num_multimask_outputs=4</c>). HQ-SAM's decoder returns SAM's mask fused
    /// with the HQ token's, or with <paramref name="highQualityTokenOnly"/> the HQ token's alone (<c>hq_token_only=True</c>).
    /// </summary>
    public (Tensor<T> Logits, Tensor<T> Iou) DecodeMasks(Tensor<T> embedding, Tensor<T> positional, Tensor<T> sparse, Tensor<T> dense, bool multimask,
        Tensor<T>? sparseValidity = null, bool allMasks = false, bool highQualityTokenOnly = false)
    {
        var (logits, iou, _) = DecodeMasksAndTokens(embedding, positional, sparse, dense, multimask, sparseValidity, allMasks, highQualityTokenOnly);
        return (logits, iou);
    }

    /// <summary>
    /// <see cref="DecodeMasks"/>, also returning the two-way transformer's output tokens <c>[N, 1 + masks + prompts, p]</c>
    /// (the first is the IoU token, or Open-Vocabulary SAM's label token). Without an IoU head the IoU predictions are 0.
    /// </summary>
    public (Tensor<T> Logits, Tensor<T> Iou, Tensor<T> Tokens) DecodeMasksAndTokens(Tensor<T> embedding, Tensor<T> positional, Tensor<T> sparse,
        Tensor<T> dense, bool multimask, Tensor<T>? sparseValidity = null, bool allMasks = false, bool highQualityTokenOnly = false)
    {
        var c = Configuration;
        int n = sparse.Shape[0], p = c.PromptDim, g = c.Grid, hw = g * g, m = c.MaskTokens;
        if (sparseValidity is not null && (sparseValidity.Rank != 2 || sparseValidity.Shape[0] != n || sparseValidity.Shape[1] != sparse.Shape[1]))
            throw new ArgumentException("Sparse validity must have one entry for each sparse prompt.", nameof(sparseValidity));
        var hq = HighQuality;
        Tensor<T>? hqFeatures = null;
        if (hq is not null)
        {
            if (allMasks) throw new NotSupportedException("HQ-SAM's decoder returns its fused mask, not every mask token's.");
            int b0 = embedding.Shape[0], vitDim = embedding.Shape[1] - p;
            if (vitDim != c.EncoderDim)
                throw new ArgumentException("HQ-SAM's decoder reads the embedding EncodeImage returns, with the early ViT features after its channels.", nameof(embedding));
            var early = _engine.TensorSlice(embedding, new[] { 0, p, 0, 0 }, new[] { b0, vitDim, g, g });
            embedding = _engine.TensorSlice(embedding, new[] { 0, 0, 0, 0 }, new[] { b0, p, g, g });
            // hq_features = embedding_encoder(image_embeddings) + compress_vit_feat(vit_features)
            var global = hq.Embedding2.Forward(Gelu(ChannelNorm(hq.EmbeddingNorm, hq.Embedding1.Forward(embedding))));
            var local = hq.Compress2.Forward(Gelu(ChannelNorm(hq.CompressNorm, hq.Compress1.Forward(early))));
            hqFeatures = _engine.TensorAdd(global, local);
        }
        int outputTokens = 1 + m + (hq is null ? 0 : 1);
        var output = _engine.TensorConcatenate(hq is null
            ? new[] { _engine.Reshape(Value(IouToken), new[] { 1, 1, p }), _engine.Reshape(Value(MaskTokenTable), new[] { 1, m, p }) }
            : new[] { _engine.Reshape(Value(IouToken), new[] { 1, 1, p }), _engine.Reshape(Value(MaskTokenTable), new[] { 1, m, p }), _engine.Reshape(Value(hq.Token), new[] { 1, 1, p }) }, 1);
        var tokens = _engine.TensorBroadcastTo(output, new[] { n, outputTokens, p });
        if (sparse.Shape[1] > 0) tokens = _engine.TensorConcatenate(new[] { tokens, sparse }, 1);
        var tokenValidity = sparseValidity is null ? null : _engine.TensorConcatenate(new[]
        {
            Tensor<T>.CreateDefault(new[] { n, outputTokens }, NumOps.One), sparseValidity,
        }, 1);
        // EfficientSAM has no dense prompt embedding: the image embedding alone enters the transformer.
        var src = Efficient ? _engine.TensorBroadcastTo(embedding, new[] { n, p, g, g })
            : _engine.TensorAdd(_engine.TensorBroadcastTo(embedding, new[] { n, p, g, g }), dense);
        Tensor<T> Sequence(Tensor<T> x) => _engine.TensorPermute(_engine.Reshape(x, new[] { x.Shape[0], p, hw }), new[] { 0, 2, 1 });
        var keys = Sequence(src);
        var keyPositional = Sequence(_engine.TensorBroadcastTo(positional, new[] { n, p, g, g }));
        var queries = tokens;
        var queryPositional = tokens;
        foreach (var block in TwoWayBlocks)
        {
            if (Efficient)
            {
                // EfficientSAM: the positions join the queries themselves (keys and values too), and the residual is
                // kept in the first block as well.
                if (!block.SkipFirstPositional) queries = _engine.TensorAdd(queries, queryPositional);
                queries = _engine.TensorAdd(queries, Attend(block.SelfAttention, queries, queries, queries, tokenValidity));
            }
            else if (block.SkipFirstPositional)
            {
                queries = Attend(block.SelfAttention, queries, queries, queries, tokenValidity);
            }
            else
            {
                var qp = _engine.TensorAdd(queries, queryPositional);
                queries = _engine.TensorAdd(queries, Attend(block.SelfAttention, qp, qp, queries, tokenValidity));
            }
            queries = Rows(block.Norm1, queries);
            var kp = _engine.TensorAdd(keys, keyPositional);
            queries = Rows(block.Norm2, _engine.TensorAdd(queries,
                Attend(block.TokenToImage, _engine.TensorAdd(queries, queryPositional), kp, keys)));
            queries = Rows(block.Norm3, _engine.TensorAdd(queries, Rows(block.Mlp2, Activation(Rows(block.Mlp1, queries)))));
            keys = Rows(block.Norm4, _engine.TensorAdd(keys,
                Attend(block.ImageToToken, kp, _engine.TensorAdd(queries, queryPositional), queries, tokenValidity)));
        }
        queries = Rows(FinalNorm, _engine.TensorAdd(queries,
            Attend(FinalAttention, _engine.TensorAdd(queries, queryPositional), _engine.TensorAdd(keys, keyPositional), keys)));

        var image = _engine.Reshape(_engine.TensorPermute(keys, new[] { 0, 2, 1 }), new[] { n, p, g, g });
        var up = Upscale1.Forward(image);
        if (UpscaleNorm is not null) up = ChannelNorm(UpscaleNorm, up);
        else if (UpscaleGroupScale is not null && UpscaleGroupShift is not null) up = GroupNormOne(UpscaleGroupScale, UpscaleGroupShift, up);
        up = Gelu(up);
        up = Gelu(Upscale2.Forward(up));                                                                    // [N, p/8, 4g, 4g]
        int side = 4 * g, low = p / 8;
        var weights = new Tensor<T>[m];
        for (int i = 0; i < m; i++)
        {
            var t = _engine.Reshape(_engine.TensorSlice(queries, new[] { 0, 1 + i, 0 }, new[] { n, 1, p }), new[] { n, p });
            var layers = Hypernetworks[i];
            t = Activation(layers[0].Forward(t));
            t = Activation(layers[1].Forward(t));
            weights[i] = _engine.Reshape(layers[2].Forward(t), new[] { n, 1, low });
        }
        var masks = _engine.Reshape(_engine.TensorMatMul(_engine.TensorConcatenate(weights, 1), _engine.Reshape(up, new[] { n, low, side * side })),
            new[] { n, m, side, side });
        var iou = _engine.Reshape(_engine.TensorSlice(queries, new[] { 0, 0, 0 }, new[] { n, 1, p }), new[] { n, p });
        for (int i = 0; i < IouHead.Length; i++)
        {
            iou = IouHead[i].Forward(iou);
            if (i < IouHead.Length - 1) iou = Activation(iou);
        }
        if (IouHead.Length == 0) iou = new Tensor<T>(new[] { n, m });
        if (hq is not null && hqFeatures is not null)
        {
            var (hqLogits, hqIou) = HighQualityMasks(hq, hqFeatures, queries, up, masks, iou, multimask, highQualityTokenOnly);
            return (hqLogits, hqIou, queries);
        }
        int first = multimask && !allMasks ? 1 : 0, count = allMasks ? m : multimask ? m - 1 : 1;
        return (_engine.TensorSlice(masks, new[] { 0, first, 0, 0 }, new[] { n, count, side, side }),
            _engine.TensorSlice(iou, new[] { 0, first }, new[] { n, count }), queries);
    }

    /// <summary>
    /// HQ-SAM's output (<c>MaskDecoderHQ.forward</c> with <c>hq_token_only=False</c>): the HQ token's MLP weights the
    /// refined mask features plus the fused early/final ViT features (<c>embedding_maskfeature(upscaled) +
    /// hq_features</c>); the HQ mask is added to SAM's mask, which is the first mask token's, or with
    /// <paramref name="multimask"/> the multimask token of highest predicted IoU (whose IoU is reported). With
    /// <paramref name="tokenOnly"/> the HQ mask is returned alone (<c>hq_token_only=True</c>, what sam-hq trains).
    /// </summary>
    private (Tensor<T> Logits, Tensor<T> Iou) HighQualityMasks(HighQualityParts hq, Tensor<T> hqFeatures, Tensor<T> queries,
        Tensor<T> upscaled, Tensor<T> masks, Tensor<T> iou, bool multimask, bool tokenOnly)
    {
        int n = masks.Shape[0], m = Configuration.MaskTokens, p = Configuration.PromptDim, low = upscaled.Shape[1], side = upscaled.Shape[2];
        var refined = hq.MaskFeature2.Forward(Gelu(ChannelNorm(hq.MaskFeatureNorm, hq.MaskFeature1.Forward(upscaled))));
        var features = _engine.TensorAdd(refined, _engine.TensorBroadcastTo(hqFeatures, new[] { n, low, side, side }));
        var t = _engine.Reshape(_engine.TensorSlice(queries, new[] { 0, 1 + m, 0 }, new[] { n, 1, p }), new[] { n, p });
        t = _engine.ReLU(hq.Mlp[0].Forward(t));
        t = _engine.ReLU(hq.Mlp[1].Forward(t));
        var weights = _engine.Reshape(hq.Mlp[2].Forward(t), new[] { n, 1, low });
        var hqMask = _engine.Reshape(_engine.TensorMatMul(weights, _engine.Reshape(features, new[] { n, low, side * side })), new[] { n, 1, side, side });
        var predicted = iou.Cast<double>().Contiguous().ToArray();
        var samMasks = new Tensor<T>[n];
        var samIou = new Tensor<T>[n];
        for (int i = 0; i < n; i++)
        {
            int chosen = 0;
            if (multimask)
            {
                // torch.max over the multimask IoU predictions (the first maximum on ties).
                chosen = 1;
                for (int k = 2; k < m; k++)
                    if (predicted[i * m + k] > predicted[i * m + chosen]) chosen = k;
            }
            samMasks[i] = _engine.TensorSlice(masks, new[] { i, chosen, 0, 0 }, new[] { 1, 1, side, side });
            samIou[i] = _engine.TensorSlice(iou, new[] { i, chosen }, new[] { 1, 1 });
        }
        var sam = n == 1 ? samMasks[0] : _engine.TensorConcatenate(samMasks, 0);
        var quality = n == 1 ? samIou[0] : _engine.TensorConcatenate(samIou, 0);
        return (tokenOnly ? hqMask : _engine.TensorAdd(sam, hqMask), quality);
    }

    /// <summary>The official <c>Sam.postprocess_masks</c>: bilinear to the encoder size, crop to the unpadded input,
    /// bilinear to the original size.</summary>
    public Tensor<T> Postprocess(Tensor<T> logits, int inputHeight, int inputWidth, int originalHeight, int originalWidth)
    {
        int s = Configuration.ImageSize;
        var x = SpatialResampling.Resize(_engine, logits, s, s);
        if (inputHeight != s || inputWidth != s)
            x = _engine.TensorSlice(x, new[] { 0, 0, 0, 0 }, new[] { x.Shape[0], x.Shape[1], inputHeight, inputWidth });
        return SpatialResampling.Resize(_engine, x, originalHeight, originalWidth);
    }

    /// <summary>The low-resolution logits resized straight to the original size, bilinearly (MedSAM's inference) or
    /// bicubically (EfficientSAM's <c>predict_masks</c>), for a model that resizes the whole image to the encoder square.</summary>
    public Tensor<T> PostprocessSquare(Tensor<T> logits, int originalHeight, int originalWidth, bool bicubic)
        => bicubic ? SpatialResampling.ResizeBicubic(_engine, logits, originalHeight, originalWidth)
            : SpatialResampling.Resize(_engine, logits, originalHeight, originalWidth);

    // ------------------------------------------------------------------ parameters

    /// <summary>
    /// Declares the prompt encoder's random Fourier matrix (<c>positional_encoding_gaussian_matrix</c>, a buffer, not a
    /// layer parameter) as model state, so a saved model's prompt and dense position encodings come back with it, whether
    /// the matrix was drawn from a seed or loaded from a checkpoint.
    /// </summary>
    /// <param name="state">The model's state registry.</param>
    /// <param name="network">The model's native network, or null for a model loaded from ONNX.</param>
    internal static void DeclareFourierMatrix(AiDotNet.Models.ModelStateRegistry<T> state, Func<SamNetwork<T>?> network)
        => state.DeclareDoubleVector("SamNetwork.FourierMatrix",
            () => network()?.FourierMatrix(),
            value =>
            {
                if (value is null) return;
                var target = network() ?? throw new InvalidOperationException(
                    "The saved model has a native SAM network but this instance has none; build it with the native constructor.");
                target.SetFourierMatrix(value);
            });

    /// <summary>The Fourier matrix <c>[2, PromptDim/2]</c>, row-major.</summary>
    private Vector<double> FourierMatrix()
    {
        int half = Configuration.PromptDim / 2;
        var values = new double[2 * half];
        for (int r = 0; r < 2; r++)
            for (int j = 0; j < half; j++) values[r * half + j] = _gaussian[r, j];
        return new Vector<double>(values);
    }

    /// <summary>Installs a Fourier matrix <c>[2, PromptDim/2]</c> (row-major) in both its host and tensor copies.</summary>
    private void SetFourierMatrix(Vector<double> values)
    {
        int half = Configuration.PromptDim / 2;
        if (values.Length != 2 * half)
            throw new InvalidOperationException(
                $"The saved Fourier matrix has {values.Length} values; this network's prompt width needs {2 * half}.");
        var flat = values.AsSpan().ToArray();
        _engine.TensorCopy(new Tensor<double>(flat, new[] { 2, half }).Cast<T>(), _gaussianTensor);
        for (int r = 0; r < 2; r++)
            for (int j = 0; j < half; j++) _gaussian[r, j] = flat[r * half + j];
        _densePositionalCache = null;
    }

    /// <summary>Loads an official state dict, given a reader of a named tensor of a given shape.</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => LoadTorchWeights(TorchTensorSource.From(read));

    /// <summary>
    /// Loads an official state dict straight from <paramref name="source"/> into the layers: <c>image_encoder.</c>
    /// (the encoder's own names), <c>prompt_encoder.</c> and <c>mask_decoder.</c> (SAM's names, or EfficientSAM's).
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        var c = Configuration;
        int p = c.PromptDim;
        bool efficient = Efficient;
        ImageEncoder.Load(source.WithPrefix("image_encoder."));
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> norm, string name)
            => TorchParameters.LayerNorm(_engine, norm, source, $"{name}.weight", $"{name}.bias");
        void Values(BiasFreeLinearLayer<T> holder, string name, int[] shape)
            => TorchParameters.Linear(holder, 1, shape.Aggregate(1, (a, b) => a * b), source, name, shape);
        void Conv(ConvolutionalLayer<T>? conv, string name, int[] shape)
            => TorchParameters.Conv2d(conv ?? throw new InvalidOperationException($"{name} is not built."), source, $"{name}.weight", shape, $"{name}.bias");
        void Attention(Attention a, string name, int downsample)
        {
            Linear(a.Query, $"{name}.q_proj", p, p / downsample);
            Linear(a.Key, $"{name}.k_proj", p, p / downsample);
            Linear(a.Value, $"{name}.v_proj", p, p / downsample);
            Linear(a.Output, $"{name}.out_proj", p / downsample, p);
        }
        // EfficientSAM's MLPBlock: Sequential(Linear, act) layers, then fc.
        string MlpLayer(string name, int i, int count) => efficient ? (i == count - 1 ? $"{name}.fc" : $"{name}.layers.{i}.0") : $"{name}.layers.{i}";

        var gaussian = source.Read("prompt_encoder.pe_layer.positional_encoding_gaussian_matrix", new[] { 2, p / 2 });
        _engine.TensorCopy(new Tensor<double>(gaussian, new[] { 2, p / 2 }).Cast<T>(), _gaussianTensor);
        for (int r = 0; r < 2; r++)
            for (int j = 0; j < p / 2; j++) _gaussian[r, j] = gaussian[r * (p / 2) + j];
        _densePositionalCache = null;
        if (efficient)
        {
            Values(NotAPoint, "prompt_encoder.invalid_points.weight", new[] { 1, p });
            Values(PointEmbeddings[0], "prompt_encoder.point_embeddings.weight", new[] { 1, p });
            Values(PointEmbeddings[1], "prompt_encoder.bbox_top_left_embeddings.weight", new[] { 1, p });
            Values(PointEmbeddings[2], "prompt_encoder.bbox_bottom_right_embeddings.weight", new[] { 1, p });
        }
        else
        {
            for (int i = 0; i < 4; i++) Values(PointEmbeddings[i], $"prompt_encoder.point_embeddings.{i}.weight", new[] { 1, p });
            Values(NotAPoint, "prompt_encoder.not_a_point_embed.weight", new[] { 1, p });
            Values(NoMask ?? throw new InvalidOperationException("The no-mask embedding is not built."), "prompt_encoder.no_mask_embed.weight", new[] { 1, p });
            int quarter = c.MaskInChannels / 4;
            Conv(MaskConv1, "prompt_encoder.mask_downscaling.0", new[] { quarter, 1, 2, 2 });
            Norm(MaskNorm1 ?? throw new InvalidOperationException("The mask prompt encoder is not built."), "prompt_encoder.mask_downscaling.1");
            Conv(MaskConv2, "prompt_encoder.mask_downscaling.3", new[] { c.MaskInChannels, quarter, 2, 2 });
            Norm(MaskNorm2 ?? throw new InvalidOperationException("The mask prompt encoder is not built."), "prompt_encoder.mask_downscaling.4");
            Conv(MaskConv3, "prompt_encoder.mask_downscaling.6", new[] { p, c.MaskInChannels, 1, 1 });
        }

        Values(IouToken, c.IouPrediction ? "mask_decoder.iou_token.weight" : "mask_decoder.label_token.weight", new[] { 1, p });
        Values(MaskTokenTable, "mask_decoder.mask_tokens.weight", new[] { c.MaskTokens, p });
        for (int i = 0; i < TwoWayBlocks.Count; i++)
        {
            var b = TwoWayBlocks[i];
            string n = $"mask_decoder.transformer.layers.{i}";
            Attention(b.SelfAttention, $"{n}.self_attn", 1);
            Norm(b.Norm1, $"{n}.norm1");
            Attention(b.TokenToImage, $"{n}.cross_attn_token_to_image", c.AttentionDownsample);
            Norm(b.Norm2, $"{n}.norm2");
            Linear(b.Mlp1, efficient ? $"{n}.mlp.layers.0.0" : $"{n}.mlp.lin1", p, c.DecoderMlp);
            Linear(b.Mlp2, efficient ? $"{n}.mlp.fc" : $"{n}.mlp.lin2", c.DecoderMlp, p);
            Norm(b.Norm3, $"{n}.norm3");
            Norm(b.Norm4, $"{n}.norm4");
            Attention(b.ImageToToken, $"{n}.cross_attn_image_to_token", c.AttentionDownsample);
        }
        Attention(FinalAttention, "mask_decoder.transformer.final_attn_token_to_image", c.AttentionDownsample);
        Norm(FinalNorm, "mask_decoder.transformer.norm_final_attn");
        if (efficient)
        {
            Upscale1.Load(source, "mask_decoder.final_output_upscaling_layers.0.0.weight", "mask_decoder.final_output_upscaling_layers.0.0.bias");
            Values(UpscaleGroupScale ?? throw new InvalidOperationException("The upscaling norm is not built."),
                "mask_decoder.final_output_upscaling_layers.0.1.weight", new[] { p / 4 });
            Values(UpscaleGroupShift ?? throw new InvalidOperationException("The upscaling norm is not built."),
                "mask_decoder.final_output_upscaling_layers.0.1.bias", new[] { p / 4 });
            Upscale2.Load(source, "mask_decoder.final_output_upscaling_layers.1.0.weight", "mask_decoder.final_output_upscaling_layers.1.0.bias");
        }
        else
        {
            Upscale1.Load(source, "mask_decoder.output_upscaling.0.weight", "mask_decoder.output_upscaling.0.bias");
            Norm(UpscaleNorm ?? throw new InvalidOperationException("The upscaling norm is not built."), "mask_decoder.output_upscaling.1");
            Upscale2.Load(source, "mask_decoder.output_upscaling.3.weight", "mask_decoder.output_upscaling.3.bias");
        }
        for (int i = 0; i < Hypernetworks.Count; i++)
        {
            string n = efficient ? $"mask_decoder.output_hypernetworks_mlps.{i}" : $"mask_decoder.output_hypernetworks_mlps.{i}.layers";
            Linear(Hypernetworks[i][0], efficient ? MlpLayer(n, 0, 3) : $"{n}.0", p, p);
            Linear(Hypernetworks[i][1], efficient ? MlpLayer(n, 1, 3) : $"{n}.1", p, p);
            Linear(Hypernetworks[i][2], efficient ? MlpLayer(n, 2, 3) : $"{n}.2", p, p / 8);
        }
        for (int i = 0; i < IouHead.Length; i++)
        {
            int inputs = i == 0 ? p : c.IouHidden, outputs = i == IouHead.Length - 1 ? c.MaskTokens : c.IouHidden;
            Linear(IouHead[i], MlpLayer("mask_decoder.iou_prediction_head", i, IouHead.Length), inputs, outputs);
        }
        if (HighQuality is { } hq)
        {
            const string d = "mask_decoder.";
            Values(hq.Token, $"{d}hf_token.weight", new[] { 1, p });
            Linear(hq.Mlp[0], $"{d}hf_mlp.layers.0", p, p);
            Linear(hq.Mlp[1], $"{d}hf_mlp.layers.1", p, p);
            Linear(hq.Mlp[2], $"{d}hf_mlp.layers.2", p, p / 8);
            hq.Compress1.Load(source, $"{d}compress_vit_feat.0.weight", $"{d}compress_vit_feat.0.bias");
            Norm(hq.CompressNorm, $"{d}compress_vit_feat.1");
            hq.Compress2.Load(source, $"{d}compress_vit_feat.3.weight", $"{d}compress_vit_feat.3.bias");
            hq.Embedding1.Load(source, $"{d}embedding_encoder.0.weight", $"{d}embedding_encoder.0.bias");
            Norm(hq.EmbeddingNorm, $"{d}embedding_encoder.1");
            hq.Embedding2.Load(source, $"{d}embedding_encoder.3.weight", $"{d}embedding_encoder.3.bias");
            Conv(hq.MaskFeature1, $"{d}embedding_maskfeature.0", new[] { p / 4, p / 8, 3, 3 });
            Norm(hq.MaskFeatureNorm, $"{d}embedding_maskfeature.1");
            Conv(hq.MaskFeature2, $"{d}embedding_maskfeature.3", new[] { p / 8, p / 4, 3, 3 });
        }
    }

    /// <summary>
    /// The official initialization: PyTorch's defaults for every convolution and linear layer (U(±1/√fan-in)),
    /// LayerNorm and BatchNorm scale 1 and shift 0 (BatchNorm statistics 0 and 1; the last BatchNorm of each MBConv and of
    /// each RepViT channel mixer scale 0, as <c>bn_weight_init=0</c> builds them), zero position, relative-position and
    /// attention-bias tables (as the builders construct them before loading a checkpoint), TinyViT's linear layers
    /// truncated N(0, 0.02²) with zero bias, EfficientSAM's two-way attention projections uniform in
    /// ±√(6/(dim + 3·inner)) with zero bias, N(0, 1) embeddings, and an N(0, 1) Fourier matrix.
    /// </summary>
    /// <param name="random">The draws' source.</param>
    /// <param name="observe">Receives each stored tensor's PyTorch name, shape and starting values (for tests).</param>
    public void InitializeLikeReference(Random random, Action<string, int[], double[]>? observe = null)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double TruncatedNormal(double std)
        {
            // timm's trunc_normal_(std): N(0, std²) cut to [−2, 2].
            while (true)
            {
                double v = Normal() * std;
                if (v >= -2 && v <= 2) return v;
            }
        }
        var c = Configuration;
        bool tinyViT = c.Encoder == SamEncoderKind.TinyViT;
        int fanIn = 1;
        LoadTorchWeights((name, shape) =>
        {
            var start = Start(name, shape);
            observe?.Invoke(name, shape, start);
            return start;
        });

        double[] Start(string name, int[] shape)
        {
            int count = shape.Aggregate(1, (x, y) => x * y);
            var values = new double[count];
            void Fill(double v) { for (int i = 0; i < count; i++) values[i] = v; }
            if (name.Contains(".bn."))
            {
                bool zeroScale = name.EndsWith(".bn.weight", StringComparison.Ordinal)
                    && (name.Contains(".conv3.bn.") && name.Contains("layers.0.blocks.") || name.Contains("channel_mixer.m.2.bn."));
                if (name.EndsWith(".bn.weight", StringComparison.Ordinal)) Fill(zeroScale ? 0.0 : 1.0);
                else if (name.EndsWith(".bn.running_var", StringComparison.Ordinal)) Fill(1.0);
                return values;
            }
            bool layerNorm = name.Contains(".norm") || name.Contains("norm_final_attn") || name.EndsWith("neck.1.weight") || name.EndsWith("neck.1.bias")
                || name.EndsWith("neck.3.weight") || name.EndsWith("neck.3.bias") || name.Contains("mask_downscaling.1.") || name.Contains("mask_downscaling.4.")
                || name.Contains("output_upscaling.1.") || name.Contains("final_output_upscaling_layers.0.1.")
                || name.Contains("compress_vit_feat.1.") || name.Contains("embedding_encoder.1.") || name.Contains("embedding_maskfeature.1.");
            if (layerNorm)
            {
                if (name.EndsWith(".weight", StringComparison.Ordinal)) Fill(1.0);
                return values;
            }
            if (name.Contains("pos_embed") || name.Contains("rel_pos") || name.Contains("attention_biases")) return values;
            if (shape.Length == 1 && (name.EndsWith(".weight", StringComparison.Ordinal) || name.EndsWith(".running_var", StringComparison.Ordinal)))
            {
                // Any other one-dimensional weight is a normalization's scale (OVSAM's CLIP BatchNorms, bn1..bn3).
                Fill(1.0);
                return values;
            }
            if (shape.Length == 1 && name.EndsWith(".running_mean", StringComparison.Ordinal)) return values;
            if (name.Contains("embed.weight") || name.Contains("embeddings.") || name.Contains("embeddings.weight") || name.Contains("invalid_points")
                || name.Contains(".iou_token.") || name.Contains(".label_token.") || name.Contains(".mask_tokens.") || name.Contains(".hf_token.")
                || name.Contains("gaussian_matrix"))
            {
                for (int i = 0; i < count; i++) values[i] = Normal();
                return values;
            }
            if (tinyViT && name.StartsWith("image_encoder.", StringComparison.Ordinal) && (shape.Length == 2 || (shape.Length == 1 && !name.Contains(".c."))))
            {
                // TinyViT._init_weights: linear weights trunc_normal_(std=0.02), biases 0.
                if (shape.Length == 2) for (int i = 0; i < count; i++) values[i] = TruncatedNormal(0.02);
                return values;
            }
            if (Efficient && (name.Contains("_attn") || name.Contains("cross_attn")) && name.Contains("mask_decoder.transformer."))
            {
                // AttentionForTwoWayAttentionBlock._reset_parameters: q, k, v uniform in ±√(6/(dim + 3·inner)), every bias 0.
                if (name.EndsWith(".bias", StringComparison.Ordinal)) return values;
                if (!name.Contains("out_proj"))
                {
                    double limit = Math.Sqrt(6.0 / (shape[1] + 3.0 * shape[0]));
                    for (int i = 0; i < count; i++) values[i] = (2 * random.NextDouble() - 1) * limit;
                    return values;
                }
            }
            if (name.EndsWith(".weight", StringComparison.Ordinal))
            {
                // PyTorch's fan-in: in·k·k for a convolution (in per group) and a linear layer's in; a transposed
                // convolution's weight is [in, out, k, k], so its fan-in is out·k·k.
                fanIn = shape.Length == 2 ? shape[1] : shape[1] * shape[2] * shape[3];
            }
            double bound = 1.0 / Math.Sqrt(fanIn);
            for (int i = 0; i < count; i++) values[i] = (2 * random.NextDouble() - 1) * bound;
            return values;
        }
    }
}
