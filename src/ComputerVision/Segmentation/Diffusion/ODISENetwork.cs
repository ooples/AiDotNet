using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Segmentation.Diffusion;

/// <summary>
/// The shape of ODISE (Xu et al., CVPR 2023; NVlabs/ODISE <c>configs/common/models/odise_with_label.py</c>). The
/// defaults are the paper's: Stable Diffusion v1.3 (VAE 128-wide, multipliers 1-2-4-4; U-Net 320-wide, multipliers
/// 1-2-4-4, two residual blocks per level, attention on the three finest levels with 8 heads and a 768-wide text
/// context) at 512x512 and timestep 0, the implicit captioner on CLIP ViT-L/14-336, 512-wide feature projections, and
/// Mask2Former's MSDeformAttn pixel decoder and 9-layer decoder (100 queries) with ODISE's pooled mask embedding and a
/// CLIP-text category head.
/// </summary>
internal sealed record ODISEConfiguration
{
    /// <summary>The side the diffusion backbone reads (ODISE: 512).</summary>
    public int ImageSize { get; init; } = 512;

    public int VaeBase { get; init; } = 128;

    public int[] VaeMultipliers { get; init; } = { 1, 2, 4, 4 };

    /// <summary>Residual blocks per VAE encoder level (the decoder has one more).</summary>
    public int VaeResBlocks { get; init; } = 2;

    public int LatentChannels { get; init; } = 4;

    public double VaeScaling { get; init; } = 0.18215;

    public int UNetBase { get; init; } = 320;

    public int[] UNetMultipliers { get; init; } = { 1, 2, 4, 4 };

    public int UNetResBlocks { get; init; } = 2;

    /// <summary>How many of the finest U-Net levels carry a spatial transformer (SD v1: levels 1, 2 and 4 of 8 -> 3).</summary>
    public int AttentionLevels { get; init; } = 3;

    public int UNetHeads { get; init; } = 8;

    /// <summary>The cross-attention context: SD's CLIP text width and token count.</summary>
    public int ContextDim { get; init; } = 768;

    public int ContextTokens { get; init; } = 77;

    /// <summary>The diffusion step (ODISE: <c>steps=(0,)</c>).</summary>
    public int Timestep { get; init; }

    /// <summary>LDM's linear schedule: <c>beta = linspace(sqrt(0.00085), sqrt(0.012), 1000)^2</c>.</summary>
    public double BetaStart { get; init; } = 0.00085;

    public double BetaEnd { get; init; } = 0.012;

    public int NoiseSeed { get; init; } = 42;

    /// <summary>The implicit captioner's frozen CLIP image tower (ViT-L/14 at 336).</summary>
    public ClipVisionConfiguration Clip { get; init; } = new();

    /// <summary>CLIP's joint embedding width (ViT-L/14: 768).</summary>
    public int ClipEmbedDim { get; init; } = 768;

    /// <summary>The width every diffusion feature is projected to (<c>projection_dim</c>).</summary>
    public int ProjectionDim { get; init; } = 512;

    /// <summary>Encoder taps (<c>encoder_block_indices</c>): the inputs of these VAE encoder residual blocks.</summary>
    public int[] EncoderTaps { get; init; } = { 5, 7 };

    /// <summary>U-Net taps (<c>unet_block_indices</c>): the inputs of these output blocks.</summary>
    public int[] UNetTaps { get; init; } = { 2, 5, 8, 11 };

    /// <summary>VAE decoder taps (<c>decoder_block_indices</c>): the inputs of these decoder residual blocks.</summary>
    public int[] DecoderTaps { get; init; } = { 2, 5 };

    /// <summary>Mask2Former's pixel decoder and transformer decoder (detectron2 defaults; no linear class head).</summary>
    public Mask2FormerNetworkConfiguration Decoder { get; init; } = new()
    {
        Queries = 100,
        LinearClassHead = false,
        Backbone = new MultiScaleBackboneConfiguration { Kind = MultiScaleBackboneKind.ConvNeXt, Widths = new[] { 512, 512, 512, 512 } },
    };

    /// <summary>The CLIP text width of the class embeddings (ViT-L/14: 768).</summary>
    public int TextDim { get; init; } = 768;

    /// <summary>The pooled mask embedding's temperature (<c>logit_scale = log(1 / 0.07)</c>).</summary>
    public double Temperature { get; init; } = 0.07;

    public int TimeDim => 4 * UNetBase;

    public int VaeStride => 1 << (VaeMultipliers.Length - 1);

    public int LatentSize => ImageSize / VaeStride;

    public int Bottleneck => ProjectionDim / 4;

    /// <summary>The four output strides <c>s2..s5</c>.</summary>
    public static readonly int[] Strides = { 4, 8, 16, 32 };

    /// <summary>Every tapped feature as (width, image stride clamped to [4, 32]), in ODISE's order: encoder, U-Net, decoder.</summary>
    public List<(int Channels, int Stride)> Taps()
    {
        var taps = new List<(int, int)>();
        int Clamp(int stride) => Math.Min(32, Math.Max(4, stride));
        foreach (int index in EncoderTaps)
        {
            int level = index / VaeResBlocks, block = index % VaeResBlocks;
            int channels = VaeBase * (block == 0 && level > 0 ? VaeMultipliers[level - 1] : VaeMultipliers[level]);
            taps.Add((channels, Clamp(1 << level)));
        }
        var unet = UNetOutputBlocks();
        foreach (int index in UNetTaps) taps.Add((unet[index].Input, Clamp(VaeStride << unet[index].Level)));
        int levels = VaeMultipliers.Length, per = VaeResBlocks + 1;
        foreach (int index in DecoderTaps)
        {
            int level = levels - 1 - index / per, block = index % per;
            int channels = VaeBase * (block == 0 && level < levels - 1 ? VaeMultipliers[level + 1] : VaeMultipliers[level]);
            taps.Add((channels, Clamp(VaeStride >> (index / per))));
        }
        return taps;
    }

    /// <summary>The U-Net output blocks: level, input width (upsampled path + skip) and output width.</summary>
    public List<(int Level, int Input, int Output)> UNetOutputBlocks()
    {
        int levels = UNetMultipliers.Length;
        var skips = new List<int> { UNetBase };
        for (int l = 0; l < levels; l++)
        {
            for (int i = 0; i < UNetResBlocks; i++) skips.Add(UNetBase * UNetMultipliers[l]);
            if (l < levels - 1) skips.Add(UNetBase * UNetMultipliers[l]);
        }
        var blocks = new List<(int, int, int)>();
        int h = UNetBase * UNetMultipliers[levels - 1];
        for (int l = levels - 1; l >= 0; l--)
        {
            int width = UNetBase * UNetMultipliers[l];
            for (int i = 0; i <= UNetResBlocks; i++)
            {
                int skip = skips[skips.Count - 1];
                skips.RemoveAt(skips.Count - 1);
                blocks.Add((l, h + skip, width));
                h = width;
            }
        }
        return blocks;
    }
}

/// <summary>
/// ODISE's network: the frozen text-to-image diffusion model as a feature extractor (VAE encoder, U-Net and VAE
/// decoder taps, ODISE's <c>LdmFeatureExtractor</c>), the implicit captioner that turns the frozen CLIP image
/// embedding into the U-Net's text and time conditioning, a d2 bottleneck projection per tap summed per stride
/// (<c>FeatureExtractorBackbone</c>), Mask2Former's pixel and transformer decoders, ODISE's <c>PooledMaskEmbed</c> and
/// its <c>CategoryEmbed</c> head (<c>text_proj</c> of the CLIP class-name embeddings plus a learned null embedding).
/// </summary>
/// <remarks>
/// The U-Net is assembled from the library's diffusion blocks (<see cref="DiffusionResBlock{T}"/>,
/// <see cref="UNetTransformer2DLayer{T}"/>, <see cref="UNetUpsample2DLayer{T}"/>) as LDM's <c>UNetModel</c>; only the
/// part the taps read is built (up to the input of the last tapped output block), and likewise the VAE decoder up to
/// its last tap. The diffusion model and CLIP stay frozen (<see cref="FrozenLayers"/>); gradients still flow through the
/// U-Net into the captioner, as ODISE's <c>set_requires_grad</c> lets them.
/// </remarks>
internal sealed class ODISENetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static readonly double[] ClipMean = { 0.48145466, 0.4578275, 0.40821073 };
    private static readonly double[] ClipStd = { 0.26862954, 0.26130258, 0.27577711 };

    private readonly IEngine _engine;
    private readonly double _signalScale;
    private readonly double _noiseScale;
    private readonly List<(int Channels, int Stride)> _taps;
    private readonly List<LayerBase<T>> _frozen = new();
    private Tensor<T>? _noise;

    internal sealed record Attention(GroupNormalizationLayer<T> Norm, ConvolutionalLayer<T> Query, ConvolutionalLayer<T> Key,
        ConvolutionalLayer<T> Value, ConvolutionalLayer<T> Output);

    internal sealed record Projection(ConvolutionalLayer<T> Conv1, GroupNormalizationLayer<T> Norm1, ConvolutionalLayer<T> Conv2,
        GroupNormalizationLayer<T> Norm2, ConvolutionalLayer<T> Conv3, GroupNormalizationLayer<T> Norm3,
        ConvolutionalLayer<T>? Shortcut, GroupNormalizationLayer<T>? ShortcutNorm);

    internal sealed record UNetBlock(DiffusionResBlock<T> Res, UNetTransformer2DLayer<T>? Transformer, LayerBase<T>? Resample);

    public ODISENetwork(IEngine engine, List<LayerBase<T>> layers, ODISEConfiguration configuration, Tensor<T> classEmbeddings,
        Random? trainingRandom = null)
    {
        Validate(configuration);
        _engine = engine;
        Configuration = configuration;
        var c = configuration;
        if (c.Decoder.Backbone.Channels.Any(ch => ch != c.ProjectionDim))
            throw new ArgumentException("The pixel decoder must read the four ProjectionDim-wide feature maps.", nameof(configuration));
        _taps = c.Taps();
        TLayer Frozen<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            _frozen.Add(layer);
            return layer;
        }
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        IActivationFunction<T> identity = new IdentityActivation<T>(), relu = new ReLUActivation<T>();
        ConvolutionalLayer<T> Conv(int i, int o, int k, int s = 1, int p = -1, bool bias = true) => ConvolutionalLayer<T>.WithInputDepth(
            i, o, k, s, p < 0 ? k / 2 : p, identity, biasMode: bias ? Enums.BiasMode.Auto : Enums.BiasMode.Never);
        GroupNormalizationLayer<T> VaeNorm(int ch) => new(32, ch, VAEResBlock<T>.GroupNormEpsilon);
        Attention VaeAttention(int ch) => new(Frozen(VaeNorm(ch)), Frozen(Conv(ch, ch, 1)), Frozen(Conv(ch, ch, 1)),
            Frozen(Conv(ch, ch, 1)), Frozen(Conv(ch, ch, 1)));

        // VAE encoder (LDM Encoder + quant_conv): conv_in, per level VaeResBlocks resnets and a pad-(0,1,0,1) stride-2
        // convolution, the middle (resnet, attention, resnet), GroupNorm + SiLU, conv_out to the moments, quant_conv.
        int levels = c.VaeMultipliers.Length, size = c.ImageSize, previous = c.VaeBase;
        EncoderIn = Frozen(Conv(3, c.VaeBase, 3));
        for (int l = 0; l < levels; l++)
        {
            int channels = c.VaeBase * c.VaeMultipliers[l];
            for (int i = 0; i < c.VaeResBlocks; i++)
            {
                EncoderBlocks.Add(Frozen(new VAEResBlock<T>(previous, channels, 32, size)));
                previous = channels;
            }
            if (l < levels - 1)
            {
                EncoderDownsamples.Add(Frozen(Conv(channels, channels, 3, 2, 0)));
                size /= 2;
            }
        }
        int top = previous;
        EncoderMid1 = Frozen(new VAEResBlock<T>(top, top, 32, size));
        EncoderMidAttention = VaeAttention(top);
        EncoderMid2 = Frozen(new VAEResBlock<T>(top, top, 32, size));
        EncoderNormOut = Frozen(VaeNorm(top));
        EncoderOut = Frozen(Conv(top, 2 * c.LatentChannels, 3));
        QuantConv = Frozen(Conv(2 * c.LatentChannels, 2 * c.LatentChannels, 1));

        // U-Net (LDM UNetModel): conv_in, the time MLP, input blocks, middle block and the output blocks up to the
        // last tap.
        int t = c.TimeDim, ulevels = c.UNetMultipliers.Length, latent = c.LatentSize;
        UNetIn = Frozen(Conv(c.LatentChannels, c.UNetBase, 3));
        TimeMlp1 = Frozen(new DenseLayer<T>(t, (IActivationFunction<T>)new SiLUActivation<T>()));
        TimeMlp2 = Frozen(new DenseLayer<T>(t, identity));
        UNetTransformer2DLayer<T>? Transformer(int level, int ch) => level < c.AttentionLevels
            ? Frozen(new UNetTransformer2DLayer<T>(ch, c.ContextDim, c.UNetHeads)) : null;
        int width = c.UNetBase, spatial = latent;
        for (int l = 0; l < ulevels; l++)
        {
            int ch = c.UNetBase * c.UNetMultipliers[l];
            for (int i = 0; i < c.UNetResBlocks; i++)
            {
                var res = Frozen(new DiffusionResBlock<T>(width, ch, spatial, t));
                InputBlocks.Add(new UNetBlock(res, Transformer(l, ch), null));
                width = ch;
            }
            if (l < ulevels - 1)
            {
                InputDownsamples.Add(Frozen(Conv(ch, ch, 3, 2, 1)));
                spatial /= 2;
            }
        }
        MidRes1 = Frozen(new DiffusionResBlock<T>(width, width, spatial, t));
        MidTransformer = Frozen(new UNetTransformer2DLayer<T>(width, c.ContextDim, c.UNetHeads));
        MidRes2 = Frozen(new DiffusionResBlock<T>(width, width, spatial, t));
        var outputs = c.UNetOutputBlocks();
        int lastUNetTap = c.UNetTaps.Max();
        for (int k = 0; k < lastUNetTap; k++)
        {
            var (level, input, output) = outputs[k];
            int levelSize = latent >> level;
            var res = Frozen(new DiffusionResBlock<T>(input, output, levelSize, t));
            var transformer = Transformer(level, output);
            bool upsample = k % (c.UNetResBlocks + 1) == c.UNetResBlocks && level > 0;
            OutputBlocks.Add(new UNetBlock(res, transformer, upsample ? Frozen(new UNetUpsample2DLayer<T>(output)) : null));
        }

        // VAE decoder (LDM Decoder after post_quant_conv) up to its last tap: conv_in, the middle, then per level (finest
        // last) VaeResBlocks + 1 resnets and a nearest-2x + 3x3 upsample.
        PostQuantConv = Frozen(Conv(c.LatentChannels, c.LatentChannels, 1));
        DecoderIn = Frozen(Conv(c.LatentChannels, top, 3));
        DecoderMid1 = Frozen(new VAEResBlock<T>(top, top, 32, latent));
        DecoderMidAttention = VaeAttention(top);
        DecoderMid2 = Frozen(new VAEResBlock<T>(top, top, 32, latent));
        int per = c.VaeResBlocks + 1, lastDecoderTap = c.DecoderTaps.Max(), decoderWidth = top, decoderSize = latent;
        for (int k = 0; k < lastDecoderTap; k++)
        {
            int level = levels - 1 - k / per, ch = c.VaeBase * c.VaeMultipliers[level];
            var res = Frozen(new VAEResBlock<T>(decoderWidth, ch, 32, decoderSize));
            decoderWidth = ch;
            bool upsample = k % per == per - 1 && level > 0;
            if (upsample) decoderSize *= 2;
            DecoderBlocks.Add((res, upsample ? Frozen(new UNetUpsample2DLayer<T>(ch)) : null));
        }

        // The implicit captioner's frozen CLIP image tower and its visual projection.
        ClipLayers = new List<LayerBase<T>>();
        Clip = new ClipVisionNetwork<T>(engine, ClipLayers, c.Clip);
        foreach (var layer in ClipLayers) Frozen(layer);
        ClipProjection = Frozen(new BiasFreeLinearLayer<T>(c.Clip.Hidden, c.ClipEmbedDim));

        // The implicit captioner (LdmImplicitCaptionerExtractor): PositionalLinear projections of the image embedding
        // into the text context (77 tokens) and the time embedding, each gated by tanh of a zero-initialized alpha.
        CaptionProjection = Own(new DenseLayer<T>(c.ContextDim, identity));
        CaptionPosition = Own(new BiasFreeLinearLayer<T>(1, c.ContextTokens * c.ContextDim));
        CaptionAlpha = Own(new BiasFreeLinearLayer<T>(1, c.ContextTokens * c.ContextDim));
        TimeProjection = Own(new DenseLayer<T>(t, identity));
        TimePosition = Own(new BiasFreeLinearLayer<T>(1, t));
        TimeAlpha = Own(new BiasFreeLinearLayer<T>(1, t));

        // FeatureExtractorBackbone: one d2 BottleneckBlock (GN) per tap.
        int p = c.ProjectionDim, q = c.Bottleneck;
        GroupNormalizationLayer<T> Gn(int ch) => Own(new GroupNormalizationLayer<T>(32, ch, 1e-5));
        foreach (var (channels, _) in _taps)
            Projections.Add(new Projection(Own(Conv(channels, q, 1, bias: false)), Gn(q), Own(Conv(q, q, 3, bias: false)), Gn(q),
                Own(Conv(q, p, 1, bias: false)), Gn(p), channels != p ? Own(Conv(channels, p, 1, bias: false)) : null,
                channels != p ? Gn(p) : null));

        // Mask2Former on the four 512-wide strides, then ODISE's heads.
        Mask2Former = new Mask2FormerNetwork<T>(engine, layers, c.Decoder, new Backbone(this, c.Decoder.Backbone.Channels.ToArray()),
            trainingRandom);
        int d = c.Decoder.Dim;
        PoolNorm = Own(new LayerNormalizationLayer<T>(d));
        PoolProjection = Own(new DenseLayer<T>(d, identity));
        EmbedNorm = Own(new LayerNormalizationLayer<T>(d));
        Embed1 = Own(new DenseLayer<T>(d, relu));
        Embed2 = Own(new DenseLayer<T>(d, relu));
        Embed3 = Own(new DenseLayer<T>(d, identity));
        LogitScale = Own(new BiasFreeLinearLayer<T>(1, 1));
        TextProjection = Own(new DenseLayer<T>(d, identity));
        NullEmbedding = Own(new BiasFreeLinearLayer<T>(1, c.TextDim));
        ClassEmbeddings = classEmbeddings;

        double alphaBar = 1.0;
        int steps = 1000;
        for (int i = 0; i <= c.Timestep; i++)
        {
            double sqrt = Math.Sqrt(c.BetaStart) + (Math.Sqrt(c.BetaEnd) - Math.Sqrt(c.BetaStart)) * i / (steps - 1);
            alphaBar *= 1 - sqrt * sqrt;
        }
        _signalScale = Math.Sqrt(alphaBar);
        _noiseScale = Math.Sqrt(1 - alphaBar);
        _unconditionalContext = new Tensor<T>(new[] { 1, c.ContextTokens, c.ContextDim });
    }

    private sealed class Backbone : IMultiScaleBackbone<T>
    {
        private readonly ODISENetwork<T> _network;

        public Backbone(ODISENetwork<T> network, int[] channels)
        {
            _network = network;
            Channels = channels;
        }

        public IReadOnlyList<int> Channels { get; }

        public List<Tensor<T>> Forward(Tensor<T> image) => _network.Features(image);
    }

    public ODISEConfiguration Configuration { get; }

    public ConvolutionalLayer<T> EncoderIn { get; }
    public List<VAEResBlock<T>> EncoderBlocks { get; } = new();
    public List<ConvolutionalLayer<T>> EncoderDownsamples { get; } = new();
    public VAEResBlock<T> EncoderMid1 { get; }
    public Attention EncoderMidAttention { get; }
    public VAEResBlock<T> EncoderMid2 { get; }
    public GroupNormalizationLayer<T> EncoderNormOut { get; }
    public ConvolutionalLayer<T> EncoderOut { get; }
    public ConvolutionalLayer<T> QuantConv { get; }
    public ConvolutionalLayer<T> UNetIn { get; }
    public DenseLayer<T> TimeMlp1 { get; }
    public DenseLayer<T> TimeMlp2 { get; }
    public List<UNetBlock> InputBlocks { get; } = new();
    public List<ConvolutionalLayer<T>> InputDownsamples { get; } = new();
    public DiffusionResBlock<T> MidRes1 { get; }
    public UNetTransformer2DLayer<T> MidTransformer { get; }
    public DiffusionResBlock<T> MidRes2 { get; }
    public List<UNetBlock> OutputBlocks { get; } = new();
    public ConvolutionalLayer<T> PostQuantConv { get; }
    public ConvolutionalLayer<T> DecoderIn { get; }
    public VAEResBlock<T> DecoderMid1 { get; }
    public Attention DecoderMidAttention { get; }
    public VAEResBlock<T> DecoderMid2 { get; }
    public List<(VAEResBlock<T> Res, UNetUpsample2DLayer<T>? Upsample)> DecoderBlocks { get; } = new();
    public List<LayerBase<T>> ClipLayers { get; }
    public ClipVisionNetwork<T> Clip { get; }
    public BiasFreeLinearLayer<T> ClipProjection { get; }
    public DenseLayer<T> CaptionProjection { get; }
    public BiasFreeLinearLayer<T> CaptionPosition { get; }
    public BiasFreeLinearLayer<T> CaptionAlpha { get; }
    public DenseLayer<T> TimeProjection { get; }
    public BiasFreeLinearLayer<T> TimePosition { get; }
    public BiasFreeLinearLayer<T> TimeAlpha { get; }
    public List<Projection> Projections { get; } = new();
    public Mask2FormerNetwork<T> Mask2Former { get; }
    public LayerNormalizationLayer<T> PoolNorm { get; }
    public DenseLayer<T> PoolProjection { get; }
    public LayerNormalizationLayer<T> EmbedNorm { get; }
    public DenseLayer<T> Embed1 { get; }
    public DenseLayer<T> Embed2 { get; }
    public DenseLayer<T> Embed3 { get; }
    public BiasFreeLinearLayer<T> LogitScale { get; }
    public DenseLayer<T> TextProjection { get; }
    public BiasFreeLinearLayer<T> NullEmbedding { get; }

    /// <summary>The frozen diffusion model and CLIP image tower.</summary>
    public IReadOnlyList<LayerBase<T>> FrozenLayers => _frozen;

    /// <summary>
    /// The class embeddings <c>[K, TextDim]</c>: CLIP's text embeddings of the class names when a text encoder is given,
    /// otherwise a fixed set.
    /// </summary>
    public Tensor<T> ClassEmbeddings { get; set; }

    /// <summary>
    /// SD's CLIP text encoding of the empty prompt <c>[1, ContextTokens, ContextDim]</c> (<c>uncond_inputs</c>), a
    /// constant of the released text encoder held as model state (saved and restored with the model). It is zeros
    /// until set, an explicit approximation: the library's text encoders give one pooled embedding per text, not SD's
    /// per-token hidden states, so the encoding is loaded with the released weights rather than computed here.
    /// </summary>
    public Tensor<T> UnconditionalContext
    {
        get => _unconditionalContext;
        set
        {
            if (value is null) throw new ArgumentNullException(nameof(value));
            var c = Configuration;
            if (value.Rank != 3 || value.Shape[0] != 1 || value.Shape[1] != c.ContextTokens || value.Shape[2] != c.ContextDim)
                throw new ArgumentException(
                    $"The unconditional context must be [1, {c.ContextTokens}, {c.ContextDim}]; got [{string.Join(", ", value.Shape.ToArray())}].",
                    nameof(value));
            _unconditionalContext = value;
        }
    }

    private Tensor<T> _unconditionalContext;

    /// <summary>Zero-initializes the captioner gates and sets the logit scale to <c>log(1 / temperature)</c>.</summary>
    public void Initialize()
    {
        CaptionAlpha.SetParameters(new Vector<T>((int)CaptionAlpha.ParameterCount));
        TimeAlpha.SetParameters(new Vector<T>((int)TimeAlpha.ParameterCount));
        LogitScale.SetParameters(new Vector<T>(new[] { NumOps.FromDouble(Math.Log(1.0 / Configuration.Temperature)) }));
    }

    private static void Validate(ODISEConfiguration c)
    {
        if (c.VaeMultipliers.Length < 2 || c.UNetMultipliers.Length < 2) throw new ArgumentException("ODISE needs at least two VAE and U-Net levels.");
        if (c.VaeBase % 32 != 0 || c.UNetBase % 32 != 0 || c.ProjectionDim % 128 != 0)
            throw new ArgumentException("The VAE and U-Net widths must be multiples of 32 and the projection width a multiple of 128 (GroupNorm).");
        if (c.ImageSize % (c.VaeStride << (c.UNetMultipliers.Length - 1)) != 0)
            throw new ArgumentException("The image side must divide by the VAE and U-Net strides.");
        if (c.Clip.ImageSize % c.Clip.PatchSize != 0) throw new ArgumentException("The CLIP side must divide by its patch side.");
        int unetBlocks = c.UNetMultipliers.Length * (c.UNetResBlocks + 1);
        if (c.UNetTaps.Length == 0 || c.UNetTaps.Any(i => i < 0 || i >= unetBlocks))
            throw new ArgumentException($"The U-Net taps must index its {unetBlocks} output blocks.");
        if (c.EncoderTaps.Any(i => i < 0 || i >= c.VaeMultipliers.Length * c.VaeResBlocks))
            throw new ArgumentException("The encoder taps must index the VAE encoder's residual blocks.");
        if (c.DecoderTaps.Length == 0 || c.DecoderTaps.Any(i => i < 0 || i >= c.VaeMultipliers.Length * (c.VaeResBlocks + 1)))
            throw new ArgumentException("The decoder taps must index the VAE decoder's residual blocks.");
        if (c.Timestep < 0 || c.Timestep > 999) throw new ArgumentException("The timestep must lie in [0, 999].");
        var strides = c.Taps().Select(tap => tap.Stride).Distinct().ToList();
        if (ODISEConfiguration.Strides.Any(s => !strides.Contains(s)))
            throw new ArgumentException("The taps must cover the strides 4, 8, 16 and 32.");
    }

    private Tensor<T> Rows(ILayer<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    private static Tensor<T> One() => new(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }));

    private Tensor<T> Values(BiasFreeLinearLayer<T> holder) => holder.Forward(One());

    private Tensor<T> AttentionForward(Attention a, Tensor<T> x)
    {
        int b = x.Shape[0], ch = x.Shape[1], n = x.Shape[2] * x.Shape[3];
        var flat = new[] { b, ch, n };
        var normalized = a.Norm.Forward(x);
        var query = _engine.Reshape(a.Query.Forward(normalized), flat);
        var key = _engine.Reshape(a.Key.Forward(normalized), flat);
        var value = _engine.Reshape(a.Value.Forward(normalized), flat);
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(_engine.TensorPermute(query, new[] { 0, 2, 1 }), key),
            NumOps.FromDouble(1.0 / Math.Sqrt(ch)));
        var attended = _engine.BatchMatMul(value, _engine.TensorPermute(_engine.Softmax(scores, 2), new[] { 0, 2, 1 }));
        return _engine.TensorAdd(x, a.Output.Forward(_engine.Reshape(attended, x.Shape.ToArray())));
    }

    /// <summary>The frozen CLIP image embedding <c>[B, ClipEmbedDim]</c> of images in [0, 1].</summary>
    public Tensor<T> ImageEmbedding(Tensor<T> images)
    {
        int side = Configuration.Clip.ImageSize;
        var x = images.Shape[2] == side && images.Shape[3] == side
            ? images : _engine.Interpolate(images, new[] { side, side }, InterpolateMode.Bilinear, false);
        var mean = new Tensor<double>(ClipMean, new[] { 1, 3, 1, 1 }).Cast<T>();
        var scale = new Tensor<double>(ClipStd.Select(s => 1.0 / s).ToArray(), new[] { 1, 3, 1, 1 }).Cast<T>();
        x = _engine.TensorMultiply(_engine.TensorSubtract(x, _engine.TensorBroadcastTo(mean, x.Shape.ToArray())),
            _engine.TensorBroadcastTo(scale, x.Shape.ToArray()));
        var states = Clip.Forward(x);
        var last = states[states.Count - 1];
        int b = last.Shape[0], hidden = last.Shape[2];
        var cls = _engine.Reshape(_engine.TensorSlice(last, new[] { 0, 0, 0 }, new[] { b, 1, hidden }), new[] { b, hidden });
        return ClipProjection.Forward(Clip.PostNorm.Forward(cls));
    }

    /// <summary>The captioner's U-Net context <c>[B, 77, 768]</c> and time-embedding addition <c>[B, TimeDim]</c>.</summary>
    public (Tensor<T> Context, Tensor<T> TimeAddition) Caption(Tensor<T> embedding)
    {
        var c = Configuration;
        int b = embedding.Shape[0], n = c.ContextTokens, w = c.ContextDim, t = c.TimeDim;
        var prefix = _engine.TensorAdd(
            _engine.TensorBroadcastTo(_engine.Reshape(CaptionProjection.Forward(embedding), new[] { b, 1, w }), new[] { b, n, w }),
            _engine.TensorBroadcastTo(_engine.Reshape(Values(CaptionPosition), new[] { 1, n, w }), new[] { b, n, w }));
        var gate = _engine.TensorBroadcastTo(_engine.Reshape(_engine.Tanh(Values(CaptionAlpha)), new[] { 1, n, w }), new[] { b, n, w });
        var context = _engine.TensorAdd(_engine.TensorBroadcastTo(UnconditionalContext, new[] { b, n, w }), _engine.TensorMultiply(gate, prefix));
        var time = _engine.TensorAdd(TimeProjection.Forward(embedding), _engine.TensorBroadcastTo(Values(TimePosition), new[] { b, t }));
        var timeAddition = _engine.TensorMultiply(_engine.TensorBroadcastTo(_engine.Tanh(Values(TimeAlpha)), new[] { b, t }), time);
        return (context, timeAddition);
    }

    /// <summary>The VAE encoder's taps and the scaled latent mean.</summary>
    private (List<Tensor<T>> Taps, Tensor<T> Latent) Encode(Tensor<T> x)
    {
        var c = Configuration;
        var taps = new List<Tensor<T>>();
        var h = EncoderIn.Forward(x);
        int block = 0;
        for (int l = 0; l < c.VaeMultipliers.Length; l++)
        {
            for (int i = 0; i < c.VaeResBlocks; i++, block++)
            {
                if (c.EncoderTaps.Contains(block)) taps.Add(h);
                h = EncoderBlocks[block].Forward(h);
            }
            if (l < c.VaeMultipliers.Length - 1)
                h = EncoderDownsamples[l].Forward(_engine.PadNd(h, new[] { 0, 1, 0, 1 }, AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero));
        }
        h = EncoderMid2.Forward(AttentionForward(EncoderMidAttention, EncoderMid1.Forward(h)));
        h = _engine.Swish(EncoderNormOut.Forward(h));
        var moments = QuantConv.Forward(EncoderOut.Forward(h));
        int b = moments.Shape[0], s = moments.Shape[2], z = c.LatentChannels;
        var mean = _engine.TensorSlice(moments, new[] { 0, 0, 0, 0 }, new[] { b, z, s, moments.Shape[3] });
        // Ordered by tap index (the order ODISE lists the features in).
        var ordered = c.EncoderTaps.Select((index, k) => (index, k)).OrderBy(e => e.index).Select(e => e.k).ToArray();
        var result = new Tensor<T>[taps.Count];
        for (int k = 0; k < ordered.Length; k++) result[ordered[k]] = taps[k];
        return (result.ToList(), _engine.TensorMultiplyScalar(mean, NumOps.FromDouble(c.VaeScaling)));
    }

    private List<Tensor<T>> UNetTaps(Tensor<T> latent, Tensor<T> context, Tensor<T> timeAddition)
    {
        var c = Configuration;
        int b = latent.Shape[0];
        var steps = new Tensor<double>(new double[] { c.Timestep }, new[] { 1 }).Cast<T>();
        var time = TimeMlp2.Forward(TimeMlp1.Forward(SdxlAddConditions<T>.FourierEmbed(steps, c.UNetBase)));
        var embedding = _engine.TensorAdd(_engine.TensorBroadcastTo(time, new[] { b, c.TimeDim }), timeAddition);

        var h = UNetIn.Forward(latent);
        var skips = new List<Tensor<T>> { h };
        int block = 0;
        for (int l = 0; l < c.UNetMultipliers.Length; l++)
        {
            for (int i = 0; i < c.UNetResBlocks; i++, block++)
            {
                var entry = InputBlocks[block];
                h = entry.Res.Forward(h, embedding);
                if (entry.Transformer is not null) h = entry.Transformer.Forward(h, context);
                skips.Add(h);
            }
            if (l < c.UNetMultipliers.Length - 1)
            {
                h = InputDownsamples[l].Forward(h);
                skips.Add(h);
            }
        }
        h = MidRes2.Forward(MidTransformer.Forward(MidRes1.Forward(h, embedding), context), embedding);

        var taps = new Tensor<T>[c.UNetTaps.Length];
        int last = c.UNetTaps.Max();
        for (int k = 0; k <= last; k++)
        {
            var skip = skips[skips.Count - 1];
            skips.RemoveAt(skips.Count - 1);
            h = _engine.TensorConcatenate(new[] { h, skip }, 1);
            int position = Array.IndexOf(c.UNetTaps, k);
            if (position >= 0) taps[position] = h;
            if (k == last) break;
            var entry = OutputBlocks[k];
            h = entry.Res.Forward(h, embedding);
            if (entry.Transformer is not null) h = entry.Transformer.Forward(h, context);
            if (entry.Resample is not null) h = entry.Resample.Forward(h);
        }
        return taps.ToList();
    }

    private List<Tensor<T>> DecoderTaps(Tensor<T> latent)
    {
        var c = Configuration;
        var z = PostQuantConv.Forward(_engine.TensorMultiplyScalar(latent, NumOps.FromDouble(1.0 / c.VaeScaling)));
        var h = DecoderMid2.Forward(AttentionForward(DecoderMidAttention, DecoderMid1.Forward(DecoderIn.Forward(z))));
        var taps = new Tensor<T>[c.DecoderTaps.Length];
        int last = c.DecoderTaps.Max();
        for (int k = 0; k <= last; k++)
        {
            int position = Array.IndexOf(c.DecoderTaps, k);
            if (position >= 0) taps[position] = h;
            if (k == last) break;
            var (res, upsample) = DecoderBlocks[k];
            h = res.Forward(h);
            if (upsample is not null) h = upsample.Forward(h);
        }
        return taps.ToList();
    }

    /// <summary>
    /// The backbone features <c>s2..s5</c> <c>[B, ProjectionDim, S/s, S/s]</c> of images in [0, 1] at the backbone side
    /// <c>S</c>: every tap resized (nearest) to its stride, projected, and the projections of a stride summed.
    /// </summary>
    public List<Tensor<T>> Features(Tensor<T> images)
    {
        var c = Configuration;
        int side = c.ImageSize;
        var x = images.Shape[2] == side && images.Shape[3] == side
            ? images : _engine.Interpolate(images, new[] { side, side }, InterpolateMode.Bilinear, false);
        x = _engine.TensorAddScalar(_engine.TensorMultiplyScalar(x, NumOps.FromDouble(2)), NumOps.FromDouble(-1));

        Tensor<T> embedding;
        List<Tensor<T>> encoderTaps, decoderTaps;
        Tensor<T> latent;
        using (new NoGradScope<T>())
        {
            embedding = ImageEmbedding(images);
            (encoderTaps, latent) = Encode(x);
            decoderTaps = DecoderTaps(latent);
        }
        if (_noise is null)
        {
            // Cached across calls: owned storage, never the arena scratch a prediction disposes when it returns.
            using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
            _noise = Noise();
        }
        var noise = _engine.TensorBroadcastTo(_noise, latent.Shape.ToArray());
        var noisy = _engine.TensorAdd(_engine.TensorMultiplyScalar(latent, NumOps.FromDouble(_signalScale)),
            _engine.TensorMultiplyScalar(noise, NumOps.FromDouble(_noiseScale)));
        var (context, timeAddition) = Caption(embedding);
        var unetTaps = UNetTaps(noisy, context, timeAddition);

        var features = encoderTaps.Concat(unetTaps).Concat(decoderTaps).ToList();
        var outputs = new Tensor<T>?[4];
        for (int i = 0; i < features.Count; i++)
        {
            int stride = _taps[i].Stride, target = side / stride;
            var f = features[i];
            if (f.Shape[2] != target || f.Shape[3] != target)
                f = _engine.Interpolate(f, new[] { target, target }, InterpolateMode.Nearest, false);
            var projected = Project(Projections[i], f);
            int slot = Array.IndexOf(ODISEConfiguration.Strides, stride);
            outputs[slot] = outputs[slot] is null ? projected : _engine.TensorAdd(outputs[slot]!, projected);
        }
        return outputs.Select(o => o!).ToList();
    }

    private Tensor<T> Project(Projection p, Tensor<T> x)
    {
        var y = _engine.ReLU(p.Norm1.Forward(p.Conv1.Forward(x)));
        y = _engine.ReLU(p.Norm2.Forward(p.Conv2.Forward(y)));
        y = p.Norm3.Forward(p.Conv3.Forward(y));
        var shortcut = p.Shortcut is null ? x : p.ShortcutNorm!.Forward(p.Shortcut.Forward(x));
        return _engine.ReLU(_engine.TensorAdd(y, shortcut));
    }

    private Tensor<T> Noise()
    {
        var c = Configuration;
        var noise = new Tensor<T>(new[] { 1, c.LatentChannels, c.LatentSize, c.LatentSize });
        SeededNoiseTensors.WriteStandardNormalPairs(noise.AsWritableSpan(), AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(c.NoiseSeed));
        return noise;
    }

    /// <summary>
    /// The predictions (initial queries, then one per decoder layer) with ODISE's class logits
    /// <c>[B, N, K + 1]</c>: <c>logit_scale</c> times the cosine similarity of the pooled mask embedding to the projected
    /// class embeddings, then to the null embedding.
    /// </summary>
    /// <param name="images">Images in [0, 1] <c>[B, 3, H, W]</c>.</param>
    /// <param name="classEmbeddings">Text embeddings <c>[K, TextDim]</c> of the categories to classify against (ODISE's
    /// open-vocabulary inference), or null for <see cref="ClassEmbeddings"/>.</param>
    public IReadOnlyList<Mask2FormerPrediction<T>> Forward(Tensor<T> images, Tensor<T>? classEmbeddings = null)
    {
        var categories = classEmbeddings ?? ClassEmbeddings;
        if (categories.Rank != 2 || categories.Shape[1] != Configuration.TextDim)
            throw new ArgumentException($"The class embeddings must be [K, {Configuration.TextDim}].", nameof(classEmbeddings));
        var (maskFeatures, levels) = Mask2Former.Encode(images);
        int b = maskFeatures.Shape[0], d = maskFeatures.Shape[1], hw = maskFeatures.Shape[2] * maskFeatures.Shape[3];
        var pixels = _engine.TensorPermute(_engine.Reshape(maskFeatures, new[] { b, d, hw }), new[] { 0, 2, 1 }); // [B, HW, D]
        var text = TextProjection.Forward(_engine.TensorConcatenate(new[] { categories, Values(NullEmbedding) }, 0));
        var normalizedText = _engine.TensorTranspose(MaskClassificationOps.NormalizeAxis(text, 1));            // [D, K + 1]
        var scale = _engine.TensorExp(Values(LogitScale));
        return Mask2Former.Decode(maskFeatures, levels).Select(prediction => Classify(prediction, pixels, normalizedText, scale)).ToList();
    }

    private Mask2FormerPrediction<T> Classify(Mask2FormerPrediction<T> prediction, Tensor<T> pixels, Tensor<T> text, Tensor<T> scale)
    {
        // MaskPooling (hard, threshold 0.5 on the detached sigmoid) of the mask features.
        var detached = _engine.StopGradient(prediction.MaskLogits);
        var binary = _engine.TensorGreaterThan(detached, Tensor<T>.CreateDefault(detached.Shape.ToArray(), NumOps.Zero));
        var area = _engine.TensorAddScalar(_engine.ReduceSum(binary, new[] { 2 }, true), NumOps.FromDouble(1e-8));
        var pooled = _engine.TensorMatMul(_engine.TensorDivide(binary, _engine.TensorBroadcastTo(area, binary.Shape.ToArray())), pixels);
        var x = _engine.TensorAdd(Rows(PoolProjection, Rows(PoolNorm, pooled)), prediction.Queries);
        var embedding = Rows(Embed3, Rows(Embed2, Rows(Embed1, Rows(EmbedNorm, x))));
        var similarity = _engine.TensorMatMul(MaskClassificationOps.NormalizeAxis(embedding, 2), text);      // [B, N, K + 1]
        // logit_scale.exp() clamped at 100.
        var clamped = _engine.TensorMin(scale, Tensor<T>.CreateDefault(scale.Shape.ToArray(), NumOps.FromDouble(100)));
        var logits = _engine.TensorMultiply(similarity, _engine.TensorBroadcastTo(_engine.Reshape(clamped, new[] { 1, 1, 1 }), similarity.Shape.ToArray()));
        return prediction.WithClassLogits(logits);
    }

    // ---- Parameter counts, mirroring the construction ----

    /// <summary>The VAE encoder with <c>quant_conv</c> (SD: 34,163,664).</summary>
    internal static long VaeEncoderParameterCount(ODISEConfiguration c)
    {
        long total = 3L * c.VaeBase * 9 + c.VaeBase, previous = c.VaeBase;
        for (int l = 0; l < c.VaeMultipliers.Length; l++)
        {
            long ch = (long)c.VaeBase * c.VaeMultipliers[l];
            for (int r = 0; r < c.VaeResBlocks; r++)
            {
                total += VaeRes(previous, ch);
                previous = ch;
            }
            if (l < c.VaeMultipliers.Length - 1) total += 9 * ch * ch + ch;
        }
        long z2 = 2L * c.LatentChannels;
        return total + 2 * VaeRes(previous, previous) + VaeAttention(previous) + 2 * previous + 9 * previous * z2 + z2 + z2 * z2 + z2;
    }

    private static long VaeRes(long i, long o) => 2 * i + 9 * i * o + o + 2 * o + 9 * o * o + o + (i != o ? i * o + o : 0);

    private static long VaeAttention(long ch) => 2 * ch + 4 * (ch * ch + ch);

    /// <summary>The VAE decoder through its last tap, <c>post_quant_conv</c> included.</summary>
    internal static long VaeDecoderParameterCount(ODISEConfiguration c)
    {
        long z = c.LatentChannels, top = (long)c.VaeBase * c.VaeMultipliers[^1];
        long total = z * z + z + 9 * z * top + top + 2 * VaeRes(top, top) + VaeAttention(top);
        int per = c.VaeResBlocks + 1, levels = c.VaeMultipliers.Length;
        long width = top;
        for (int k = 0; k < c.DecoderTaps.Max(); k++)
        {
            int level = levels - 1 - k / per;
            long ch = (long)c.VaeBase * c.VaeMultipliers[level];
            total += VaeRes(width, ch);
            width = ch;
            if (k % per == per - 1 && level > 0) total += 9 * ch * ch + ch;
        }
        return total;
    }

    /// <summary>The whole SD VAE (encoder, decoder with its three-resnet levels, norm_out and conv_out; SD: 83,653,863).</summary>
    internal static long FullVaeParameterCount(ODISEConfiguration c)
    {
        long z = c.LatentChannels, top = (long)c.VaeBase * c.VaeMultipliers[^1];
        long total = VaeEncoderParameterCount(c) + z * z + z + 9 * z * top + top + 2 * VaeRes(top, top) + VaeAttention(top);
        int levels = c.VaeMultipliers.Length;
        long width = top;
        for (int level = levels - 1; level >= 0; level--)
        {
            long ch = (long)c.VaeBase * c.VaeMultipliers[level];
            for (int r = 0; r <= c.VaeResBlocks; r++)
            {
                total += VaeRes(width, ch);
                width = ch;
            }
            if (level > 0) total += 9 * ch * ch + ch;
        }
        return total + 2 * width + 9 * width * 3 + 3;
    }

    private static long UNetRes(long i, long o, long t) => 2 * i + 9 * i * o + o + t * o + o + 2 * o + 9 * o * o + o + (i != o ? i * o + o : 0);

    private static long UNetTransformer(long ch, long ctx)
        => 2 * ch + (ch * ch + ch) + 2 * ch + 3 * ch * ch + (ch * ch + ch) + 2 * ch + ch * ch + 2 * ctx * ch + (ch * ch + ch)
           + 2 * ch + (ch * 8 * ch + 8 * ch) + (4 * ch * ch + ch) + (ch * ch + ch);

    /// <summary>The U-Net through the input of its last tapped output block.</summary>
    internal static long UNetParameterCount(ODISEConfiguration c) => UNetCount(c, c.UNetTaps.Max(), full: false);

    /// <summary>The whole SD U-Net (every output block, norm_out and conv_out; SD v1: 859,520,964).</summary>
    internal static long FullUNetParameterCount(ODISEConfiguration c)
        => UNetCount(c, c.UNetMultipliers.Length * (c.UNetResBlocks + 1), full: true);

    private static long UNetCount(ODISEConfiguration c, int outputBlocks, bool full)
    {
        long t = c.TimeDim, ctx = c.ContextDim, b0 = c.UNetBase;
        long total = 9L * c.LatentChannels * b0 + b0 + b0 * t + t + t * t + t;
        long width = b0;
        for (int l = 0; l < c.UNetMultipliers.Length; l++)
        {
            long ch = b0 * c.UNetMultipliers[l];
            for (int i = 0; i < c.UNetResBlocks; i++)
            {
                total += UNetRes(width, ch, t) + (l < c.AttentionLevels ? UNetTransformer(ch, ctx) : 0);
                width = ch;
            }
            if (l < c.UNetMultipliers.Length - 1) total += 9 * ch * ch + ch;
        }
        total += 2 * UNetRes(width, width, t) + UNetTransformer(width, ctx);
        var blocks = c.UNetOutputBlocks();
        for (int k = 0; k < outputBlocks; k++)
        {
            var (level, input, output) = blocks[k];
            total += UNetRes(input, output, t) + (level < c.AttentionLevels ? UNetTransformer(output, ctx) : 0);
            if (k % (c.UNetResBlocks + 1) == c.UNetResBlocks && level > 0) total += 9L * output * output + output;
        }
        if (full) total += 2 * b0 + 9 * b0 * c.LatentChannels + c.LatentChannels;
        return total;
    }

    /// <summary>CLIP's vision tower (Hugging Face layout, pre- and post-LayerNorm) plus the visual projection.</summary>
    internal static long ClipParameterCount(ODISEConfiguration c)
    {
        var v = c.Clip;
        long h = v.Hidden, patches = (long)(v.ImageSize / v.PatchSize) * (v.ImageSize / v.PatchSize);
        long layer = 2 * h + 4 * (h * h + h) + 2 * h + (h * v.Intermediate + v.Intermediate) + (v.Intermediate * h + h);
        return (long)v.Channels * v.PatchSize * v.PatchSize * h + h + (patches + 1) * h + 2 * h + v.Layers * layer + 2 * h
            + h * c.ClipEmbedDim;
    }

    /// <summary>The feature projections: one d2 BottleneckBlock (GN) per tap (paper: 5,873,664).</summary>
    internal static long ProjectionParameterCount(ODISEConfiguration c)
    {
        long p = c.ProjectionDim, q = c.Bottleneck, total = 0;
        foreach (var (channels, _) in c.Taps())
            total += channels * q + 2 * q + 9 * q * q + 2 * q + q * p + 2 * p + (channels != p ? channels * p + 2 * p : 0);
        return total;
    }

    /// <summary>The implicit captioner (paper: 1,695,744).</summary>
    internal static long CaptionerParameterCount(ODISEConfiguration c)
    {
        long e = c.ClipEmbedDim, w = c.ContextDim, n = c.ContextTokens, t = c.TimeDim;
        return e * w + w + 2 * n * w + e * t + t + 2 * t;
    }

    /// <summary>ODISE's heads: the pooled mask embedding with its logit scale (264,193) and the category head (197,632).</summary>
    internal static long HeadParameterCount(ODISEConfiguration c)
    {
        long d = c.Decoder.Dim;
        return 2 * d + (d * d + d) + 2 * d + 3 * (d * d + d) + 1 + (c.TextDim * d + d) + c.TextDim;
    }

    /// <summary>The trainable parameters (paper: 28,067,009, published as 28.1M).</summary>
    internal static long TrainableParameterCount(ODISEConfiguration c)
        => ProjectionParameterCount(c) + CaptionerParameterCount(c) + c.Decoder.PixelDecoderParameterCount()
           + c.Decoder.DecoderSpec.ParameterCount() + HeadParameterCount(c);

    /// <summary>The frozen parameters this network builds: the VAE and U-Net through their taps and CLIP.</summary>
    internal static long FrozenParameterCount(ODISEConfiguration c)
        => VaeEncoderParameterCount(c) + VaeDecoderParameterCount(c) + UNetParameterCount(c) + ClipParameterCount(c);

    /// <summary>Every parameter of the network.</summary>
    internal static long ParameterCount(ODISEConfiguration c) => TrainableParameterCount(c) + FrozenParameterCount(c);
}
