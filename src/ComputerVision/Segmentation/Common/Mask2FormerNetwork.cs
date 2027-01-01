using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>The backbone families the Mask2Former-style segmenters are built on.</summary>
internal enum MultiScaleBackboneKind
{
    /// <summary>A torchvision ResNet (the library's <c>ResNet</c> detection backbone).</summary>
    ResNet,

    /// <summary>A Swin Transformer with a LayerNorm on every stage output (Mask2Former's <c>D2SwinTransformer</c>).</summary>
    Swin,

    /// <summary>A ConvNeXt trunk (the timm/open_clip ConvNeXt of the CLIP ConvNeXt models), stage outputs unnormalized.</summary>
    ConvNeXt,

    /// <summary>A DiNAT (dilated neighborhood attention transformer) with a LayerNorm on every stage output (OneFormer's
    /// <c>D2DiNAT</c>).</summary>
    DiNAT,

    /// <summary>The shared <see cref="FocalNetBackbone{T}"/> (X-Decoder's <c>D2FocalNet</c>), configured by
    /// <see cref="MultiScaleBackboneConfiguration.FocalConfiguration"/>.</summary>
    FocalNet,

    /// <summary>The shared <see cref="DaViTBackbone{T}"/> (X-Decoder's <c>D2DaViT</c>), configured by
    /// <see cref="MultiScaleBackboneConfiguration.DaViTConfiguration"/>.</summary>
    DaViT,
}

/// <summary>
/// A hierarchical backbone that emits the four maps <c>res2..res5</c> (strides 4, 8, 16, 32) the Mask2Former pixel
/// decoder reads.
/// </summary>
/// <summary>
/// A proportional reduction of a paper configuration, so a test can build every model size small while the sizes stay
/// distinct: widths divide by <see cref="Width"/> (at least one), depths by <see cref="Depth"/> (rounded up, at least
/// one), and head counts are kept (a head keeps <c>width / heads / Width</c> channels).
/// </summary>
/// <param name="Width">The width divisor (1 keeps the paper's widths).</param>
/// <param name="Depth">The depth divisor (1 keeps the paper's depths).</param>
internal sealed record ArchitectureScale(int Width, int Depth)
{
    /// <summary>A width divided by <see cref="Width"/>, at least one.</summary>
    public int Narrow(int width) => Math.Max(1, width / Width);

    /// <summary>A depth divided by <see cref="Depth"/>, rounded up and at least one.</summary>
    public int Shallow(int depth) => Math.Max(1, (depth + Depth - 1) / Depth);

    /// <summary>Rejects a non-positive divisor.</summary>
    public void Validate()
    {
        if (Width < 1 || Depth < 1)
            throw new ArgumentException($"An architecture scale divides by positive factors; got width {Width}, depth {Depth}.");
    }
}

internal sealed record MultiScaleBackboneConfiguration
{
    public MultiScaleBackboneKind Kind { get; init; } = MultiScaleBackboneKind.Swin;

    public int InputChannels { get; init; } = 3;

    /// <summary>Image height the Swin token grids are laid out for.</summary>
    public int ImageHeight { get; init; } = 512;

    /// <summary>Image width the Swin token grids are laid out for.</summary>
    public int ImageWidth { get; init; } = 512;

    /// <summary>Blocks per stage.</summary>
    public int[] Depths { get; init; } = { 2, 2, 6, 2 };

    /// <summary>Swin: the stage widths (embed dim doubling per stage). ResNet: the bottleneck widths (outputs are 4x).</summary>
    public int[] Widths { get; init; } = { 96, 192, 384, 768 };

    /// <summary>ResNet stem width (64).</summary>
    public int StemWidth { get; init; } = 64;

    /// <summary>Swin attention heads per stage.</summary>
    public int[] Heads { get; init; } = { 3, 6, 12, 24 };

    public int WindowSize { get; init; } = 7;

    public int PatchSize { get; init; } = 4;

    public int MlpRatio { get; init; } = 4;

    /// <summary>DiNAT: the neighborhood size of every block's attention.</summary>
    public int KernelSize { get; init; } = 7;

    /// <summary>DiNAT: the dilation of every block, per stage (null: no dilation, NAT).</summary>
    public int[][]? Dilations { get; init; }

    /// <summary>DiNAT: the initial value of the per-channel residual scales <c>gamma1</c>/<c>gamma2</c> (null: none, as
    /// OneFormer's <c>D2DiNAT</c> builds it).</summary>
    public double? LayerScale { get; init; }

    /// <summary>DiNAT: the dilation of block <paramref name="block"/> of stage <paramref name="stage"/>; a stage deeper
    /// than its dilation list repeats the list.</summary>
    public int DilationOf(int stage, int block)
        => Dilations is { } d && stage < d.Length && d[stage].Length > 0 ? d[stage][block % d[stage].Length] : 1;

    /// <summary>Swin stochastic-depth rate of the last block (linearly increasing from 0).</summary>
    public double DropPathRate { get; init; } = 0.3;

    /// <summary>Channels of res2..res5.</summary>
    public int[] Channels => Kind == MultiScaleBackboneKind.ResNet ? ResNetWidths.Select(w => w * Expansion).ToArray() : Widths.ToArray();

    /// <summary>
    /// The ResNet widths' divisor (1: torchvision's widths, which the checkpoints need). The torchvision layout fixes
    /// <see cref="Widths"/> and <see cref="StemWidth"/>, so a reduced-width ResNet (test scale) keeps them and divides
    /// them here; the block counts stay the variant's.
    /// </summary>
    public int WidthDivisor { get; init; } = 1;

    /// <summary>The ResNet stage widths the trunk is built with (<see cref="Widths"/> over <see cref="WidthDivisor"/>).</summary>
    public int[] ResNetWidths => Widths.Select(w => w / WidthDivisor).ToArray();

    /// <summary>The ResNet stem width the trunk is built with (<see cref="StemWidth"/> over <see cref="WidthDivisor"/>).</summary>
    public int ResNetStemWidth => StemWidth / WidthDivisor;

    /// <summary>
    /// This configuration reduced by <paramref name="scale"/>: a ResNet keeps its block counts and divides its widths
    /// (<see cref="WidthDivisor"/>); a Swin or ConvNeXt divides its widths and its stage depths and keeps its head counts
    /// and window, so every size stays distinct and keeps its own shape.
    /// </summary>
    public MultiScaleBackboneConfiguration Scaled(ArchitectureScale scale)
    {
        if (Kind == MultiScaleBackboneKind.ResNet) return this with { WidthDivisor = WidthDivisor * scale.Width };
        if (Kind == MultiScaleBackboneKind.FocalNet)
        {
            // FocalNet is built from its own configuration: narrow and shorten that, then re-derive the stage shape.
            var focal = FocalConfiguration ?? throw new InvalidOperationException("A FocalNet backbone needs its configuration.");
            var scaled = focal with
            {
                EmbedDim = scale.Narrow(focal.EmbedDim),
                StageWidths = focal.StageWidths?.Select(scale.Narrow).ToArray(),
                Depths = focal.Depths.Select(scale.Shallow).ToArray(),
            };
            return this with { FocalConfiguration = scaled, Depths = scaled.Depths, Widths = Enumerable.Range(0, 4).Select(scaled.StageChannels).ToArray() };
        }
        if (Kind == MultiScaleBackboneKind.DaViT)
        {
            // DaViT likewise; its head and group counts stay, so each keeps width / count / scale channels.
            var davit = DaViTConfiguration ?? throw new InvalidOperationException("A DaViT backbone needs its configuration.");
            var scaled = davit with
            {
                EmbedDims = davit.EmbedDims.Select(scale.Narrow).ToArray(),
                Depths = davit.Depths.Select(scale.Shallow).ToArray(),
            };
            return this with { DaViTConfiguration = scaled, Depths = scaled.Depths, Widths = scaled.EmbedDims };
        }
        return this with { Widths = Widths.Select(scale.Narrow).ToArray(), Depths = Depths.Select(scale.Shallow).ToArray() };
    }

    /// <summary>
    /// ResNet: detectron2's FrozenBatchNorm2d in the backbone (the reference R50 configurations of Mask2Former, MaskDINO
    /// and UniVS): fixed per-channel affine and statistics, applied in eval form even in training, never updated.
    /// Default on, as those configurations set it.
    /// </summary>
    public bool FrozenBatchNorm { get; init; } = true;

    /// <summary>ResNet: bottleneck blocks (R50 and deeper) rather than basic blocks (R18, R34).</summary>
    public bool Bottleneck { get; init; } = true;

    private int Expansion => Bottleneck ? 4 : 1;

    /// <summary>The torchvision variant of a ResNet configuration.</summary>
    public ResNetVariant ResNetVariant => (Bottleneck, Depths.Sum()) switch
    {
        (false, 8) => ResNetVariant.ResNet18,
        (false, 16) => ResNetVariant.ResNet34,
        (true, 16) => ResNetVariant.ResNet50,
        (true, 33) => ResNetVariant.ResNet101,
        (true, 50) => ResNetVariant.ResNet152,
        _ => throw new NotSupportedException("The ResNet backbone supports torchvision's R18, R34, R50, R101 and R152."),
    };

    /// <summary>A torchvision ResNet (R50: bottleneck blocks 3, 4, 6, 3; R101: 3, 4, 23, 3; R18: basic 2, 2, 2, 2).</summary>
    public static MultiScaleBackboneConfiguration ResNet(int[] blocks, int inputChannels = 3, bool bottleneck = true) => new()
    {
        Kind = MultiScaleBackboneKind.ResNet,
        InputChannels = inputChannels,
        Depths = blocks,
        Widths = new[] { 64, 128, 256, 512 },
        Bottleneck = bottleneck,
    };

    /// <summary>A Swin Transformer (Swin-T: 96, depths 2-2-6-2, heads 3-6-12-24, window 7).</summary>
    public static MultiScaleBackboneConfiguration Swin(int embedDim, int[] depths, int[] heads, int windowSize, int height, int width,
        double dropPathRate = 0.3, int inputChannels = 3) => new()
    {
        Kind = MultiScaleBackboneKind.Swin,
        InputChannels = inputChannels,
        ImageHeight = height,
        ImageWidth = width,
        Depths = depths,
        Widths = Enumerable.Range(0, 4).Select(i => embedDim << i).ToArray(),
        Heads = heads,
        WindowSize = windowSize,
        DropPathRate = dropPathRate,
    };

    /// <summary>FocalNet's configuration, read when <see cref="Kind"/> is <see cref="MultiScaleBackboneKind.FocalNet"/>.</summary>
    public FocalNetConfiguration? FocalConfiguration { get; init; }

    /// <summary>A FocalNet backbone (<see cref="FocalNetBackbone{T}"/>), its stage widths and depths taken from
    /// <paramref name="focal"/>.</summary>
    public static MultiScaleBackboneConfiguration Focal(FocalNetConfiguration focal) => new()
    {
        Kind = MultiScaleBackboneKind.FocalNet,
        FocalConfiguration = focal ?? throw new ArgumentNullException(nameof(focal)),
        InputChannels = focal.InputChannels,
        Depths = focal.Depths,
        Widths = Enumerable.Range(0, 4).Select(focal.StageChannels).ToArray(),
    };

    /// <summary>DaViT's configuration, read when <see cref="Kind"/> is <see cref="MultiScaleBackboneKind.DaViT"/>; set
    /// <see cref="Depths"/> and <see cref="Widths"/> to its depths and stage widths.</summary>
    public DaViTConfiguration? DaViTConfiguration { get; init; }

    /// <summary>A ConvNeXt trunk (ConvNeXt-B: 128, ConvNeXt-L: 192; depths 3-3-27-3).</summary>
    public static MultiScaleBackboneConfiguration ConvNeXt(int width, int[] depths, int inputChannels = 3) => new()
    {
        Kind = MultiScaleBackboneKind.ConvNeXt,
        InputChannels = inputChannels,
        Depths = depths,
        Widths = Enumerable.Range(0, 4).Select(i => width << i).ToArray(),
        DropPathRate = 0.0,
    };

    /// <summary>
    /// The BatchNorm running statistics (mean and variance per channel) of a ResNet backbone: buffers in PyTorch, so not
    /// in <see cref="ParameterCount"/>, but part of the library layers' parameter vector.
    /// </summary>
    public long BatchNormStatistics()
    {
        if (Kind != MultiScaleBackboneKind.ResNet) return 0;
        var widths = ResNetWidths;
        long channels = ResNetStemWidth, inputs = ResNetStemWidth;
        for (int s = 0; s < 4; s++)
        {
            long w = widths[s], o = Expansion * w;
            for (int b = 0; b < Depths[s]; b++)
            {
                channels += Bottleneck ? 2 * w + o : w + o;
                if (b == 0 && (s > 0 || inputs != o)) channels += o;
                inputs = o;
            }
        }
        return 2 * channels;
    }

    /// <summary>The backbone's parameter count, mirroring the construction (no classifier head).</summary>
    public long ParameterCount()
    {
        if (Kind == MultiScaleBackboneKind.FocalNet)
            return (FocalConfiguration ?? throw new InvalidOperationException("A FocalNet backbone needs its configuration.")).ParameterCount();
        if (Kind == MultiScaleBackboneKind.DaViT)
            return (DaViTConfiguration ?? throw new InvalidOperationException("A DaViT backbone needs its configuration.")).ParameterCount();
        if (Kind == MultiScaleBackboneKind.ConvNeXt)
        {
            long c0 = Widths[0];
            long total = 16L * InputChannels * c0 + c0 + 2 * c0;                      // stem: 4x4/4 convolution + LayerNorm
            for (int s = 0; s < 4; s++)
            {
                long c = Widths[s];
                if (s > 0) total += 2L * Widths[s - 1] + 4L * Widths[s - 1] * c + c; // downsample: LayerNorm + 2x2/2 convolution
                total += Depths[s] * (8 * c * c + 58 * c);                          // dw 7x7, LN, 4c MLP, layer scale
            }
            return total;
        }

        if (Kind == MultiScaleBackboneKind.ResNet)
        {
            var widths = ResNetWidths;
            long total = (long)InputChannels * ResNetStemWidth * 49 + 2L * ResNetStemWidth;
            long inputs = ResNetStemWidth;
            for (int s = 0; s < 4; s++)
            {
                long w = widths[s], o = Expansion * w;
                for (int b = 0; b < Depths[s]; b++)
                {
                    total += Bottleneck
                        ? inputs * w + 2 * w + 9 * w * w + 2 * w + w * o + 2 * o
                        : 9 * inputs * w + 2 * w + 9 * w * o + 2 * o;
                    if (b == 0 && (s > 0 || inputs != o)) total += inputs * o + 2 * o;
                    inputs = o;
                }
            }
            return total;
        }

        if (Kind == MultiScaleBackboneKind.DiNAT)
        {
            long e = Widths[0], half = e / 2;
            long total = 9L * InputChannels * half + half + 9 * half * e + e + 2 * e;   // ConvTokenizer: two 3x3/2 convolutions + LayerNorm
            for (int s = 0; s < 4; s++)
            {
                long d = Widths[s], hidden = d * MlpRatio;
                long block = 2 * d + NeighborhoodAttention2D<int>.ParameterCount((int)d, Heads[s], KernelSize) + 2 * d
                    + (d * hidden + hidden) + (hidden * d + d) + (LayerScale is null ? 0 : 2 * d);
                total += Depths[s] * block + 2 * d;                 // blocks, then the stage's output LayerNorm
                if (s < 3) total += 9 * d * (2 * d) + 2 * (2 * d);  // ConvDownsampler: bias-free 3x3/2 convolution + LayerNorm
            }
            return total;
        }

        long e0 = Widths[0];
        long swin = (long)PatchSize * PatchSize * InputChannels * e0 + e0 + 2 * e0;
        for (int s = 0; s < 4; s++)
        {
            long d = Widths[s], hidden = d * MlpRatio, table = (2L * WindowSize - 1) * (2L * WindowSize - 1);
            long block = 2 * d + (3 * d * d + 3 * d) + table * Heads[s] + (d * d + d) + 2 * d + (d * hidden + hidden) + (hidden * d + d);
            swin += Depths[s] * block + 2 * d;                     // blocks, then the stage's output LayerNorm
            if (s < 3) swin += 2 * (4 * d) + 4 * d * (2 * d);      // patch merging: LayerNorm(4d) + bias-free 4d -> 2d
        }
        return swin;
    }
}

/// <summary>A backbone emitting the NCHW maps res2..res5.</summary>
internal interface IMultiScaleBackbone<T>
{
    IReadOnlyList<int> Channels { get; }

    List<Tensor<T>> Forward(Tensor<T> image);
}

/// <summary>Builds the backbones of <see cref="MultiScaleBackboneConfiguration"/>.</summary>
internal static class MultiScaleBackbones
{
    public static IMultiScaleBackbone<T> Create<T>(IEngine engine, List<LayerBase<T>> layers, MultiScaleBackboneConfiguration c, Random random)
        => c.Kind switch
        {
            MultiScaleBackboneKind.ResNet => new ResNetMultiScaleBackbone<T>(engine, layers, c, random),
            MultiScaleBackboneKind.ConvNeXt => new ConvNeXtMultiScaleBackbone<T>(engine, layers, c),
            MultiScaleBackboneKind.DiNAT => new DiNATMultiScaleBackbone<T>(engine, layers, c, random),
            MultiScaleBackboneKind.FocalNet => new FocalNetMultiScaleBackbone<T>(engine, layers, c, random),
            MultiScaleBackboneKind.DaViT => new DaViTMultiScaleBackbone<T>(engine, layers, c, random),
            _ => new SwinMultiScaleBackbone<T>(engine, layers, c),
        };
}

/// <summary>The shared <see cref="FocalNetBackbone{T}"/> as a res2..res5 backbone; its layers join the owner's list.</summary>
internal sealed class FocalNetMultiScaleBackbone<T> : IMultiScaleBackbone<T>
{
    public FocalNetMultiScaleBackbone(IEngine engine, List<LayerBase<T>> layers, MultiScaleBackboneConfiguration c, Random random)
    {
        var focal = c.FocalConfiguration ?? throw new ArgumentException("A FocalNet backbone needs its configuration.", nameof(c));
        LayerBase<T> Own(LayerBase<T> layer)
        {
            layers.Add(layer);
            return layer;
        }
        Network = new FocalNetBackbone<T>(engine, Own, focal, random);
        Channels = c.Channels;
    }

    public FocalNetBackbone<T> Network { get; }

    public IReadOnlyList<int> Channels { get; }

    public List<Tensor<T>> Forward(Tensor<T> image) => Network.Forward(image);
}

/// <summary>
/// The library's torchvision ResNet backbone (res2..res5, initialized as torchvision initializes it). Its layers join
/// the owning model's layer list, so the model trains, counts and serializes them.
/// </summary>
internal sealed class ResNetMultiScaleBackbone<T> : IMultiScaleBackbone<T>
{
    public ResNetMultiScaleBackbone(IEngine engine, List<LayerBase<T>> layers, MultiScaleBackboneConfiguration c, Random random)
    {
        _ = engine;
        if (c.StemWidth != 64 || !c.Widths.SequenceEqual(new[] { 64, 128, 256, 512 }))
            throw new ArgumentException("The ResNet backbone has torchvision's widths.", nameof(c));
        if (c.WidthDivisor < 1 || c.StemWidth % c.WidthDivisor != 0)
            throw new ArgumentException("The ResNet width divisor must be positive and divide the stem width (64).", nameof(c));
        var variant = c.ResNetVariant;   // the block counts are a torchvision variant's at any width
        // The torchvision initialization draws from the owner's seeded stream: left unseeded, the nested model
        // construction initialized the trunk from an unseeded generator, so a seeded owner differed per build.
        int seed = random.Next();
        Network = c.WidthDivisor == 1
            ? new AiDotNet.ComputerVision.Detection.Backbones.ResNet<T>(
                new AiDotNet.ComputerVision.Detection.Backbones.ResNetBackboneOptions
                {
                    Variant = variant,
                    InChannels = c.InputChannels,
                    FrozenBatchNorm = c.FrozenBatchNorm,
                    Seed = seed,
                })
            // A reduced width (test scale) builds the same shared trunk at the divided widths.
            : new AiDotNet.ComputerVision.Detection.Backbones.ResNet<T>(
                new AiDotNet.NeuralNetworks.ResNetTrunkConfiguration(c.Depths.ToArray(), c.Bottleneck, c.InputChannels,
                    new[] { c.ResNetStemWidth }.Concat(c.ResNetWidths).ToArray(), FrozenBatchNorm: c.FrozenBatchNorm), seed);
        layers.AddRange(Network.Layers.Cast<LayerBase<T>>());
        Channels = c.Channels;
    }

    public AiDotNet.ComputerVision.Detection.Backbones.ResNet<T> Network { get; }

    public IReadOnlyList<int> Channels { get; }

    public List<Tensor<T>> Forward(Tensor<T> image) => Network.ExtractFeatures(image);
}

/// <summary>
/// Mask2Former's <c>D2SwinTransformer</c>: patch embedding (4x4 convolution + LayerNorm), four stages of (shifted-)window
/// attention blocks with patch merging between them, and a LayerNorm on every stage's output before it is returned.
/// </summary>
internal sealed class SwinMultiScaleBackbone<T> : IMultiScaleBackbone<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly SwinPatchEmbeddingLayer<T> _patchEmbed;
    private readonly List<List<SwinTransformerBlockLayer<T>>> _stages = new();
    private readonly List<SwinPatchMergingLayer<T>> _merges = new();
    private readonly List<LayerNormalizationLayer<T>> _outNorms = new();
    private readonly (int H, int W)[] _grids = new (int, int)[4];

    public SwinMultiScaleBackbone(IEngine engine, List<LayerBase<T>> layers, MultiScaleBackboneConfiguration c)
    {
        _constructionEngine = engine;
        Channels = c.Channels;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }

        _patchEmbed = Own(new SwinPatchEmbeddingLayer<T>(c.PatchSize, c.Widths[0]));
        int gh = c.ImageHeight / c.PatchSize, gw = c.ImageWidth / c.PatchSize;
        int total = c.Depths.Sum(), index = 0;
        for (int s = 0; s < 4; s++)
        {
            _grids[s] = (gh, gw);
            var blocks = new List<SwinTransformerBlockLayer<T>>();
            for (int b = 0; b < c.Depths[s]; b++)
            {
                double dropPath = total > 1 ? c.DropPathRate * index / (total - 1) : 0.0;
                blocks.Add(Own(new SwinTransformerBlockLayer<T>(c.Widths[s], c.Heads[s], c.WindowSize, b % 2 == 1 ? c.WindowSize / 2 : 0,
                    c.MlpRatio, dropPath, exactGelu: true, inputHeight: gh, inputWidth: gw)));
                index++;
            }
            _stages.Add(blocks);
            _outNorms.Add(Own(new LayerNormalizationLayer<T>(c.Widths[s], 1e-5)));
            if (s < 3)
            {
                _merges.Add(Own(new SwinPatchMergingLayer<T>(c.Widths[s], gh, gw)));
                gh = (gh + 1) / 2;
                gw = (gw + 1) / 2;
            }
        }
    }

    public IReadOnlyList<int> Channels { get; }

    public List<Tensor<T>> Forward(Tensor<T> image)
    {
        var x = _patchEmbed.Forward(image);                                                   // [B, L, C]
        int b = image.Shape[0];
        var outputs = new List<Tensor<T>>(4);
        for (int s = 0; s < 4; s++)
        {
            foreach (var block in _stages[s]) x = block.Forward(x);
            var (h, w) = _grids[s];
            var tap = _engine.Reshape(_outNorms[s].Forward(_engine.Reshape(x, new[] { b * h * w, Channels[s] })), new[] { b, h, w, Channels[s] });
            outputs.Add(_engine.TensorPermute(tap, new[] { 0, 3, 1, 2 }));
            if (s < 3) x = _merges[s].Forward(x);
        }
        return outputs;
    }
}

/// <summary>
/// The ConvNeXt trunk (Liu et al. 2022; timm <c>ConvNeXt</c>, as open_clip's CLIP ConvNeXt wraps it): a 4x4/4 stem
/// convolution and channel LayerNorm, then per stage a LayerNorm and 2x2/2 convolution (from stage 2 on) and blocks of
/// a 7x7 depthwise convolution, LayerNorm (eps 1e-6), a 4x GELU MLP and a per-channel layer scale, with a residual.
/// </summary>
internal sealed class ConvNeXtMultiScaleBackbone<T> : IMultiScaleBackbone<T>
{
    private sealed record Block(ConvolutionalLayer<T> Depthwise, LayerNormalizationLayer<T> Norm, DenseLayer<T> Expand,
        DenseLayer<T> Project, DenseLayer<T> Scale);

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly ConvolutionalLayer<T> _stem;
    private readonly LayerNormalizationLayer<T> _stemNorm;
    private readonly List<(LayerNormalizationLayer<T> Norm, ConvolutionalLayer<T> Conv)?> _downsamples = new();
    private readonly List<List<Block>> _stages = new();

    public ConvNeXtMultiScaleBackbone(IEngine engine, List<LayerBase<T>> layers, MultiScaleBackboneConfiguration c)
    {
        _constructionEngine = engine;
        Channels = c.Channels;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }

        _stem = Own(ConvolutionalLayer<T>.WithInputDepth(c.InputChannels, c.Widths[0], 4, 4));
        _stemNorm = Own(new LayerNormalizationLayer<T>(c.Widths[0], 1e-6));
        for (int s = 0; s < 4; s++)
        {
            int width = c.Widths[s];
            _downsamples.Add(s == 0 ? null
                : (Own(new LayerNormalizationLayer<T>(c.Widths[s - 1], 1e-6)), Own(ConvolutionalLayer<T>.WithInputDepth(c.Widths[s - 1], width, 2, 2))));
            var blocks = new List<Block>();
            for (int b = 0; b < c.Depths[s]; b++)
            {
                var scale = new DenseLayer<T>(width, biasMode: Enums.BiasMode.Never);
                blocks.Add(new Block(
                    Own(ConvolutionalLayer<T>.WithInputDepth(width, width, 7, 1, 3, groups: width)),
                    Own(new LayerNormalizationLayer<T>(width, 1e-6)),
                    Own(new DenseLayer<T>(4 * width)),
                    Own(new DenseLayer<T>(width)),
                    Own(scale)));
            }
            _stages.Add(blocks);
        }
    }

    public IReadOnlyList<int> Channels { get; }

    /// <summary>Sets every layer scale to its reference initial value (<c>ls_init_value</c> 1e-6).</summary>
    public void InitializeLayerScale(double value)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        foreach (var block in _stages.SelectMany(stage => stage))
        {
            block.Scale.Forward(new Tensor<T>(new[] { 1, 1 }));
            var scale = ops.FromDouble(value);
            block.Scale.SetParameters(new Vector<T>(Enumerable.Repeat(scale, block.Scale.GetParameters().Length).ToArray()));
        }
    }

    public List<Tensor<T>> Forward(Tensor<T> image)
    {
        var x = ChannelNorm(_stemNorm, _stem.Forward(image));
        var outputs = new List<Tensor<T>>(4);
        var one = new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { MathHelper.GetNumericOperations<T>().One }));
        for (int s = 0; s < 4; s++)
        {
            if (_downsamples[s] is { } down) x = down.Conv.Forward(ChannelNorm(down.Norm, x));
            foreach (var block in _stages[s])
            {
                int b = x.Shape[0], c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
                var y = _engine.Reshape(_engine.TensorPermute(block.Depthwise.Forward(x), new[] { 0, 2, 3, 1 }), new[] { b * h * w, c });
                y = block.Project.Forward(ActivationHelper.ExactGelu(block.Expand.Forward(block.Norm.Forward(y)), _engine));
                y = _engine.TensorMultiply(y, _engine.TensorBroadcastTo(block.Scale.Forward(one), y.Shape.ToArray()));
                x = _engine.TensorAdd(x, _engine.TensorPermute(_engine.Reshape(y, new[] { b, h, w, c }), new[] { 0, 3, 1, 2 }));
            }
            outputs.Add(x);
        }
        return outputs;
    }

    /// <summary>LayerNorm over the channel axis of an NCHW map (timm's <c>LayerNorm2d</c>).</summary>
    private Tensor<T> ChannelNorm(LayerNormalizationLayer<T> norm, Tensor<T> x)
    {
        int b = x.Shape[0], c = x.Shape[1], h = x.Shape[2], w = x.Shape[3];
        var rows = _engine.Reshape(_engine.TensorPermute(x, new[] { 0, 2, 3, 1 }), new[] { b * h * w, c });
        return _engine.TensorPermute(_engine.Reshape(norm.Forward(rows), new[] { b, h, w, c }), new[] { 0, 3, 1, 2 });
    }
}

/// <summary>
/// DiNAT (Hassani &amp; Shi 2022) as OneFormer's <c>D2DiNAT</c> builds it (SHI-Labs/OneFormer
/// oneformer/modeling/backbone/dinat.py): NAT's overlapping tokenizer (two 3x3 stride-2 convolutions and a LayerNorm),
/// four stages of pre-norm blocks (<see cref="NeighborhoodAttention2D{T}"/> with the block's dilation, then a GELU MLP,
/// each on a stochastic-depth residual, optionally scaled by <c>gamma1</c>/<c>gamma2</c>), a bias-free 3x3 stride-2
/// convolution and LayerNorm between stages, and a LayerNorm on every stage's output before it is returned.
/// </summary>
internal sealed class DiNATMultiScaleBackbone<T> : IMultiScaleBackbone<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>One <c>NATLayer</c>.</summary>
    internal sealed record Block(LayerNormalizationLayer<T> Norm1, NeighborhoodAttention2D<T> Attention, LayerNormalizationLayer<T> Norm2,
        DenseLayer<T> Fc1, DenseLayer<T> Fc2, BiasFreeLinearLayer<T>? Gamma1, BiasFreeLinearLayer<T>? Gamma2, double DropPath);

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly Random _random;
    private readonly ConvolutionalLayer<T> _tokenizer1;
    private readonly ConvolutionalLayer<T> _tokenizer2;
    private readonly LayerNormalizationLayer<T> _tokenizerNorm;
    private readonly List<List<Block>> _stages = new();
    private readonly List<(ConvolutionalLayer<T> Reduction, LayerNormalizationLayer<T> Norm)> _downsamples = new();
    private readonly List<LayerNormalizationLayer<T>> _outNorms = new();
    private readonly MultiScaleBackboneConfiguration _c;

    public DiNATMultiScaleBackbone(IEngine engine, List<LayerBase<T>> layers, MultiScaleBackboneConfiguration c, Random random)
    {
        _constructionEngine = engine;
        _random = random;
        _c = c;
        Channels = c.Channels;
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }

        int e = c.Widths[0];
        if (e % 2 != 0) throw new ArgumentException("The DiNAT embedding width must be even (the tokenizer's first convolution is half wide).", nameof(c));
        _tokenizer1 = Own(ConvolutionalLayer<T>.WithInputDepth(c.InputChannels, e / 2, 3, 2, 1));
        _tokenizer2 = Own(ConvolutionalLayer<T>.WithInputDepth(e / 2, e, 3, 2, 1));
        _tokenizerNorm = Own(new LayerNormalizationLayer<T>(e, 1e-5));
        int total = c.Depths.Sum(), index = 0;
        for (int s = 0; s < 4; s++)
        {
            int d = c.Widths[s];
            var blocks = new List<Block>();
            for (int b = 0; b < c.Depths[s]; b++)
            {
                // torch.linspace(0, drop_path_rate, sum(depths)).
                double dropPath = total > 1 ? c.DropPathRate * index / (total - 1) : 0.0;
                var norm1 = Own(new LayerNormalizationLayer<T>(d, 1e-5));
                var attention = new NeighborhoodAttention2D<T>(engine, layers, d, c.Heads[s], c.KernelSize, c.DilationOf(s, b), random);
                var norm2 = Own(new LayerNormalizationLayer<T>(d, 1e-5));
                var fc1 = Own(new DenseLayer<T>(d * c.MlpRatio));
                var fc2 = Own(new DenseLayer<T>(d));
                BiasFreeLinearLayer<T>? gamma1 = null, gamma2 = null;
                if (c.LayerScale is double scale)
                {
                    gamma1 = Own(new BiasFreeLinearLayer<T>(1, d));
                    gamma2 = Own(new BiasFreeLinearLayer<T>(1, d));
                    TorchParameters.Linear(gamma1, 1, d, () => scale);
                    TorchParameters.Linear(gamma2, 1, d, () => scale);
                }
                blocks.Add(new Block(norm1, attention, norm2, fc1, fc2, gamma1, gamma2, dropPath));
                index++;
            }
            _stages.Add(blocks);
            if (s < 3)
                _downsamples.Add((Own(ConvolutionalLayer<T>.WithInputDepth(d, 2 * d, 3, 2, 1, biasMode: Enums.BiasMode.Never)),
                    Own(new LayerNormalizationLayer<T>(2 * d, 1e-5))));
        }
        for (int s = 0; s < 4; s++) _outNorms.Add(Own(new LayerNormalizationLayer<T>(c.Widths[s], 1e-5)));
    }

    public IReadOnlyList<int> Channels { get; }

    internal IReadOnlyList<IReadOnlyList<Block>> Stages => _stages;

    public List<Tensor<T>> Forward(Tensor<T> image)
    {
        var x = _tokenizer2.Forward(_tokenizer1.Forward(image));                                    // [B, C, H/4, W/4]
        int b = x.Shape[0], h = x.Shape[2], w = x.Shape[3];
        x = Rows(_tokenizerNorm, Tokens(x));                                                          // [B, HW, C]
        var outputs = new List<Tensor<T>>(4);
        for (int s = 0; s < 4; s++)
        {
            foreach (var block in _stages[s]) x = Forward(block, x, h, w);
            int c = Channels[s];
            outputs.Add(_engine.TensorPermute(_engine.Reshape(Rows(_outNorms[s], x), new[] { b, h, w, c }), new[] { 0, 3, 1, 2 }));
            if (s < 3)
            {
                var (reduction, norm) = _downsamples[s];
                var map = reduction.Forward(_engine.TensorPermute(_engine.Reshape(x, new[] { b, h, w, c }), new[] { 0, 3, 1, 2 }));
                h = map.Shape[2];
                w = map.Shape[3];
                x = Rows(norm, Tokens(map));
            }
        }
        return outputs;
    }

    /// <summary>One <c>NATLayer</c> on <c>[B, HW, C]</c> tokens.</summary>
    private Tensor<T> Forward(Block block, Tensor<T> x, int h, int w)
    {
        bool training = block.Norm1.InTrainingMode;
        var one = new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }));
        Tensor<T> Scaled(BiasFreeLinearLayer<T>? gamma, Tensor<T> y)
            => gamma is null ? y : _engine.TensorMultiply(y, _engine.TensorBroadcastTo(
                _engine.Reshape(gamma.Forward(one), new[] { 1, 1, y.Shape[2] }), y.Shape.ToArray()));

        var attended = block.Attention.Forward(Rows(block.Norm1, x), h, w);
        x = _engine.TensorAdd(x, DropPath(Scaled(block.Gamma1, attended), block.DropPath, training));
        int b = x.Shape[0], n = x.Shape[1], c = x.Shape[2];
        var hidden = ActivationHelper.ExactGelu(block.Fc1.Forward(_engine.Reshape(Rows(block.Norm2, x), new[] { b * n, c })), _engine);
        var mlp = _engine.Reshape(block.Fc2.Forward(hidden), new[] { b, n, c });
        return _engine.TensorAdd(x, DropPath(Scaled(block.Gamma2, mlp), block.DropPath, training));
    }

    /// <summary>timm's <c>DropPath</c>: a per-sample keep mask scaled by <c>1 / (1 - rate)</c> in training.</summary>
    private Tensor<T> DropPath(Tensor<T> x, double rate, bool training)
    {
        if (!training || rate <= 0) return x;
        var mask = AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(new[] { x.Shape[0], 1, 1 }, _random, rate);
        return _engine.TensorMultiply(x, _engine.TensorBroadcastTo(mask, x.Shape.ToArray()));
    }

    /// <summary>NCHW to <c>[B, HW, C]</c> tokens.</summary>
    private Tensor<T> Tokens(Tensor<T> map)
    {
        int b = map.Shape[0], c = map.Shape[1], h = map.Shape[2], w = map.Shape[3];
        return _engine.Reshape(_engine.TensorPermute(map, new[] { 0, 2, 3, 1 }), new[] { b, h * w, c });
    }

    /// <summary>A LayerNorm over the channels of <c>[B, N, C]</c> tokens.</summary>
    private Tensor<T> Rows(LayerNormalizationLayer<T> norm, Tensor<T> x)
    {
        int b = x.Shape[0], n = x.Shape[1], c = x.Shape[2];
        return _engine.Reshape(norm.Forward(_engine.Reshape(x, new[] { b * n, c })), new[] { b, n, c });
    }

    /// <summary>
    /// Loads a DiNAT state dict under OneFormer's <c>D2DiNAT</c> names (with the checkpoint's <c>backbone.</c> prefix
    /// stripped): <c>patch_embed.proj.0/1</c>, <c>patch_embed.norm</c>, <c>levels.i.blocks.j</c> (<c>norm1</c>,
    /// <c>attn.qkv</c>, <c>attn.rpb</c>, <c>attn.proj</c>, <c>norm2</c>, <c>mlp.fc1</c>, <c>mlp.fc2</c>, <c>gamma1</c>,
    /// <c>gamma2</c>), <c>levels.i.downsample.reduction/norm</c> and <c>norm0..norm3</c>.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        void Norm(LayerNormalizationLayer<T> norm, string name) => TorchParameters.LayerNorm(_engine, norm, source, $"{name}.weight", $"{name}.bias");
        int e = _c.Widths[0];
        TorchParameters.Conv2d(_tokenizer1, source, "patch_embed.proj.0.weight", new[] { e / 2, _c.InputChannels, 3, 3 }, "patch_embed.proj.0.bias");
        TorchParameters.Conv2d(_tokenizer2, source, "patch_embed.proj.1.weight", new[] { e, e / 2, 3, 3 }, "patch_embed.proj.1.bias");
        Norm(_tokenizerNorm, "patch_embed.norm");
        for (int s = 0; s < 4; s++)
        {
            int d = _c.Widths[s], hidden = d * _c.MlpRatio;
            for (int j = 0; j < _stages[s].Count; j++)
            {
                var block = _stages[s][j];
                string n = $"levels.{s}.blocks.{j}";
                Norm(block.Norm1, $"{n}.norm1");
                block.Attention.LoadTorchWeights(source, $"{n}.attn.");
                Norm(block.Norm2, $"{n}.norm2");
                TorchParameters.Linear(_engine, block.Fc1, d, hidden, source, $"{n}.mlp.fc1.weight", $"{n}.mlp.fc1.bias");
                TorchParameters.Linear(_engine, block.Fc2, hidden, d, source, $"{n}.mlp.fc2.weight", $"{n}.mlp.fc2.bias");
                if (block.Gamma1 is not null) TorchParameters.Linear(block.Gamma1, 1, d, source, $"{n}.gamma1", new[] { d });
                if (block.Gamma2 is not null) TorchParameters.Linear(block.Gamma2, 1, d, source, $"{n}.gamma2", new[] { d });
            }
            if (s < 3)
            {
                TorchParameters.Conv2d(_downsamples[s].Reduction, source, $"levels.{s}.downsample.reduction.weight", new[] { 2 * d, d, 3, 3 }, null);
                Norm(_downsamples[s].Norm, $"levels.{s}.downsample.norm");
            }
            Norm(_outNorms[s], $"norm{s}");
        }
    }
}

/// <summary>
/// The widths of Mask2Former's meta-architecture: the <c>MSDeformAttnPixelDecoder</c> (6 deformable encoder layers on
/// res3..res5, FPN to 1/4) and the <c>MultiScaleMaskedTransformerDecoder</c> (9 layers, 100 queries), with the
/// defaults of the official configs (Base-*.yaml and maskformer2_*.yaml).
/// </summary>
internal sealed record Mask2FormerNetworkConfiguration
{
    public MultiScaleBackboneConfiguration Backbone { get; init; } = new();

    /// <summary><c>CONVS_DIM</c> = <c>MASK_DIM</c> = <c>HIDDEN_DIM</c> (256).</summary>
    public int Dim { get; init; } = 256;

    /// <summary><c>TRANSFORMER_ENC_LAYERS</c> (6).</summary>
    public int EncoderLayers { get; init; } = 6;

    /// <summary>The pixel decoder's deformable encoder FFN (1024).</summary>
    public int EncoderFeedForward { get; init; } = 1024;

    /// <summary>Deformable attention heads (8) and sampling points (4).</summary>
    public int EncoderHeads { get; init; } = 8;

    public int EncoderPoints { get; init; } = 4;

    /// <summary>Transformer-decoder heads (8).</summary>
    public int Heads { get; init; } = 8;

    /// <summary>Transformer-decoder FFN (2048).</summary>
    public int FeedForward { get; init; } = 2048;

    /// <summary><c>DEC_LAYERS - 1</c> (9).</summary>
    public int DecoderLayers { get; init; } = 9;

    public int Queries { get; init; } = 100;

    public int Classes { get; init; } = 150;

    /// <summary>Whether the initial queries are a learned table (Mask2Former) or supplied by the model (OneFormer).</summary>
    public bool LearnedQueryFeatures { get; init; } = true;

    /// <summary>Whether the decoder has Mask2Former's linear <c>K + 1</c> class head (false: the model classifies, as
    /// OMG-Seg's CLIP-space classifier does).</summary>
    public bool LinearClassHead { get; init; } = true;

    /// <summary>Whether the pixel decoder's input projections have a bias (detectron2: yes; mmdet's <c>ConvModule</c>
    /// with GroupNorm: no).</summary>
    public bool InputProjectionBias { get; init; } = true;

    /// <summary>Whether the pixel decoder builds the stride-4 FPN level and the <c>mask_features</c> projection
    /// (Mask2Former, Mask DINO). Without it (Deformable DETR's encoder, as UNINEXT's) the decoder returns the finest
    /// encoder level as its mask features.</summary>
    public bool MaskFeaturePyramid { get; init; } = true;

    /// <summary>The number of feature levels the encoder and the masked attention use (res3, res4, res5).</summary>
    public const int Levels = 3;

    /// <summary>
    /// Extra encoder levels below res5, each a stride-2 3x3 convolution + GroupNorm of the previous one (Mask DINO's
    /// <c>TOTAL_NUM_FEATURE_LEVELS - NUM_FEATURE_LEVELS</c>: 1; Mask2Former: 0). They join the deformable encoder only;
    /// the masked-attention decoder reads the three res3..res5 levels.
    /// </summary>
    public int ExtraLevels { get; init; }

    /// <summary>The levels the deformable encoder refines: res3..res5 and the extra levels.</summary>
    public int EncoderLevels => Levels + ExtraLevels;

    public Mask2FormerDecoderSpec DecoderSpec => new(Dim, FeedForward, DecoderLayers, Heads, Queries, LinearClassHead ? Classes + 1 : 0,
        TextSpace: false, Levels: Levels, LearnedQueryFeatures: LearnedQueryFeatures);

    /// <summary>GroupNorm groups (32, or the largest divisor of the width below 32 for narrow test widths).</summary>
    public int Groups => GreatestCommonDivisor(32, Dim);

    /// <summary>
    /// This configuration reduced by <paramref name="scale"/> (tests): the backbone (see
    /// <see cref="MultiScaleBackboneConfiguration.Scaled"/>), the decoder width and both feed-forward widths narrow, the
    /// encoder and decoder layer counts shorten, and the head counts, levels, points, queries and classes stay.
    /// </summary>
    public Mask2FormerNetworkConfiguration Scaled(ArchitectureScale scale) => this with
    {
        Backbone = Backbone.Scaled(scale),
        Dim = scale.Narrow(Dim),
        EncoderFeedForward = scale.Narrow(EncoderFeedForward),
        FeedForward = scale.Narrow(FeedForward),
        EncoderLayers = scale.Shallow(EncoderLayers),
        DecoderLayers = scale.Shallow(DecoderLayers),
    };

    /// <summary>One deformable encoder layer: MSDeformAttn (offsets, weights, value, output), FFN and two LayerNorms.</summary>
    public long EncoderLayerParameterCount()
    {
        long d = Dim, f = EncoderFeedForward, samples = (long)EncoderHeads * EncoderLevels * EncoderPoints;
        return (d * 2 * samples + 2 * samples) + (d * samples + samples) + 2 * (d * d + d) + 2 * d + (d * f + f) + (f * d + d) + 2 * d;
    }

    /// <summary>The pixel decoder's parameter count, mirroring <see cref="MSDeformAttnPixelDecoder{T}"/>.</summary>
    public long PixelDecoderParameterCount()
    {
        long d = Dim;
        var channels = Backbone.Channels;
        long total = 0;
        for (int i = 1; i < 4; i++) total += channels[i] * d + (InputProjectionBias ? d : 0) + 2 * d; // input_proj: 1x1 conv + GroupNorm
        for (int i = 0; i < ExtraLevels; i++) total += (i == 0 ? channels[3] : d) * d * 9 + d + 2 * d; // extra level: 3x3/2 conv + GroupNorm
        total += EncoderLevels * d;                                             // level_embed
        total += EncoderLayers * EncoderLayerParameterCount();
        if (!MaskFeaturePyramid) return total;
        total += d * d + d;                                                     // mask_features
        total += channels[0] * d + 2 * d;                                       // lateral conv (bias-free) + GroupNorm
        total += 9 * d * d + 2 * d;                                             // output conv (bias-free) + GroupNorm
        return total;
    }

    /// <summary>Running statistics the library's BatchNorm layers keep in the parameter vector (see
    /// <see cref="MultiScaleBackboneConfiguration.BatchNormStatistics"/>).</summary>
    public long BatchNormStatistics() => Backbone.BatchNormStatistics();

    /// <summary>The whole network's parameter count: backbone, pixel decoder and transformer decoder.</summary>
    public long ParameterCount() => Backbone.ParameterCount() + PixelDecoderParameterCount() + DecoderSpec.ParameterCount();

    private static int GreatestCommonDivisor(int a, int b) => b == 0 ? a : GreatestCommonDivisor(b, a % b);
}

/// <summary>
/// Mask2Former's <c>MSDeformAttnPixelDecoder</c>: res3..res5 are projected to <c>D</c> (1x1 convolution + GroupNorm),
/// refined jointly by 6 multi-scale deformable-attention encoder layers (sine positions plus a level embedding), and
/// the 1/8 output is fused top-down with the res2 lateral (1x1 + GroupNorm, sum, 3x3 + GroupNorm + ReLU); a 1x1
/// convolution turns the 1/4 map into the mask features.
/// </summary>
internal sealed class MSDeformAttnPixelDecoder<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly Mask2FormerNetworkConfiguration _c;
    private readonly ConvolutionalLayer<T>[] _inputProjections;
    private readonly GroupNormalizationLayer<T>[] _inputNorms;
    private readonly DenseLayer<T> _levelEmbed;
    private readonly ConvolutionalLayer<T>? _lateral;
    private readonly GroupNormalizationLayer<T>? _lateralNorm;
    private readonly ConvolutionalLayer<T>? _output;
    private readonly GroupNormalizationLayer<T>? _outputNorm;
    private readonly ConvolutionalLayer<T>? _maskFeatures;

    /// <param name="dropout">The encoder layers' dropout rate in training (Mask DINO's; 0 for none).</param>
    public MSDeformAttnPixelDecoder(IEngine engine, List<LayerBase<T>> layers, IReadOnlyList<int> inputChannels, Mask2FormerNetworkConfiguration c,
        double dropout = 0.0)
    {
        _constructionEngine = engine;
        _c = c;
        int d = c.Dim;
        _inputProjections = new ConvolutionalLayer<T>[c.EncoderLevels];
        _inputNorms = new GroupNormalizationLayer<T>[c.EncoderLevels];
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }

        // Level l reads res(5 - l): the reference iterates transformer_in_features[::-1], so input_proj[0] is res5's.
        for (int l = 0; l < Mask2FormerNetworkConfiguration.Levels; l++)
        {
            _inputProjections[l] = Own(ConvolutionalLayer<T>.WithInputDepth(inputChannels[3 - l], d, 1,
                biasMode: c.InputProjectionBias ? Enums.BiasMode.Auto : Enums.BiasMode.Never));
            _inputNorms[l] = Own(new GroupNormalizationLayer<T>(c.Groups, d, 1e-5));
        }
        // Mask DINO's extra levels (input_proj[3..]): a biased 3x3 stride-2 convolution of res5, then of the previous extra level.
        for (int e = 0; e < c.ExtraLevels; e++)
        {
            int l = Mask2FormerNetworkConfiguration.Levels + e;
            _inputProjections[l] = Own(ConvolutionalLayer<T>.WithInputDepth(e == 0 ? inputChannels[3] : d, d, 3, 2, 1));
            _inputNorms[l] = Own(new GroupNormalizationLayer<T>(c.Groups, d, 1e-5));
        }
        _levelEmbed = Own(new DenseLayer<T>(d, biasMode: Enums.BiasMode.Never));
        for (int i = 0; i < c.EncoderLayers; i++)
            EncoderLayers.Add(new DeformableEncoderLayer<T>(d, c.EncoderFeedForward, c.EncoderLevels, c.EncoderHeads, c.EncoderPoints, dropout));
        if (!c.MaskFeaturePyramid) return;
        _maskFeatures = Own(ConvolutionalLayer<T>.WithInputDepth(d, d, 1));
        _lateral = Own(ConvolutionalLayer<T>.WithInputDepth(inputChannels[0], d, 1, biasMode: Enums.BiasMode.Never));
        _lateralNorm = Own(new GroupNormalizationLayer<T>(c.Groups, d, 1e-5));
        _output = Own(ConvolutionalLayer<T>.WithInputDepth(d, d, 3, 1, 1, biasMode: Enums.BiasMode.Never));
        _outputNorm = Own(new GroupNormalizationLayer<T>(c.Groups, d, 1e-5));
    }

    /// <summary>The deformable encoder layers (parameter modules, registered by the model as one component).</summary>
    public List<DeformableEncoderLayer<T>> EncoderLayers { get; } = new();

    /// <summary>
    /// Runs the pixel decoder on res2..res5.
    /// </summary>
    /// <returns>The mask features <c>[B, D, H/4, W/4]</c> and the encoder outputs at 1/32, 1/16 and 1/8 (in that order,
    /// the order the transformer decoder cycles through) as <c>[B, D, h * w]</c>.</returns>
    /// <summary>
    /// The mask features <c>[B, D, H/4, W/4]</c> (without the FPN level: the finest encoder level) and the encoder levels,
    /// coarsest first. <paramref name="fuse"/>, when given, transforms the flattened projected levels <c>[B, S, D]</c>
    /// before the first encoder layer (UNINEXT's early vision-language fusion).
    /// </summary>
    public (Tensor<T> MaskFeatures, List<Mask2FormerMemoryLevel<T>> Levels) Forward(IReadOnlyList<Tensor<T>> features,
        Func<Tensor<T>, Tensor<T>>? fuse = null)
    {
        int levels = _c.EncoderLevels, extra = _c.ExtraLevels;
        int d = _c.Dim, b = features[0].Shape[0];
        // Levels coarsest first: the extra levels (Mask DINO's srcsl[::-1]), then res5, res4, res3.
        var maps = new Tensor<T>[levels];
        for (int l = 0; l < Mask2FormerNetworkConfiguration.Levels; l++)
            maps[extra + l] = _inputNorms[l].Forward(_inputProjections[l].Forward(features[3 - l]));
        var previous = features[3];
        for (int e = 0; e < extra; e++)
        {
            int l = Mask2FormerNetworkConfiguration.Levels + e;
            previous = _inputNorms[l].Forward(_inputProjections[l].Forward(previous));
            maps[extra - 1 - e] = previous;
        }
        var shapes = new int[levels][];
        var starts = new int[levels];
        var sources = new Tensor<T>[levels];
        var positions = new Tensor<T>[levels];
        var levelEmbed = _levelEmbed.Forward(Mask2FormerTransformerDecoder.GetIdentity<T>(_engine, levels)); // [L, D]
        int length = 0;
        for (int l = 0; l < levels; l++)
        {
            var projected = maps[l];
            int h = projected.Shape[2], w = projected.Shape[3], hw = h * w;
            shapes[l] = new[] { h, w };
            starts[l] = length;
            length += hw;
            sources[l] = _engine.TensorPermute(_engine.Reshape(projected, new[] { b, d, hw }), new[] { 0, 2, 1 });
            var position = _engine.TensorAdd(Mask2FormerTransformerDecoder.SinePositionEmbedding<T>(d, h, w),
                _engine.TensorBroadcastTo(_engine.TensorSlice(levelEmbed, new[] { l, 0 }, new[] { 1, d }), new[] { hw, d }));
            positions[l] = _engine.TensorBroadcastTo(_engine.Reshape(position, new[] { 1, hw, d }), new[] { b, hw, d });
        }

        var source = _engine.TensorConcatenate(sources, 1);                                       // [B, sum(HW), D]
        var positional = _engine.TensorConcatenate(positions, 1);
        var reference = ReferencePoints(shapes, b, length);
        if (fuse is not null) source = fuse(source);
        foreach (var layer in EncoderLayers) source = layer.Forward(source, positional, reference, shapes, starts);

        var outputs = new List<Mask2FormerMemoryLevel<T>>(levels);
        Tensor<T>? finest = null;
        for (int l = 0; l < levels; l++)
        {
            int h = shapes[l][0], w = shapes[l][1];
            var level = _engine.TensorPermute(
                _engine.TensorSlice(source, new[] { 0, starts[l], 0 }, new[] { b, h * w, d }), new[] { 0, 2, 1 }); // [B, D, HW]
            outputs.Add(new Mask2FormerMemoryLevel<T>(level, h, w));
            if (l == levels - 1) finest = _engine.Reshape(level, new[] { b, d, h, w });
        }

        if (finest is null) throw new InvalidOperationException("The pixel decoder has no encoder level.");
        if (_lateral is null || _lateralNorm is null || _output is null || _outputNorm is null || _maskFeatures is null)
            return (finest, outputs);

        // The FPN level on res2: lateral + upsampled 1/8 output, then the 3x3 output convolution.
        var lateral = _lateralNorm.Forward(_lateral.Forward(features[0]));
        var fused = _engine.TensorAdd(lateral, SpatialResampling.Resize(_engine, finest, lateral.Shape[2], lateral.Shape[3]));
        var y = _engine.ReLU(_outputNorm.Forward(_output.Forward(fused)));
        return (_maskFeatures.Forward(y), outputs);
    }

    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, Tensor<T>> _refPointCache = new();

    /// <summary>Deformable DETR's encoder reference points with no padding: every token's normalized pixel centre
    /// <c>((x + 0.5) / w, (y + 0.5) / h)</c>, the same at every level. <c>[B, sum(HW), L, 2]</c>.</summary>
    private Tensor<T> ReferencePoints(int[][] shapes, int batch, int length)
    {
        int levels = shapes.Length;
        var sb = new System.Text.StringBuilder(32);
        sb.Append(batch).Append(':');
        for (int l = 0; l < levels; l++) sb.Append(shapes[l][0]).Append('x').Append(shapes[l][1]).Append(',');
        string key = sb.ToString();
        if (_refPointCache.TryGetValue(key, out var cached)) return cached;

        var values = new double[length * levels * 2];
        int token = 0;
        foreach (var shape in shapes)
        {
            int h = shape[0], w = shape[1];
            double invW = 1.0 / w, invH = 1.0 / h;
            for (int y = 0; y < h; y++)
            {
                double ny = (y + 0.5) * invH;
                for (int x = 0; x < w; x++, token++)
                {
                    double nx = (x + 0.5) * invW;
                    int baseIdx = token * levels * 2;
                    for (int l = 0; l < levels; l++)
                    {
                        values[baseIdx + l * 2] = nx;
                        values[baseIdx + l * 2 + 1] = ny;
                    }
                }
            }
        }
        var table = new Tensor<double>(new[] { 1, length, levels, 2 }, new Vector<double>(values)).Cast<T>();
        var result = batch == 1 ? table : _engine.TensorBroadcastTo(table, new[] { batch, length, levels, 2 });
        // The engine reuses the memory of a prediction's tensors afterwards, so the kept points own their values.
        result = new Tensor<T>(result.ToArray(), result.Shape.ToArray());
        if (_refPointCache.Count > 16) _refPointCache.Clear();
        _refPointCache[key] = result;
        return result;
    }
}

/// <summary>
/// Mask2Former (Cheng et al. 2022; facebookresearch/Mask2Former): a multi-scale backbone, the MSDeformAttn pixel
/// decoder and the masked-attention transformer decoder with a linear <c>K + 1</c> class head and a 3-layer mask MLP.
/// Every layer is held in the model's layer list except the deformable encoder layers, which the model registers as one
/// parameter component (<see cref="EncoderComponent"/>).
/// </summary>
internal sealed class Mask2FormerNetwork<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly List<ILayer<T>> _decoderLayers;

    public Mask2FormerNetwork(IEngine engine, List<LayerBase<T>> layers, Mask2FormerNetworkConfiguration configuration, Random random,
        IMultiScaleBackbone<T>? suppliedBackbone = null)
        : this(engine, layers, configuration, suppliedBackbone ?? MultiScaleBackbones.Create(engine, layers, configuration.Backbone, random), random)
    {
    }

    /// <summary>
    /// Builds the pixel decoder and the transformer decoder on a given backbone (ODISE's diffusion feature extractor);
    /// <see cref="Mask2FormerNetworkConfiguration.Backbone"/> is not read.
    /// </summary>
    /// <param name="engine">The engine.</param>
    /// <param name="layers">Receives the network's layers.</param>
    /// <param name="configuration">The configuration.</param>
    /// <param name="backbone">The backbone.</param>
    /// <param name="trainingRandom">The model's seeded generator, which draws the loss's sampled mask points, or null.</param>
    public Mask2FormerNetwork(IEngine engine, List<LayerBase<T>> layers, Mask2FormerNetworkConfiguration configuration, IMultiScaleBackbone<T> backbone,
        Random? trainingRandom = null)
    {
        _constructionEngine = engine;
        TrainingRandom = trainingRandom;
        Configuration = configuration;
        if (configuration.Dim % configuration.Heads != 0 || configuration.Dim % configuration.EncoderHeads != 0)
            throw new ArgumentException("The attention heads must divide the hidden width.");
        Backbone = backbone ?? throw new ArgumentNullException(nameof(backbone));
        // Supplied layers are in the model's list but not in this one, which follows them there.
        PixelDecoderLayerStart = layers.Count + ((backbone as SuppliedLayersBackbone<T>)?.Layers.Count ?? 0);
        PixelDecoder = new MSDeformAttnPixelDecoder<T>(engine, layers, Backbone.Channels, configuration);
        Spec = configuration.DecoderSpec;
        _decoderLayers = Mask2FormerTransformerDecoder.CreateLayers<T>(Spec).ToList();
        layers.AddRange(_decoderLayers.Cast<LayerBase<T>>());
        EncoderComponent = new DelegatingCvParameterModule<T>(() => PixelDecoder.EncoderLayers);
    }

    public Mask2FormerNetworkConfiguration Configuration { get; }

    /// <summary>The model's seeded generator (it first initializes the backbone), which draws the set-prediction loss's
    /// sampled mask points; null for a network built on a given backbone without one.</summary>
    internal Random? TrainingRandom { get; }

    public Mask2FormerDecoderSpec Spec { get; }

    /// <summary>The transformer decoder's layers, in <see cref="Mask2FormerDecoderSpec"/> order.</summary>
    public IReadOnlyList<ILayer<T>> DecoderLayers => _decoderLayers;

    public IMultiScaleBackbone<T> Backbone { get; }

    /// <summary>
    /// The index in the model's layer list where the pixel decoder's layers begin: a backbone built into that list ends there.
    /// </summary>
    public int PixelDecoderLayerStart { get; }

    public MSDeformAttnPixelDecoder<T> PixelDecoder { get; }

    /// <summary>
    /// The transformer decoder's <c>nn.Embedding</c> tables (<c>query_feat</c>, <c>query_embed</c>, <c>level_embed</c>), which
    /// detectron2's solver trains without weight decay (<c>WEIGHT_DECAY_EMBED</c> 0). The pixel decoder's
    /// <c>level_embed</c> is an <c>nn.Parameter</c> in the reference and decays like any weight.
    /// </summary>
    public IEnumerable<ILayer<T>> EmbeddingLayers()
    {
        if (Spec.LearnedQueryFeatures) yield return _decoderLayers[Spec.QueryFeaturesIndex];
        yield return _decoderLayers[Spec.QueryEmbedIndex];
        if (Spec.Levels > 1) yield return _decoderLayers[Spec.LevelIndex];
    }

    /// <summary>
    /// detectron2's solver over a model whose layer list holds this network's backbone first (Mask2Former, OneFormer,
    /// OMG-Seg): the backbone is the first <see cref="PixelDecoderLayerStart"/> layers, the embeddings are
    /// <see cref="EmbeddingLayers"/>, and the deformable encoder layers are walked with the model's layers for their norms.
    /// </summary>
    internal AiDotNet.Optimizers.AdamWOptimizer<T, Tensor<T>, Tensor<T>> CreateSolver(DetectronSolver solver,
        IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<ILayer<T>> layers, IEnumerable<ILayer<T>> modelModules)
        => solver.Create(parameters, layers.Take(PixelDecoderLayerStart), EmbeddingLayers(),
            modelModules.Cast<object?>().Concat(PixelDecoder.EncoderLayers));

    /// <summary>The deformable encoder layers as one parameter source.</summary>
    public CvParameterModule<T> EncoderComponent { get; }

    /// <summary>Backbone and pixel decoder: the mask features <c>[B, D, H/4, W/4]</c> and the three memory levels.</summary>
    public (Tensor<T> MaskFeatures, List<Mask2FormerMemoryLevel<T>> Levels) Encode(Tensor<T> image)
        => PixelDecoder.Forward(Backbone.Forward(image));

    /// <summary>The transformer decoder's predictions (initial queries, then one per layer).</summary>
    public IReadOnlyList<Mask2FormerPrediction<T>> Decode(Tensor<T> maskFeatures, IReadOnlyList<Mask2FormerMemoryLevel<T>> levels,
        Tensor<T>? initialQueries = null)
    {
        int b = maskFeatures.Shape[0], d = maskFeatures.Shape[1], h = maskFeatures.Shape[2], w = maskFeatures.Shape[3];
        return Mask2FormerTransformerDecoder.Run(_decoderLayers, 0, Spec, levels,
            _engine.Reshape(maskFeatures, new[] { b, d, h * w }), h, w, initialQueries);
    }

    /// <summary>The learned query positions (<c>query_embed</c>) <c>[N, D]</c>.</summary>
    public Tensor<T> QueryPositions()
        => _decoderLayers[Spec.QueryEmbedIndex].Forward(
            _engine.TensorOneHot<T>(_engine.TensorArange<int>(0, Spec.Queries, 1), Spec.Queries));

    /// <summary>The transformer decoder run from given queries and positions <c>[B, M, D]</c>.</summary>
    public IReadOnlyList<Mask2FormerPrediction<T>> DecodeQueries(Tensor<T> maskFeatures, IReadOnlyList<Mask2FormerMemoryLevel<T>> levels,
        Tensor<T> queries, Tensor<T> positions)
    {
        int b = maskFeatures.Shape[0], d = maskFeatures.Shape[1], h = maskFeatures.Shape[2], w = maskFeatures.Shape[3];
        return Mask2FormerTransformerDecoder.RunWithQueries(_decoderLayers, 0, Spec, levels,
            _engine.Reshape(maskFeatures, new[] { b, d, h * w }), h, w, queries, positions);
    }

    public IReadOnlyList<Mask2FormerPrediction<T>> Forward(Tensor<T> image)
    {
        var (maskFeatures, levels) = Encode(image);
        return Decode(maskFeatures, levels);
    }

    /// <summary>
    /// Mask2Former's <c>semantic_inference</c> at <paramref name="height"/> x <paramref name="width"/>: the mask logits are
    /// upsampled (bilinear, <c>align_corners=False</c>), and the per-class score is
    /// <c>sum_q softmax(class_q)[k] * sigmoid(mask_q)</c> over the classes without no-object. <c>[B, K, H, W]</c>.
    /// </summary>
    public static Tensor<T> SemanticInference(IEngine engine, Mask2FormerPrediction<T> prediction, int height, int width)
    {
        var classLogits = prediction.ClassLogits;
        int b = classLogits.Shape[0], n = classLogits.Shape[1], k = classLogits.Shape[2] - 1;
        var probabilities = engine.TensorSlice(engine.TensorSoftmax(classLogits, 2), new[] { 0, 0, 0 }, new[] { b, n, k }); // [B, N, K]
        var masks = engine.TensorSigmoid(Mask2FormerTransformerDecoder.ResizeMasks(
            prediction.MaskLogits, prediction.Height, prediction.Width, height, width));               // [B, N, HW]
        var scores = engine.TensorMatMul(engine.TensorPermute(probabilities, new[] { 0, 2, 1 }), masks); // [B, K, HW]
        return engine.Reshape(scores, new[] { b, k, height, width });
    }

    /// <summary>
    /// The value of the objective a model of this family trains, for <see cref="ITrainingObjectiveProvider{T}"/>: the
    /// set-prediction loss when Train runs it, else the standard objective Train then descends (the configured loss on
    /// the training forward, through <see cref="NeuralNetworkBase{T}.EvaluateTrainingObjective"/>). Nothing is recorded
    /// for gradients and no parameter or other state changes (running statistics do not advance, and the random progress
    /// of the drop-path masks and sampled points is put back); the caller's training mode (dropout) is kept.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="setPredictionLoss">The model's set-prediction loss of <c>(input, target)</c>, or null when its Train
    /// takes the standard step (a loss function was given to the constructor).</param>
    /// <param name="input">The objective input.</param>
    /// <param name="target">The training target.</param>
    /// <param name="sampledPoints">The generator <paramref name="setPredictionLoss"/> draws its sampled mask points from, or
    /// null. The evaluation draws them from a fixed seed instead and then puts the generator back, so the value is a
    /// function of the weights alone: every step advances the generator, and two evaluations around a step otherwise
    /// compared two different point samples, whose difference (a few tenths on an untrained deep-supervised loss) is
    /// not the step's.</param>
    internal static T EvaluateTrainingObjective(NeuralNetworkBase<T> model, Func<Tensor<T>, Tensor<T>, Tensor<T>>? setPredictionLoss,
        Tensor<T> input, Tensor<T> target, Random? sampledPoints = null)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (setPredictionLoss is null) return model.EvaluateTrainingObjective(input, target);
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGradient = new NoGradScope<T>();
        using var notAStep = model.BeginObjectiveEvaluation();
        var live = sampledPoints is null ? null : LayerCloning.CloneRandom(sampledPoints);
        try
        {
            if (sampledPoints is not null)
                LayerCloning.RestoreRandomInPlace(sampledPoints,
                    AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(ObjectiveEvaluationPointSeed));
            return setPredictionLoss(input, target)[0];
        }
        finally
        {
            if (sampledPoints is not null && live is not null) LayerCloning.RestoreRandomInPlace(sampledPoints, live);
        }
    }

    /// <summary>The seed of the sampled mask points an objective evaluation draws (see <see cref="EvaluateTrainingObjective"/>).</summary>
    private const int ObjectiveEvaluationPointSeed = 42;

    /// <summary>
    /// Mask2Former's training loss: the set-prediction loss (Hungarian matching on <c>2 (-p) + 5 BCE + 5 Dice</c>; class
    /// CE with no-object weight 0.1, mask BCE and Dice weighted 5) summed over every prediction (deep supervision). The
    /// semantic target is turned into one segment per present class at its own resolution, so a class too thin for the
    /// mask-feature grid is still matched and supervised.
    /// </summary>
    /// <remarks>With <paramref name="pointRandom"/>, the matcher and the mask losses read 12544 sampled points
    /// (<see cref="MaskPointSamplingSettings.Mask2Former"/>: uniform points shared by predictions and segments for the
    /// matching, importance sampling with oversample 3 and importance 0.75 for the losses, bilinear with
    /// <c>align_corners=False</c>), as the reference's <c>HungarianMatcher</c> and <c>SetCriterion</c>; without it, every
    /// pixel of the target, with the mask logits resized to it.</remarks>
    public static Tensor<T> SetPredictionLoss(IEngine engine, IReadOnlyList<Mask2FormerPrediction<T>> predictions, Tensor<T> target,
        int classes, int? ignoreIndex, Random? pointRandom = null)
    {
        var final = predictions[predictions.Count - 1];
        int height = target.Rank >= 3 ? target.Shape[target.Rank - 2] : final.Height;
        int width = target.Rank >= 3 ? target.Shape[target.Rank - 1] : final.Width;
        var segments = SemanticSegments(target, classes, final.MaskLogits.Shape[0], height, width, ignoreIndex);
        Tensor<T>? total = null;
        foreach (var prediction in predictions)
        {
            var term = pointRandom is null
                ? MaskSetPredictionLoss.Mask2Former(prediction.ClassLogits, Mask2FormerTransformerDecoder.ResizeMasks(
                    prediction.MaskLogits, prediction.Height, prediction.Width, height, width), segments)
                : MaskSetPredictionLoss.Mask2Former(prediction.ClassLogits, prediction.MaskLogits, segments,
                    MaskPointSamplingSettings.Mask2Former, prediction.Height, prediction.Width, pointRandom.NextDouble, height, width);
            total = total is null ? term : engine.TensorAdd(total, term);
        }
        return total ?? throw new InvalidOperationException("The decoder produced no prediction.");
    }

    /// <summary>
    /// One segment per class present in each image of a semantic target (<c>[B, K, H, W]</c> scores, argmaxed, or a
    /// <c>[B, H, W]</c> class-index map), nearest-sampled to <paramref name="height"/> x <paramref name="width"/>. Pixels
    /// with the ignore label, outside <c>[0, K)</c>, or with an all-zero score vector belong to no segment.
    /// </summary>
    internal static MaskSetPredictionLoss.Segments<T>[] SemanticSegments(Tensor<T> target, int classes, int batch, int height, int width,
        int? ignoreIndex)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        bool isRank4 = target.Rank == 4 && target.Shape[0] == batch && target.Shape[1] == classes;
        bool isRank3 = target.Rank == 3 && target.Shape[0] == batch;
        if (!isRank4 && !isRank3)
        {
            throw new ArgumentException(
                $"The target must be [{batch}, {classes}, H, W] class scores or a [{batch}, H, W] class-index map; got " +
                $"[{string.Join(", ", target.Shape.ToArray())}].", nameof(target));
        }

        int sourceHeight = isRank4 ? target.Shape[2] : target.Shape[1];
        int sourceWidth = isRank4 ? target.Shape[3] : target.Shape[2];
        int hw = height * width;
        var result = new MaskSetPredictionLoss.Segments<T>[batch];

        var yMap = System.Buffers.ArrayPool<int>.Shared.Rent(height);
        var xMap = System.Buffers.ArrayPool<int>.Shared.Rent(width);
        var labels = System.Buffers.ArrayPool<int>.Shared.Rent(hw);
        var presentFlag = new bool[classes];
        var classToIdx = new int[classes];
        try
        {
            for (int y = 0; y < height; y++)
                yMap[y] = Math.Min(sourceHeight - 1, (int)((long)y * sourceHeight / height));
            for (int x = 0; x < width; x++)
                xMap[x] = Math.Min(sourceWidth - 1, (int)((long)x * sourceWidth / width));

            bool directFloat = typeof(T) == typeof(float) && target is not SparseTensor<T> && target.IsContiguous && !target.HasPendingGpuData;
            bool directDouble = typeof(T) == typeof(double) && target is not SparseTensor<T> && target.IsContiguous && !target.HasPendingGpuData;
            double[]? fallbackData = (!directFloat && !directDouble) ? target.Cast<double>().ToArray() : null;
            int plane = sourceHeight * sourceWidth;

            for (int b = 0; b < batch; b++)
            {
                Array.Clear(presentFlag, 0, classes);
                if (isRank4)
                {
                    if (directFloat)
                    {
                        ref float src = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                            ref System.Runtime.InteropServices.MemoryMarshal.GetReference(target.AsSpan()));
                        int bBase = b * classes * plane;
                        for (int y = 0; y < height; y++)
                        {
                            int syOff = yMap[y] * sourceWidth;
                            int rowOff = y * width;
                            for (int x = 0; x < width; x++)
                            {
                                int pOff = bBase + syOff + xMap[x];
                                int best = -1;
                                float max = float.NegativeInfinity, sum = 0f;
                                for (int k = 0; k < classes; k++)
                                {
                                    float v = System.Runtime.CompilerServices.Unsafe.Add(ref src, pOff + k * plane);
                                    sum += Math.Abs(v);
                                    if (v > max) { max = v; best = k; }
                                }
                                int c = sum == 0f ? -1 : best;
                                if (c < 0 || c >= classes || c == ignoreIndex) labels[rowOff + x] = -1;
                                else { labels[rowOff + x] = c; presentFlag[c] = true; }
                            }
                        }
                    }
                    else
                    {
                        ref double src = ref directDouble
                            ? ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(target.AsSpan()))
                            : ref (fallbackData ?? Array.Empty<double>())[0];
                        int bBase = b * classes * plane;
                        for (int y = 0; y < height; y++)
                        {
                            int syOff = yMap[y] * sourceWidth;
                            int rowOff = y * width;
                            for (int x = 0; x < width; x++)
                            {
                                int pOff = bBase + syOff + xMap[x];
                                int best = -1;
                                double max = double.NegativeInfinity, sum = 0.0;
                                for (int k = 0; k < classes; k++)
                                {
                                    double v = System.Runtime.CompilerServices.Unsafe.Add(ref src, pOff + k * plane);
                                    sum += Math.Abs(v);
                                    if (v > max) { max = v; best = k; }
                                }
                                int c = sum == 0.0 ? -1 : best;
                                if (c < 0 || c >= classes || c == ignoreIndex) labels[rowOff + x] = -1;
                                else { labels[rowOff + x] = c; presentFlag[c] = true; }
                            }
                        }
                    }
                }
                else
                {
                    if (directFloat)
                    {
                        ref float src = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                            ref System.Runtime.InteropServices.MemoryMarshal.GetReference(target.AsSpan()));
                        int bBase = b * plane;
                        for (int y = 0; y < height; y++)
                        {
                            int syOff = bBase + yMap[y] * sourceWidth;
                            int rowOff = y * width;
                            for (int x = 0; x < width; x++)
                            {
                                int c = (int)Math.Round(System.Runtime.CompilerServices.Unsafe.Add(ref src, syOff + xMap[x]));
                                if (c < 0 || c >= classes || c == ignoreIndex) labels[rowOff + x] = -1;
                                else { labels[rowOff + x] = c; presentFlag[c] = true; }
                            }
                        }
                    }
                    else
                    {
                        ref double src = ref directDouble
                            ? ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(target.AsSpan()))
                            : ref (fallbackData ?? Array.Empty<double>())[0];
                        int bBase = b * plane;
                        for (int y = 0; y < height; y++)
                        {
                            int syOff = bBase + yMap[y] * sourceWidth;
                            int rowOff = y * width;
                            for (int x = 0; x < width; x++)
                            {
                                int c = (int)Math.Round(System.Runtime.CompilerServices.Unsafe.Add(ref src, syOff + xMap[x]));
                                if (c < 0 || c >= classes || c == ignoreIndex) labels[rowOff + x] = -1;
                                else { labels[rowOff + x] = c; presentFlag[c] = true; }
                            }
                        }
                    }
                }

                int presentCount = 0;
                for (int k = 0; k < classes; k++)
                {
                    if (presentFlag[k]) classToIdx[k] = presentCount++;
                }
                var present = new int[presentCount];
                for (int k = 0; k < classes; k++)
                {
                    if (presentFlag[k]) present[classToIdx[k]] = k;
                }

                var masks = new Tensor<T>(new[] { presentCount, hw });
                if (presentCount > 0)
                {
                    var dstSpan = masks.AsWritableSpan();
                    T one = ops.One;
                    for (int p = 0; p < hw; p++)
                    {
                        int c = labels[p];
                        if (c >= 0) dstSpan[classToIdx[c] * hw + p] = one;
                    }
                }
                result[b] = new MaskSetPredictionLoss.Segments<T>(masks, present);
            }
            return result;
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(yMap);
            System.Buffers.ArrayPool<int>.Shared.Return(xMap);
            System.Buffers.ArrayPool<int>.Shared.Return(labels);
        }
    }
}
