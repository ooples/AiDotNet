using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Panoptic;

/// <summary>
/// Sizes of CUPS's Panoptic Cascade Mask R-CNN (visinf/cups, <c>cups/model/Panoptic-Cascade-Mask-R-CNN.yaml</c> on
/// detectron2's <c>Base-Panoptic-FPN.yaml</c>): a DINO ResNet-50, a 256-wide FPN, the Panoptic FPN semantic head and the
/// cascade instance head.
/// </summary>
internal sealed record CUPSConfiguration
{
    /// <summary>Image channels.</summary>
    public int InputChannels { get; init; } = 3;

    /// <summary>Bottleneck blocks per ResNet stage (ResNet-50: 3, 4, 6, 3).</summary>
    public int[] BackboneBlocks { get; init; } = { 3, 4, 6, 3 };

    /// <summary>Stem width; the stages are 1, 1, 2, 4 and 8 times as wide (bottleneck widths, expansion 4).</summary>
    public int BackboneWidth { get; init; } = 64;

    /// <summary>FPN width (detectron2 <c>FPN.OUT_CHANNELS</c>).</summary>
    public int FpnChannels { get; init; } = 256;

    /// <summary>Semantic head width (<c>SEM_SEG_HEAD.CONVS_DIM</c>).</summary>
    public int SemanticChannels { get; init; } = 128;

    /// <summary>Group-norm groups of the semantic head (<c>SEM_SEG_HEAD.NORM = "GN"</c>, 32 groups).</summary>
    public int SemanticGroups { get; init; } = 32;

    /// <summary>Hidden width of each cascade stage's two-FC box head (<c>ROI_BOX_HEAD.FC_DIM</c>).</summary>
    public int BoxHeadDimension { get; init; } = 1024;

    /// <summary>Pseudo classes (<c>DATA.NUM_PSEUDO_CLASSES</c>).</summary>
    public int Classes { get; init; } = 27;

    /// <summary>Stage widths for the ResNet trunk: stem, then the four bottleneck widths.</summary>
    internal int[] TrunkWidths => new[] { BackboneWidth, BackboneWidth, 2 * BackboneWidth, 4 * BackboneWidth, 8 * BackboneWidth };

    /// <summary>Channels of res2-res5.</summary>
    internal int[] StageChannels => TrunkWidths.Skip(1).Select(w => 4 * w).ToArray();
}

/// <summary>
/// CUPS's panoptic network without the instance head: the DINO ResNet-50 backbone, the FPN (P2-P5) and the Panoptic FPN
/// semantic head (Kirillov et al. 2019), with detectron2's input normalization.
/// </summary>
/// <remarks>
/// <para>
/// detectron2 modules mirrored: <c>build_resnet_backbone</c> (torchvision-style stride in the 3x3, BatchNorm, every
/// stage trained, <c>FREEZE_AT 0</c>), <c>FPN</c> (lateral 1x1 and output 3x3 convolutions without bias, each followed by
/// the norm; top-down nearest 2x upsampling and sum) and <c>SemSegFPNHead</c> (per level
/// <c>max(1, log2(stride) - 2)</c> blocks of conv3x3 + GN(32) + ReLU, each followed by a bilinear 2x upsampling while
/// the level is coarser than stride 4; the levels are summed, a 1x1 predictor gives the logits and a bilinear 4x
/// upsampling brings them to the image).
/// </para>
/// <para>
/// The semantic head predicts every pseudo class. CUPS's detectron2 head predicts the stuff classes plus one merged
/// "thing" class, a split that is only known once the pseudo labels are seen; this model fits that split after
/// construction (<see cref="CUPS{T}.FitThingStuffSplit"/>), so the head keeps one logit per pseudo class.
/// </para>
/// </remarks>
internal sealed class CUPSNetwork<T> : ILayerAliasOwner<T>
{
    public void RebindLayerAliases(IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> previousLayers, IReadOnlyList<AiDotNet.Interfaces.ILayer<T>> replacementLayers)
        => LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "CUPS");

    /// <summary>The FPN levels (P2-P5) and their strides.</summary>
    internal const int Levels = 4;

    /// <summary>The image side must divide by the coarsest stride.</summary>
    internal const int Divisor = 32;

    // detectron2 MODEL.PIXEL_MEAN / PIXEL_STD as CUPS sets them, for an image in [0, 1].
    private static readonly double[] PixelMean = { 0.485, 0.456, 0.406 };
    private static readonly double[] PixelStd = { 0.229, 0.224, 0.225 };

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal sealed record SemanticBlock(ConvolutionalLayer<T> Conv, GroupNormalizationLayer<T> Norm, bool Upsample);

    internal CUPSNetwork(IEngine engine, List<LayerBase<T>> layers, CUPSConfiguration configuration)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        Validate(c);
        _constructionEngine = engine;
        Configuration = c;

        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }

        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        ConvolutionalLayer<T> Conv(int inputs, int outputs, int kernel, bool bias) => Add(ConvolutionalLayer<T>.WithInputDepth(
            inputs, outputs, kernel, 1, kernel / 2, identity, biasMode: bias ? Enums.BiasMode.Always : Enums.BiasMode.Never));

        // The library's ResNet backbone, at CUPS's depth and width; its layers are this network's.
        Backbone = new AiDotNet.ComputerVision.Detection.Backbones.ResNet<T>(new ResNetTrunkConfiguration(
            (int[])c.BackboneBlocks.Clone(), true, c.InputChannels, c.TrunkWidths));
        layers.AddRange(Backbone.Layers.Cast<LayerBase<T>>());
        var stages = c.StageChannels;
        for (int i = 0; i < Levels; i++)
        {
            LateralConvs.Add(Conv(stages[i], c.FpnChannels, 1, false));
            LateralNorms.Add(Add(new BatchNormalizationLayer<T>(c.FpnChannels, 1e-5, 0.9)));
            OutputConvs.Add(Conv(c.FpnChannels, c.FpnChannels, 3, false));
            OutputNorms.Add(Add(new BatchNormalizationLayer<T>(c.FpnChannels, 1e-5, 0.9)));
        }

        for (int level = 0; level < Levels; level++)
        {
            var head = new List<SemanticBlock>();
            int length = SemanticHeadLength(level);
            for (int k = 0; k < length; k++)
            {
                head.Add(new SemanticBlock(
                    Conv(k == 0 ? c.FpnChannels : c.SemanticChannels, c.SemanticChannels, 3, false),
                    Add(new GroupNormalizationLayer<T>(c.SemanticGroups, c.SemanticChannels, 1e-5)),
                    level > 0));
            }
            SemanticHeads.Add(head);
        }

        Predictor = Conv(c.SemanticChannels, c.Classes, 1, true);
    }

    private static void Validate(CUPSConfiguration c)
    {
        if (c.InputChannels < 1) throw new ArgumentException("CUPS needs at least one image channel.", nameof(c));
        if (c.BackboneBlocks is null || c.BackboneBlocks.Length != 4 || c.BackboneBlocks.Any(b => b < 1))
            throw new ArgumentException("The ResNet backbone has four stages of at least one bottleneck block.", nameof(c));
        if (c.BackboneWidth < 1 || c.FpnChannels < 1 || c.BoxHeadDimension < 1)
            throw new ArgumentException("The backbone, FPN and box-head widths must be positive.", nameof(c));
        if (c.SemanticGroups < 1 || c.SemanticChannels < 1 || c.SemanticChannels % c.SemanticGroups != 0)
            throw new ArgumentException("The semantic head width must divide into its group-norm groups.", nameof(c));
        if (c.Classes < 1) throw new ArgumentException("CUPS needs at least one pseudo class.", nameof(c));
    }

    /// <summary>detectron2's <c>max(1, log2(stride) - log2(common_stride))</c> for P2-P5 (strides 4 to 32).</summary>
    internal static int SemanticHeadLength(int level) => Math.Max(1, level);

    public CUPSConfiguration Configuration { get; }

    public AiDotNet.ComputerVision.Detection.Backbones.ResNet<T> Backbone { get; }

    public ResNetTrunk<T> Trunk => Backbone.Trunk;

    public List<ConvolutionalLayer<T>> LateralConvs { get; } = new();

    public List<BatchNormalizationLayer<T>> LateralNorms { get; } = new();

    public List<ConvolutionalLayer<T>> OutputConvs { get; } = new();

    public List<BatchNormalizationLayer<T>> OutputNorms { get; } = new();

    public List<List<SemanticBlock>> SemanticHeads { get; } = new();

    public ConvolutionalLayer<T> Predictor { get; }

    /// <summary>The first layer of the semantic head (the layers before it are the backbone and the FPN).</summary>
    public LayerBase<T> FirstSemanticLayer => SemanticHeads[0][0].Conv;

    /// <summary>
    /// Runs the backbone and the FPN on <paramref name="images"/> <c>[B, C, H, W]</c> (H and W multiples of 32,
    /// values in [0, 1]) and returns P2-P5.
    /// </summary>
    public List<Tensor<T>> Pyramid(Tensor<T> images)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        var c = Configuration;
        if (images.Rank != 4 || images.Shape[1] != c.InputChannels || images.Shape[2] % Divisor != 0 || images.Shape[3] % Divisor != 0)
            throw new ArgumentException(
                $"CUPS reads [B, {c.InputChannels}, H, W] images with sides that are multiples of {Divisor}.", nameof(images));
        var stages = Trunk.Forward(Normalize(images));
        var pyramid = new Tensor<T>[Levels];
        Tensor<T>? previous = null;
        for (int i = Levels - 1; i >= 0; i--)
        {
            var lateral = LateralNorms[i].Forward(LateralConvs[i].Forward(stages[i]));
            if (previous is not null)
                lateral = _engine.TensorAdd(lateral, _engine.Interpolate(previous,
                    new[] { lateral.Shape[2], lateral.Shape[3] }, InterpolateMode.Nearest, false));
            previous = lateral;
            pyramid[i] = OutputNorms[i].Forward(OutputConvs[i].Forward(lateral));
        }
        return pyramid.ToList();
    }

    /// <summary>The Panoptic FPN semantic logits <c>[B, K, H, W]</c> of P2-P5.</summary>
    public Tensor<T> Semantic(IReadOnlyList<Tensor<T>> pyramid)
    {
        Tensor<T>? sum = null;
        for (int level = 0; level < Levels; level++)
        {
            var x = pyramid[level];
            foreach (var block in SemanticHeads[level])
            {
                x = _engine.ReLU(block.Norm.Forward(block.Conv.Forward(x)));
                if (block.Upsample)
                    x = _engine.Interpolate(x, new[] { 2 * x.Shape[2], 2 * x.Shape[3] }, InterpolateMode.Bilinear, false);
            }
            sum = sum is null ? x : _engine.TensorAdd(sum, x);
        }
        var logits = Predictor.Forward(sum ?? throw new InvalidOperationException("The semantic head has no pyramid levels."));
        return _engine.Interpolate(logits, new[] { 4 * logits.Shape[2], 4 * logits.Shape[3] }, InterpolateMode.Bilinear, false);
    }

    private Tensor<T> Normalize(Tensor<T> images)
    {
        if (images.Shape[1] != 3) return images;
        var mean = new Tensor<double>(PixelMean.ToArray(), new[] { 1, 3, 1, 1 }).Cast<T>();
        var scale = new Tensor<double>(PixelStd.Select(v => 1.0 / v).ToArray(), new[] { 1, 3, 1, 1 }).Cast<T>();
        var shape = images.Shape.ToArray();
        return _engine.TensorMultiply(
            _engine.TensorSubtract(images, _engine.TensorBroadcastTo(mean, shape)), _engine.TensorBroadcastTo(scale, shape));
    }

    /// <summary>Draws the backbone's reference initialization (He-normal convolutions, unit norms).</summary>
    public void Initialize(Random random) => Trunk.InitializeLikeReference(random);

    /// <summary>Parameters of the backbone, the FPN and the semantic head (the layers this network adds).</summary>
    internal static long ParameterCount(CUPSConfiguration c)
    {
        long count = 0;
        var widths = c.TrunkWidths;
        count += 49L * c.InputChannels * widths[0] + 2L * widths[0];                       // stem conv + BN
        int inputs = widths[0];
        for (int s = 0; s < 4; s++)
        {
            int width = widths[s + 1], outputs = 4 * width;
            for (int b = 0; b < c.BackboneBlocks[s]; b++)
            {
                count += (long)inputs * width + 2L * width;                                 // 1x1
                count += 9L * width * width + 2L * width;                                   // 3x3
                count += (long)width * outputs + 2L * outputs;                              // 1x1 expansion
                if (b == 0) count += (long)inputs * outputs + 2L * outputs;                 // projection shortcut
                inputs = outputs;
            }
        }

        foreach (int channels in c.StageChannels)
            count += (long)channels * c.FpnChannels + 2L * c.FpnChannels                     // lateral + BN
                + 9L * c.FpnChannels * c.FpnChannels + 2L * c.FpnChannels;                   // output + BN
        for (int level = 0; level < Levels; level++)
            for (int k = 0; k < SemanticHeadLength(level); k++)
                count += 9L * (k == 0 ? c.FpnChannels : c.SemanticChannels) * c.SemanticChannels + 2L * c.SemanticChannels;
        count += (long)c.SemanticChannels * c.Classes + c.Classes;                           // predictor
        return count;
    }

    /// <summary>
    /// Parameters of the cascade instance head (<see cref="CascadeMaskRCNNHead{T}"/>): the RPN (shared 3x3 conv, one
    /// sigmoid objectness logit and four deltas for each of three anchors, matching detectron2 StandardRPNHead),
    /// three stages of two FCs with a classifier over
    /// the K classes and the background and a class-agnostic box regressor, and the four-conv mask head with its
    /// deconvolution and per-class predictor.
    /// </summary>
    internal static long InstanceHeadParameterCount(CUPSConfiguration c)
    {
        const int anchors = 3, roi = 7, maskWidth = 256;
        long ch = c.FpnChannels, fc = c.BoxHeadDimension, k = c.Classes;
        long rpn = 9 * ch * ch + ch + ch * anchors + anchors + ch * 4 * anchors + 4 * anchors;
        long stage = (roi * roi * ch * fc + fc) + (fc * fc + fc) + (fc * (k + 1) + k + 1) + (fc * 4 + 4);
        long mask = 9 * ch * maskWidth + maskWidth + 3 * (9L * maskWidth * maskWidth + maskWidth)
            + (4L * maskWidth * maskWidth + maskWidth) + (maskWidth * k + k);
        return rpn + 3 * stage + mask;
    }
}
