using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>The ultralytics model generations the YOLO instance segmenters build.</summary>
internal enum YoloSegmentationFamily
{
    /// <summary>yolov8-seg.yaml: Conv/C2f backbone, SPPF, C2f PAN-FPN, the legacy Segment head.</summary>
    V8,

    /// <summary>yolov9c-seg.yaml / yolov9e-seg.yaml: GELAN (RepNCSPELAN4, ADown, SPPELAN), the legacy Segment head.</summary>
    V9,

    /// <summary>yolo11-seg.yaml: C3k2 backbone, SPPF, C2PSA, C3k2 PAN-FPN, the depth-wise Segment head.</summary>
    V11,

    /// <summary>yolo12-seg.yaml: C3k2 and A2C2f area attention (no SPPF, no C2PSA), the depth-wise Segment head.</summary>
    V12,

    /// <summary>yolo26-seg.yaml: YOLO11's layout with the residual SPPF and attention C3k2, the end-to-end Segment26.</summary>
    V26,
}

/// <summary>
/// The full YOLO instance-segmentation network of one ultralytics model: backbone, PAN-FPN neck and the
/// <see cref="YoloSegmentHead{T}"/>, built from the library's YOLO blocks as the model's YAML lays them out.
/// </summary>
/// <remarks>
/// Every ultralytics segmentation YAML shares one neck topology: upsample P5 and fuse it with P4, upsample and fuse
/// with P3 (the P3 output), downsample and fuse with the P4 result (the P4 output), downsample and fuse with P5 (the
/// P5 output). Only the blocks differ. The layer at ultralytics index <c>k</c> is <c>model.k</c> in the state dict;
/// with the backbone's last index <c>b</c>, the neck's blocks are <c>b+3, b+6, b+7, b+9, b+10, b+12</c> and the
/// head is <c>b+13</c>.
/// </remarks>
internal sealed class YoloSegmentationNetwork<T>
{
    private const int NumMasks = 32;
    private readonly List<LayerBase<T>> _stages;
    private readonly int[] _taps;
    private readonly YoloV9CompositeBackbone<T>? _dual;
    private readonly LayerBase<T> _topDown4;
    private readonly LayerBase<T> _topDown3;
    private readonly LayerBase<T> _down3;
    private readonly LayerBase<T> _bottomUp4;
    private readonly LayerBase<T> _down4;
    private readonly LayerBase<T> _bottomUp5;
    private readonly YoloSegmentHead<T> _head;
    private readonly List<LayerBase<T>> _layers;

    /// <summary>Builds the network and appends every layer it owns to <paramref name="layers"/>.</summary>
    internal YoloSegmentationNetwork(YoloSegmentationFamily family, ModelSize size, int numClasses, List<LayerBase<T>> layers)
    {
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        _layers = layers ?? throw new ArgumentNullException(nameof(layers));
        Family = family;
        int[] levels;
        int prototypeWidth;
        bool legacy = family is YoloSegmentationFamily.V8 or YoloSegmentationFamily.V9;
        switch (family)
        {
            case YoloSegmentationFamily.V8:
            {
                _stages = YOLOv8Backbone<T>.CreateStages(size);
                _taps = new[] { 4, 6, 9 };
                var pan = YOLOv8Neck<T>.BuildBlocks(size);
                (_topDown4, _topDown3, _down3, _bottomUp4, _down4, _bottomUp5) =
                    (pan.TopDown4, pan.TopDown3, pan.Down3, pan.BottomUp4, pan.Down4, pan.BottomUp5);
                levels = pan.LevelChannels.ToArray();
                prototypeWidth = YoloScale.ForV8(size).Channels(256);
                break;
            }
            case YoloSegmentationFamily.V11:
            {
                _stages = YOLOv11Backbone<T>.CreateStages(size);
                _taps = new[] { 4, 6, 10 };
                var pan = YOLOv11Neck<T>.BuildBlocks(size);
                (_topDown4, _topDown3, _down3, _bottomUp4, _down4, _bottomUp5) =
                    (pan.TopDown4, pan.TopDown3, pan.Down3, pan.BottomUp4, pan.Down4, pan.BottomUp5);
                levels = pan.LevelChannels.ToArray();
                prototypeWidth = YoloScale.ForV11(size).Channels(256);
                break;
            }
            case YoloSegmentationFamily.V9:
            {
                var c = YoloV9Config.For(size);
                _stages = c.BuildStages<T>();
                // The dual (E) backbone runs a second, CBLinear/CBFuse-linked copy whose stages 4, 6 and 8 are the taps.
                if (c.DualBackbone)
                    _dual = new YoloV9CompositeBackbone<T>(c, new[] { 0, 2, 4, 6, 8 }, new[] { 0, 1, 3, 5, 7 });
                _stages.Add(new SPPELANBlock<T>(c.Spp[0], c.Spp[1]));                   // model.9: SPPELAN on P5
                _taps = new[] { 4, 6, _stages.Count - 1 };
                _topDown4 = YoloV9Config.Elan<T>(c.Td4);
                _topDown3 = YoloV9Config.Elan<T>(c.Td3);
                _down3 = c.Down<T>(c.HeadDowns[0]);
                _bottomUp4 = YoloV9Config.Elan<T>(c.Bu4);
                _down4 = c.Down<T>(c.HeadDowns[1]);
                _bottomUp5 = YoloV9Config.Elan<T>(c.Bu5);
                levels = new[] { c.Td3[0], c.Bu4[0], c.Bu5[0] };
                prototypeWidth = 256;
                break;
            }
            case YoloSegmentationFamily.V12:
            {
                // yolo12-seg.yaml (Tian, Ye, Doermann 2025): the l and x scales make A2C2f residual with mlp_ratio 1.2.
                var s = YoloScale.ForV11(size);
                bool c3k = s.ForcesC3k;
                bool large = size is ModelSize.Large or ModelSize.XLarge;
                double mlpRatio = large ? 1.2 : 2.0;
                int c64 = s.Channels(64), c128 = s.Channels(128), c256 = s.Channels(256), c512 = s.Channels(512), c1024 = s.Channels(1024);
                _stages = new List<LayerBase<T>>
                {
                    new YoloConv<T>(c64, 3, 2),                                           // 0  P1/2
                    new YoloConv<T>(c128, 3, 2),                                          // 1  P2/4
                    new C3k2Block<T>(c256, s.Repeats(2), c3k, 0.25),                      // 2
                    new YoloConv<T>(c256, 3, 2),                                          // 3  P3/8
                    new C3k2Block<T>(c512, s.Repeats(2), c3k, 0.25),                      // 4  -> P3
                    new YoloConv<T>(c512, 3, 2),                                          // 5  P4/16
                    new A2C2fBlock<T>(c512, s.Repeats(4), true, 4, large, mlpRatio),      // 6  -> P4
                    new YoloConv<T>(c1024, 3, 2),                                         // 7  P5/32
                    new A2C2fBlock<T>(c1024, s.Repeats(4), true, 1, large, mlpRatio),     // 8  -> P5
                };
                _taps = new[] { 4, 6, 8 };
                _topDown4 = new A2C2fBlock<T>(c512, s.Repeats(2), false);                // 11
                _topDown3 = new A2C2fBlock<T>(c256, s.Repeats(2), false);                // 14
                _down3 = new YoloConv<T>(c256, 3, 2);                                     // 15
                _bottomUp4 = new A2C2fBlock<T>(c512, s.Repeats(2), false);               // 17
                _down4 = new YoloConv<T>(c512, 3, 2);                                     // 18
                _bottomUp5 = new C3k2Block<T>(c1024, s.Repeats(2), true);                 // 20
                levels = new[] { c256, c512, c1024 };
                prototypeWidth = s.Channels(256);
                break;
            }
            case YoloSegmentationFamily.V26:
            {
                // yolo26-seg.yaml: YOLO11's backbone with SPPF(k=5, n=3, shortcut) and an attention C3k2 last.
                var s = YoloScale.ForV11(size);
                bool c3k = s.ForcesC3k;
                int c64 = s.Channels(64), c128 = s.Channels(128), c256 = s.Channels(256), c512 = s.Channels(512), c1024 = s.Channels(1024);
                int n = s.Repeats(2);
                _stages = new List<LayerBase<T>>
                {
                    new YoloConv<T>(c64, 3, 2),                                           // 0  P1/2
                    new YoloConv<T>(c128, 3, 2),                                          // 1  P2/4
                    new C3k2Block<T>(c256, n, c3k, 0.25),                                 // 2
                    new YoloConv<T>(c256, 3, 2),                                          // 3  P3/8
                    new C3k2Block<T>(c512, n, c3k, 0.25),                                 // 4  -> P3
                    new YoloConv<T>(c512, 3, 2),                                          // 5  P4/16
                    new C3k2Block<T>(c512, n, true),                                      // 6  -> P4
                    new YoloConv<T>(c1024, 3, 2),                                         // 7  P5/32
                    new C3k2Block<T>(c1024, n, true),                                     // 8
                    new SPPFLayer<T>(c1024, c1024, 5, activateReduction: false, shortcut: true), // 9
                    new C2PSABlock<T>(c1024, n),                                          // 10 -> P5
                };
                _taps = new[] { 4, 6, 10 };
                _topDown4 = new C3k2Block<T>(c512, n, true);                              // 13
                _topDown3 = new C3k2Block<T>(c256, n, true);                              // 16
                _down3 = new YoloConv<T>(c256, 3, 2);                                     // 17
                _bottomUp4 = new C3k2Block<T>(c512, n, true);                             // 19
                _down4 = new YoloConv<T>(c512, 3, 2);                                     // 20
                _bottomUp5 = new C3k2Block<T>(c1024, s.Repeats(1), true, 0.5, true, attention: true); // 22
                levels = new[] { c256, c512, c1024 };
                prototypeWidth = s.Channels(256);
                break;
            }
            default:
                throw new ArgumentOutOfRangeException(nameof(family), family, "Unknown YOLO segmentation family.");
        }

        layers.AddRange(_stages);
        if (_dual is not null) layers.AddRange(_dual.Layers());
        layers.Add(_topDown4);
        layers.Add(_topDown3);
        layers.Add(_down3);
        layers.Add(_bottomUp4);
        layers.Add(_down4);
        layers.Add(_bottomUp5);
        bool endToEnd = family == YoloSegmentationFamily.V26;
        _head = new YoloSegmentHead<T>(levels, numClasses, NumMasks, prototypeWidth, endToEnd ? 1 : 16, legacy, endToEnd, layers);
    }

    /// <summary>The model generation this network builds.</summary>
    internal YoloSegmentationFamily Family { get; }

    /// <summary>True when boxes are corners (<c>xyxy</c>, YOLO26) rather than centre and size.</summary>
    internal bool CornerBoxes => Family == YoloSegmentationFamily.V26;

    /// <summary>The segmentation head.</summary>
    internal YoloSegmentHead<T> Head => _head;

    /// <summary>Runs the network; returns <c>[B, 4 + nc + 32, A]</c> predictions and <c>[B, 32, H/4, W/4]</c> prototypes.</summary>
    internal (Tensor<T> Predictions, Tensor<T> Prototypes) Forward(Tensor<T> input) => _head.Forward(Neck(input));

    /// <summary>
    /// The training forward (ultralytics' head in training mode): the one-to-many raw outputs, the prototypes and, for
    /// YOLO26, the one-to-one raw outputs over neck features cut from the graph (<c>x.detach()</c>, so the one-to-one
    /// loss trains only its own branches) and the <c>Proto26</c> semantic logits. The layers' mode is the caller's.
    /// </summary>
    internal YoloSegmentationTrainingOutputs<T> ForwardTraining(Tensor<T> input)
    {
        var features = Neck(input);
        var oneToMany = _head.ForwardBranches(features, oneToOne: false);
        YoloSegmentationRawOutputs<T>? oneToOne = null;
        if (_head.EndToEnd)
        {
            var engine = AiDotNetEngine.Current;
            oneToOne = _head.ForwardBranches(features.Select(f => engine.StopGradient(f)).ToArray(), oneToOne: true);
        }
        var (prototypes, semantic) = _head.ForwardPrototypes(features, semantic: _head.EndToEnd);
        var levels = features.Select(f => (f.Shape[2], f.Shape[3])).ToArray();
        return new YoloSegmentationTrainingOutputs<T>(oneToMany, oneToOne, prototypes, semantic, levels);
    }

    private Tensor<T>[] Neck(Tensor<T> input)
    {
        if (input.Rank != 4)
            throw new ArgumentException($"The YOLO network takes a [B, C, H, W] batch; got rank {input.Rank}.", nameof(input));
        if (input.Shape[2] % 32 != 0 || input.Shape[3] % 32 != 0)
            throw new ArgumentException(
                $"YOLO needs the height and width to be multiples of the largest stride, 32; got {input.Shape[2]}x{input.Shape[3]}.",
                nameof(input));
        var outputs = new List<Tensor<T>>(_stages.Count);
        var x = input;
        int primaryCount = _dual is null ? _stages.Count : _stages.Count - 1;
        for (int i = 0; i < primaryCount; i++) { x = _stages[i].Forward(x); outputs.Add(x); }
        Tensor<T> p3, p4, p5;
        if (_dual is not null)
        {
            var main = _dual.Forward(input, outputs);
            (p3, p4) = (main[4], main[6]);
            p5 = _stages[^1].Forward(main[8]);
        }
        else
        {
            (p3, p4, p5) = (outputs[_taps[0]], outputs[_taps[1]], outputs[_taps[2]]);
        }

        var engine = AiDotNetEngine.Current;
        var n4 = _topDown4.Forward(engine.TensorConcatenate(new[] { UpTo(p5, p4), p4 }, axis: 1));
        var out3 = _topDown3.Forward(engine.TensorConcatenate(new[] { UpTo(n4, p3), p3 }, axis: 1));
        var out4 = _bottomUp4.Forward(engine.TensorConcatenate(new[] { _down3.Forward(out3), n4 }, axis: 1));
        var out5 = _bottomUp5.Forward(engine.TensorConcatenate(new[] { _down4.Forward(out4), p5 }, axis: 1));
        return new[] { out3, out4, out5 };
    }

    private static Tensor<T> UpTo(Tensor<T> x, Tensor<T> target)
        => CvTensorOps<T>.ResizeNearest(x, target.Shape[2], target.Shape[3]);

    /// <summary>
    /// Materializes the lazily sized layers with one inference pass at 32x32 and applies the reference's
    /// non-default initial values (Detect.bias_init and A2C2f's gamma).
    /// </summary>
    internal void Materialize(int inputChannels)
    {
        foreach (var layer in _layers) layer.SetTrainingMode(false);
        // The training forward reaches every layer, the training-only YOLO26 branches included; in evaluation mode it
        // leaves the batch-norm statistics alone.
        ForwardTraining(new Tensor<T>(new[] { 1, inputChannels, 32, 32 }));
        _head.InitializeBiases();
        _head.CopyOneToManyIntoOneToOne();
        foreach (var layer in _layers)
            if (layer is A2C2fBlock<T> a2) a2.InitializeResidualScale();
    }

    /// <summary>
    /// Loads an ultralytics segmentation state dict (<c>model.0...</c>, as <c>SegmentationModel.state_dict()</c> names
    /// it). The network must be materialized first.
    /// </summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        int b;
        if (_dual is null)
        {
            for (int i = 0; i < _stages.Count; i++) LoadBlock(source, _stages[i], $"model.{i}");
            b = _stages.Count - 1;
        }
        else
        {
            // yolov9e-seg.yaml: model.0 is nn.Identity, model.1-9 the primary GELAN, model.10-14 the CBLinear
            // projections of model.1/3/5/7/9, and the main path model.15-28 with the CBFuse layers (16, 18, 21, 24,
            // 27, parameter-free) between its stages; model.29 is SPPELAN.
            int primaryCount = _stages.Count - 1;
            for (int i = 0; i < primaryCount; i++) LoadBlock(source, _stages[i], $"model.{i + 1}");
            _dual.LoadProjectionWeights(source, new[] { "model.10", "model.11", "model.12", "model.13", "model.14" });
            int[] dualIndices = { 15, 17, 19, 20, 22, 23, 25, 26, 28 };
            for (int i = 0; i < _dual.Stages.Count; i++) LoadBlock(source, _dual.Stages[i], $"model.{dualIndices[i]}");
            LoadBlock(source, _stages[primaryCount], "model.29");
            b = 29;
        }
        LoadBlock(source, _topDown4, $"model.{b + 3}");
        LoadBlock(source, _topDown3, $"model.{b + 6}");
        LoadBlock(source, _down3, $"model.{b + 7}");
        LoadBlock(source, _bottomUp4, $"model.{b + 9}");
        LoadBlock(source, _down4, $"model.{b + 10}");
        LoadBlock(source, _bottomUp5, $"model.{b + 12}");
        _head.LoadTorchWeights(source, $"model.{b + 13}");
    }

    private static void LoadBlock(TorchTensorSource source, LayerBase<T> block, string prefix)
    {
        switch (block)
        {
            case YoloConv<T> conv: conv.LoadTorchWeights(source, prefix); break;
            case C2fBlock<T> c2f: c2f.LoadTorchWeights(source, prefix); break;
            case C3k2Block<T> c3k2: c3k2.LoadTorchWeights(source, prefix); break;
            case C3kBlock<T> c3k: c3k.LoadTorchWeights(source, prefix); break;
            case SPPFLayer<T> sppf: sppf.LoadTorchWeights(source, prefix); break;
            case C2PSABlock<T> c2psa: c2psa.LoadTorchWeights(source, prefix); break;
            case A2C2fBlock<T> a2c2f: a2c2f.LoadTorchWeights(source, prefix); break;
            case RepNCSPELAN4Block<T> elan: elan.LoadTorchWeights(source, prefix); break;
            case ADownBlock<T> adown: adown.LoadTorchWeights(source, prefix); break;
            case SPPELANBlock<T> sppelan: sppelan.LoadTorchWeights(source, prefix); break;
            default: throw new NotSupportedException($"No ultralytics weight mapping for {block.GetType().Name} at {prefix}.");
        }
    }
}

/// <summary>What the training forward returns: the raw head outputs the ultralytics losses read.</summary>
/// <param name="OneToMany">The one-to-many branches (the only ones before YOLO26).</param>
/// <param name="OneToOne">YOLO26's one-to-one branches, over detached features; null otherwise.</param>
/// <param name="Prototypes">The prototypes <c>[B, nm, H/4, W/4]</c>.</param>
/// <param name="Semantic">YOLO26's semantic logits <c>[B, nc, H/8, W/8]</c>; null otherwise.</param>
/// <param name="Levels">Height and width of the P3, P4 and P5 maps.</param>
internal sealed record YoloSegmentationTrainingOutputs<T>(
    YoloSegmentationRawOutputs<T> OneToMany, YoloSegmentationRawOutputs<T>? OneToOne, Tensor<T> Prototypes,
    Tensor<T>? Semantic, (int Height, int Width)[] Levels);
