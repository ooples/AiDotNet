using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using System.Linq;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;

// YOLOv10's own blocks and layout (Wang et al. 2024, "YOLOv10: Real-Time End-to-End Object Detection", section 3.2;
// ultralytics/nn/modules/block.py SCDown, CIB, C2fCIB, RepVGGDW and cfg/models/v10). Rank-4 [batch, channels, H, W].

/// <summary>
/// YOLOv10's spatial-channel decoupled downsampling: a 1x1 Conv sets the width, then a depth-wise 3x3 stride-2
/// convolution with batch norm and no activation halves the resolution.
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.DownSampling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, TestInputShape = "1, 4, 8, 8", TestConstructorArgs = "8")]
[AutoParameters]
internal partial class SCDownBlock<T> : LayerBase<T>, IShapeContract
{
    private readonly int _outChannels;
    private readonly YoloConv<T> _cv1;
    private readonly YoloConv<T> _cv2;

    /// <summary>Creates the block: <c>SCDown(c1, outChannels, 3, 2)</c>.</summary>
    public SCDownBlock([LayerState] int outChannels)
        : base(new[] { -1, -1, -1 }, new[] { outChannels, -1, -1 }, (IActivationFunction<T>)new IdentityActivation<T>())
    {
        _outChannels = outChannels;
        _cv1 = new YoloConv<T>(outChannels);
        _cv2 = new YoloConv<T>(outChannels, 3, 2, groups: outChannels, act: false);
    }

    internal IEnumerable<LayerBase<T>> Children() { yield return _cv1; yield return _cv2; }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 4 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outChannels)),
        new OutputAxisContract(TensorAxis.Height, AxisRelation.Window(TensorAxis.Height, 3, 2, 1)),
        new OutputAxisContract(TensorAxis.Width, AxisRelation.Window(TensorAxis.Width, 3, 2, 1)),
    };

    /// <inheritdoc/>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Convolutional;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);
        return _cv2.Forward(_cv1.Forward(input));
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate) { foreach (var l in Children()) l.UpdateParameters(learningRate); }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining) { base.SetTrainingMode(isTraining); foreach (var l in Children()) l.SetTrainingMode(isTraining); }

    /// <inheritdoc/>
    public override void ResetState() { foreach (var l in Children()) l.ResetState(); }

    /// <summary>Loads the weights from an ultralytics state dict under <paramref name="prefix"/>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        _cv1.LoadTorchWeights(source, prefix + ".cv1");
        _cv2.LoadTorchWeights(source, prefix + ".cv2");
    }
}

/// <summary>
/// YOLOv10's compact inverted block: depth-wise 3x3, 1x1 to twice the width, depth-wise 3x3, 1x1 back and depth-wise
/// 3x3, optionally added to the input.
/// </summary>
/// <remarks>
/// With <c>largeKernel</c> the middle depth-wise convolution is the reference's <c>RepVGGDW</c>: a 7x7 and a 3x3
/// depth-wise branch, each batch-normalized, summed before the activation. The paper uses it in the small scales only.
/// The widths are those <see cref="C2fCIBBlock{T}"/> gives it (equal input and output, expansion 1).
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = false, ExpectedInputRank = 4, TestInputShape = "1, 4, 8, 8", TestConstructorArgs = "4, true, true")]
[AutoParameters]
internal partial class CIBBlock<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly bool _shortcut;
    private readonly bool _largeKernel;
    private readonly YoloConv<T> _spatialIn;
    private readonly YoloConv<T> _expand;
    private readonly List<YoloConv<T>> _middle;
    private readonly YoloConv<T> _reduce;
    private readonly YoloConv<T> _spatialOut;
    private readonly IActivationFunction<T> _silu = new SiLUActivation<T>();

    /// <summary>Creates the block: <c>CIB(channels, channels, shortcut, e=1.0, lk=largeKernel)</c>.</summary>
    public CIBBlock([LayerState] int channels, [LayerState] bool shortcut = true, [LayerState] bool largeKernel = false)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 }, (IActivationFunction<T>)new IdentityActivation<T>())
    {
        _channels = channels;
        _shortcut = shortcut;
        _largeKernel = largeKernel;
        int wide = 2 * channels;
        _spatialIn = new YoloConv<T>(channels, 3, groups: channels);
        _expand = new YoloConv<T>(wide);
        _middle = largeKernel
            ? new List<YoloConv<T>> { new(wide, 7, groups: wide, act: false), new(wide, 3, groups: wide, act: false) }
            : new List<YoloConv<T>> { new(wide, 3, groups: wide) };
        _reduce = new YoloConv<T>(channels);
        _spatialOut = new YoloConv<T>(channels, 3, groups: channels);
    }

    internal IEnumerable<LayerBase<T>> Children()
    {
        yield return _spatialIn; yield return _expand;
        foreach (var m in _middle) yield return m;
        yield return _reduce; yield return _spatialOut;
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 4 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_channels)),
        new OutputAxisContract(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
        new OutputAxisContract(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
    };

    /// <inheritdoc/>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Identity;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);
        var x = _expand.Forward(_spatialIn.Forward(input));
        x = _largeKernel
            ? _silu.Activate(AiDotNetEngine.Current.TensorAdd(_middle[0].Forward(x), _middle[1].Forward(x)))
            : _middle[0].Forward(x);
        x = _spatialOut.Forward(_reduce.Forward(x));
        return _shortcut ? BackboneOps<T>.AddResidual(x, input) : x;
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate) { foreach (var l in Children()) l.UpdateParameters(learningRate); }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining) { base.SetTrainingMode(isTraining); foreach (var l in Children()) l.SetTrainingMode(isTraining); }

    /// <inheritdoc/>
    public override void ResetState() { foreach (var l in Children()) l.ResetState(); }

    /// <summary>Loads the weights from an ultralytics state dict under <paramref name="prefix"/>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        _spatialIn.LoadTorchWeights(source, prefix + ".cv1.0");
        _expand.LoadTorchWeights(source, prefix + ".cv1.1");
        if (_largeKernel)
        {
            _middle[0].LoadTorchWeights(source, prefix + ".cv1.2.conv");
            _middle[1].LoadTorchWeights(source, prefix + ".cv1.2.conv1");
        }
        else
        {
            _middle[0].LoadTorchWeights(source, prefix + ".cv1.2");
        }
        _reduce.LoadTorchWeights(source, prefix + ".cv1.3");
        _spatialOut.LoadTorchWeights(source, prefix + ".cv1.4");
    }
}

/// <summary>YOLOv10's <c>C2fCIB</c>: the C2f block with compact inverted blocks in place of its bottlenecks.</summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.FeatureFusion)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, TestInputShape = "1, 4, 8, 8", TestConstructorArgs = "8, 1, true, false")]
[AutoParameters]
internal partial class C2fCIBBlock<T> : LayerBase<T>, IShapeContract
{
    private readonly int _outChannels;
    private readonly int _depth;
    private readonly bool _shortcut;
    private readonly bool _largeKernel;
    private readonly YoloConv<T> _cv1a;
    private readonly YoloConv<T> _cv1b;
    private readonly List<CIBBlock<T>> _blocks;
    private readonly YoloConv<T> _cv2;

    /// <summary>Creates the block: <c>C2fCIB(c1, outChannels, depth, shortcut, lk=largeKernel)</c>.</summary>
    public C2fCIBBlock([LayerState] int outChannels, [LayerState] int depth, [LayerState] bool shortcut = true, [LayerState] bool largeKernel = false)
        : base(new[] { -1, -1, -1 }, new[] { outChannels, -1, -1 }, (IActivationFunction<T>)new IdentityActivation<T>())
    {
        _outChannels = outChannels;
        _depth = depth;
        _shortcut = shortcut;
        _largeKernel = largeKernel;
        int hidden = Math.Max(1, outChannels / 2);
        _cv1a = new YoloConv<T>(hidden);
        _cv1b = new YoloConv<T>(hidden);
        _blocks = Enumerable.Range(0, Math.Max(1, depth)).Select(_ => new CIBBlock<T>(hidden, shortcut, largeKernel)).ToList();
        _cv2 = new YoloConv<T>(outChannels);
    }

    internal IEnumerable<LayerBase<T>> Children()
    {
        yield return _cv1a; yield return _cv1b;
        foreach (var b in _blocks) yield return b;
        yield return _cv2;
    }

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 4 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outChannels)),
        new OutputAxisContract(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
        new OutputAxisContract(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
    };

    /// <inheritdoc/>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Convolutional;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);
        var parts = new List<Tensor<T>> { _cv1a.Forward(input), _cv1b.Forward(input) };
        foreach (var block in _blocks) parts.Add(block.Forward(parts[^1]));
        return _cv2.Forward(AiDotNetEngine.Current.TensorConcatenate(parts.ToArray(), axis: 1));
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate) { foreach (var l in Children()) l.UpdateParameters(learningRate); }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining) { base.SetTrainingMode(isTraining); foreach (var l in Children()) l.SetTrainingMode(isTraining); }

    /// <inheritdoc/>
    public override void ResetState() { foreach (var l in Children()) l.ResetState(); }

    /// <summary>Loads the weights from an ultralytics state dict under <paramref name="prefix"/>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        int hidden = _cv1a.OutChannels;
        _cv1a.LoadTorchWeightRows(source, prefix + ".cv1", 2 * hidden, YoloTorchWeights.Range(0, hidden));
        _cv1b.LoadTorchWeightRows(source, prefix + ".cv1", 2 * hidden, YoloTorchWeights.Range(hidden, hidden));
        for (int i = 0; i < _blocks.Count; i++) _blocks[i].LoadTorchWeights(source, $"{prefix}.m.{i}");
        _cv2.LoadTorchWeights(source, prefix + ".cv2");
    }
}

/// <summary>
/// YOLOv10's backbone (yolov10n/s/m/b/l/x.yaml): YOLOv8's stages with spatial-channel decoupled downsampling to P4 and
/// P5, compact inverted blocks where the size's YAML has them, and partial self-attention after SPPF.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
// Part of YOLOv10, not a model of its own: the detector carries the model metadata.
[ModelMetadataExempt]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
internal sealed partial class YOLOv10Backbone<T> : YoloStagedBackboneBase<T>
{
    /// <summary>Creates the backbone at the options' size.</summary>
    public YOLOv10Backbone(YoloBackboneOptions? options = null)
        : base($"YOLOv10Backbone-{YoloBackboneOptions.OrDefault(options).Size}", YoloBackboneOptions.OrDefault(options))
    {
        var resolved = YoloBackboneOptions.OrDefault(options);
        resolved.Validate();
        foreach (var stage in CreateStages(resolved.Size)) AddStage(stage);
        var s = YoloScale.ForV10(resolved.Size);
        CompleteStages(new[] { 4, 6, 10 }, new[] { s.Channels(256), s.Channels(512), s.Channels(1024) });
    }

    internal static List<LayerBase<T>> CreateStages(ModelSize size)
    {
        var s = YoloScale.ForV10(size);
        int c64 = s.Channels(64), c128 = s.Channels(128), c256 = s.Channels(256), c512 = s.Channels(512), c1024 = s.Channels(1024);
        return new List<LayerBase<T>>
        {
            new YoloConv<T>(c64, 3, 2),                       // 0  P1/2
            new YoloConv<T>(c128, 3, 2),                      // 1  P2/4
            new C2fBlock<T>(c128, s.Repeats(3), true),        // 2
            new YoloConv<T>(c256, 3, 2),                      // 3  P3/8
            new C2fBlock<T>(c256, s.Repeats(6), true),        // 4  -> P3
            new SCDownBlock<T>(c512),                         // 5  P4/16
            size == ModelSize.XLarge                          // 6  -> P4
                ? (LayerBase<T>)new C2fCIBBlock<T>(c512, s.Repeats(6))
                : new C2fBlock<T>(c512, s.Repeats(6), true),
            new SCDownBlock<T>(c1024),                        // 7  P5/32
            size == ModelSize.Nano                            // 8
                ? (LayerBase<T>)new C2fBlock<T>(c1024, s.Repeats(3), true)
                : new C2fCIBBlock<T>(c1024, s.Repeats(3), largeKernel: size == ModelSize.Small),
            new SPPFLayer<T>(c1024, c1024, 5),                // 9
            new C2PSABlock<T>(c1024, 1),                      // 10 PSA -> P5
        };
    }

    /// <inheritdoc/>
    private protected override void LoadStage(TorchTensorSource source, LayerBase<T> stage, string prefix)
    {
        if (stage is C2PSABlock<T> psa) psa.LoadTorchPsaWeights(source, prefix);
        else base.LoadStage(source, stage, prefix);
    }
}

/// <summary>
/// YOLOv10's PAN-FPN neck (the head section of yolov10n/s/m/b/l/x.yaml): YOLOv8's, with a decoupled downsampling into P5
/// and compact inverted blocks at the levels the size's YAML gives them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
// Part of YOLOv10, not a model of its own: the detector carries the model metadata.
[ModelMetadataExempt]
internal sealed partial class YOLOv10Neck<T> : YoloPanNeckBase<T>
{
    /// <summary>Creates the neck at the given size.</summary>
    public YOLOv10Neck(ModelSize size)
        : base("YOLOv10-PAN", BuildBlocks(size))
    {
    }

    internal static YoloPanBlocks<T> BuildBlocks(ModelSize size)
    {
        var s = YoloScale.ForV10(size);
        int c256 = s.Channels(256), c512 = s.Channels(512), c1024 = s.Channels(1024);
        int n = s.Repeats(3);
        bool small = size == ModelSize.Nano || size == ModelSize.Small;
        bool large = size == ModelSize.Balanced || size == ModelSize.Large || size == ModelSize.XLarge;
        LayerBase<T> down4 = new SCDownBlock<T>(c512);
        return new YoloPanBlocks<T>(
            topDown4: large ? (LayerBase<T>)new C2fCIBBlock<T>(c512, n) : new C2fBlock<T>(c512, n, false),
            topDown3: new C2fBlock<T>(c256, n, false),
            down3: new YoloConv<T>(c256, 3, 2),
            bottomUp4: small ? (LayerBase<T>)new C2fBlock<T>(c512, n, false) : new C2fCIBBlock<T>(c512, n),
            down4: down4,
            bottomUp5: new C2fCIBBlock<T>(c1024, n, largeKernel: small),
            levelChannels: new[] { c256, c512, c1024 });
    }
}
